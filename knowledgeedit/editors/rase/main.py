"""RASE per-step 5-stage editing pipeline (Algorithm 1 in Appendix A)."""
from __future__ import annotations

import time
from dataclasses import replace

import torch

from knowledgeedit.common import nethook
from knowledgeedit.editors.base import ApplyResult, EditorContext, resolve_subject_carrier
from knowledgeedit.editors.memit.compute_ks import compute_ks
from knowledgeedit.editors.memit.compute_z import compute_z, get_module_input_output_at_words
from knowledgeedit.editors.rase.cov_backend import CovSolver
from knowledgeedit.editors.rase.equations import CASCADE_WEIGHTINGS, cascade_residual
from knowledgeedit.editors.rase.history_direction import HistoryDirectionSolver
from knowledgeedit.editors.rase.hparams import RASEHyperParams


class RASEEditor:
    """Relation-Aware Sequential Editing (CascResidual + SeqConsensus)."""

    name = "rase"

    def apply_edit(self, model, tok, requests, hparams: RASEHyperParams, ctx: EditorContext) -> ApplyResult:
        return apply_edit(model, tok, requests, hparams, ctx)


def _self_request(request) -> dict:
    template, subj, _ = resolve_subject_carrier(request.prompt, request.subject)
    return {"prompt": template, "subject": subj, "target_new": {"str": request.target_new}}


def _cascade_request(request, pair) -> tuple[str, str, dict]:
    prompt, subject, _ = resolve_subject_carrier(pair.prompt, pair.subject or request.subject)
    target = pair.target_new if isinstance(pair.target_new, dict) else {"str": pair.target_new}
    return prompt, subject, {"prompt": prompt, "subject": subject, "target_new": target}


def _gradient_cosines(g_self: torch.Tensor, gradients: list[torch.Tensor]) -> list[float | None]:
    base = g_self.float()
    base_norm = base.norm()
    out = []
    for g in gradients:
        gf = g.float()
        denom = base_norm * gf.norm()
        out.append((torch.dot(base, gf) / denom).clamp(-1.0, 1.0).item() if denom > 1e-12 else None)
    return out


def _validate_hparams(hparams: RASEHyperParams) -> None:
    if hparams.cascade_weighting not in CASCADE_WEIGHTINGS:
        raise ValueError(f"Unknown cascade weighting: {hparams.cascade_weighting!r}")
    if hparams.consensus_mode not in {"local", "zero"}:
        raise ValueError(f"Unknown consensus mode: {hparams.consensus_mode!r}")
    if not hparams.layers or hparams.cascade_steps < 1 or hparams.v_num_grad_steps < hparams.cascade_steps:
        raise ValueError("RASE requires non-empty layers and v_num_grad_steps >= cascade_steps >= 1")


def apply_edit(model, tok, requests, hparams: RASEHyperParams, ctx: EditorContext) -> ApplyResult:
    """Execute Algorithm 1 serially over the supplied editing requests."""
    _validate_hparams(hparams)
    if not requests:
        return ApplyResult(ok=True, case_id=None, layer_deltas=None, diagnostics={"cases": [], "n_cases": 0, "n_ok": 0})

    device = next(model.parameters()).device
    z_layer = hparams.layers[-1]
    template_groups = ctx.templates.nested if (ctx.templates is not None and ctx.templates.nested) else [["{}"]]
    consensus = ctx.consensus if (hparams.consensus_mode == "local" and ctx.consensus is not None) else None

    cov_solver = ctx.cov_provider
    if cov_solver is None:
        cov_solver = CovSolver(model=model, tok=tok, hparams=hparams)
        if hparams.use_history_key and hparams.history_key_strength > 0:
            cov_solver = HistoryDirectionSolver(cov_solver, strength=hparams.history_key_strength)

    weights = {
        f"{hparams.rewrite_module_tmp.format(layer)}.weight": nethook.get_parameter(
            model, f"{hparams.rewrite_module_tmp.format(layer)}.weight"
        )
        for layer in hparams.layers
    }

    summary = {"cases": [], "n_cases": len(requests), "n_ok": 0, "failed": None, "total_time_s": 0.0}
    deltas_acc: dict[int, torch.Tensor] = {}
    t_all = time.perf_counter()

    for index, request in enumerate(requests):
        detail: dict = {"case_id": request.case_id, "index": index}
        case_t0 = time.perf_counter()
        try:
            # Stage 1: Neighbor Consensus Initialization (Eq. 2)
            req = _self_request(request)
            nbr_ids = [str(uid) for uid in request.neighbor_ids if uid != request.unit_id]
            if consensus is not None:
                init, cons_info = consensus.get_initial_residual(
                    z_layer, device=device, neighbor_ids=nbr_ids, mode=hparams.consensus_mode
                )
            else:
                init = None
                cons_info = {"mode": hparams.consensus_mode, "n_matched": 0, "matched_units": [], "history_norm": 0.0}
            detail["consensus"] = cons_info

            # Stage 2: Self Residual Optimization (Eq. 3)
            t0 = time.perf_counter()
            self_result = compute_z(
                model, tok, req, hparams, z_layer, template_groups,
                init_delta=init, return_details=True, gradient_steps=hparams.cascade_steps,
            )
            detail["time_self_opt_s"] = time.perf_counter() - t0
            detail["self_opt_steps"] = self_result.get("steps")
            anchor = self_result["anchor"]
            g_i = self_result["gradient"]

            # Stage 3: Cascade Residual Optimization (Eq. 4 - Eq. 6)
            targets, gradients, anchors, neighbor_details = [], [], [], []
            if hparams.use_cascade and hparams.constraint_weight:
                s_casc = int(hparams.cascade_optimization_steps)
                if s_casc < hparams.cascade_steps:
                    raise ValueError("cascade_optimization_steps (s_casc) must be >= cascade_steps (s_grad)")
                casc_hp = replace(hparams, v_num_grad_steps=s_casc)
                t0 = time.perf_counter()
                for pair in request.cascade_train:
                    prompt, subject, casc_req = _cascade_request(request, pair)
                    pair_t0 = time.perf_counter()
                    res = compute_z(
                        model, tok, casc_req, casc_hp, z_layer, template_groups,
                        return_details=True, gradient_steps=hparams.cascade_steps,
                    )
                    targets.append(res["target"])
                    gradients.append(res["gradient"])
                    anchors.append(res["anchor"])
                    neighbor_details.append({"subject": subject, "prompt": prompt, "steps": res.get("steps"), "time_s": time.perf_counter() - pair_t0})
                detail["time_cascade_opt_s"] = time.perf_counter() - t0

            detail["cascade_count"] = len(targets)
            detail["cascade_neighbors"] = neighbor_details
            detail["neighbor_cosines"] = _gradient_cosines(g_i, gradients)

            cascade = cascade_residual(
                anchor, g_i, targets, gradients,
                references=anchors,
                weighting=hparams.cascade_weighting,
                diagnostics=detail,
            )

            # Stage 4: Residual Fusion (Eq. 7)
            eff_lambda = float(hparams.constraint_weight) if hparams.use_cascade else 0.0
            r_self = self_result["delta"].float()
            fused = r_self + eff_lambda * cascade
            desired = (anchor.float() + fused)[:, None]
            denom = r_self.norm() * cascade.norm()
            detail.update(
                self_norm=r_self.norm().item(),
                cascade_norm=cascade.norm().item(),
                fused_norm=fused.norm().item(),
                self_cascade_cosine=(torch.dot(r_self, cascade) / denom).clamp(-1.0, 1.0).item() if denom > 1e-12 else None,
            )

            # Stage 5: Constrained Weight Update with Atomic Rollback (Eq. 8)
            def current_output():
                return get_module_input_output_at_words(
                    model, tok, z_layer,
                    context_templates=[req["prompt"]],
                    words=[req["subject"]],
                    module_template=hparams.layer_module_tmp,
                    fact_token_strategy=hparams.fact_token,
                )[1].T.float()

            originals = {name: w.detach().cpu().clone() for name, w in weights.items()}
            case_deltas: dict[int, torch.Tensor] = {}
            t0 = time.perf_counter()
            try:
                for q, layer in enumerate(hparams.layers):
                    keys = compute_ks(model, tok, [req], hparams, layer, template_groups).T
                    current = current_output()
                    residual = (desired - current) / (len(hparams.layers) - q)
                    adjusted = cov_solver(hparams.rewrite_module_tmp.format(layer), keys, hparams.mom2_update_weight)
                    update = adjusted @ residual.double().T
                    module = nethook.get_module(model, hparams.rewrite_module_tmp.format(layer))
                    if isinstance(module, torch.nn.Linear):
                        update = update.T
                    name = f"{hparams.rewrite_module_tmp.format(layer)}.weight"
                    if update.shape != weights[name].shape or not torch.isfinite(update).all():
                        raise ValueError(f"Invalid weight update for {name}")
                    with torch.no_grad():
                        weights[name].add_(update.to(weights[name]))
                    if not torch.isfinite(weights[name]).all():
                        raise FloatingPointError(f"Non-finite weights after update in {name}")
                    case_deltas[layer] = update.detach().to("cpu", torch.float32)

                # Update unit-level EMA memory strictly with r_self (Eq. 9)
                if consensus is not None:
                    consensus.update(z_layer, self_result["delta"], unit_id=request.unit_id)
                    detail["consensus_updated"] = True

                # Admit post-edit keys satisfying nu(x) > 0 into H_ell (Eq. 10)
                if isinstance(cov_solver, HistoryDirectionSolver):
                    n_admitted = cov_solver.record_accepted(model, tok, request, hparams, ctx.templates)
                    detail["history_keys_admitted"] = n_admitted
                    detail["history_keys_total"] = len(cov_solver.records)
            except Exception:
                with torch.no_grad():
                    for name, orig in originals.items():
                        weights[name].copy_(orig)
                raise
            detail["time_write_s"] = time.perf_counter() - t0
        except Exception as exc:
            detail["error"] = f"{type(exc).__name__}: {exc}"
            detail["total_time_s"] = time.perf_counter() - case_t0
            summary["failed"] = {"index": index, "case_id": request.case_id, "error": detail["error"]}
            summary["cases"].append(detail)
            break

        detail["total_time_s"] = time.perf_counter() - case_t0
        summary["cases"].append(detail)
        summary["n_ok"] += 1
        for layer, delta in case_deltas.items():
            deltas_acc[layer] = delta if layer not in deltas_acc else deltas_acc[layer] + delta

    summary["total_time_s"] = time.perf_counter() - t_all
    return ApplyResult(
        ok=summary["failed"] is None,
        case_id=requests[0].case_id if len(requests) == 1 else None,
        layer_deltas=deltas_acc or None,
        diagnostics=summary,
    )
