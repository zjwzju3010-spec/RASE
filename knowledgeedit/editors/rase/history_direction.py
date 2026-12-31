"""SeqConsensus soft history-key regularization and admission criterion (Eq. 8 & Eq. 10)."""
from __future__ import annotations

import math
import os
import time
import torch

from knowledgeedit.evaluation.scoring import score_continuation


def solve_with_history(
    cov: torch.Tensor,
    keys: torch.Tensor,
    history: torch.Tensor | None,
    background_weight: float,
    strength: float,
) -> torch.Tensor:
    """Solve Eq. (8): (mu * C_ell + K_ell K_ell^T + eta * H_ell H_ell^T) X_ell = K_ell in float64."""
    if background_weight <= 0 or strength < 0 or not math.isfinite(strength):
        raise ValueError("Invalid covariance/history strength")
    k64 = keys.double()
    system = cov.to(device=k64.device, dtype=torch.float64) * float(background_weight)
    system.addmm_(k64, k64.T)
    if history is not None and history.numel() and strength > 0:
        h64 = history.to(device=k64.device, dtype=torch.float64)
        if h64.ndim != 2 or h64.shape[0] != k64.shape[0]:
            raise ValueError("History key dimension mismatch")
        system.addmm_(h64, h64.T, alpha=float(strength))
    if not torch.isfinite(system).all() or not torch.isfinite(k64).all():
        raise FloatingPointError("Non-finite linear system in Eq. (8)")
    sol = torch.linalg.solve(system, k64)
    if not torch.isfinite(sol).all():
        raise FloatingPointError("Non-finite solution in Eq. (8)")
    return sol


def training_probes(request) -> list[tuple[str, str, str]]:
    """Return (prompt, target_new, target_old) for {p_i} U C_i^{train}."""
    probes = [(request.prompt, request.target_new, request.target_old)]
    for pair in request.cascade_train:
        probes.append((pair.prompt, pair.target_new, pair.target_old))
    return probes


@torch.no_grad()
def score_margins(model, tok, probes: list[tuple[str, str, str]]) -> list[float]:
    """Compute Eq. (10): nu(x) = NLL(t_old | p_x) - NLL(t_new | p_x)."""
    margins = []
    for prompt, t_new, t_old in probes:
        scores = score_continuation(model, tok, prompt, [t_new, t_old], length_norm=False)
        margins.append(float(scores[t_old].nll_sum - scores[t_new].nll_sum))
    return margins


class HistoryDirectionSolver:
    """Maintains CPU float32 post-edit key bank H_ell and solves Eq. (8)."""

    def __init__(self, base_solver, strength: float = 1.0):
        if strength <= 0 or not math.isfinite(strength):
            raise ValueError("history_key_strength must be positive and finite")
        self.base = base_solver
        self.strength = float(strength)
        self.keys: dict[str, torch.Tensor] = {}
        self.records: list[dict] = []
        self.last_diagnostics: dict = {}

    def __call__(self, module_name: str, keys: torch.Tensor, weight: float) -> torch.Tensor:
        history = self.keys.get(module_name)
        n = 0 if history is None else int(history.shape[1])
        self.last_diagnostics[module_name] = {"history_keys": n, "strength": self.strength}
        if n == 0:
            return self.base(module_name, keys, weight)
        out_dev = keys.device
        solve_dev = out_dev if os.environ.get("RASE_GPU_SOLVE") == "1" and torch.cuda.is_available() else torch.device("cpu")
        cov, _ = self.base._mom2(module_name)
        t0 = time.perf_counter()
        adjusted = solve_with_history(cov, keys.to(solve_dev), history, weight, self.strength)
        if adjusted.is_cuda:
            torch.cuda.synchronize(adjusted.device)
        self.last_diagnostics[module_name]["solve_seconds"] = time.perf_counter() - t0
        return adjusted.to(out_dev)

    def append_keys(self, module_keys: dict[str, torch.Tensor], records: list[dict]) -> None:
        if not records:
            return
        for name, value in module_keys.items():
            v = value.detach().float().cpu().clone()
            if v.ndim != 2 or v.shape[1] != len(records) or not torch.isfinite(v).all():
                raise ValueError(f"Invalid history keys for {name}")
            old = self.keys.get(name)
            self.keys[name] = v if old is None else torch.cat([old, v], dim=1)
        self.records.extend(records)

    @torch.no_grad()
    def record_accepted(self, model, tok, request, hparams, templates) -> int:
        """Admit post-edit keys satisfying Eq. (10): nu(x) > 0."""
        from knowledgeedit.editors.memit.compute_ks import compute_ks
        from knowledgeedit.editors.rase.main import _cascade_request, _self_request

        probes = training_probes(request)
        if any(not t_old or t_new == t_old for _, t_new, t_old in probes):
            return 0
        margins = score_margins(model, tok, probes)
        reqs = [_self_request(request)] + [_cascade_request(request, p)[2] for p in request.cascade_train]
        keep = [i for i, m in enumerate(margins) if math.isfinite(m) and m > 0.0]
        if not keep:
            return 0
        kept_reqs = [reqs[i] for i in keep]
        records = [
            {"case_id": request.case_id, "probe_index": i, "kind": "main" if i == 0 else "cascade_train"}
            for i in keep
        ]
        nested = templates.nested if (templates is not None and templates.nested) else [["{}"]]
        layer_keys = {
            hparams.rewrite_module_tmp.format(layer): compute_ks(model, tok, kept_reqs, hparams, layer, nested).T
            for layer in hparams.layers
        }
        self.append_keys(layer_keys, records)
        return len(keep)
