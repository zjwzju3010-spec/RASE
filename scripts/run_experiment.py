"""Unified supervision-matched runner for RASE and all 11 baselines."""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SUPPORTED_METHODS = (
    "unedited", "ft", "rome", "memit", "prune", "alphaedit",
    "lyaplock", "chainedit", "sgr_memit", "rase", "grace", "ice", "ike",
)
ADAPTER_METHODS = {"grace", "ice", "ike", "chainedit", "sgr_memit"}
DATASET_MAP = {
    "law_ku": ("data/law_ku", "data/validation/law_ku_val", "data/orders/law_ku.json", "legal_zh"),
    "med_ku": ("data/med_ku", "data/validation/med_ku_val", "data/orders/med_ku.json", "plain"),
}


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RASE or baseline sequential/single editing.")
    parser.add_argument("--model", required=True, choices=("Meta-Llama-3-8B", "Qwen2-7B"))
    parser.add_argument("--dataset", required=True, choices=("law_ku", "med_ku"))
    parser.add_argument("--method", required=True, choices=SUPPORTED_METHODS)
    parser.add_argument("--seed", type=int, default=42, choices=(42, 43, 44))
    parser.add_argument("--protocol", default="sequential", choices=("sequential", "single"))
    parser.add_argument("--out-dir", required=True, help="Output directory for run artifacts.")
    parser.add_argument("--limit", type=int, default=None, help="Optional case limit for smoke testing.")
    # Paper ablation flags for RASE (Table 4, Table 15, Table 16, Table 17)
    parser.add_argument("--weighting", choices=("cosine", "uniform"), default="cosine")
    parser.add_argument("--s-casc", type=int, default=None)
    parser.add_argument("--no-cascade", action="store_true")
    parser.add_argument("--no-consensus", action="store_true")
    parser.add_argument("--no-history-key", action="store_true")
    args = parser.parse_args()

    import torch
    from knowledgeedit.common.seeding import set_seed
    from knowledgeedit.dataset.loaders import load
    from knowledgeedit.evaluation import metrics
    from knowledgeedit.evaluation.runner import RunConfig, build_request, create_editor_and_context, neighbor_index
    from knowledgeedit.evaluation.validation_metrics import summarize_job
    from knowledgeedit.experiments.baseline_protocol import expand_training_request, training_bundle
    from knowledgeedit.models.loader import load_model_and_tok

    ds_rel, val_rel, order_rel, templates = DATASET_MAP[args.dataset]
    ds = load(ROOT / ds_rel, verify_manifest=True)
    orders = json.loads((ROOT / order_rel).read_text(encoding="utf-8"))
    order = list(orders[str(args.seed)])
    if args.limit is not None:
        order = order[: args.limit]

    out_dir = Path(args.out_dir)
    (out_dir / "per_case").mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()

    model, tok = load_model_and_tok(args.model)
    adj = neighbor_index(ds)
    loc_by_case = {cid: [p for p in ds.locality if p["case_id"] == cid] for cid in order}

    editor = hp = ctx = adapter = None
    if args.method in ADAPTER_METHODS:
        acfg = json.loads((ROOT / f"configs/baselines/{args.method}.{args.model}.json").read_text(encoding="utf-8"))
        val_ds = load(ROOT / val_rel, verify_manifest=True)
        val_bundles = [training_bundle(val_ds, c.case_id) for c in val_ds.cases]
        if args.method in ("ike", "ice"):
            from knowledgeedit.adapters.in_context import InContextAdapter
            adapter = InContextAdapter(model, tok, acfg, val_bundles, args.method)
        elif args.method == "grace":
            from knowledgeedit.adapters.grace import GraceAdapter
            adapter = GraceAdapter(model, tok, acfg)
        else:
            from knowledgeedit.adapters.generated import GeneratedAdapter
            adapter = GeneratedAdapter(model, tok, acfg, args.method, out_dir / "preprocessing")
            adapter.prepare([training_bundle(ds, cid) for cid in order])

    if args.method not in {"unedited", "grace", "ice", "ike"}:
        if args.method == "rase":
            hp_path = str(ROOT / f"configs/rase/{args.model}.json")
            core_method, wrapper = "rase", None
        elif args.method in ("chainedit", "sgr_memit"):
            hp_path = str(ROOT / f"configs/baselines/memit.{args.model}.json")
            core_method, wrapper = "memit", None
        elif args.method == "prune":
            hp_path = str(ROOT / f"configs/baselines/prune.{args.model}.json")
            core_method, wrapper = "memit", "prune"
        else:
            hp_path = str(ROOT / f"configs/baselines/{args.method}.{args.model}.json")
            core_method, wrapper = args.method, None

        rcfg = RunConfig(model_name=args.model, method=core_method, hparams_path=hp_path,
                         seed=args.seed, templates=templates, wrapper=wrapper)
        editor, hp, ctx = create_editor_and_context(rcfg, model, tok)

        if args.method == "rase":
            hp.cascade_weighting = args.weighting
            if args.s_casc is not None:
                hp.cascade_optimization_steps = int(args.s_casc)
            if args.no_cascade:
                hp.use_cascade = False
            if args.no_consensus:
                hp.consensus_mode = "zero"
                ctx.consensus = None
            if args.no_history_key:
                hp.use_history_key = False
                from knowledgeedit.editors.rase.cov_backend import CovSolver
                ctx.cov_provider = CovSolver(model=model, tok=tok, hparams=hp)

    # Snapshot editable weights for single-edit control protocol (Table 18)
    base_weights = {}
    if args.protocol == "single" and hp is not None:
        param_dict = dict(model.named_parameters())
        for layer in hp.layers:
            name = hp.rewrite_module_tmp.format(layer)
            if not name.endswith(".weight"):
                name += ".weight"
            base_weights[name] = param_dict[name].detach().cpu().clone()

    def evaluate(cid: str, full: bool = True) -> dict:
        c = ds.cases_by_id[cid]
        res = {
            "rewrite": metrics.eval_rewrite_prompts(model, tok, c, [c.rewrite.prompt]),
            "cascade": metrics.eval_cascade_rows(model, tok, ds.cascade_pairs_for(cid, "test")),
        }
        raw = [("rewrite", [{"distractors": list(c.distractors)}]), ("cascade", ds.cascade_pairs_for(cid, "test"))]
        if full:
            res.update(
                cascade_train=metrics.eval_cascade_rows(model, tok, ds.cascade_pairs_for(cid, "train")),
                paraphrase=metrics.eval_rewrite_prompts(model, tok, c, list(ds.paraphrases[cid])),
                locality=metrics.eval_locality_rows(model, tok, loc_by_case[cid]),
            )
            for row, s in zip(loc_by_case[cid], res["locality"]):
                s.update(domain=row.get("domain"), scope=row.get("scope"))
            raw += [
                ("cascade_train", ds.cascade_pairs_for(cid, "train")),
                ("paraphrase", [{"distractors": list(c.distractors)} for _ in ds.paraphrases[cid]]),
                ("locality", loc_by_case[cid]),
            ]
        for kind, probes in raw:
            for row, s in zip(probes, res[kind]):
                s["distractors"] = list(row.get("distractors") or [])
        return res

    # Pre-edit evaluation
    pre = {cid: evaluate(cid, full=True) for cid in order}
    save_json(out_dir / "pre_edit.json", pre)

    rows = []
    checkpoints = []
    t_start = time.time()
    for step, cid in enumerate(order, 1):
        if args.protocol == "single":
            if adapter is not None:
                adapter.reset()
            if base_weights:
                param_dict = dict(model.named_parameters())
                with torch.no_grad():
                    for k, v in base_weights.items():
                        param_dict[k].copy_(v)
                editor, hp, ctx = create_editor_and_context(rcfg, model, tok)

        t0 = time.time()
        diag = {}
        if editor is not None or adapter is not None:
            req = build_request(ds, ds.cases_by_id[cid], adj)
            requests = expand_training_request(req)
            adapter_diag = {}
            if adapter is not None and args.method in ("sgr_memit", "chainedit"):
                requests, adapter_diag = adapter.transform(requests)
            if editor is None:
                diag = adapter.apply(requests)
            else:
                batches = [[req]] if args.method == "rase" else ([[r] for r in requests] if args.method == "rome" else [requests])
                for batch in batches:
                    result = editor.apply_edit(model, tok, batch, hp, ctx)
                    if not result.ok:
                        raise RuntimeError(result.diagnostics)
                    if ctx.prune is not None and result.layer_deltas is not None:
                        ctx.prune.accumulate(result.layer_deltas)
                    diag = copy.deepcopy(result.diagnostics)
                diag.update(adapter_diag)
        elapsed = time.time() - t0
        imm = pre[cid] if args.method == "unedited" else evaluate(cid, full=True)
        row = {
            "step": step,
            "case_id": cid,
            "apply": {"diagnostics": diag, "elapsed": elapsed, "candidate_seconds": elapsed},
            "guard": {"rejected": False, "alpha": 1.0},
            "immediate": imm,
        }
        save_json(out_dir / "per_case" / f"{step:04d}_{cid}.json", row)
        rows.append(row)

        if args.protocol == "sequential" and step % 20 == 0:
            checkpoints.append({"step": step, "cases": {c: evaluate(c, full=False) for c in order[:step]}})

    if ctx is not None and ctx.prune is not None and args.protocol == "sequential":
        ctx.prune.shrink_and_apply(model)

    final = {cid: evaluate(cid, full=True) for cid in order}
    save_json(out_dir / "final.json", final)

    manifest = {
        "model": args.model,
        "dataset": args.dataset,
        "method": args.method,
        "seed": args.seed,
        "protocol": args.protocol,
        "order": order,
        "elapsed_seconds": time.time() - t_start,
        "total_gradient_updates": 0,
        "peak_cuda_allocated_GiB": torch.cuda.max_memory_allocated() / (1024 ** 3),
    }
    job = {"model": args.model, "dataset": args.dataset, "method": args.method, "seed": args.seed, "protocol": args.protocol}
    summary = summarize_job(job, manifest, pre, rows, final, checkpoints)
    save_json(out_dir / "run_manifest.json", manifest)
    save_json(out_dir / "metrics.json", summary)
    print(f"Done: {args.method} | {args.model} | {args.dataset} | seed={args.seed} -> {out_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
