"""Print Table 2 metrics and optional paired bootstrap / McNemar significance test."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from knowledgeedit.evaluation.validation_metrics import success


def _pct(val) -> float:
    return float(val["value"] if isinstance(val, dict) else val) * 100.0


def load_summary(run_dir: Path) -> dict:
    m = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    eff, gen, casc = _pct(m["Eff"]), _pct(m["Gen"]), _pct(m["Casc"])
    cf, ret = _pct(m["Casc_final"]), _pct(m["Ret"])
    sm = _pct(m["main_Stab"]) if m.get("main_Stab") is not None else float("nan")
    sc = _pct(m["cascade_Stab"]) if m.get("cascade_Stab") is not None else float("nan")
    ld, lr = _pct(m["Spec_domain"]), _pct(m["Spec_related"])
    core = [eff, gen, cf, ret, ld, lr]
    score = 6.0 / sum(1.0 / v for v in core) if all(v > 0 for v in core) else float("nan")
    return {
        "Eff": eff, "Gen": gen, "Casc": casc, "Casc_f": cf,
        "Ret": ret, "Stab_m": sm, "Stab_c": sc,
        "Loc_D": ld, "Loc_R": lr, "Score": score, "s/c": float(m.get("mean_edit_seconds", 0.0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize run metrics (Table 2).")
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--compare-baseline", type=Path, default=None)
    args = parser.parse_args()

    print(f"{'Run':<36s} {'Eff':>6s} {'Gen':>6s} {'Casc':>6s} {'Casc_f':>6s} {'Ret':>6s} {'Stab_m':>6s} {'Stab_c':>6s} {'Loc_D':>6s} {'Loc_R':>6s} {'Score':>6s} {'s/c':>5s}")
    print("-" * 114)
    for d in args.run_dirs:
        s = load_summary(d)
        print(
            f"{d.name:<36s} {s['Eff']:6.1f} {s['Gen']:6.1f} {s['Casc']:6.1f} {s['Casc_f']:6.1f} "
            f"{s['Ret']:6.1f} {s['Stab_m']:6.1f} {s['Stab_c']:6.1f} {s['Loc_D']:6.1f} {s['Loc_R']:6.1f} {s['Score']:6.1f} {s['s/c']:5.1f}"
        )

    if args.compare_baseline and len(args.run_dirs) == 1:
        from scipy.stats import binomtest
        f_a = json.loads((args.run_dirs[0] / "final.json").read_text(encoding="utf-8"))
        f_b = json.loads((args.compare_baseline / "final.json").read_text(encoding="utf-8"))
        cids = sorted(set(f_a) & set(f_b))
        b = c = 0
        for cid in cids:
            ok_a = success(f_a[cid]["rewrite"][0])
            ok_b = success(f_b[cid]["rewrite"][0])
            if ok_a and not ok_b:
                b += 1
            elif ok_b and not ok_a:
                c += 1
        p = binomtest(b, b + c, 0.5).pvalue if (b + c) > 0 else 1.0
        print(f"\nPaired McNemar Ret test (n={len(cids)}): b={b}, c={c}, exact two-sided p={p:.4g}")


if __name__ == "__main__":
    main()
