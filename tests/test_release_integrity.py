"""CPU-only integrity, math, config, dataset, and privacy tests for the RASE release."""
from __future__ import annotations

import json
import py_compile
import re
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_all_python_files_compile():
    py_files = sorted(p for p in ROOT.rglob("*.py") if "__pycache__" not in p.parts)
    assert len(py_files) >= 40
    for p in py_files:
        py_compile.compile(str(p), doraise=True)


def test_core_imports():
    from knowledgeedit.adapters.generated import GeneratedAdapter  # noqa: F401
    from knowledgeedit.adapters.grace import GraceAdapter  # noqa: F401
    from knowledgeedit.adapters.in_context import InContextAdapter  # noqa: F401
    from knowledgeedit.dataset.loaders import load  # noqa: F401
    from knowledgeedit.editors.alphaedit.main import AlphaEditEditor  # noqa: F401
    from knowledgeedit.editors.ft.main import FTEditor  # noqa: F401
    from knowledgeedit.editors.lyaplock.main import LyaplockEditor  # noqa: F401
    from knowledgeedit.editors.memit.main import MemitEditor  # noqa: F401
    from knowledgeedit.editors.rase import ConsensusState, HistoryDirectionSolver, RASEEditor, RASEHyperParams, cascade_residual  # noqa: F401
    from knowledgeedit.editors.rome.main import RomeEditor  # noqa: F401
    from knowledgeedit.evaluation.criteria import em_success_legal  # noqa: F401
    from knowledgeedit.evaluation.validation_metrics import success, summarize_job  # noqa: F401
    from knowledgeedit.wrappers.lyaplock import LyapLockState  # noqa: F401
    from knowledgeedit.wrappers.prune import PruneState  # noqa: F401
    assert em_success_legal("第一百一十四条", "第114条")


@pytest.mark.parametrize(
    "rel,n_cases,n_train,n_eval",
    [
        ("data/law_ku", 400, 1600, 800),
        ("data/med_ku", 190, 386, 190),
        ("data/validation/law_ku_val", 100, 400, 200),
        ("data/validation/med_ku_val", 25, 58, 25),
    ],
)
def test_datasets_load_and_match_paper_stats(rel, n_cases, n_train, n_eval):
    from knowledgeedit.dataset.loaders import load
    ds = load(ROOT / rel, verify_manifest=True)
    assert len(ds.cases) == n_cases
    assert len(ds.cascade_train) == n_train
    assert len(ds.cascade_test) == n_eval
    # Zero prompt overlap between held-out C_eval and primary or C_train prompts
    train_or_primary = {c.rewrite.prompt for c in ds.cases} | {r["prompt"] for r in ds.cascade_train}
    eval_prompts = {r["prompt"] for r in ds.cascade_test}
    assert not (train_or_primary & eval_prompts)


def test_fixed_orders_are_exact_permutations():
    from knowledgeedit.dataset.loaders import load
    for name, ds_rel, ord_rel in [
        ("law_ku", "data/law_ku", "data/orders/law_ku.json"),
        ("med_ku", "data/med_ku", "data/orders/med_ku.json"),
    ]:
        ds = load(ROOT / ds_rel, verify_manifest=True)
        want = set(ds.cases_by_id.keys())
        orders = json.loads((ROOT / ord_rel).read_text(encoding="utf-8"))
        for seed in ("42", "43", "44"):
            seq = orders[seed]
            assert len(seq) == len(want) and set(seq) == want, f"{name} seed {seed} invalid"


def test_rase_configs_match_table5():
    from knowledgeedit.editors.rase import RASEHyperParams
    for model in ("Meta-Llama-3-8B", "Qwen2-7B"):
        hp = RASEHyperParams.from_json(ROOT / f"configs/rase/{model}.json")
        assert hp.layers == [4, 5, 6, 7, 8]
        assert hp.v_num_grad_steps == 25
        assert hp.v_lr == 0.04
        assert hp.clamp_norm_factor == 0.5
        assert hp.cascade_optimization_steps == 8
        assert hp.cascade_steps == 3
        assert hp.constraint_weight == 0.8
        assert hp.mom2_update_weight == 15000
        assert hp.consensus_beta == 0.7
        assert hp.history_key_strength == 1.0
        assert hp.cascade_weighting == "cosine"
        assert hp.consensus_mode == "local"
        assert hp.use_history_key is True
        assert hp.use_cascade is True


def test_all_baseline_configs_parse():
    cfgs = sorted((ROOT / "configs/baselines").glob("*.json"))
    assert len(cfgs) == 22  # 11 baselines x 2 models
    for p in cfgs:
        data = json.loads(p.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and data


def test_rase_core_equations():
    from knowledgeedit.editors.rase.consensus import ConsensusState
    from knowledgeedit.editors.rase.equations import cascade_residual
    from knowledgeedit.editors.rase.history_direction import solve_with_history

    # Eq. (2) & Eq. (9): one-hop neighbor EMA
    cs = ConsensusState(beta=0.7, mode="local")
    init0, info0 = cs.get_initial_residual(8, neighbor_ids=["u1"])
    assert init0 is None and info0["n_matched"] == 0
    r1 = torch.tensor([1.0, 3.0])
    r2 = torch.tensor([5.0, 1.0])
    cs.update(8, r1, unit_id="u1")
    cs.update(8, r2, unit_id="u2")
    init1, info1 = cs.get_initial_residual(8, neighbor_ids=["u1", "u2"])
    assert info1["n_matched"] == 2
    assert torch.allclose(init1, 0.3 * (r1 + r2) / 2.0, atol=1e-6)
    init_zero, _ = cs.get_initial_residual(8, neighbor_ids=["u1"], mode="zero")
    assert init_zero is None

    # Eq. (5) & Eq. (6): affine cosine weighting vs uniform + zero-mass fallback
    anchor = torch.zeros(2)
    g_self = torch.tensor([1.0, 0.0])
    g_pos = torch.tensor([1.0, 0.0])   # cos=+1 -> G=1.0
    g_neg = torch.tensor([-1.0, 0.0])  # cos=-1 -> G=0.0
    t_pos = torch.tensor([2.0, 0.0])
    t_neg = torch.tensor([0.0, 2.0])
    r_cos = cascade_residual(anchor, g_self, [t_pos, t_neg], [g_pos, g_neg], references=[anchor, anchor], weighting="cosine")
    assert torch.allclose(r_cos, torch.tensor([2.0, 0.0]), atol=1e-6)
    r_uni = cascade_residual(anchor, g_self, [t_pos, t_neg], [g_pos, g_neg], references=[anchor, anchor], weighting="uniform")
    assert torch.allclose(r_uni, torch.tensor([1.0, 1.0]), atol=1e-6)
    r_zero = cascade_residual(anchor, g_self, [t_neg], [g_neg], references=[anchor], weighting="cosine")
    assert torch.allclose(r_zero, torch.zeros(2), atol=1e-6)

    # Eq. (8): double-precision constrained linear system
    cov = torch.eye(3)
    keys = torch.tensor([[1.0], [0.5], [-0.5]])
    hist = torch.tensor([[0.0], [1.0], [0.0]])
    sol = solve_with_history(cov, keys, hist, background_weight=2.0, strength=3.0)
    lhs = (2.0 * cov.double() + keys.double() @ keys.double().T + 3.0 * hist.double() @ hist.double().T) @ sol
    assert torch.allclose(lhs, keys.double(), atol=1e-10)


def test_privacy_and_hygiene_scan():
    forbidden = [
        "/home/",
        "u22502058",
        "zjw",
        "medlasa",
        "AAAI",
        "DMXAPI",
        "env_zjw",
        "history_guard",
        "cov_guard",
        "gradsim",
        "tune_medical",
        "baseline_balanced",
        "v3a",
        "v4a",
        "qm_kl4",
    ]
    pat = re.compile("|".join(re.escape(w) for w in forbidden), re.IGNORECASE)
    hits = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts or ".pytest_cache" in p.parts:
            continue
        if p.name == "test_release_integrity.py":
            continue
        if p.suffix.lower() not in {".py", ".json", ".md", ".yml", ".yaml", ".toml", ".txt", ""}:
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for m in pat.finditer(txt):
            hits.append(f"{p.relative_to(ROOT)}: {m.group(0)}")
            if len(hits) >= 20:
                break
    assert not hits, "Forbidden strings found:\n" + "\n".join(hits)
