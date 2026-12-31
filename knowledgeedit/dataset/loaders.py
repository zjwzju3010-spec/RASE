"""rase_law_v2 冻结数据集加载器：类型化视图 + 加载期完整性检查。

评测 runner 只经本模块取数，不直接 open() 冻结文件。加载时：
1. 9 文件存在性（缺失给出构建提示）；
2. MANIFEST 哈希核验（默认开启——runner preflight 的第一锚点）；
3. 交叉引用检查（case↔unit、cascade↔case/edge、orders 全量置换）。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from knowledgeedit.common import config
from knowledgeedit.common.io import load_json, sha256_file
from knowledgeedit.dataset import schema as S

REQUIRED_FILES = (
    "knowledge_units.json",
    "legal_knowledge_graph.json",
    "editing_cases.json",
    "cascade_train.json",
    "cascade_test.json",
    "paraphrase_test.json",
    "locality_test.json",
    "sequential_orders.json",
)


@dataclass(frozen=True)
class Rewrite:
    prompt: str
    subject: str
    target_new: str
    target_old: str | None


@dataclass(frozen=True)
class EditCase:
    case_id: str
    unit_id: str
    rewrite: Rewrite
    distractors: tuple[str, ...]
    generation_prompts: tuple[str, ...]
    change_shape: str | None
    raw: dict


@dataclass(frozen=True)
class FrozenDataset:
    units_by_id: dict[str, dict]
    edges_by_id: dict[str, dict]
    cases: tuple[EditCase, ...]
    cases_by_id: dict[str, EditCase]
    case_by_unit: dict[str, EditCase]   # editable unit -> case; derived units need not have cases
    cascade_train: tuple[dict, ...]
    cascade_test: tuple[dict, ...]
    locality: tuple[dict, ...]
    paraphrases: dict[str, tuple[str, ...]]     # case_id -> prompts
    orders: dict                                 # raw sequential_orders payload
    manifest: dict | None

    def order(self, seed: int | str, order_name: str) -> list[str]:
        """取一条编辑顺序（所有方法必须消费同一份 orders 文件）。"""
        by_order = self.orders["orders"][f"seed{seed}"]
        return list(by_order[order_name])

    def cascade_pairs_for(self, case_id: str, split: str) -> list[dict]:
        """某案的级联对（split: 'train' 监督 / 'test' held-out 评分）。"""
        rows = self.cascade_train if split == "train" else self.cascade_test
        return [r for r in rows if r["case_id"] == case_id]


def _load_manifest_checked(fd: Path, verify_hashes: bool) -> dict | None:
    mpath = fd / "MANIFEST.json"
    if not mpath.exists():
        return None
    manifest = load_json(mpath)
    if verify_hashes:
        bad = []
        for name, want in (manifest.get("files") or {}).items():
            got = sha256_file(fd / name)
            if got != want:
                bad.append(f"{name}: {got[:12]} != {want[:12]}")
        if bad:
            raise ValueError(f"MANIFEST 哈希核验失败（数据可能被改动或过期）:\n" + "\n".join(bad))
    return manifest


def load(frozen_dir: Path | None = None, verify_manifest: bool = True) -> FrozenDataset:
    fd = Path(frozen_dir) if frozen_dir else config.frozen_dir()
    missing = [f for f in REQUIRED_FILES if not (fd / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"冻结目录缺文件 {missing}。先运行 `python data/MANIFEST.json verification`。")
    manifest = _load_manifest_checked(fd, verify_manifest)

    units = load_json(fd / "knowledge_units.json")["units"]
    graph = load_json(fd / "legal_knowledge_graph.json")
    cases_raw = load_json(fd / "editing_cases.json")["cases"]
    casc_train = load_json(fd / "cascade_train.json").get("pairs", [])
    casc_eval = load_json(fd / "cascade_test.json").get("pairs", [])
    para_raw = load_json(fd / "paraphrase_test.json").get("paraphrases", [])
    locality = load_json(fd / "locality_test.json").get("probes", [])
    orders = load_json(fd / "sequential_orders.json")

    # ── 加载期交叉引用（schema 校验的另一道独立执行点）──
    unit_ids = {u["unit_id"] for u in units}
    edge_ids = {e["edge_id"] for e in graph["edges"]}
    errors: list[str] = []
    errors += S.check_units(units)
    errors += S.check_graph(graph, unit_ids)
    errors += S.check_cases(cases_raw, unit_ids)
    errors += S.check_cascade(casc_train, {c["case_id"] for c in cases_raw}, edge_ids)
    errors += S.check_cascade(casc_eval, {c["case_id"] for c in cases_raw}, edge_ids)
    train_keys = {(r["case_id"], r["prompt"], r["edge_id"]) for r in casc_train}
    eval_keys = {(r["case_id"], r["prompt"], r["edge_id"]) for r in casc_eval}
    if train_keys & eval_keys:
        errors.append(f"cascade train/test 交集非空: {len(train_keys & eval_keys)} 条")
    errors += S.check_locality(locality, {c["case_id"] for c in cases_raw})
    errors += S.check_orders(orders, {c["case_id"] for c in cases_raw})
    errors += S.check_paraphrases(para_raw, {c["case_id"] for c in cases_raw})
    if errors:
        raise ValueError("数据集加载校验失败:\n" + "\n".join(errors[:30]))

    cases = tuple(
        EditCase(
            case_id=c["case_id"],
            unit_id=c["unit_id"],
            rewrite=Rewrite(
                prompt=c["requested_rewrite"]["prompt"],
                subject=c["requested_rewrite"]["subject"],
                target_new=c["requested_rewrite"]["target_new"],
                target_old=c["requested_rewrite"].get("target_old"),
            ),
            distractors=tuple(c.get("distractors") or []),
            generation_prompts=tuple(c.get("generation_prompts") or []),
            change_shape=c.get("change_shape"),
            raw=c,
        )
        for c in cases_raw
    )
    return FrozenDataset(
        units_by_id={u["unit_id"]: u for u in units},
        edges_by_id={e["edge_id"]: e for e in graph["edges"]},
        cases=cases,
        cases_by_id={c.case_id: c for c in cases},
        case_by_unit={c.unit_id: c for c in cases},
        cascade_train=tuple(casc_train),
        cascade_test=tuple(casc_eval),
        locality=tuple(locality),
        paraphrases={r["case_id"]: tuple(r.get("prompts") or []) for r in para_raw},
        orders=orders,
        manifest=manifest,
    )
