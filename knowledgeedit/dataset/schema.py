"""9 文件冻结数据集的 schema 校验器。

设计原则：schema 校验是纯函数（输入 dict，输出错误列表），管线 S8 与 dataset/loaders 共用。
所有文件禁止包含时间戳（字节级确定性是 MANIFEST 复算的前提）。
"""
from __future__ import annotations

from typing import Any

RELATION_TYPES = {
    "logical_implication",
    "doctrinal_dependency",
    "exception",
    "condition_consequence",
    "interpretative_dependency",
    "normative_hierarchy",
    "untyped",
}

CF_PROVENANCES = {"expert_amendment", "expert_scenario", "llm_frozen", "deterministic_counterfactual"}
EDGE_PROVENANCES = {"expert_link", "expert_derived", "deterministic_derived", "llm_frozen"}
LOCALITY_KINDS = {"A_unrelated", "B_related_unchanged", "C_multihop"}
CHANGE_SHAPES = {"insert", "delete", "replace", "mixed", None}


def _err(errors: list[str], cond: bool, msg: str) -> None:
    if not cond:
        errors.append(msg)


def check_units(units: list[dict]) -> list[str]:
    errors: list[str] = []
    ids = set()
    for u in units:
        uid = u.get("unit_id", "?")
        _err(errors, uid and uid not in ids, f"units: unit_id 缺失或重复: {uid}")
        ids.add(uid)
        src = u.get("source") or {}
        _err(errors, isinstance(src, dict) and src.get("file") and src.get("sha256") and "locator" in src,
             f"units[{uid}]: source 需要 file/sha256/locator")
        _err(errors, u.get("origin") in ("lekube", "lkmbench", "legacy_legal", "medcf", "chembl", "drugmechdb"), f"units[{uid}]: origin 非法")
        _err(errors, bool(u.get("rule_text")), f"units[{uid}]: rule_text 为空")
        cf = u.get("counterfactual")
        if u.get("needs_llm"):
            _err(errors, cf is None, f"units[{uid}]: needs_llm=true 但 counterfactual 非空")
        elif cf is not None:
            _err(errors, cf.get("provenance") in CF_PROVENANCES, f"units[{uid}]: counterfactual.provenance 非法")
            _err(errors, bool(cf.get("scenario")), f"units[{uid}]: counterfactual.scenario 为空")
            if cf.get("provenance") == "llm_frozen":
                _err(errors, isinstance(cf.get("llm_meta"), dict), f"units[{uid}]: llm_frozen 缺 llm_meta")
    return errors


def check_graph(g: dict, unit_ids: set[str]) -> list[str]:
    errors: list[str] = []
    edge_ids = set()
    for e in g.get("edges", []):
        eid = e.get("edge_id", "?")
        _err(errors, eid and eid not in edge_ids, f"graph: edge_id 缺失或重复: {eid}")
        edge_ids.add(eid)
        _err(errors, e.get("target") in unit_ids, f"graph[{eid}]: target 不在单元集")
        if e.get("relation_type") == "normative_hierarchy":
            # 修正案事件边：source 是规范名（如"刑法修正案（十一）(2021)"），非单元 id
            _err(errors, bool(e.get("source")), f"graph[{eid}]: normative_hierarchy 边缺 source_norm")
        else:
            _err(errors, e.get("source") in unit_ids, f"graph[{eid}]: source 不在单元集")
        _err(errors, e.get("relation_type") in RELATION_TYPES, f"graph[{eid}]: relation_type 非法")
        _err(errors, e.get("provenance") in EDGE_PROVENANCES, f"graph[{eid}]: provenance 非法")
        _err(errors, e.get("propagates") in (True, False, None), f"graph[{eid}]: propagates 必须是 true/false/null")
    return errors


def _check_probe(p: dict, prefix: str, require_case: bool = True) -> None:
    if not p.get("prompt"):
        _err([], False, f"{prefix}: prompt 为空")
    if not p.get("target_new"):
        _err([], False, f"{prefix}: target_new 为空")
    if require_case and not p.get("case_id"):
        _err([], False, f"{prefix}: case_id 为空")


def check_cases(cases: list[dict], unit_ids: set[str]) -> list[str]:
    errors: list[str] = []
    seen = set()
    for c in cases:
        cid = c.get("case_id", "?")
        _err(errors, cid and cid not in seen, f"cases: case_id 缺失或重复: {cid}")
        seen.add(cid)
        _err(errors, c.get("unit_id") in unit_ids, f"cases[{cid}]: unit_id 不在单元集")
        rw = c.get("requested_rewrite") or {}
        _check_probe(rw, f"cases[{cid}].requested_rewrite")
        _err(errors, isinstance(c.get("distractors"), list), f"cases[{cid}]: distractors 缺失")
        _err(errors, c.get("change_shape") in CHANGE_SHAPES, f"cases[{cid}]: change_shape 非法")
    return errors


def check_cascade(rows: list[dict], case_ids: set[str], edge_ids: set[str]) -> list[str]:
    errors: list[str] = []
    keys = set()
    for r in rows:
        k = (r.get("case_id"), r.get("prompt"), r.get("edge_id"))
        _err(errors, k not in keys, f"cascade: (case_id,prompt,edge_id) 重复: {k}")
        keys.add(k)
        _err(errors, r.get("case_id") in case_ids, f"cascade: case_id 不存在: {r.get('case_id')}")
        _err(errors, r.get("edge_id") in edge_ids, f"cascade: edge_id 不存在: {r.get('edge_id')}")
        _err(errors, r.get("hop") in (1, 2), f"cascade: hop 非法")
    return errors


def check_locality(rows: list[dict], case_ids: set[str]) -> list[str]:
    errors: list[str] = []
    for r in rows:
        _err(errors, r.get("case_id") in case_ids, f"locality: case_id 不存在: {r.get('case_id')}")
        _err(errors, r.get("kind") in LOCALITY_KINDS, f"locality: kind 非法: {r.get('kind')}")
        _err(errors, bool(r.get("prompt")) and bool(r.get("expected_target")),
             f"locality[{r.get('case_id')}/{r.get('kind')}]: prompt/expected_target 缺失")
    return errors


def check_orders(orders: dict, case_ids: set[str]) -> list[str]:
    errors: list[str] = []
    base = orders.get("base_list") or []
    _err(errors, set(base) == case_ids, "orders: base_list 与 case 集不一致")
    for seed_key, by_order in (orders.get("orders") or {}).items():
        for order_name, seq in by_order.items():
            _err(errors, len(seq) == len(base) and set(seq) == case_ids,
                 f"orders[{seed_key}/{order_name}]: 不是全量置换")
    return errors


def check_paraphrases(rows: list[dict], case_ids: set[str]) -> list[str]:
    errors: list[str] = []
    for r in rows:
        _err(errors, r.get("case_id") in case_ids, f"paraphrase: case_id 不存在: {r.get('case_id')}")
        ps = r.get("prompts") or []
        _err(errors, 1 <= len(ps) <= 3 and all(bool(p) for p in ps),
             f"paraphrase[{r.get('case_id')}]: prompts 需 1-3 条非空")
    return errors
