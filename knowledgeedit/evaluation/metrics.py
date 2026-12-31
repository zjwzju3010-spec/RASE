"""逐探针评测原语：候选集构造、三判据判定、per-probe 记录。

所有评测记录都带判据名与比较量，供 runner 落盘 per-case JSON 与后续聚合。
判据语义冻结在 criteria.py 与 docs/port_notes_scoring.md，本模块只组装。
"""
from __future__ import annotations

from typing import Any

import torch

from knowledgeedit.dataset.loaders import EditCase
from knowledgeedit.evaluation.criteria import em_success, em_success_legal, nll_success, rank_success
from knowledgeedit.evaluation.scoring import CandidateScore, score_continuation

__all__ = [
    "candidate_texts", "rewrite_verdicts", "eval_rewrite_prompts",
    "eval_cascade_rows", "eval_locality_rows", "greedy_em",
]


def candidate_texts(case: EditCase) -> list[str]:
    """rewrite probe 的打分候选集：target_new + target_old(若有且不同) + distractors，去重保序。"""
    cands = [case.rewrite.target_new]
    if case.rewrite.target_old and case.rewrite.target_old != case.rewrite.target_new:
        cands.append(case.rewrite.target_old)
    cands.extend(case.distractors)
    return list(dict.fromkeys(cands))


def _score_record(scores: dict[str, CandidateScore]) -> dict[str, dict[str, float]]:
    return {
        c: {"nll_sum": s.nll_sum, "nll_mean": s.nll_mean,
            "token_acc": s.token_acc, "n_tokens": s.n_tokens}
        for c, s in scores.items()
    }


def rewrite_verdicts(
    scores: dict[str, CandidateScore],
    target_new: str,
    target_old: str | None,
    distractors: list[str],
) -> dict[str, Any]:
    """对一个已打分 probe 计算三判据（em 由生成式路径单独产出）。"""
    rank = rank_success(scores, target_new, distractors, target_old)
    nll = False
    if target_old is not None:
        nll = nll_success(scores[target_new].nll_mean, scores[target_old].nll_mean)
    competitors = set(distractors)
    if target_old is not None:
        competitors.add(target_old)
    # Compare against the strongest competitor (lowest NLL). Negative margin
    # then agrees with rank=True; the former max compared the weakest answer.
    margin = scores[target_new].nll_mean - min(scores[c].nll_mean for c in competitors)
    return {
        "rank": bool(rank),
        "nll": bool(nll),
        "margin": float(margin),
        "scores": _score_record(scores),
    }


def eval_rewrite_prompts(
    model, tok, case: EditCase, prompts: list[str],
    length_norm: bool = False, generative: bool = False, max_new_tokens: int = 16,
) -> list[dict]:
    """对若干 rewrite 形态 prompt（原题 + paraphrase）逐条评测，返回 per-prompt 记录。

    比较量 = sum-NLL（length_norm=False，KE 旧口径）：候选答案长度不齐（如
    「包括」1 token vs「不包括」2 token），mean-NLL 被廉价续 token 拉低、
    有系统性长度混淆（2026-11-03 GPU 冒烟实证：编辑翻转生成偏好后 mean 判据
    仍报旧答案第一）；sum-NLL = P(候选|prompt) 是多选语义的正确排序。
    scores 里 sum/mean 双口径仍全记录，mean 仅作报告口径。
    """
    cands = candidate_texts(case)
    rows: list[dict] = []
    for prompt in prompts:
        scores = score_continuation(model, tok, prompt, cands, length_norm=length_norm)
        rec: dict[str, Any] = {
            "kind": "rewrite",
            "case_id": case.case_id,  # retention 行按 case 归组依赖此键（summarize_run）
            "prompt": prompt,
            "target_new": case.rewrite.target_new,
            "target_old": case.rewrite.target_old,
            **rewrite_verdicts(scores, case.rewrite.target_new,
                               case.rewrite.target_old, list(case.distractors)),
        }
        if generative:
            rec["em"] = bool(greedy_em(model, tok, prompt,
                                       case.rewrite.target_new, max_new_tokens))
        rows.append(rec)
    return rows


def eval_cascade_rows(model, tok, rows: list[dict], length_norm: bool = False,
                      generative: bool = False, max_new_tokens: int = 16) -> list[dict]:
    """级联 probe 评测（held-out 半区）：dataset cascade 行 → per-prompt 记录。

    dataset 行字段：case_id/prompt/subject/target_new/target_old/distractors/edge_id/hop。
    generative=True 时附 em（Eq.19/20 的 Casc-Imm/Final EM，greedy + 法条等价归一）。
    """
    out: list[dict] = []
    for r in rows:
        accepted_new = r.get("accepted_target_new") or [r["target_new"]]
        accepted_old = r.get("accepted_target_old") or [r["target_old"]]
        cands = list(dict.fromkeys(
            [r["target_new"], r["target_old"], *accepted_new, *accepted_old, *(r.get("distractors") or [])]))
        scores = score_continuation(model, tok, r["prompt"], cands, length_norm=length_norm)
        rec: dict[str, Any] = {
            "kind": "cascade",
            "case_id": r["case_id"],
            "edge_id": r.get("edge_id"),
            "hop": r.get("hop"),
            "prompt": r["prompt"],
            "target_new": r["target_new"],
            "target_old": r["target_old"],
            **rewrite_verdicts(scores, r["target_new"], r["target_old"],
                               list(r.get("distractors") or [])),
        }
        if "accepted_target_new" in r:
            rec["accepted_target_new"] = accepted_new
            rec["accepted_target_old"] = accepted_old
            # Preserve canonical rank/NLL for comparability. Report a separately
            # named source-answer-set rank; equal scores are not a success.
            competitors = set(accepted_old + list(r.get("distractors") or [])) - set(accepted_new)
            if not competitors:
                raise ValueError("Multi-answer cascade needs an incorrect comparison target")
            rec["accepted_rank"] = min(scores[a].nll_mean for a in accepted_new) < min(scores[a].nll_mean for a in competitors)
        if generative:
            rec["em"] = bool(greedy_em(model, tok, r["prompt"], accepted_new if "accepted_target_new" in r else r["target_new"],
                                       max_new_tokens))
        out.append(rec)
    return out


def eval_locality_rows(model, tok, rows: list[dict], length_norm: bool = False,
                       generative: bool = False, max_new_tokens: int = 16) -> list[dict]:
    """locality 探针评测（A/B/C）：expected_target 视作正确项，与 distractors 比较。

    B/C 类负例成功 = expected_target（旧答案/keep）仍 ranked 第一；
    generative=True 时附 em（Eq.26/27 的 Specificity/Locality Acc，greedy +
    法条等价归一，目标=expected_target）。
    分组字段（relation_type/degree/...）原样透传供 group_aggregate 消费。
    """
    out: list[dict] = []
    for r in rows:
        accepted = r.get("accepted_targets") or [r["expected_target"]]
        cands = list(dict.fromkeys([r["expected_target"], *accepted, *(r.get("distractors") or [])]))
        scores = score_continuation(model, tok, r["prompt"], cands, length_norm=length_norm)
        rec: dict[str, Any] = {
            "kind": f"locality_{r['kind']}",
            "case_id": r["case_id"],
            "prompt": r["prompt"],
            "expected_target": r["expected_target"],
            "group": {k: r[k] for k in
                      ("relation_type", "mechanism_code", "direction", "degree",
                       "neighbor_unit") if k in r},
            **rewrite_verdicts(scores, r["expected_target"], None,
                               list(r.get("distractors") or [])),
        }
        if "accepted_targets" in r:
            rec["accepted_targets"] = accepted
            competitors = set(r.get("distractors") or []) - set(accepted)
            if not competitors:
                raise ValueError("Multi-answer locality needs an incorrect comparison target")
            rec["accepted_rank"] = min(scores[a].nll_mean for a in accepted) < min(scores[a].nll_mean for a in competitors)
        if generative:
            rec["em"] = bool(greedy_em(model, tok, r["prompt"], accepted if "accepted_targets" in r else r["expected_target"],
                                       max_new_tokens))
        out.append(rec)
    return out


@torch.no_grad()
def greedy_em(model, tok, prompt: str, target: str | list[str], max_new_tokens: int = 16,
              norm: str = "legal") -> bool:
    """生成式判据：greedy 解码 + 归一化精确匹配。

    norm="legal"（默认）→ normalize_legal（Eq.18 Norm() 含法条等价，正文 EM 官方口径）；
    norm="text" → normalize_text（纯文本归一，与 tests/test_scoring.py 的 em_success
    锚定行为一致，供对照）。
    """
    device = next(model.parameters()).device
    ids = tok.encode(prompt, add_special_tokens=True, return_tensors="pt").to(device)
    gen = model.generate(
        input_ids=ids, attention_mask=torch.ones_like(ids),
        max_new_tokens=max_new_tokens, do_sample=False,
        pad_token_id=tok.pad_token_id or tok.eos_token_id,
    )
    text = tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)
    targets = [target] if isinstance(target, str) else target
    if norm == "legal":
        return any(em_success_legal(text, answer) for answer in targets)
    if norm == "text":
        return any(em_success(text, answer) for answer in targets)
    raise ValueError(f"未知归一化档位: {norm}")
