"""Teacher-forced 条件续写打分内核（移植自旧仓库 KE evaluate/target_scoring.py）。

契约要点（与 KE 的差异见 docs/port_notes_scoring.md）：
- 续写边界显式化：prompt 用 ``add_special_tokens=True`` 编码、candidate 用
  ``add_special_tokens=False`` 编码后拼接，边界 = (len(prefix), len(suffix))，
  不做任何 tokenizer 名称启发式（KE 原注释保留）；
- KE 中经 ``utils.edit_hooks.prompt_spans`` 模块级全局暴露 span（GRACE 激活适配器
  需要），本仓库无消费者，span 逻辑内联为本模块局部变量，**不得** import
  utils.edit_hooks；
- 输出归一：transformers 4.57 的 ModelOutput / dict / tuple / 裸 tensor 统一提取
  logits（KE 假定恒有 ``.logits``）；
- 确定性：前向期间强制 ``model.eval()``（结束后恢复原模式）+ ``torch.no_grad()``，
  禁 dropout；
- 右 padding 断言：batch 由本模块手工构造，断言每行注意力掩码恰为前缀模式
  （非 padding 区在左、padding 在右）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

__all__ = ["CandidateScore", "score_continuation", "score_continuations"]

DEFAULT_BATCH_SIZE = 8


@dataclass(frozen=True)
class CandidateScore:
    """单条 (prompt, candidate) 的 teacher-forced 打分结果。

    nll_sum   续写 token 的 sum-NLL（KE 旧口径 ``sum_token_nll``）
    nll_mean  长度归一 mean-NLL = nll_sum / n_tokens；``length_norm=False`` 时
              退化为 nll_sum（即 KE 旧比较口径）
    token_acc 续写 token 上 argmax 命中率（KE 同名语义）
    n_tokens  续写 token 数（含 add_suffix 编出的 token）
    """

    nll_sum: float
    nll_mean: float
    token_acc: float
    n_tokens: int


def _extract_logits(output: object) -> torch.Tensor:
    """从模型前向输出中提取 logits（transformers 4.57 兼容 + hook/wrap 兼容）。

    KE 只写 ``model(...).logits``；本仓库的模型可能被编辑器 hook 包装，前向可能
    返回 ModelOutput、dict、tuple 或裸 tensor，这里统一归一。
    """
    if isinstance(output, torch.Tensor):
        return output
    logits = getattr(output, "logits", None)
    if logits is not None:
        return logits
    if isinstance(output, dict):
        logits = output.get("logits")
        if logits is not None:
            return logits
    if isinstance(output, (tuple, list)) and len(output) > 0:
        first = output[0]
        if isinstance(first, torch.Tensor):
            return first
        inner = getattr(first, "logits", None)
        if inner is not None:
            return inner
    raise TypeError(
        f"Cannot extract logits from model output of type {type(output).__name__!r}; "
        "expected ModelOutput/dict/tuple/tensor with logits"
    )


def _build_rows(
    tok, prompt: str, target_texts: Sequence[str]
) -> tuple[list[list[int]], list[tuple[int, int]]]:
    """显式构造 续写边界：rows = prefix + suffix，spans = (prefix_len, suffix_len)。"""
    prefix = tok.encode(prompt, add_special_tokens=True)
    rows: list[list[int]] = []
    spans: list[tuple[int, int]] = []
    for text in target_texts:
        suffix = tok.encode(text, add_special_tokens=False)
        if not prefix or not suffix:
            # KE 行为保留：打分要求 prompt 与 target token 非空
            raise ValueError("Scoring requires nonempty prompt and target tokens")
        rows.append(list(prefix) + list(suffix))
        spans.append((len(prefix), len(suffix)))
    return rows, spans


def _forward_scores(
    model,
    tok,
    rows: list[list[int]],
    spans: list[tuple[int, int]],
    batch_size: int,
) -> list[tuple[float, float]]:
    """右 padding 批前向，返回与 rows 对齐的 (nll_sum, token_acc) 列表。"""
    try:
        device = next(model.parameters()).device
    except StopIteration:  # 无参数模型（纯函数式 mock）回退 CPU
        device = torch.device("cpu")
    if tok.pad_token_id is None:
        raise ValueError(
            "Tokenizer has no pad_token_id; batched scoring requires an explicit pad id"
        )
    results: list[tuple[float, float]] = []
    was_training = bool(model.training)
    try:
        model.eval()  # 确定性：禁 dropout / BN 更新；结束时恢复调用方原模式
        for start in range(0, len(rows), batch_size):
            chunk_rows = rows[start : start + batch_size]
            chunk_spans = spans[start : start + batch_size]
            width = max(map(len, chunk_rows))
            ids = torch.full(
                (len(chunk_rows), width), tok.pad_token_id, device=device, dtype=torch.long
            )
            mask = torch.zeros_like(ids)
            for index, row in enumerate(chunk_rows):
                ids[index, : len(row)] = torch.tensor(row, device=device, dtype=torch.long)
                mask[index, : len(row)] = 1
            # 右 padding 断言（KE 契约显式化）：每行掩码必须是前缀模式——
            # 非 padding 区严格在左，padding 严格在右。
            lengths = mask.sum(dim=1)
            prefix_pattern = (torch.arange(width, device=device) < lengths[:, None]).to(
                mask.dtype
            )
            if not bool((mask == prefix_pattern).all()):
                raise AssertionError(
                    "Scoring batch is not right-padded: attention mask deviates from "
                    "the prefix pattern"
                )
            from knowledgeedit.adapters.prompt_scope import prompt_spans
            with torch.no_grad(), prompt_spans(chunk_spans):
                output = model(input_ids=ids, attention_mask=mask)
                logits = _extract_logits(output)
                for index, (offset, length) in enumerate(chunk_spans):
                    # 位置 t 的 logits 预测 token t+1：续写窗口 [offset-1, offset+length-1)
                    scores = logits[index, offset - 1 : offset + length - 1].float()
                    labels = ids[index, offset : offset + length]
                    nll = torch.nn.functional.cross_entropy(scores, labels, reduction="sum")
                    if not torch.isfinite(nll):
                        # KE 行为保留（含原报错文案）：非法分数直接中止评测
                        raise FloatingPointError(
                            "Non-finite target score; aborting invalid evaluation"
                        )
                    accuracy = (scores.argmax(-1) == labels).float().mean()
                    results.append((nll.item(), accuracy.item()))
    finally:
        if was_training:
            model.train()
    return results


def _make_score(nll_sum: float, token_acc: float, n_tokens: int, length_norm: bool) -> CandidateScore:
    mean = nll_sum / n_tokens if length_norm else nll_sum
    return CandidateScore(nll_sum=nll_sum, nll_mean=mean, token_acc=token_acc, n_tokens=n_tokens)


def score_continuation(
    model,
    tok,
    prompt: str,
    candidates: list[str],
    add_suffix: str = "",
    length_norm: bool = True,
) -> dict[str, CandidateScore]:
    """对一个 prompt 的多个候选续写做 teacher-forced 打分。

    返回 ``{candidate: CandidateScore}``；重复候选串按 dict 语义去重（只打分一次）。
    ``add_suffix`` 拼接在候选文本之后参与编码（用于句尾标点/换行等 trailing 约定）。
    ``length_norm=False`` 时 ``nll_mean`` 退化为 ``nll_sum``，即 KE 旧
    ``sum_token_nll`` 比较口径。空候选列表返回 ``{}``。
    """
    cand_list = list(candidates)
    if not cand_list:
        return {}
    unique = list(dict.fromkeys(cand_list))  # 去重且保序，确定性
    scores = score_continuations(
        model,
        tok,
        [prompt] * len(unique),
        unique,
        add_suffix=add_suffix,
        length_norm=length_norm,
    )
    return dict(zip(unique, scores))


def score_continuations(
    model,
    tok,
    prompts: Sequence[str],
    candidates: Sequence[str],
    add_suffix: str = "",
    length_norm: bool = True,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> list[CandidateScore]:
    """批量接口：平行序列 ``(prompts[i], candidates[i])`` 逐对打分。

    - ``len(prompts) == len(candidates)``，返回按输入顺序对齐的 ``list[CandidateScore]``；
    - 同一 prompt 的多候选传 ``[p] * k`` 即可一次（或按 ``batch_size`` 分批）前向；
    - 确定性：``model.eval()`` 强制 + ``no_grad``，无 dropout，无随机源。
    """
    prompt_list = list(prompts)
    cand_list = list(candidates)
    if len(prompt_list) != len(cand_list):
        raise ValueError("Prompts and candidates must have equal lengths")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    if not prompt_list:
        return []
    rows: list[list[int]] = []
    spans: list[tuple[int, int]] = []
    for prompt, candidate in zip(prompt_list, cand_list):
        augment = getattr(model, '_ke_prompt_augmenter', None)
        if augment is not None:
            prompt = augment(prompt)
        pair_rows, pair_spans = _build_rows(tok, prompt, [candidate + add_suffix])
        rows.extend(pair_rows)
        spans.extend(pair_spans)
    raw = _forward_scores(model, tok, rows, spans, batch_size)
    return [
        _make_score(nll_sum, acc, length, length_norm)
        for (nll_sum, acc), (_offset, length) in zip(raw, spans)
    ]
