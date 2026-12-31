"""三判据（全部显式命名）：rank_success（主判据）/ nll_success（legacy）/ em_success。

判据定义与边界规则同时冻结在 docs/port_notes_scoring.md；修改任何边界规则必须
同步改文档并在 PR 中声明（评测口径可审计）。
"""
from __future__ import annotations

import re
import unicodedata
from types import MappingProxyType
from typing import Mapping

__all__ = ["rank_success", "nll_success", "em_success", "normalize_text",
           "normalize_legal", "em_success_legal"]


# ---------------------------------------------------------------------------
# em_success 归一化规则（冻结常量表）
#
# 管线：NFKC → _PUNCT_TABLE 直译 → lower → 空白折叠。
# _PUNCT_TABLE 只收录 NFKC 不折叠的 CJK/全角标点（已逐一在 unicodedata 下验证：
# ，？！：；（）％Ａ１等 FFxx 形态由 NFKC 折叠，不在此表）。表冻结后不可随意增删。
# ---------------------------------------------------------------------------
_PUNCT_TABLE: Mapping[str, str] = MappingProxyType(
    {
        "。": ".",  # U+3002 ideographic full stop
        "、": ",",  # U+3001 enumeration comma
        "·": ".",  # U+00B7 middle dot
        "・": ".",  # U+30FB katakana middle dot
        "“": '"',  # U+201C
        "”": '"',  # U+201D
        "‘": "'",  # U+2018
        "’": "'",  # U+2019
        "「": '"',  # U+300C
        "」": '"',  # U+300D
        "『": '"',  # U+300E
        "』": '"',  # U+300F
        "《": "<",  # U+300A
        "》": ">",  # U+300B
        "〈": "<",  # U+3008
        "〉": ">",  # U+3009
        "【": "[",  # U+3010
        "】": "]",  # U+3011
        "〔": "[",  # U+3014
        "〕": "]",  # U+3015
        "—": "-",  # U+2014 em dash
        "–": "-",  # U+2013 en dash
        "〜": "~",  # U+301C wave dash
    }
)
_PUNCT_TRANS: Mapping[int, str] = MappingProxyType(
    {ord(source): target for source, target in _PUNCT_TABLE.items()}
)


def normalize_text(text: str) -> str:
    """em_success 的冻结归一化管线，返回规范化文本。

    1. NFKC：折叠全角字母/数字/ASCII 区全角标点（，？！：（）ＡＢ１２→半角）；
    2. ``_PUNCT_TABLE``：把 NFKC 不折叠的 CJK 标点直译为 ASCII 对应物；
    3. ``str.lower()``：ASCII 案例折叠；
    4. 空白归一：任意连续空白（含全角空格 U+3000、NBSP、换行）折叠为单个空格并
       去首尾。
    标点只归一、不删除：``"对。"`` 归一为 ``"对."``，与 ``"对"`` 不相等。
    """
    if not isinstance(text, str):
        raise TypeError(f"normalize_text expects str, got {type(text).__name__}")
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.translate(_PUNCT_TRANS)
    normalized = normalized.lower()
    return " ".join(normalized.split())


def em_success(generated: str, target: str) -> bool:
    """判据三（生成式）：规范化精确匹配。

    em = 1 当且仅当 ``normalize_text(generated) == normalize_text(target)``。
    边界：空串对空串为 True（runner 侧不应在 target 为空时调用）；非 str 输入
    抛 TypeError（不做静默 coerce）。
    """
    return normalize_text(generated) == normalize_text(target)


# ---------------------------------------------------------------------------
# 法条等价层（修订稿 Eq.18 的 Norm() 承诺：归一化须含法条号等价）
#
# canonical 形态 = 第<阿拉伯数字>条(之<数字>)?。汉字数位经 _cn2int
# （与数据管线同一解析器，避免第二套数字口径）；"之一/之二/之三"后缀本地映射
# （s1 的 _SUFFIX_NUM 为私有实现细节，此处不依赖）。无法解析的 token 原样保留。
# ---------------------------------------------------------------------------
_ART_TOKEN_RE = re.compile(r"第([0-9零一二两三四五六七八九十百千]+)条(之([0-9一二三]+))?")
_ART_SUFFIX_NUM: Mapping[str, str] = MappingProxyType(
    {"一": "1", "二": "2", "三": "3"})



_CN_DIGITS = {'零': 0, '一': 1, '二': 2, '两': 2, '三': 3, '四': 4, '五': 5, '六': 6, '七': 7, '八': 8, '九': 9}
_CN_UNITS = {'十': 10, '百': 100, '千': 1000}

def _cn2int(s: str) -> int:
    total, cur = 0, 0
    for ch in s:
        if ch in _CN_DIGITS:
            cur = _CN_DIGITS[ch]
        elif ch in _CN_UNITS:
            unit = _CN_UNITS[ch]
            total += (cur if cur else 1) * unit
            cur = 0
        else:
            raise ValueError(f'Unknown Chinese numeral: {ch}')
    return total + cur

def _canonical_article(m: "re.Match[str]") -> str:
    num, sfx = m.group(1), m.group(3)
    if num.isdigit():
        n = int(num)
    else:
        try:
            n = _cn2int(num)
        except (ValueError, KeyError):
            return m.group(0)
    if sfx is None:
        return f"第{n}条"
    s = str(int(sfx)) if sfx.isdigit() else _ART_SUFFIX_NUM.get(sfx)
    return f"第{n}条" + (f"之{s}" if s is not None else "")


def normalize_legal(text: str) -> str:
    """法条等价归一化（Eq.18 Norm()）：normalize_text 之上 canonical 化法条号。

    例：``"第一百一十四条"`` 与 ``"第114条"`` 同归一为 ``"第114条"``；
    ``"第一百一十四条之一"`` → ``"第114条之1"``。非法条 token 一律走 normalize_text。
    """
    if not isinstance(text, str):
        raise TypeError(f"normalize_legal expects str, got {type(text).__name__}")
    return _ART_TOKEN_RE.sub(_canonical_article, normalize_text(text))


def em_success_legal(generated: str, target: str) -> bool:
    """判据三·法条等价变体（修订稿正文 EM 的官方口径）。"""
    return normalize_legal(generated) == normalize_legal(target)


def nll_success(nll_new: float, nll_old: float) -> bool:
    """判据二（legacy 概率比较口径，与旧表可比）：``nll_new < nll_old``。

    只比较 target_new 与 target_old 的 NLL，不看干扰项——AI Review W2 指出第三
    答案概率最高时该口径仍记成功，rank_success 修复之；本判据仅为与旧表可比而
    保留。边界：任一侧为 NaN 时比较恒 False（NaN 永不判成功，保守语义）。
    """
    return float(nll_new) < float(nll_old)


def rank_success(
    cand_scores: Mapping[str, object],
    target_new: str,
    distractors: list[str],
    target_old: str | None = None,
) -> bool:
    """判据一（主判据）：target_new 的 mean-NLL 严格小于竞争集全部成员。

    竞争集 = {target_old} ∪ distractors（集合去重）；``target_old=None`` 时只在
    distractors 上比较。比较量是 ``CandidateScore.nll_mean``（其 sum/mean 语义由
    打分时 ``length_norm`` 决定，见 scoring.py）。

    边界规则：
    - 严格不等号：并列（mean-NLL 相等）即失败；
    - target_new 本身出现在竞争集中（如退化配置 target_new == target_old）⇒
      对自身严格比较恒假 ⇒ False（诚实呈现"编辑是空操作"）;
    - 竞争集为空（无 distractors 且 target_old=None）⇒ ValueError（空比较无信息，
      静默记 True 会虚增成功率）;
    - target_new 或任一竞争成员未被打分 ⇒ KeyError（评测器配置错误必须炸出来，
      不得与"模型没排第一"混淆）。
    """
    if target_new not in cand_scores:
        raise KeyError(
            f"rank_success: target_new {target_new!r} is not among the scored candidates"
        )
    competitors = set(distractors)
    if target_old is not None:
        competitors.add(target_old)
    if not competitors:
        raise ValueError(
            "rank_success requires at least one competitor "
            "(non-empty distractors, or a target_old)"
        )
    for competitor in competitors:
        if competitor not in cand_scores:
            raise KeyError(
                f"rank_success: competitor {competitor!r} is not among the scored candidates"
            )
    nll_new = cand_scores[target_new].nll_mean  # type: ignore[attr-defined]
    return all(nll_new < cand_scores[competitor].nll_mean for competitor in competitors)  # type: ignore[attr-defined]
