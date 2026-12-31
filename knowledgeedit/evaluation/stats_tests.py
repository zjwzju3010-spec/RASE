"""统计检验原语：配对 Wilcoxon 符号秩检验 + 确定性配对 bootstrap 置信区间。

协议口径（冻结）：
- Wilcoxon 地板：配对数 n < 6 或全部差值为零时检验无定义，返回 NaN 而不是报错
  （调用方在汇总 JSON 里能直接看到 nan，不得把小样本 p 值写进论文）；
- bootstrap 用 ``numpy.random.RandomState(seed)``（MT19937 冻结流），同 seed 逐位
  可复现；这是配对 bootstrap——按案例索引重采样，两臂共享同一索引。
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

__all__ = ["wilcoxon_signed_stat_p", "wilcoxon_signed_p", "bootstrap_ci_difference"]

MIN_WILCOXON_N = 6  # 低于该配对数不报告检验结果（协议地板）


def _validate_paired(a: Sequence[float], b: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    va = np.asarray(list(a), dtype=float)
    vb = np.asarray(list(b), dtype=float)
    if va.ndim != 1 or vb.ndim != 1 or va.shape != vb.shape:
        raise ValueError(
            f"paired inputs must be equal-length 1-D sequences, got shapes {va.shape} vs {vb.shape}"
        )
    if va.size and not (np.isfinite(va).all() and np.isfinite(vb).all()):
        raise ValueError("paired inputs contain non-finite values; clean or impute first")
    return va, vb


def wilcoxon_signed_stat_p(
    a: Sequence[float], b: Sequence[float]
) -> tuple[float, float]:
    """配对 Wilcoxon 符号秩检验，返回 ``(statistic, p_value)``。

    边界规则（与 :func:`aggregation.paired_wilcoxon` 共享）：
    - ``len(a) != len(b)`` 或含非有限值 ⇒ ValueError；
    - n < ``MIN_WILCOXON_N``（=6）⇒ ``(nan, nan)``：小样本下精确/正态近似都无
      解释力，协议规定不报告；
    - 全部差值为零 ⇒ ``(nan, nan)``：scipy 会直接抛错（zero_method='wilcox' 不接受
      全零差），无变异即无检验。
    """
    va, vb = _validate_paired(a, b)
    n = va.size
    if n < MIN_WILCOXON_N:
        return (float("nan"), float("nan"))
    if np.all(va - vb == 0):
        return (float("nan"), float("nan"))
    try:
        from scipy.stats import wilcoxon
    except ImportError as exc:  # pragma: no cover - env_user 自带 scipy
        raise ImportError("scipy is required for the Wilcoxon signed-rank test") from exc
    stat, p = wilcoxon(va, vb)
    return (float(stat), float(p))


def wilcoxon_signed_p(a: Sequence[float], b: Sequence[float]) -> float:
    """只返回 p 值的便捷形式；无定义情形返回 NaN（规则见 wilcoxon_signed_stat_p）。"""
    return wilcoxon_signed_stat_p(a, b)[1]


def bootstrap_ci_difference(
    a: Sequence[float],
    b: Sequence[float],
    n_boot: int = 10000,
    seed: int = 42,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """配对均值差 ``mean(a) - mean(b)`` 的确定性 bootstrap 百分位置信区间。

    - 配对重采样：``np.random.RandomState(seed).randint(0, n, size=(n_boot, n))``
      生成索引矩阵，两臂共享同一索引（同案例配对结构在重采样中保持）；
    - 返回 ``(ci_lo, ci_hi)`` = 重采样均值差的 ``[(1-conf)/2, (1+conf)/2]`` 分位数；
    - 确定性：同 (输入, n_boot, seed, confidence) 逐位一致（MT19937 冻结流，
      numpy RandomState 官方承诺跨版本复现）。
    """
    va, vb = _validate_paired(a, b)
    n = va.size
    if n == 0:
        raise ValueError("bootstrap_ci_difference needs at least one paired sample")
    if not isinstance(n_boot, int) or isinstance(n_boot, bool) or n_boot < 1:
        raise ValueError(f"n_boot must be a positive integer, got {n_boot!r}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence!r}")
    rng = np.random.RandomState(seed)
    indices = rng.randint(0, n, size=(n_boot, n))
    diffs = va[indices].mean(axis=1) - vb[indices].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.percentile(diffs, [100.0 * alpha, 100.0 * (1.0 - alpha)])
    return (float(lo), float(hi))
