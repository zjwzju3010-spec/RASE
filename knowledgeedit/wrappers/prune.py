"""PRUNE 基线：对顺序编辑累积的 ΣΔW 做谱收缩（Ma et al., ICLR 2025, arXiv:2405.16821）。

机制（原文 §4, Eq.3-6, p.6）：编辑器照常逐案写入（MemitEditor/RASEEditor），本包装器
经 ctx.prune 累积每层 dense ΔW；在 end_of_sequence 时刻对累积矩阵做 SVD 并按原文
Eq.4 的分段规则重标定奇异值——
  - σ̂ ≤ σ_max(W_original) 的方向：**原样保留**（原文明确只约束"超出天花板"的谱段）；
  - σ̂ > σ_max(W_original) 的方向：F(σ̂) = log_α(σ̂) − log_α(σ_max(W)) + σ_max(W)
    （Eq.5，对数压向天花板，恒 ≥ σ_max(W)，α=e 为原文 Table 4 中 MEMIT@LLaMA 的取值）；
把修正量 (ΣΔW' − ΣΔW) 写回模型权重（与 Eq.6 整体替换代数等价）。

天花板必须取**原始（未编辑）W** 的 σ_max（Eq.3-4 "original W"；Fig.2 表明 W_N 的
σ_max 随编辑暴涨——若误用当前权重则最该收缩的方向反而不被收缩）。实现上由
shrink_and_apply 以 (当前权重 − 累积 ΣΔW) 精确还原 W_original，零额外前向：
这要求编辑器的 ApplyResult.layer_deltas 与实际写入权重的矩阵严格一致（BaseEditor
契约，MEMIT 路径已逐一核实）。

无需改动 MEMIT 内核：全部拦截发生在 ApplyResult.layer_deltas（base.py 契约）。
主协议 = end_of_sequence 一次收缩（原文 §5 只施加一次）；per_edit 模式对应附录
C.6 的 multiple 增强变体（原文未给时刻表，休眠功能，启用须自行声明）。
"""
from __future__ import annotations

import math

import torch

from knowledgeedit.models.module_map import get_module, module_map

__all__ = ["PruneState", "shrink_singular_values"]


def shrink_singular_values(sigma: torch.Tensor, sigma_max_w: float, alpha: float = math.e) -> torch.Tensor:
    """原文 Eq.4 分段规则：σ̂ ≤ σ_max(W) 原样保留；σ̂ > σ_max(W) 施加 Eq.5 对数压缩。

    F(σ̂) = log_α(σ̂) − log_α(σ_max(W)) + σ_max(W) = σ_max(W) + log_α(σ̂/σ_max(W))：
    σ̂=σ_max(W) 处为不动点；σ̂>σ_max(W) 时 F ∈ (σ_max(W), σ̂)——压向天花板但不
    越过；α>1 时 F 恒正，无需任何截断（早期实现的 clamp_min(0) 抬升下方谱/删除
    小方向，是对原文"下方谱段不动"规则的违反，已移除）。
    """
    if alpha <= 1:
        raise ValueError(f"PRUNE 要求 alpha > 1（对数压缩仅在 α>1 时成立），got {alpha}")
    sigma = sigma.clamp_min(0.0)
    log_term = torch.log(sigma.clamp_min(1e-12)) / math.log(alpha)
    f = log_term - math.log(max(sigma_max_w, 1e-12)) / math.log(alpha) + sigma_max_w
    return torch.where(sigma > sigma_max_w, f, sigma)


class PruneState:
    """PRUNE 累积状态（ctx.prune 持有；跨编辑由 runner 驱动）。

    module_tracker: 形如 'mlp.down_proj'（与 hparams.rewrite_module_tmp 对应）。
    mode: per_edit=每次编辑后立即收缩；end_of_sequence=序列末统一收缩（默认）。
    """

    def __init__(self, module_tracker: str, mode: str = "end_of_sequence",
                 alpha: float = math.e):
        if mode not in ("per_edit", "end_of_sequence"):
            raise ValueError(f"未知 PRUNE 模式: {mode}")
        # 兼容两种形态：'mlp.down_proj'（module_map tracker）或完整模板
        # 'model.layers.{}.mlp.down_proj'（hparams.rewrite_module_tmp）
        if module_tracker.startswith("model.layers.{}."):
            module_tracker = module_tracker[len("model.layers.{}."):]
        self.module_tracker = module_tracker
        self.mode = mode
        self.alpha = alpha
        self.sum_deltas: dict[int, torch.Tensor] = {}
        self.shrunk_layers: list[int] = []

    def accumulate(self, layer_deltas: dict[int, torch.Tensor]) -> None:
        for layer, d in (layer_deltas or {}).items():
            d = d.detach().float().cpu()
            if layer in self.sum_deltas:
                self.sum_deltas[layer] += d
            else:
                self.sum_deltas[layer] = d.clone()

    def shrink_and_apply(self, model) -> dict:
        """对累积 ΣΔW 做 SVD 收缩并把修正量写回模型；返回诊断。"""
        diagnostics: dict = {}
        for layer in sorted(self.sum_deltas):
            sum_d = self.sum_deltas[layer].to(model.device if hasattr(model, "device") else "cpu")
            name, need_transpose = module_map(model, layer, self.module_tracker)
            weight = get_module(model, name).weight
            w = weight.detach().float()
            dw = sum_d if not need_transpose else sum_d.T  # 权重形状约定：统一为 [out, in]

            # σ_max(W_original)（Eq.3-4：天花板 = 未编辑权重，非当前 W+ΣΔW）——
            # w − ΣΔW 精确还原，依赖 layer_deltas 与实际写入严格一致（BaseEditor 契约）
            sigma_max_w = torch.linalg.svdvals(w - dw).max().item()
            # 收缩累积增量
            u, s, vh = torch.linalg.svd(dw, full_matrices=False)
            s_new = shrink_singular_values(s, sigma_max_w, self.alpha)
            dw_shrunk = (u * s_new) @ vh
            correction = dw_shrunk - dw
            if need_transpose:
                correction = correction.T

            with torch.no_grad():
                weight[...] += correction.to(weight.dtype)
            diagnostics[layer] = {
                "sigma_max_w": round(sigma_max_w, 6),
                "sigma_max_delta_before": round(s.max().item(), 6),
                "sigma_max_delta_after": round(s_new.max().item(), 6),
                "correction_fro": round(correction.norm().item(), 6),
                "delta_fro": round(dw.norm().item(), 6),
            }
            self.shrunk_layers.append(layer)
            self.sum_deltas[layer] = torch.zeros_like(self.sum_deltas[layer])
        return diagnostics
