"""LyapLock 包装器状态机——逐层 Lyapunov 虚拟队列约束的 MEMIT solve 替换。

对齐官方实现（arXiv 2505.15702，github.com/caskcsg/LyapLock，lyaplock_main.py
execute_lyaplock）逐式核对；本模块只承载状态与逐层闭式解，编排（compute_z 目标
向量、compute_ks、残差分层、事务写回）在 editors/lyaplock/main.py。

算法（论文 Eq.7/12/13，逐层独立队列）：
  求解（t>1）  left = V·(resid·K₁ᵀ) + aZ·w·(V₀K₀ᵀ − W·K₀K₀ᵀ) + V·(P₀ − W·P₁)
              A    = V·(K₁K₁ᵀ) + aZ·w·C₀ + V·P₁；  upd = left·A⁻¹（A 对称）
  求解（t=1）  left = resid·K₁ᵀ；A = K₁K₁ᵀ + w·C₀（≡ 纯 MEMIT 闭式，drift=0、
              P 空 ⇒ 式 13 保留项恰好为零——官方 cnt==0 分支同此）
  提交（每层） drift += upd；PL = tr(drift·C₀·driftᵀ)；D_base 懒初始化 = 首轮
              实测 PL；队列 Z ← max[Z + a(PL − α·D_base) + b, zmax]（Eq.7）；
              P₀ += (W·K₁)K₁ᵀ、P₁ += K₁K₁ᵀ（W=写后实测输出，官方 Pre_Cache 同）

与官方的两处等价改写（数值恒等，见 docs/port_notes_backbones.md §LyapLock）：
1. 保留分子/PL 用漂移形式：V₀ = W₀K₀（论文 A.3）⇒ V₀K₀ᵀ − W·K₀K₀ᵀ =
   −drift·C₀、PL = tr(drift·C₀·driftᵀ)。官方缓存的 VK_T/VV_T 矩阵不必构建，
   mom2（E[kkᵀ]，未中心化 SecondMoment，与官方 layer_stats 同约定）即唯一外部
   统计量——零新增 stats 管线，与 memit 共享磁盘缓存。
2. solve(A, leftᵀ).T 代替官方 solve(A, I) 全逆（A 对称，结果恒等，rhs 从 d 列
   降到 d_out 列）。

事务性：commit 全部函数式替换（不动旧张量）；编辑器在写回前快照
{layer: LayerLyap} 引用，写回失败整体还原，n_edits 只在全层写回成功后自增。
"""
from __future__ import annotations

from dataclasses import dataclass
import os

import torch

from knowledgeedit.editors.rome.layer_stats import layer_stats

__all__ = ["LyapLockState", "LayerLyap"]


def _accumulate_outer_fp32(left, right, previous=None, block_rows=256):
    """FP64 outer-product accumulation with FP32 storage and bounded workspace.

    Same per-element computation as (previous.double() + left @ right.T).float(),
    without allocating several full d-by-d FP64 matrices at once.
    """
    out = torch.empty((left.shape[0], right.shape[0]), dtype=torch.float32, device="cpu")
    for start in range(0, left.shape[0], block_rows):
        stop = min(start + block_rows, left.shape[0])
        block = left[start:stop] @ right.T
        if previous is not None:
            block.add_(previous[start:stop].double())
        out[start:stop].copy_(block)
    return out


@dataclass
class LayerLyap:
    """单层队列状态（全部 fp32 CPU；求解时按需升 fp64）。"""

    Z: float | None = None        # 虚拟队列值（Eq.7）；None=未初始化
    a: float | None = None        # 队列增益（spec 解析后）
    D_base: float | None = None   # 首轮实测保留损失（懒初始化）
    zmax: float | None = None     # 队列下限（论文 Z_max>0 保 PL 权重不归零）
    drift: torch.Tensor | None = None   # W(t−1) − W₀，d_out×d_in
    P0: torch.Tensor | None = None      # Σ (W·K₁)K₁ᵀ 实测输出滑动和，d_out×d_in
    P1: torch.Tensor | None = None      # Σ K₁K₁ᵀ 滑动和，d×d
    C0: torch.Tensor | None = None      # mom2 二阶矩 E[kkᵀ]，d×d（懒加载缓存）


def _resolve_spec(spec, alpha: float, D_base: float, what: str) -> float:
    """解析 a/Z/zmax 设定。官方代码对 a 与 Z/zmax 用两种不同解析器，此处分派复刻：

    - what="a"（除法语义）：float 直用；"c_sqrtD" → c/√(α·D_base)；
      "1_D" → 1/(α·D_base)。（官方 kwargs['a']=='1_D' 与 a.split('_')[0]/√ 分支）
    - 其余（Z/zmax，乘法语义）：float 直用；"c_sqrtD" → c·√(α·D_base)。
      （官方 Z.replace('sqrtD','') 前缀×√ 分支；下划线容错）
    """
    if isinstance(spec, (int, float)):
        return float(spec)
    s = str(spec)
    if what == "a":
        if s == "1_D":
            return 1.0 / (alpha * D_base)
        if "sqrtD" in s:
            prefix = s.split("_")[0] or "1"
            return float(prefix) / (alpha * D_base) ** 0.5
    else:
        if "sqrtD" in s:
            prefix = s.replace("sqrtD", "").strip("_") or "1"
            return float(prefix) * (alpha * D_base) ** 0.5
    raise ValueError(f"无法解析 LyapLock {what} spec: {spec!r}")


class LyapLockState:
    """跨编辑持久的 LyapLock 状态（挂 EditorContext.lyap，一次 run 一个实例）。"""

    def __init__(self, hparams):
        self.hparams = hparams
        self.n_edits = 0  # 官方 kwargs['cnt']：0=首轮（纯 MEMIT solve + D_base 校准）
        self.layers = {layer: LayerLyap() for layer in hparams.layers}

    # ── 外部统计量 C₀ ──
    def cov(self, model, tok, layer: int) -> torch.Tensor:
        """K₀K₀ᵀ（E[kkᵀ]，SecondMoment 口径）——layer_stats 磁盘缓存解析，懒加载。

        与 memit get_cov 完全同参（dataset/n_samples/dtype），两臂共享 npz 缓存。
        """
        L = self.layers[layer]
        if L.C0 is None:
            h = self.hparams
            stat = layer_stats(
                model, tok,
                h.rewrite_module_tmp.format(layer),
                h.mom2_dataset,
                to_collect=["mom2"],
                sample_size=h.mom2_n_samples,
                precision=h.mom2_dtype,
                force_recompute=False,
            )
            L.C0 = stat.mom2.moment().float().cpu()
        return L.C0

    # ── 逐层闭式解（Eq.13）──
    def solve_layer(
        self,
        model,
        tok,
        layer: int,
        layer_ks: torch.Tensor,   # d×n（fp64）
        resid: torch.Tensor,      # d_out×n（fp64）
        W_pre: torch.Tensor,      # d_out×d_in 写前权重（nn.Parameter 引用即可）
    ) -> tuple[torch.Tensor, dict]:
        """返回 (upd d_out×d_in fp64, 诊断 dict)。模型不被修改。"""
        h = self.hparams
        L = self.layers[layer]
        # State stays on CPU; A100 can opt into FP64 CUDA solves. All operands
        # use the same device, and the default CPU path is retained for A10.
        device = layer_ks.device if os.environ.get("KE_GPU_SOLVE") == "1" else torch.device("cpu")
        layer_ks = layer_ks.detach().to(device=device, dtype=torch.float64)
        resid = resid.detach().to(device=device, dtype=torch.float64)
        if W_pre is not None:
            W_pre = W_pre.detach().to(device=device, dtype=torch.float64)
        C = self.cov(model, tok, layer).to(device=device, dtype=torch.float64)
        w = float(h.mom2_update_weight)
        V = float(h.lyap_V)
        first = self.n_edits == 0
        diag: dict = {"first_edit": first, "solve_device": str(device)}

        if first:
            # 官方 cnt==0 分支：纯 MEMIT 闭式（drift=0 ⇒ 保留分子恰为零）
            left = resid @ layer_ks.T
            A = layer_ks @ layer_ks.T + w * C
            diag["pres_weight"] = w
        else:
            aZ = L.a * L.Z
            drift = L.drift.to(device=device, dtype=torch.float64)
            P0 = L.P0.to(device=device, dtype=torch.float64)
            P1 = L.P1.to(device=device, dtype=torch.float64)
            pres_num = -(drift @ C)  # ≡ V₀K₀ᵀ − W·K₀K₀ᵀ
            left = (
                V * (resid @ layer_ks.T)
                + aZ * w * pres_num
                + V * (P0 - W_pre @ P1)
            )
            A = V * (layer_ks @ layer_ks.T) + aZ * w * C + V * P1
            diag["pres_weight"] = aZ * w
            diag["queue_Z"] = float(L.Z)

        # upd = left·A⁻¹（A 对称；等价官方 left @ solve(A, I).T，rhs 降为 d_out 列）
        upd = torch.linalg.solve(A, left.T).T
        return upd, diag

    # ── 提交（写回成功后逐层调用；函数式，失败可整体还原）──
    def commit_layer(
        self,
        layer: int,
        layer_ks: torch.Tensor,   # d×n（fp32 cpu 即可）
        upd: torch.Tensor,        # d_out×d_in 已写回的增量
        W_post: torch.Tensor,     # d_out×d_in 写后权重
    ) -> dict:
        """推进 drift/D_base/队列/Pre_Cache；返回该层诊断（JSON 标量）。"""
        h = self.hparams
        L = self.layers[layer]
        assert L.C0 is not None, "solve_layer 未先行调用（C₀ 未加载）"
        device = torch.device("cuda") if os.environ.get("KE_GPU_SOLVE") == "1" else torch.device("cpu")
        C = L.C0.to(device=device, dtype=torch.float64)
        ks = layer_ks.double()
        upd_d = upd.double()

        drift_new = upd_d if L.drift is None else L.drift.double() + upd_d
        drift_eval = drift_new.to(device)
        pl_post = float((drift_eval @ C @ drift_eval.T).trace())  # ‖(W−W₀)K₀‖²_F
        drift_stored = drift_new.float().cpu()
        # The covariance FP64 copy is no longer needed during cache updates.
        del C, drift_eval, drift_new, upd_d

        diag: dict = {"PL": pl_post}
        D_base, a, Z, zmax = L.D_base, L.a, L.Z, L.zmax
        if D_base is None:
            # 官方懒初始化：D_base = 首轮（纯 MEMIT 解）实测 PL；随后解析全部 spec。
            # 全部解析进局部变量（不原地改 L，保证 snapshot/restore 的事务性承诺）
            D_base = pl_post
            a = _resolve_spec(h.lyap_a_spec, h.lyap_alpha, D_base, "a")
            Z = _resolve_spec(h.lyap_z_init_spec, h.lyap_alpha, D_base, "Z")
            zmax = _resolve_spec(h.lyap_zmax_spec, h.lyap_alpha, D_base, "zmax")
            diag["D_base"] = D_base
            diag["alpha"] = float(h.lyap_alpha)
        D = float(h.lyap_alpha) * D_base

        # Eq.7 队列更新（max 的第二参 = 下限，Z 单调不低于 zmax）
        Z = max(Z + a * (pl_post - D) + float(h.lyap_b), zmax)

        # Pre_Cache：实测后验输出滑动和（官方同款；P₂ 官方亦不消费，省略）
        layer_v = W_post.double() @ ks
        P0_new = _accumulate_outer_fp32(layer_v, ks, L.P0)
        P1_new = _accumulate_outer_fp32(ks, ks, L.P1)

        self.layers[layer] = LayerLyap(
            Z=Z, a=a, D_base=D_base, zmax=zmax, C0=L.C0,
            drift=drift_stored, P0=P0_new, P1=P1_new,
        )
        diag.update({"Z": float(Z), "a": float(a), "D_base": float(D_base),
                     "zmax": float(zmax)})
        return diag

    def snapshot(self) -> dict:
        """事务快照：{layer: LayerLyap} 引用拷贝（commit 全函数式 ⇒ 还原即回滚）。"""
        return dict(self.layers)

    def restore(self, snap: dict) -> None:
        self.layers = dict(snap)
