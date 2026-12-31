"""CascResidual gradient-weighted aggregation (Eq. 5 & Eq. 6)."""
from __future__ import annotations

import torch

CASCADE_WEIGHTINGS = {"cosine", "uniform"}
_FALLBACK_EPS = torch.finfo(torch.float32).eps


def cascade_residual(
    anchor: torch.Tensor,
    self_gradient: torch.Tensor,
    targets: list[torch.Tensor],
    gradients: list[torch.Tensor],
    references: list[torch.Tensor] | None = None,
    weighting: str = "cosine",
    diagnostics: dict | None = None,
) -> torch.Tensor:
    """Aggregate probe-specific cascade residuals via Eq. (5)-(6).

    For each cascade training probe j:
        r_{i,j}^{casc} = z_{i,j}^{casc} - h_{i,j}^{casc}
        G_{i,j} = (1 + cos(g_i, g_{i,j})) / 2      (weighting == "cosine")
        G_{i,j} = 1                                (weighting == "uniform", ablation)
    If total weight mass Z_i <= eps, fall back to the zero residual vector.
    """
    if weighting not in CASCADE_WEIGHTINGS:
        raise ValueError(f"Unknown cascade weighting: {weighting!r}")
    if len(targets) != len(gradients):
        raise ValueError("targets and gradients must have equal length")
    if references is not None and len(references) != len(targets):
        raise ValueError("references must match targets length")

    result = torch.zeros_like(anchor, dtype=torch.float32)
    if not targets:
        return result

    g_self = self_gradient.float()
    g_self_norm = g_self.norm()
    weights = []
    for g in gradients:
        if weighting == "uniform":
            weights.append(result.new_ones(()))
        else:
            gf = g.float()
            denom = g_self_norm * gf.norm()
            if denom <= 1e-12:
                weights.append(result.new_zeros(()))
            else:
                cos_val = (torch.dot(g_self, gf) / denom).clamp(-1.0, 1.0)
                weights.append((1.0 + cos_val) / 2.0)

    total = torch.stack(weights).sum()
    zero_fallback = float(total.item()) <= _FALLBACK_EPS
    if zero_fallback:
        if diagnostics is not None:
            diagnostics.update(
                weighting=weighting,
                raw_weights=[float(w) for w in weights],
                effective_weights=[0.0 for _ in weights],
                zero_fallback=True,
            )
        return result

    for idx, target in enumerate(targets):
        ref = anchor if references is None else references[idx]
        result = result + weights[idx] * (target.float() - ref.float())

    if diagnostics is not None:
        denom_val = float(total.item())
        diagnostics.update(
            weighting=weighting,
            raw_weights=[float(w) for w in weights],
            effective_weights=[float(w) / denom_val for w in weights],
            zero_fallback=False,
        )
    return result / total
