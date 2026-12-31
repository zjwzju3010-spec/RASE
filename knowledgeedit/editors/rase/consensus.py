"""SeqConsensus sparse unit-level EMA memory over one-hop graph neighbors (Eq. 2 & Eq. 9)."""
from __future__ import annotations

import torch

CONSENSUS_MODES = {"local", "zero"}


class ConsensusState:
    """Stores per-unit EMA self residuals M_u in CPU float32 memory."""

    def __init__(self, beta: float = 0.7, mode: str = "local"):
        if not 0.0 <= float(beta) < 1.0:
            raise ValueError(f"consensus_beta must be in [0, 1), got {beta}")
        if mode not in CONSENSUS_MODES:
            raise ValueError(f"consensus_mode must be in {CONSENSUS_MODES}, got {mode!r}")
        self.beta = float(beta)
        self.mode = mode
        self._local: dict[int, dict[str, torch.Tensor]] = {}

    def get_initial_residual(
        self,
        layer: int,
        device="cpu",
        neighbor_ids: list[str] | tuple[str, ...] | None = None,
        mode: str | None = None,
    ) -> tuple[torch.Tensor | None, dict]:
        """Compute Eq. (2): uniform mean of M_v over previously edited one-hop neighbors H_i."""
        eff_mode = mode or self.mode
        if eff_mode not in CONSENSUS_MODES:
            raise ValueError(f"Unknown consensus mode: {eff_mode!r}")

        info = {
            "mode": eff_mode,
            "n_matched": 0,
            "matched_units": [],
            "history_norm": 0.0,
        }
        if eff_mode == "zero":
            return None, info

        table = self._local.get(layer, {})
        matched = [str(uid) for uid in dict.fromkeys(neighbor_ids or ()) if str(uid) in table]
        info["n_matched"] = len(matched)
        info["matched_units"] = matched
        if not matched:
            return None, info

        total = None
        for uid in matched:
            vec = table[uid]
            total = vec.clone() if total is None else total + vec
        init = (total / float(len(matched))).to(device)
        info["history_norm"] = float(init.norm())
        return init, info

    def update(self, layer: int, self_residual: torch.Tensor, unit_id: str) -> None:
        """Compute Eq. (9): M_{u_i} <- beta * M_{u_i} + (1 - beta) * r_i^{self}."""
        key = str(unit_id)
        residual = self_residual.detach().float().cpu().clone()
        table = self._local.setdefault(layer, {})
        prev = table.get(key)
        if prev is None:
            table[key] = (1.0 - self.beta) * residual
        else:
            table[key] = self.beta * prev + (1.0 - self.beta) * residual

    def count(self) -> int:
        return max((len(t) for t in self._local.values()), default=0)
