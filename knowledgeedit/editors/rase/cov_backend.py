"""Wikipedia second-moment covariance loader and linear solver for MEMIT/RASE."""
from __future__ import annotations

import os
import torch


class CovSolver:
    """Computes (mu * C_ell + K_ell K_ell^T)^{-1} K_ell in float64."""

    def __init__(self, model=None, tok=None, hparams=None):
        self.model = model
        self.tok = tok
        self.hparams = hparams
        self._mom2_cache: dict[str, tuple[torch.Tensor, int]] = {}

    def _mom2(self, layer_name: str) -> tuple[torch.Tensor, int]:
        if layer_name in self._mom2_cache:
            return self._mom2_cache[layer_name]
        from knowledgeedit.editors.alphaedit.main import get_cov

        layer = int(layer_name.split(".")[2])
        cov = get_cov(
            self.model,
            self.tok,
            layer_name,
            self.hparams.mom2_dataset,
            self.hparams.mom2_n_samples,
            self.hparams.mom2_dtype,
        ).cpu()
        self._mom2_cache[layer_name] = (cov, layer)
        return self._mom2_cache[layer_name]

    def __call__(self, module_name: str, keys: torch.Tensor, weight: float) -> torch.Tensor:
        out_dev = keys.device
        solve_dev = out_dev if os.environ.get("RASE_GPU_SOLVE") == "1" and torch.cuda.is_available() else torch.device("cpu")
        k64 = keys.to(device=solve_dev, dtype=torch.float64)
        cov, _ = self._mom2(module_name)
        system = cov.to(device=solve_dev, dtype=torch.float64) * float(weight)
        system.addmm_(k64, k64.T)
        return torch.linalg.solve(system, k64).to(out_dev)
