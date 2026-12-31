"""Frozen RASE hyperparameters matching Table 5 of the paper."""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import List, Literal


@dataclass
class RASEHyperParams:
    """Hyperparameters for RASE (CascResidual + SeqConsensus)."""

    # Backbone latent-optimization and target-layer fields
    model_name: str
    layers: List[int]
    layer_selection: Literal["all", "random"]
    fact_token: Literal["last", "subject_first", "subject_last", "subject_first_after_last"]
    v_num_grad_steps: int          # T_self (default: 25)
    v_lr: float                    # self optimization learning rate (default: 0.04)
    v_loss_layer: int
    v_weight_decay: float
    clamp_norm_factor: float       # norm clamp (default: 0.5)
    kl_factor: float
    mom2_adjustment: bool
    mom2_update_weight: float      # mu (default: 15000)

    # Module name templates
    rewrite_module_tmp: str
    layer_module_tmp: str
    mlp_module_tmp: str
    attn_module_tmp: str
    ln_f_module: str
    lm_head_module: str

    # Background key second-moment statistics
    mom2_dataset: str              # wikipedia
    mom2_n_samples: int            # 10000
    mom2_dtype: str                # float32

    # CascResidual (Section 3.2.4 - 3.2.5)
    constraint_weight: float = 0.8                         # lambda
    cascade_steps: int = 3                                 # s_grad
    cascade_optimization_steps: int = 8                    # s_casc
    cascade_weighting: Literal["cosine", "uniform"] = "cosine"
    use_cascade: bool = True

    # SeqConsensus (Section 3.2.2 & 3.2.6)
    consensus_beta: float = 0.7                            # beta
    consensus_mode: Literal["local", "zero"] = "local"
    history_key_strength: float = 1.0                      # eta
    use_history_key: bool = True

    @classmethod
    def from_json(cls, fpath):
        with open(fpath, "r", encoding="utf-8") as f:
            return cls(**json.load(f))
