"""MEMIT 超参数（字段对齐 configs/memit/*.json 全部键）。"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Literal


@dataclass
class MEMITHyperParams:
    # Method
    model_name: str
    layers: List[int]
    layer_selection: Literal["all", "random"]
    fact_token: Literal[
        "last", "subject_first", "subject_last", "subject_first_after_last"
    ]
    v_num_grad_steps: int
    v_lr: float
    v_loss_layer: int
    v_weight_decay: float
    clamp_norm_factor: float
    kl_factor: float
    mom2_adjustment: bool
    mom2_update_weight: float

    # Module templates
    rewrite_module_tmp: str
    layer_module_tmp: str
    mlp_module_tmp: str
    attn_module_tmp: str
    ln_f_module: str
    lm_head_module: str

    # Statistics
    mom2_dataset: str
    mom2_n_samples: int
    mom2_dtype: str
    # Explicit opt-in for controlled comparisons; historical runs retain their
    # original tokenization and early stopping when this is left at legacy.
    target_optimization: Literal["legacy", "matched_fixed_steps"] = "legacy"
    cascade_num_grad_steps: int | None = None  # None uses v_num_grad_steps for every target.

    @classmethod
    def from_json(cls, fpath: str | Path) -> "MEMITHyperParams":
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data)
