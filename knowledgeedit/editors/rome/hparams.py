"""ROME 超参数（字段对齐 configs/rome/*.json 全部键）。

差异：stats_dir 默认值由 KE 的 "data/stats" 改为 None——None 时协方差查找走
config.stats_local_dir() → stats_reuse_dirs()；显式给定则按 KE 原语义只用该目录。
context_template_length_params 仅作配置兼容保留（KE 用它驱动 generate_fast
自生成英文模板；新契约模板经 EditorContext.templates.flat 显式传入，不再生成）。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass
class ROMEHyperParams:
    # Method
    layers: List[int]
    fact_token: str
    v_num_grad_steps: int
    v_lr: float
    v_loss_layer: int
    v_weight_decay: float
    clamp_norm_factor: float
    kl_factor: float
    mom2_adjustment: bool
    context_template_length_params: List[List[int]]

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
    stats_dir: str = None  # 兼容键；None = 走 config 查找顺序

    @classmethod
    def from_json(cls, fpath: str | Path) -> "ROMEHyperParams":
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data)
