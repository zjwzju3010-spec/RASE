"""FT 超参数（字段对齐 configs/ft/*.json 全部键 + dataclass 原有默认值）。

自 editors/ft/hparams.py 移植：去掉 utils.hparams.HyperParams 基类
（新仓库无该模块），from_json 以类方法内联（语义同 KE：cls(**json)）。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List


@dataclass
class FTHyperParams:
    # Method
    layers: List[int]
    num_steps: int
    lr: float
    weight_decay: float
    kl_factor: float
    norm_constraint: float

    # Module templates
    rewrite_module_tmp: str
    layer_module_tmp: str
    mlp_module_tmp: str
    attn_module_tmp: str
    ln_f_module: str
    lm_head_module: str

    # Defaults
    batch_size: int = 64
    wd_power_law: tuple = None  # Scale weight decay by number of edits

    @classmethod
    def from_json(cls, fpath: str | Path) -> "FTHyperParams":
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data)
