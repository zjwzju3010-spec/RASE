"""LyapLock 超参：MEMIT 全字段 + 队列参数（论文 §3.3 默认）。"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Literal, Union

from knowledgeedit.editors.memit.hparams import MEMITHyperParams


@dataclass
class LyapLockHyperParams(MEMITHyperParams):
    """官方 hparams/LyapLock/*.json 与 MEMIT 同族（LyapLock 论文附录：
    LLaMA3 基于 AlphaEdit 配置、GPT2/GPT-J 基于 MEMIT 配置）；队列参数
    alpha/V/b/a/Z/zmax 全模型统一（论文附录 C：α=60）。

    spec 字段接受 float 或字符串：
      a_spec        "1_sqrtD" → a = 1/√(α·D_base)（论文默认 a=1/√D）
      z_init_spec   "1_sqrtD" → Z(1) = √(α·D_base)（论文默认 z_init=√D）
      zmax_spec     "1_sqrtD" → Z_max = √(α·D_base)（论文默认 z_max=√D）
      b             队列常数偏置（论文默认 0；附录敏感性实验 b>0 劣化 Eff/Gen）
      V             Lyapunov 权衡参数（论文默认 1）
    """

    lyap_alpha: float = 60.0
    lyap_V: float = 1.0
    lyap_b: float = 0.0
    lyap_a_spec: Union[float, str] = "1_sqrtD"
    lyap_z_init_spec: Union[float, str] = "1_sqrtD"
    lyap_zmax_spec: Union[float, str] = "1_sqrtD"

    @classmethod
    def from_json(cls, fpath: str | Path) -> "LyapLockHyperParams":
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data)
