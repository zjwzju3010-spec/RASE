"""种子设定：所有实验共享的确定性随机源。

顺序置换、负例采样、LLM 生成 prompt 序号等一律经由本模块或显式 random.Random(seed)，
禁止在管线里使用全局 hash()（PYTHONHASHSEED 不可复现）。
"""
from __future__ import annotations

import random

import numpy as np


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def rng(seed: int) -> random.Random:
    return random.Random(seed)
