"""模型加载门面（KE evaluate.py 加载侧行为的对齐层）。

权威实现在 knowledgeedit/models/module_map.py 的 load_model_and_tok；
本文件补齐旧仓库 evaluate.py 的两处加载后归一化，使编辑器/统计缓存路径
与 KE 时代逐字节一致：

1. ``model.config._name_or_path`` 归一为短名（如 "Qwen2-7B"）。
   KE evaluate.py L228 同款行为——layer_stats 的 npz 缓存目录
   （``data/stats/<model_name>/...``）与 AlphaEdit 零空间 P 缓存
   （``data/stats/<model_name>/<ds>_stats/...``）都以此名为键，
   不归一会导致换机器/换路径后缓存全部 miss。
2. ``tok.padding_side = "right"``。compute_z(return_details=True) 的
   保留 target 边界的 batch 构造要求右 padding（左 padding 会直接
   ValueError）；KE evaluate.py L235 同款。

只读加载：local_files_only，权重经 config.models_root 解析。
"""
from __future__ import annotations

from knowledgeedit.models.module_map import (  # noqa: F401  (re-export)
    get_module,
    load_model_and_tok as _load_model_and_tok,
    module_map,
    n_layers,
    updown_projection,
)


def load_model_and_tok(model_name: str, fp16: bool = True):
    """加载模型与 tokenizer，并做 _name_or_path / padding_side 归一化。"""
    model, tok = _load_model_and_tok(model_name, fp16=fp16)
    # KE evaluate.py L228：缓存键用短名，与 data/stats 布局兼容
    model.config._name_or_path = model_name
    # KE evaluate.py L235：compute_z(return_details=True) 要求右 padding
    tok.padding_side = "right"
    return model, tok


__all__ = [
    "load_model_and_tok",
    "module_map",
    "get_module",
    "updown_projection",
    "n_layers",
]
