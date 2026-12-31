"""knowledgeedit.editors.rome — ROME 骨干（统一契约：RomeEditor.apply_edit）。

layer_stats 为 MEMIT/AlphaEdit 共用的协方差收集入口。
"""
from .hparams import ROMEHyperParams
from .main import RomeEditor, execute_rome, upd_matrix_match_shape

__all__ = [
    "ROMEHyperParams",
    "RomeEditor",
    "execute_rome",
    "upd_matrix_match_shape",
]
