"""knowledgeedit — RASE 修订版 artifact 包。

分层纪律：
- pipeline/ 只从 data/upstream + data/llm_frozen 确定性产出 9 文件冻结数据集；
- editors/ 只做单步编辑、无顺序语义；
- evaluation/runner.py 拥有顺序/评测/持久化全部逻辑；
- wrappers/ 以 MEMIT 骨干包装 PRUNE/LyapLock/ChainEdit。
"""

__version__ = "2.0.0"
