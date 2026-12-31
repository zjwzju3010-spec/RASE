"""冻结模板注册表：显式模板集合，替代旧仓库的模块级 CONTEXT_TEMPLATES 全局与运行时 patch。

模板是方法超参的一部分——换模板集等于换算法口径，因此必须：
1. 冻结为常量（下方 LEGAL_ZH_*，与旧仓库 evaluate.py 的中文补丁逐字一致）；
2. 经 EditorContext.templates 显式传入；
3. run manifest 记录所用模板集名（见 evaluation/runner.py）。
"""
from __future__ import annotations

from knowledgeedit.editors.base import TemplateSet

# MEMIT/AlphaEdit/RASE 形态（嵌套列表）：[["{}"], [五个法律语境前缀]]
LEGAL_ZH_NESTED: list[list[str]] = [
    ["{}"],
    [
        "根据我国刑法的相关规定，{}",
        "在司法实践中，{}",
        "从法律角度分析，{}",
        "依据法律规定，{}",
        "在刑事司法领域，{}",
    ],
]

# ROME 形态（扁平列表）
LEGAL_ZH_FLAT: list[str] = [
    "{}",
    "根据我国刑法的相关规定，{}",
    "在司法实践中，{}",
    "从法律角度分析，{}",
    "依据法律规定，{}",
    "在刑事司法领域，{}",
]

# 匹配监督对照臂口径对齐用：各臂只差请求维度时强制裸模板
PLAIN_NESTED: list[list[str]] = [["{}"]]
PLAIN_FLAT: list[str] = ["{}"]

# 名称 → TemplateSet（runner 按 (method, template_set) 解析，名字进 run manifest）
REGISTRY: dict[str, TemplateSet] = {
    "legal_zh": TemplateSet(nested=LEGAL_ZH_NESTED, flat=LEGAL_ZH_FLAT),
    "plain": TemplateSet(nested=PLAIN_NESTED, flat=PLAIN_FLAT),
}


def get_template_set(name: str) -> TemplateSet:
    if name not in REGISTRY:
        raise KeyError(f"未知模板集: {name}（可用: {sorted(REGISTRY)}）")
    return REGISTRY[name]
