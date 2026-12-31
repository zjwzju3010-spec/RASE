"""编辑器统一契约：所有方法（四骨干 + RASE + wrappers）共同遵守的数据结构与协议。

这是消灭旧仓库三套算法不一致的关键：
- 请求侧显式区分 target 监督与 cascade_train 监督（谁拿到什么监督，由实验臂决定，不由编辑器决定）；
- 模板/统计缓存/共识状态全部经 EditorContext 显式传入，禁止模块级全局；
- ApplyResult 携带层增量与诊断，PRUNE/LyapLock 包装器据此拦截。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


@dataclass
class CascadePair:
    """一条级联监督对（只来自数据集 cascade_train 半区，held-out 由管线保证）。"""

    prompt: str
    subject: str
    target_new: str
    target_old: str
    edge_id: str
    relation_type: str
    mechanism_code: str | None = None
    hop: int = 1


@dataclass
class EditRequest:
    """单条编辑请求。

    cascade_train 为空 ⇔ 该请求只带 target 监督（MEMIT-Target 臂 / unsupervised propagation 臂）。
    """

    case_id: str
    prompt: str
    subject: str
    target_new: str
    target_old: str | None = None
    cascade_train: list[CascadePair] = field(default_factory=list)
    neighbor_ids: list[str] = field(default_factory=list)
    neighbor_subjects: list[str] = field(default_factory=list)
    unit_id: str | None = None  # canonical KU identity; subject is not an identifier
    optimization_role: str = "main"  # Explicit role for per-target step budgets.


def resolve_subject_carrier(prompt: str, subject: str) -> tuple[str, str, str]:
    """编辑请求的载体解析（三模式，确定性；评测探针路径零关联）。

    编辑机械（compute_z / repr_tools）需要 `{}` 模板 + subject 定位主语 span：
    编辑文本 = template.format(subject_effective)。

    - "asis"        prompt 已含 `{}`：原样直用。
    - "replace"     subject 在 prompt 字面出现：全部出现替换为 `{}`（ROME 同款
                    约定）；若出现 >1 次，除最后一处外全部原位填回 subject
                    （多占位符塌缩）——repr/lookup 机械依赖单占位符
                    （repr_tools.get_words_idxs_in_templates 的 count("{}")==1
                    断言；E2 sup-joint C0003 test 半区 L003 对子 subject「甲」
                    两出现曾炸断言致整臂中止）。塌缩后 format(subject) 仍逐位
                    还原原问句，subject_last 读数位置=最后一处出现，与
                    全替换+fill_template 的填充结果完全一致。
    - "whole_prompt" subject 不在 prompt 字面出现（数据集 257 案中 181 案：
                    LeKUBE 的 subject 是概念标签如"假释特殊情况核准机关"，探针
                    是自然问句，无字面出现）→ 整问句作主语载体：template="{}"、
                    subject_effective=prompt。编辑文本=原问句逐字不变（与评测
                    探针同分布），k/z 读数位置=问句末 token（答案起始位），
                    repr_tools 的空前缀/后缀 span 算术自洽（encode("") 的特殊
                    token 两侧同加可约掉）。

    返回 (template, subject_effective, mode)。此前第三模式抛
    ValueError（181/257 案不可编辑、正式 driver 静默截断的根因），
    2026-11-04 改为 whole_prompt 载体；冻结数据集零改动。
    """
    if "{}" in prompt:
        return prompt, subject, "asis"
    if subject in prompt:
        template = prompt.replace(subject, "{}")
        parts = template.split("{}")
        if len(parts) > 2:  # >1 占位符：塌缩为单占位符（除最后一处外原位填回）
            template = (
                parts[0] + "".join(subject + p for p in parts[1:-1])
                + "{}" + parts[-1]
            )
        return template, subject, "replace"
    return "{}", prompt, "whole_prompt"


def fill_template(template: str, subject: str) -> str:
    """模板填充（多占位符安全）：template.format 的多出现安全版。

    replace 模式下 subject 的全部出现都被替换为 `{}`，.format(subject) 单参数
    只能填第一个。主探针 257 案实测 0 例多出现；级联对子存在多出现
    （cascade_test C0003/L003「甲」×2），此 helper 是多占位符路径的机械统一，
    不改变任何单占位符路径的数值。
    """
    return template.format(*([subject] * template.count("{}")))


def prompt_to_template(prompt: str, subject: str) -> str:
    """literal-subject prompt → `{}` 占位形态（仅模板；subject 修正见
    resolve_subject_carrier——subject 缺席时调用方必须用后者同步改写
    subject，否则 format(subject) 会把编辑文本变成 subject 本身）。"""
    return resolve_subject_carrier(prompt, subject)[0]


@dataclass
class TemplateSet:
    """编辑器上下文模板（显式传入，替代旧仓库 CONTEXT_TEMPLATES 模块级全局与运行时 patch）。

    nested: MEMIT/AlphaEdit/RASE 形态——每个上下文位置一个模板列表；
    flat:   ROME 形态——单层模板列表。
    """

    nested: list[list[str]] | None = None
    flat: list[str] | None = None

    @staticmethod
    def default() -> "TemplateSet":
        return TemplateSet(nested=[["{}"]], flat=["{}"])


@dataclass
class EditorContext:
    """单次 apply_edit 调用的全部外部状态。"""

    templates: TemplateSet = field(default_factory=TemplateSet.default)
    cov_provider: Any | None = None       # 协方差二阶矩提供器（memit/alphaedit/rase-cov）
    projection_cache: Path | None = None  # AlphaEdit 零空间 P 缓存目录（只读复用）
    consensus: Any | None = None          # RASE ConsensusState（caller 持有，跨编辑持久）
    prune: Any | None = None              # PRUNE 累积状态（wrapper 用）
    lyap: Any | None = None               # LyapLock 状态（wrapper 用）
    chainedit: Any | None = None          # ChainEdit 组装状态（含数据集引用）
    diagnostics: dict = field(default_factory=dict)  # caller 可收集的额外输出槽


@dataclass
class ApplyResult:
    """单步编辑结果。

    layer_deltas: {layer: delta}，PRUNE/LyapLock 需要每层增量做累积/收缩；
    diagnostics: loss 曲线、梯度权重、γ、耗时等——进 per-case JSON，支撑计算开销报告。
    """

    ok: bool
    case_id: str | None = None
    layer_deltas: dict[int, Any] | None = None
    diagnostics: dict = field(default_factory=dict)
    weights_backup: Any | None = None


class BaseEditor(Protocol):
    """统一编辑接口。

    约定：
    - 编辑器只做单步编辑，不拥有顺序语义（序列由 evaluation/runner.py 驱动）；
    - 事务性：层写入失败时必须恢复已写层的权重并返回 ok=False；
    - fp16 模型 + fp32 计算是常态，任何 fp32 master 权重由编辑器自行管理并在返回前写回。
    """

    name: str

    def apply_edit(
        self,
        model,
        tok,
        requests: list[EditRequest],
        hparams: Any,
        ctx: EditorContext,
    ) -> ApplyResult: ...
