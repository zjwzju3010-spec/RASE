"""ROME 骨干——自 editors/rome/main.py 移植并按新契约清洗。

相对 KE 的清洗点（详见 docs/port_notes_backbones.md）：
- 模板经 ctx.templates.flat 显式传入（None 回落 ["{}"]）；
  CONTEXT_TEMPLATES_CACHE 模块全局与 utils.generate.generate_fast 依赖删除；
  hparams.context_template_length_params 保留为配置兼容键，不再参与任何逻辑；
- 请求归一经 compute_z 侧同款 normalize_request（rome 本地复制一份，避免跨包耦合）；
  单请求硬约束：len(requests) != 1 直接 ValueError（KE 静默取 [0]，审稿口径下
  静默截断会掩盖批量误用）；
- 事务性：execute 阶段失败恢复已写层；apply_edit 捕获异常→恢复→ok=False；
- ApplyResult.layer_deltas = {layer(int): rank-1 dense ΔW(fp32, CPU)}。
"""
from __future__ import annotations

import time
from copy import deepcopy
from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from knowledgeedit.common import nethook
from knowledgeedit.editors.base import (
    ApplyResult, EditRequest, EditorContext, fill_template, resolve_subject_carrier,
)

from .compute_u import compute_u
from .compute_v import compute_v
from .hparams import ROMEHyperParams


def normalize_request(request) -> Dict:
    """EditRequest / KE 风格 dict → 扁平内部 dict（与 memit.compute_z 同款）。"""
    if isinstance(request, dict):
        target = request.get("target_new")
        if isinstance(target, dict):
            target = target.get("str")
        return {
            "case_id": request.get("case_id"),
            "prompt": request["prompt"],
            "subject": request["subject"],
            "target_new": target,
        }
    return {
        "case_id": request.case_id,
        "prompt": request.prompt,
        "subject": request.subject,
        "target_new": request.target_new,
    }


class RomeEditor:
    """ROME 单步编辑器（统一契约；单请求）。"""

    name = "rome"

    def apply_edit(
        self,
        model: AutoModelForCausalLM,
        tok: AutoTokenizer,
        requests: List[EditRequest],
        hparams: ROMEHyperParams,
        ctx: EditorContext,
    ) -> ApplyResult:
        if len(requests) != 1:
            raise ValueError(
                f"ROME is a single-edit method; got {len(requests)} requests "
                "(evaluation runner must enforce num_edits=1)"
            )
        t0 = time.time()
        case_id = getattr(requests[0], "case_id", None)
        # 清洗点 1：flat 模板显式传入；None 回落 ["{}"]（不再自生成）
        templates = ["{}"]
        if ctx is not None and ctx.templates is not None and ctx.templates.flat is not None:
            templates = ctx.templates.flat

        weights = {
            f"{hparams.rewrite_module_tmp.format(layer)}.weight": nethook.get_parameter(
                model, f"{hparams.rewrite_module_tmp.format(layer)}.weight"
            )
            for layer in hparams.layers
        }
        backup = {k: v.detach().clone() for k, v in weights.items()}

        try:
            deltas = execute_rome(model, tok, requests[0], hparams, context_templates=templates)
        except BaseException as e:  # noqa: BLE001
            with torch.no_grad():
                for k, v in weights.items():
                    v[...] = backup[k]
            return ApplyResult(
                ok=False,
                case_id=case_id,
                diagnostics={"error": repr(e), "phase": "execute_rome"},
                weights_backup={k: v.cpu() for k, v in backup.items()},
            )

        layer_deltas: Dict[int, torch.Tensor] = {}
        try:
            with torch.no_grad():
                for layer in hparams.layers:
                    w_name = f"{hparams.rewrite_module_tmp.format(layer)}.weight"
                    delta_u, delta_v = deltas[w_name]
                    upd_matrix = delta_u.unsqueeze(1) @ delta_v.unsqueeze(0)
                    w = nethook.get_parameter(model, w_name)
                    upd_matrix = upd_matrix_match_shape(upd_matrix, w.shape)
                    layer_deltas[layer] = upd_matrix.detach().float().cpu()
                    w[...] += upd_matrix
            print(f"New weights successfully inserted into {list(deltas.keys())}")
        except BaseException as e:  # noqa: BLE001
            with torch.no_grad():
                for k, v in weights.items():
                    v[...] = backup[k]
            return ApplyResult(
                ok=False,
                case_id=case_id,
                diagnostics={"error": repr(e), "phase": "write"},
                weights_backup={k: v.cpu() for k, v in backup.items()},
            )

        return ApplyResult(
            ok=True,
            case_id=case_id,
            layer_deltas=layer_deltas,
            diagnostics={"elapsed_s": time.time() - t0},
            weights_backup={k: v.cpu() for k, v in backup.items()},
        )


def execute_rome(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    request,
    hparams: ROMEHyperParams,
    context_templates: Optional[List[str]] = None,
) -> Dict[str, Tuple[torch.Tensor]]:
    """
    Executes the ROME update algorithm for the specified update at the specified layer
    Invariant: model at beginning of function == model at end of function
    （失败路径除外：层写入抛错前恢复全部已写层，再向上抛出。）

    context_templates：ROME 形态（flat）。None 时回落 ["{}"]——KE 版本此处走
    generate_fast 自生成英文模板 + 模块级缓存，已删除。
    """

    # Update target and print info
    request = normalize_request(deepcopy(request))
    if not request["target_new"].startswith(" "):
        # Space required for correct tokenization
        request["target_new"] = " " + request["target_new"]

    # 载体解析统一走 base.resolve_subject_carrier（asis/replace/whole_prompt 三模式；
    # whole_prompt=subject 不在探针字面出现时整问句作主语载体，2026-11-04）
    request["prompt"], request["subject"], _mode = resolve_subject_carrier(
        request["prompt"], request["subject"])

    print(
        f"Executing ROME algorithm for the update: "
        f"[{fill_template(request['prompt'], request['subject'])}] -> [{request['target_new']}]"
    )

    if context_templates is None:
        context_templates = ["{}"]

    # Retrieve weights that user desires to change
    weights = {
        f"{hparams.rewrite_module_tmp.format(layer)}.weight": nethook.get_parameter(
            model, f"{hparams.rewrite_module_tmp.format(layer)}.weight"
        )
        for layer in hparams.layers
    }
    # Save old weights for future restoration
    weights_copy = {k: v.detach().clone() for k, v in weights.items()}

    try:
        # Update loop: sequentially intervene at each specified layer
        deltas = {}
        for layer in sorted(hparams.layers):
            # Compute rank-1 update matrix
            left_vector: torch.Tensor = compute_u(
                model,
                tok,
                request,
                hparams,
                layer,
                context_templates,
            )
            print("Left vector shape:", left_vector.shape)
            right_vector: torch.Tensor = compute_v(
                model,
                tok,
                request,
                hparams,
                layer,
                left_vector,
                context_templates,
            )
            print("Right vector shape:", right_vector.shape)

            with torch.no_grad():
                # Determine correct transposition of delta matrix
                weight_name = f"{hparams.rewrite_module_tmp.format(layer)}.weight"
                upd_matrix = left_vector.unsqueeze(1) @ right_vector.unsqueeze(0)
                upd_matrix = upd_matrix_match_shape(upd_matrix, weights[weight_name].shape)

                # Update model weights and record desired changes in `delta` variable
                weights[weight_name][...] += upd_matrix
                deltas[weight_name] = (
                    left_vector.detach(),
                    right_vector.detach(),
                )
    except BaseException:
        # 事务性：任何失败都把模型恢复到本函数进入时的权重状态（KE 版本缺此守卫）
        with torch.no_grad():
            for k, v in weights.items():
                v[...] = weights_copy[k]
        raise

    # Restore state of original model
    with torch.no_grad():
        for k, v in weights.items():
            v[...] = weights_copy[k]

    print(f"Deltas successfully computed for {list(weights.keys())}")

    torch.cuda.empty_cache()

    return deltas


def upd_matrix_match_shape(matrix: torch.Tensor, shape: torch.Size) -> torch.Tensor:
    """
    GPT-2 and GPT-J have transposed weight representations.
    Returns a matrix that matches the desired shape, else raises a ValueError
    """

    if matrix.shape == shape:
        return matrix
    elif matrix.T.shape == shape:
        return matrix.T
    else:
        raise ValueError(
            "Update matrix computed by ROME does not match original weight shape. "
            "Check for bugs in the code?"
        )
