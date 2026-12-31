"""LyapLock 编辑器——MEMIT 编排 + 队列约束 solve 替换（wrappers/lyaplock.py 状态机）。

与 MemitEditor 的差别仅在 execute 阶段的逐层闭式解与写回后的状态提交：
- compute_z 目标向量 / compute_ks / 残差分层 / upd_matrix_match_shape 全部复用
  MEMIT 同款（官方 LyapLock 即 MEMIT 代码族的 solve 替换）；
- 首轮 solve ≡ 纯 MEMIT（drift=0、Pre_Cache 空 ⇒ Eq.13 保留项恰为零），
  D_base 于首轮写回后按实测 PL 校准（官方懒初始化同款）；
- 状态推进全部函数式（wrappers/lyaplock.LyapLockState.commit_layer），写回
  失败 = 权重恢复 + 状态快照还原，n_edits 不推进（重试语义正确）。
"""
from __future__ import annotations

import time
from copy import deepcopy
from typing import Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from knowledgeedit.common import nethook
from knowledgeedit.editors.base import (
    ApplyResult, EditorContext, EditRequest, fill_template,
)
from knowledgeedit.editors.memit.compute_ks import compute_ks
from knowledgeedit.editors.memit.compute_z import (
    compute_z,
    get_module_input_output_at_words,
    normalize_request,
)
from knowledgeedit.editors.memit.main import upd_matrix_match_shape, _expand_cascade
from knowledgeedit.wrappers.lyaplock import LyapLockState

from .hparams import LyapLockHyperParams


class LyaplockEditor:
    """LyapLock 单步编辑器（统一契约）。"""

    name = "lyaplock"

    def apply_edit(
        self,
        model: AutoModelForCausalLM,
        tok: AutoTokenizer,
        requests: List[EditRequest],
        hparams: LyapLockHyperParams,
        ctx: EditorContext,
    ) -> ApplyResult:
        t0 = time.time()
        case_id = getattr(requests[0], "case_id", None) if requests else None
        templates = [["{}"]]
        if ctx is not None and ctx.templates is not None and ctx.templates.nested is not None:
            templates = ctx.templates.nested
        state: LyapLockState | None = getattr(ctx, "lyap", None) if ctx is not None else None
        if state is None:
            # 直接调用（冒烟/测试）未经 runner._make_context 时兜底自建
            state = LyapLockState(hparams)
            if ctx is not None:
                ctx.lyap = state

        weights = {
            f"{hparams.rewrite_module_tmp.format(layer)}.weight": nethook.get_parameter(
                model, f"{hparams.rewrite_module_tmp.format(layer)}.weight"
            )
            for layer in hparams.layers
        }
        backup = {k: v.detach().clone() for k, v in weights.items()}
        expanded = _expand_cascade(requests)

        try:
            deltas, layer_meta, layer_diag = execute_lyaplock(
                model, tok, expanded, hparams,
                context_templates=templates, state=state)
        except BaseException as e:  # noqa: BLE001 —— 事务性：恢复已写层后上报
            with torch.no_grad():
                for k, v in weights.items():
                    v[...] = backup[k]
            return ApplyResult(
                ok=False, case_id=case_id,
                diagnostics={"error": repr(e), "phase": "execute_lyaplock"},
                weights_backup={k: v.cpu() for k, v in backup.items()},
            )

        # 写回 + 状态提交（函数式 commit；失败还原权重与状态快照）
        snap = state.snapshot()
        layer_deltas: Dict[int, torch.Tensor] = {}
        layer_stats_diag: Dict[int, Dict[str, float]] = {}
        try:
            with torch.no_grad():
                for layer in hparams.layers:
                    w_name = f"{hparams.rewrite_module_tmp.format(layer)}.weight"
                    upd_matrix = deltas[w_name].to(weights[w_name].device)
                    upd_matrix = upd_matrix_match_shape(upd_matrix, weights[w_name].shape)
                    w = nethook.get_parameter(model, w_name)
                    layer_deltas[layer] = upd_matrix.detach().float().cpu()
                    w[...] += upd_matrix.float()
                    diag_l = state.commit_layer(
                        layer, layer_meta[w_name], upd_matrix.detach().float().cpu(),
                        w.detach().float().cpu())
                    layer_stats_diag[layer] = {
                        "orig_norm": float(torch.linalg.norm(backup[w_name])),
                        "upd_norm": float(torch.linalg.norm(upd_matrix)),
                        **diag_l,
                    }
                state.n_edits += 1  # 全层写回成功才推进时间戳（官方 kwargs['cnt']）
        except BaseException as e:  # noqa: BLE001
            with torch.no_grad():
                for k, v in weights.items():
                    v[...] = backup[k]
            state.restore(snap)
            return ApplyResult(
                ok=False, case_id=case_id,
                diagnostics={"error": repr(e), "phase": "write_or_commit"},
                weights_backup={k: v.cpu() for k, v in backup.items()},
            )

        return ApplyResult(
            ok=True, case_id=case_id, layer_deltas=layer_deltas,
            diagnostics={"layers": layer_stats_diag,
                         "n_solve_requests": len(expanded),
                         "n_edits": state.n_edits,
                         "elapsed_s": time.time() - t0},
            weights_backup={k: v.cpu() for k, v in backup.items()},
        )


def execute_lyaplock(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    requests: List,
    hparams: LyapLockHyperParams,
    context_templates: Optional[List[List[str]]] = None,
    state: Optional[LyapLockState] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[int, dict]]:
    """逐层计算 LyapLock 闭式解。不变式：进入/离开时模型权重不变（memit 同款）。

    返回 (deltas{w_name: upd fp32 cpu}, layer_meta{w_name: ks fp32 cpu}, 层诊断)。
    """
    assert state is not None
    if context_templates is None:
        context_templates = [["{}"]]

    deltas: Dict[str, torch.Tensor] = {}
    layer_meta: Dict[str, torch.Tensor] = {}
    layer_diag: Dict[int, dict] = {}

    requests = [normalize_request(r) for r in deepcopy(requests)]
    for i, request in enumerate(requests):
        if not request["target_new"].startswith(" "):
            requests[i]["target_new"] = " " + request["target_new"]
    for request in requests[:10]:
        print(f"LyapLock request sample: "
              f"[{fill_template(request['prompt'], request['subject'])}] -> [{request['target_new']}]")

    weights = {
        f"{hparams.rewrite_module_tmp.format(layer)}.weight": nethook.get_parameter(
            model, f"{hparams.rewrite_module_tmp.format(layer)}.weight")
        for layer in hparams.layers
    }
    weights_copy = {k: v.detach().clone() for k, v in weights.items()}

    try:
        # 目标向量 zs（与 MEMIT 完全同款：compute_z 逐请求优化）
        z_layer = hparams.layers[-1]
        z_list = []
        for request in requests:
            cur_z = compute_z(model, tok, request, hparams, z_layer, context_templates)
            z_list.append(cur_z)
        zs = torch.stack(z_list, dim=1)

        for i, layer in enumerate(hparams.layers):
            print(f"\n\nLAYER {layer}\n")
            layer_ks = compute_ks(model, tok, requests, hparams, layer,
                                  context_templates).T
            print(f"Writing {layer_ks.size(1)} key/value pair(s) into layer {layer}")

            cur_zs = get_module_input_output_at_words(
                model, tok, z_layer,
                context_templates=[r["prompt"] for r in requests],
                words=[r["subject"] for r in requests],
                module_template=hparams.layer_module_tmp,
                fact_token_strategy=hparams.fact_token,
            )[1].T
            targets = zs - cur_zs
            print("z error", torch.linalg.norm(targets, dim=0).mean())
            repeat_factor = (layer_ks.size(1) // targets.size(1))
            targets = targets.repeat_interleave(repeat_factor, dim=1)

            layer_ks_d, targets_d = layer_ks.double(), targets.double()
            resid = targets_d / (len(hparams.layers) - i)  # 残差分层（MEMIT 同款）
            W_pre = weights_copy[  # 写前权重（本函数不变式保证 == 当前模型权重）
                f"{hparams.rewrite_module_tmp.format(layer)}.weight"]

            upd, diag = state.solve_layer(model, tok, layer, layer_ks_d, resid, W_pre)
            weight_name = f"{hparams.rewrite_module_tmp.format(layer)}.weight"
            upd = upd_matrix_match_shape(upd, weights[weight_name].shape)
            upd = upd.to(weights[weight_name].device)
            print("orig norm", torch.linalg.norm(weights[weight_name]))
            print("upd norm", torch.linalg.norm(upd))

            # 层内就地临时写回（官方/our-memit 同款语义）：后续层的 compute_ks 与
            # cur_zs 必须在"前序层已更新"的模型上采集；函数末统一恢复（不变式），
            # 真正写回在 apply_edit 的 write 阶段。
            with torch.no_grad():
                weights[weight_name][...] = weights_copy[weight_name] + upd.float()

            deltas[weight_name] = upd.detach().float().cpu()
            layer_meta[weight_name] = layer_ks.detach().float().cpu()
            layer_diag[layer] = diag

            for x in [layer_ks, cur_zs, targets]:
                x.cpu()
                del x
            torch.cuda.empty_cache()
    finally:
        # Both success and failure restore temporary layer updates. apply_edit
        # performs the sole persistent write after this function returns.
        with torch.no_grad():
            for k, v in weights.items():
                v[...] = weights_copy[k]

    print(f"LyapLock deltas computed for {list(weights.keys())}")
    return deltas, layer_meta, layer_diag
