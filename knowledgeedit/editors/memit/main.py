"""MEMIT 骨干——自 editors/memit/main.py 移植并按新契约清洗。

相对 KE 的清洗点（详见 docs/port_notes_backbones.md）：
- 模板经 ctx.templates.nested 显式传入（None 回落 [["{}"]]）；
  CONTEXT_TEMPLATES_CACHE 模块全局与 utils.generate.generate_fast 依赖删除；
- COV_CACHE 模块全局删除：cov 每次经 layer_stats 的磁盘 npz 缓存解析，
  跨调用复用由调用方以 ctx.cov_provider 注入（KE cov_solver 协议）；
- 模块级 _EDIT_INTERNALS / get_edit_internals 不存在（本就属于 alphaedit）；
- 事务性：execute 阶段逐层写入失败即恢复已写层并 raise；
  apply_edit 捕获一切异常→恢复→返回 ApplyResult(ok=False)；
- ApplyResult.layer_deltas = {layer(int): dense ΔW(fp32, CPU)}，PRUNE 包装器消费。
"""
from __future__ import annotations

import os
import time
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from knowledgeedit.common import nethook
from knowledgeedit.editors.base import (
    ApplyResult, EditorContext, EditRequest, fill_template,
)
from knowledgeedit.editors.rome.layer_stats import layer_stats

from .compute_ks import compute_ks
from .compute_z import compute_z, get_module_input_output_at_words, normalize_request
from .hparams import MEMITHyperParams


class MemitEditor:
    """MEMIT 单步编辑器（统一契约）。"""

    name = "memit"

    def apply_edit(
        self,
        model: AutoModelForCausalLM,
        tok: AutoTokenizer,
        requests: List[EditRequest],
        hparams: MEMITHyperParams,
        ctx: EditorContext,
    ) -> ApplyResult:
        t0 = time.time()
        case_id = getattr(requests[0], "case_id", None) if requests else None
        # 清洗点 1：nested 模板显式传入；None 回落 [["{}"]]（不再自生成）
        templates = [["{}"]]
        if ctx is not None and ctx.templates is not None and ctx.templates.nested is not None:
            templates = ctx.templates.nested
        cov_solver = getattr(ctx, "cov_provider", None) if ctx is not None else None
        momentum = getattr(ctx, "consensus", None) if ctx is not None else None

        # Retrieve weights that user desires to change（写前备份，供事务回滚）
        weights = {
            f"{hparams.rewrite_module_tmp.format(layer)}.weight": nethook.get_parameter(
                model, f"{hparams.rewrite_module_tmp.format(layer)}.weight"
            )
            for layer in hparams.layers
        }
        backup = {k: v.detach().clone() for k, v in weights.items()}

        expanded = _expand_cascade(requests)
        optimization_records = []
        try:
            deltas = execute_memit(
                model,
                tok,
                expanded,
                hparams,
                context_templates=templates,
                momentum=momentum,
                cov_solver=cov_solver,
                optimization_records=optimization_records,
            )
        except BaseException as e:  # noqa: BLE001 —— 事务性：恢复已写层后上报
            with torch.no_grad():
                for k, v in weights.items():
                    v[...] = backup[k]
            return ApplyResult(
                ok=False,
                case_id=case_id,
                diagnostics={"error": repr(e), "phase": "execute_memit"},
                weights_backup={k: v.cpu() for k, v in backup.items()},
            )

        layer_deltas: Dict[int, torch.Tensor] = {}
        layer_stats_diag: Dict[int, Dict[str, float]] = {}
        try:
            with torch.no_grad():
                for layer in hparams.layers:
                    w_name = f"{hparams.rewrite_module_tmp.format(layer)}.weight"
                    key_mat, val_mat = deltas[w_name]
                    key_mat, val_mat = key_mat.to("cuda"), val_mat.to("cuda")
                    upd_matrix = key_mat @ val_mat.T
                    w = nethook.get_parameter(model, w_name)
                    upd_matrix = upd_matrix_match_shape(upd_matrix, w.shape)
                    layer_deltas[layer] = upd_matrix.detach().float().cpu()
                    layer_stats_diag[layer] = {
                        "orig_norm": float(torch.linalg.norm(w)),
                        "upd_norm": float(torch.linalg.norm(upd_matrix)),
                    }
                    w[...] += upd_matrix.float()
        except BaseException as e:  # noqa: BLE001 —— 事务性：恢复已写层后上报
            with torch.no_grad():
                for k, v in weights.items():
                    v[...] = backup[k]
            return ApplyResult(
                ok=False,
                case_id=case_id,
                diagnostics={"error": repr(e), "phase": "write"},
                weights_backup={k: v.cpu() for k, v in backup.items()},
            )

        print(f"New weights successfully inserted into {list(deltas.keys())}")
        return ApplyResult(
            ok=True,
            case_id=case_id,
            layer_deltas=layer_deltas,
            diagnostics={
                "layers": layer_stats_diag,
                "n_solve_requests": len(expanded),
                "optimization_records": optimization_records,
                "elapsed_s": time.time() - t0,
            },
            weights_backup={k: v.cpu() for k, v in backup.items()},
        )


def _expand_cascade(requests: List[EditRequest]) -> List[EditRequest]:
    """cascade_train 非空 ⇒ 展开为联合求解的额外请求（matched 协议写入器）。

    - 主请求保首位；级联对按序追加（prompt/subject/target_new 直接消费；
      case_id 复合键保留溯源）。
    - target_new 为空的槽位（ChainEdit 2-hop 自查询占位）跳过——它们必须先经
      ChainEditEditor 自查询填充，空槽进入 solve 属于上游 bug。
    - cascade_train 为空 ⇒ 返回 [main]，与原 MEMIT-Target 逐位一致。
    """
    expanded = []
    for r in requests:
        expanded.append(r)
        for j, pair in enumerate(r.cascade_train or []):
            if not (pair.target_new or "").strip():
                continue
            expanded.append(EditRequest(
                case_id=f"{r.case_id}#{pair.edge_id}#{j}",
                prompt=pair.prompt, subject=pair.subject,
                target_new=pair.target_new, target_old=pair.target_old,
                optimization_role="cascade",
            ))
    return expanded


def _target_hparams(request, hparams):
    """Select a budget from an explicit request role, never from ID spelling."""
    role = request.get("optimization_role", "main")
    if role not in ("main", "cascade"):
        raise ValueError(f"Unknown optimization role: {role}")
    steps = getattr(hparams, "cascade_num_grad_steps", None)
    if steps is not None and steps < 1:
        raise ValueError("cascade_num_grad_steps must be positive")
    return replace(hparams, v_num_grad_steps=steps) if role == "cascade" and steps is not None else hparams


def execute_memit(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    requests: List,
    hparams: MEMITHyperParams,
    context_templates: Optional[List[List[str]]] = None,
    cache_template: Optional[str] = None,
    momentum: Optional[object] = None,
    cov_solver=None,
    optimization_records=None,
) -> Dict[str, Tuple[torch.Tensor]]:
    """
    Executes the MEMIT update algorithm for the specified update at the specified layer
    Invariant: model at beginning of function == model at end of function
    （失败路径除外：层写入抛错前恢复全部已写层，再向上抛出。）

    context_templates：MEMIT/AlphaEdit 形态（nested）。None 时回落 [["{}"]]——
    KE 版本此处走 generate_fast 自生成英文模板 + 模块级缓存，已删除。
    """

    deltas = {}

    # Update target and print info
    requests = [normalize_request(r) for r in deepcopy(requests)]
    matched = getattr(hparams, "target_optimization", "legacy") == "matched_fixed_steps"
    if getattr(hparams, "target_optimization", "legacy") not in ("legacy", "matched_fixed_steps"):
        raise ValueError("Unknown MEMIT target optimization protocol")
    if matched and cache_template is not None:
        raise ValueError("Fixed-step comparison must not reuse cached optimized targets")
    if not matched and getattr(hparams, "cascade_num_grad_steps", None) is not None:
        raise ValueError("Separate cascade budgets require matched_fixed_steps")
    for i, request in enumerate(requests):
        if not matched and not request["target_new"].startswith(" "):
            # Space required for correct tokenization
            requests[i]["target_new"] = " " + request["target_new"]
    for request in requests[:10]:
        print(
            f"MEMIT request sample: "
            f"[{fill_template(request['prompt'], request['subject'])}] -> [{request['target_new']}]"
        )

    if context_templates is None:
        context_templates = [["{}"]]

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
        # Compute z for final layer
        z_layer = hparams.layers[-1]
        z_list = []

        for request in requests:
            # Retrieve k/v pair if already stored in cache
            cache_fname = (
                Path(
                    str(cache_template).format(
                        z_layer, hparams.clamp_norm_factor, request["case_id"]
                    )
                )
                if cache_template is not None
                else None
            )
            data_loaded = False
            if (
                cache_fname is not None  # Require cache template
                and cache_fname.exists()  # Cache file must exist
            ):
                try:
                    data = np.load(cache_fname)
                    z_list.append(torch.from_numpy(data["v_star"]).to("cuda"))
                    data_loaded = True
                except Exception as e:
                    print(f"Error reading cache file due to {e}. Recomputing...")

            # Compute k/v pair if not loaded from cache
            if not data_loaded:
                # Momentum: get initial direction from accumulated deltas
                init_delta = None
                if momentum is not None:
                    init_delta = momentum.get_initial_delta(z_layer)

                if matched:
                    # Same target token boundaries, loss, gradient collection and
                    # stopping policy as RASE; the MEMIT joint writer is unchanged.
                    target_hp = _target_hparams(request, hparams)
                    optimized = compute_z(model, tok, request, target_hp, z_layer,
                        context_templates, init_delta=init_delta, return_details=True,
                        gradient_steps=min(3, target_hp.v_num_grad_steps), early_stop_loss=None)
                    cur_z, cur_delta = optimized["target"], optimized["delta"]
                    if optimized["steps"] != target_hp.v_num_grad_steps:
                        raise RuntimeError("MEMIT did not execute the fixed optimization budget")
                    if optimization_records is not None:
                        optimization_records.append(dict(case_id=request["case_id"],
                            steps=optimized["steps"], target_new=request["target_new"],
                            optimization_role=request.get("optimization_role", "main"),
                            protocol="matched_fixed_steps"))
                else:
                    cur_z, cur_delta = compute_z(
                        model, tok, request, hparams, z_layer, context_templates,
                        init_delta=init_delta, return_delta=True)

                # Momentum: track delta (editing direction), not full target z.
                # Full target z = target_init + delta has norm ~48 dominated by
                # target_init; tracking delta captures editing direction.
                if momentum is not None:
                    # KG-aware: only update if subject is KG-adjacent to
                    # a previously-edited subject
                    momentum.update(
                        z_layer,
                        cur_delta.detach(),
                        subject=request["subject"],
                        neighbor_subjects=request["neighbor_subjects"],
                    )

                z_list.append(cur_z)

                if cache_fname is not None:
                    cache_fname.parent.mkdir(exist_ok=True, parents=True)
                    np.savez(
                        cache_fname,
                        **{
                            "v_star": cur_z.detach().cpu().numpy(),
                        },
                    )
                    print(f"Cached k/v pair at {cache_fname}")
        zs = torch.stack(z_list, dim=1)

        # Insert
        for i, layer in enumerate(hparams.layers):
            print(f"\n\nLAYER {layer}\n")

            # Get current model activations
            layer_ks = compute_ks(model, tok, requests, hparams, layer, context_templates).T
            print(f"Writing {layer_ks.size(1)} key/value pair(s) into layer {layer}")

            # Compute residual error
            cur_zs = get_module_input_output_at_words(
                model,
                tok,
                z_layer,
                context_templates=[request["prompt"] for request in requests],
                words=[request["subject"] for request in requests],
                module_template=hparams.layer_module_tmp,
                fact_token_strategy=hparams.fact_token,
            )[1].T
            targets = zs - cur_zs
            print("z error", torch.linalg.norm(targets, dim=0).mean())

            repeat_factor = (layer_ks.size(1) // targets.size(1))
            targets = targets.repeat_interleave(repeat_factor, dim=1)

            # Load covariance matrix
            force_recompute = False
            # force_recompute = layer != hparams.layers[0]
            cov = None if cov_solver is not None else get_cov(
                model,
                tok,
                hparams.rewrite_module_tmp.format(layer),
                hparams.mom2_dataset,
                hparams.mom2_n_samples
                if not force_recompute
                else hparams.mom2_n_samples // 10,
                hparams.mom2_dtype,
                force_recompute=force_recompute,
            )

            # Compute update in double precision
            layer_ks, targets = (
                layer_ks.double(),
                targets.double(),
            )

            if os.environ.get("KE_GPU_SOLVE") == "1" and cov_solver is None and torch.cuda.is_available():
                # Same math as the CPU branch below, but the 18944x18944 fp64 LU runs
                # on the GPU (A100 fp64 ~9.7 TFLOPS vs CPU minutes under external load).
                # Opt-in via KE_GPU_SOLVE=1; default path is untouched.
                adj_k = torch.linalg.solve(
                    hparams.mom2_update_weight * cov.cuda().double() + layer_ks @ layer_ks.T,
                    layer_ks,
                )
                cov = None
            elif cov_solver is None:
                # cov.cpu() first: keep the fp32→fp64 conversion off the GPU (2.9 GiB
                # transient per layer would collide with concurrent GPU tenants)
                adj_k = torch.linalg.solve(
                    hparams.mom2_update_weight * cov.cpu().double() + (layer_ks @ layer_ks.T).cpu(),
                    layer_ks.cpu(),
                ).to(layer_ks.device)
            else:
                adj_k = cov_solver(hparams.rewrite_module_tmp.format(layer), layer_ks,
                                   hparams.mom2_update_weight)
            resid = targets / (len(hparams.layers) - i)  # Distribute residual across layers
            upd_matrix = resid @ adj_k.T

            # Adjust update matrix shape
            weight_name = f"{hparams.rewrite_module_tmp.format(layer)}.weight"
            upd_matrix = upd_matrix_match_shape(upd_matrix, weights[weight_name].shape)

            print("orig norm", torch.linalg.norm(weights[weight_name]))
            print("upd norm", torch.linalg.norm(upd_matrix))

            # Update model weights and record desired changes in `delta` variable
            with torch.no_grad():
                weights[weight_name][...] = weights_copy[weight_name] + upd_matrix.float()
                deltas[weight_name] = (
                    adj_k.detach().cpu(),
                    resid.detach().cpu(),
                )

            # Clear GPU memory
            if cov is not None:
                cov.cpu()
            for x in [layer_ks, cur_zs, targets]:
                x.cpu()
                del x
            torch.cuda.empty_cache()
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

    return deltas


def get_cov(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    layer_name: str,
    mom2_dataset: str,
    mom2_n_samples: str,
    mom2_dtype: str,
    inv: bool = False,
    force_recompute: bool = False,
) -> torch.Tensor:
    """
    Retrieves covariance statistics, then computes the algebraic inverse.

    stats 查找顺序 = config.stats_local_dir() → config.stats_reuse_dirs()
    （只读复用 data/stats；新算的 npz 落 stats_local_dir）。
    KE 的 COV_CACHE 模块全局已删：进程内跨调用复用改由调用方 cov_provider 承担。
    """

    model_name = model.config._name_or_path.replace("/", "_")

    print(f"Retrieving covariance statistics for {model_name} @ {layer_name}.")
    stat = layer_stats(
        model,
        tok,
        layer_name,
        mom2_dataset,
        to_collect=["mom2"],
        sample_size=mom2_n_samples,
        precision=mom2_dtype,
        force_recompute=force_recompute,
    )
    cov = stat.mom2.moment().float().to("cpu")

    return torch.inverse(cov.to("cuda")) if inv else cov.to("cuda")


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
            "Update matrix computed by MEMIT does not match original weight shape. "
            "Check for bugs in the code?"
        )
