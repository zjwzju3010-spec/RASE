"""AlphaEdit 骨干——自 editors/alphaedit/main.py 移植并按新契约清洗。

相对 KE 的清洗点（详见 docs/port_notes_backbones.md）：
- 模板经 ctx.templates.nested 显式传入（None 回落 [["{}"]]）；
  CONTEXT_TEMPLATES_CACHE 与 generate_fast 依赖删除；
- 零空间投影 get_project 内置本模块：缓存目录 = ctx.projection_cache
  （None 时 stats_local_dir()），命中直接 torch.load；未命中就地生成并只写
  本仓库目录，另以只读方式探测 stats_reuse_dirs() 里 KE 时代的 P 缓存；
- KE 的模块级 _EDIT_INTERNALS/get_edit_internals 删除：诊断走
  ApplyResult.diagnostics；
- cache_c（C = Σ K Kᵀ 累积）归调用方持有：入参与回写都走 ctx.diagnostics
  ["alphaedit_cache_c"]（[L, d, d] fp32，原地累加，KE evaluate.py 同款协议）；
  纯内存状态，不进 ApplyResult.diagnostics（JSON 不可序列化）。
- 事务性：P 计算与逐层写入任一失败 → 恢复已写层、cache_c 不动、ok=False。
  写后第二轮 compute_ks 只收集各层 K Kᵀ，全部成功后才批量累加进 cache_c
  （前向失败时缓存零污染）。
- z 结果 npz 缓存（cache_template）删除：KE evaluate 对 AlphaEdit 从未传该参
  （恒为 None），行为等价。
"""
from __future__ import annotations

import os
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from knowledgeedit.common import config, nethook
from knowledgeedit.editors.base import (
    ApplyResult, EditorContext, EditRequest, fill_template,
)
from knowledgeedit.editors.rome.layer_stats import layer_stats

from .compute_ks import compute_ks
from .compute_z import compute_z, get_module_input_output_at_words, normalize_request
from .hparams import AlphaEditHyperParams


class AlphaEditEditor:
    """AlphaEdit 单步编辑器（统一契约）。"""

    name = "alphaedit"

    def apply_edit(
        self,
        model: AutoModelForCausalLM,
        tok: AutoTokenizer,
        requests: List[EditRequest],
        hparams: AlphaEditHyperParams,
        ctx: EditorContext,
    ) -> ApplyResult:
        t0 = time.time()
        case_id = getattr(requests[0], "case_id", None) if requests else None
        # 清洗点 1：nested 模板显式传入；None 回落 [["{}"]]
        templates = [["{}"]]
        if ctx is not None and ctx.templates is not None and ctx.templates.nested is not None:
            templates = ctx.templates.nested
        # 零空间 P 缓存目录（写自己仓库；KE 侧只读复用走 reuse 探测）
        p_cache_dir = config.stats_local_dir()
        if ctx is not None and ctx.projection_cache is not None:
            p_cache_dir = Path(ctx.projection_cache)

        # Retrieve weights that user desires to change（写前备份，供事务回滚）
        weights = {
            f"{hparams.rewrite_module_tmp.format(layer)}.weight": nethook.get_parameter(
                model, f"{hparams.rewrite_module_tmp.format(layer)}.weight"
            )
            for layer in hparams.layers
        }
        backup = {k: v.detach().clone() for k, v in weights.items()}

        internals: Dict[str, Any] = {
            "z_errors": [], "upd_norms": [], "orig_norms": [], "relative_upds": [],
            "z_target_norms": [], "cache_c_norms_pre": [], "cache_c_norms_post": [],
            "solve_residuals": [], "n_layers": len(hparams.layers),
        }
        layer_deltas: Dict[int, torch.Tensor] = {}

        try:
            # Update target and print info
            reqs = [normalize_request(r) for r in deepcopy(requests)]
            for i, request in enumerate(reqs):
                if not request["target_new"].startswith(" "):
                    # Space required for correct tokenization
                    reqs[i]["target_new"] = " " + request["target_new"]
            for request in reqs[:10]:
                print(
                    f"MEMIT request sample: "
                    f"[{fill_template(request['prompt'], request['subject'])}] -> [{request['target_new']}]"
                )

            # Compute z for final layer
            z_layer = hparams.layers[-1]
            z_list = []
            for request in reqs:
                cur_z = compute_z(model, tok, request, hparams, z_layer, templates)
                z_list.append(cur_z)
            zs = torch.stack(z_list, dim=1)
            internals["z_target_norms"] = [z.norm().item() for z in z_list]

            # Null-space projection stack（在写入前、当前权重态下解析；磁盘缓存命中时
            # 与 KE 逐字节同源）
            P = torch.stack(
                [get_project(model, tok, layer, hparams, cache_dir=p_cache_dir)
                 for layer in hparams.layers]
            )

            # Caller-owned null-space second-moment accumulator（KE evaluate.py 协议：
            # runner 创建 zeros(L, width, width) 并跨 batch 持有）
            cache_c = None
            if ctx is not None:
                cache_c = ctx.diagnostics.get("alphaedit_cache_c")
            if cache_c is None:
                weight = weights[f"{hparams.rewrite_module_tmp.format(hparams.layers[-1])}.weight"]
                width = weight.shape[0] if hparams.model_name == "gpt2-xl" else weight.shape[1]
                cache_c = torch.zeros(len(hparams.layers), width, width)

            for i, layer in enumerate(hparams.layers):
                print(f"\n\nLAYER {layer}\n")

                # Get current model activations
                layer_ks = compute_ks(model, tok, reqs, hparams, layer, templates).T
                print(f"Writing {layer_ks.size(1)} key/value pair(s) into layer {layer}")

                # Compute residual error
                cur_zs = get_module_input_output_at_words(
                    model,
                    tok,
                    z_layer,
                    context_templates=[request["prompt"] for request in reqs],
                    words=[request["subject"] for request in reqs],
                    module_template=hparams.layer_module_tmp,
                    fact_token_strategy=hparams.fact_token,
                )[1].T
                targets = zs - cur_zs
                print("z error", torch.linalg.norm(targets, dim=0).mean())
                internals["z_errors"].append(
                    torch.linalg.norm(targets, dim=0).mean().item()
                )

                repeat_factor = (layer_ks.size(1) // targets.size(1))
                targets = targets.repeat_interleave(repeat_factor, dim=1)
                resid = targets / (len(hparams.layers) - i)  # Distribute residual across layers

                # Move heavy matrix ops to CPU to avoid GPU OOM
                layer_ks_cpu = layer_ks.cpu()
                resid_cpu = resid.cpu()
                P_i = P[i, :, :]
                cc_i = cache_c[i, :, :]

                if os.environ.get("KE_GPU_SOLVE") == "1" and torch.cuda.is_available():
                    # Same math as the CPU branch below, but the 18944x18944 matmul + LU
                    # run on the GPU. Opt-in via KE_GPU_SOLVE=1; default path untouched.
                    KKT = layer_ks @ layer_ks.T
                    P_dev = P_i.cuda()
                    A_dev = P_dev @ (KKT + cc_i.cuda())
                    A_dev.diagonal().add_(hparams.L2)
                    B_dev = P_dev.to(layer_ks.dtype) @ layer_ks @ resid.to(layer_ks.dtype).T
                    upd_matrix_dev = torch.linalg.solve(A_dev.float(), B_dev.float())
                    internals["solve_residuals"].append(_solve_residual(
                        A_dev.float(), upd_matrix_dev.float(), B_dev.float()))
                    del KKT, P_dev, A_dev, B_dev
                    del layer_ks_cpu, resid_cpu
                    torch.cuda.empty_cache()
                    upd_matrix = upd_matrix_dev.to(upd_matrix_dev.dtype)
                else:
                    KKT_cpu = layer_ks_cpu @ layer_ks_cpu.T
                    A_cpu = P_i @ (KKT_cpu + cc_i)
                    A_cpu.diagonal().add_(hparams.L2)
                    resid_cpu = resid_cpu.to(layer_ks_cpu.dtype)
                    B_cpu = P_i.to(layer_ks_cpu.dtype) @ layer_ks_cpu @ resid_cpu.T

                    # linalg.solve doesn't support float16; use float32 for solve
                    upd_matrix_cpu = torch.linalg.solve(A_cpu.float(), B_cpu.float()).to(B_cpu.dtype)
                    internals["solve_residuals"].append(_solve_residual(
                        A_cpu.float(), upd_matrix_cpu.float(), B_cpu.float()))
                    upd_matrix = upd_matrix_cpu.to("cuda")
                    del layer_ks_cpu, resid_cpu, KKT_cpu, A_cpu, B_cpu, upd_matrix_cpu

                # Adjust update matrix shape
                weight_name = f"{hparams.rewrite_module_tmp.format(layer)}.weight"
                upd_matrix = upd_matrix_match_shape(upd_matrix, weights[weight_name].shape)
                print("orig norm", torch.linalg.norm(weights[weight_name]))
                print("upd norm", torch.linalg.norm(upd_matrix))
                internals["upd_norms"].append(torch.linalg.norm(upd_matrix).item())
                internals["orig_norms"].append(torch.linalg.norm(weights[weight_name]).item())
                internals["relative_upds"].append(
                    internals["upd_norms"][-1] / max(internals["orig_norms"][-1], 1e-12)
                )
                layer_deltas[layer] = upd_matrix.detach().float().cpu()

                with torch.no_grad():
                    weights[weight_name][...] = weights[weight_name] + upd_matrix
                # Clear GPU memory
                for x in [layer_ks, cur_zs, targets, upd_matrix]:
                    x.cpu()
                    del x
                torch.cuda.empty_cache()

            # ── Post-edit keys: refresh cache_c with K Kᵀ measured on the edited model
            # （KE 第二轮循环同款；此处改为先收集后累加，前向失败不污染调用方缓存）
            internals["cache_c_norms_pre"].append(cache_c.norm().item())
            kks = []
            for i, layer in enumerate(hparams.layers):
                layer_ks = compute_ks(model, tok, reqs, hparams, layer, templates).T
                kks.append(layer_ks.cpu() @ layer_ks.cpu().T)
            with torch.no_grad():
                for i, kk in enumerate(kks):
                    cache_c[i, :, :] += kk
            internals["cache_c_norms_post"].append(cache_c.norm().item())

            print(f"Deltas successfully computed for {list(weights.keys())}")
        except BaseException as e:  # noqa: BLE001 —— 事务性：恢复已写层后上报
            with torch.no_grad():
                for k, v in weights.items():
                    v[...] = backup[k]
            return ApplyResult(
                ok=False,
                case_id=case_id,
                diagnostics={"error": repr(e), "phase": "alphaedit", **internals},
                weights_backup={k: v.cpu() for k, v in backup.items()},
            )

        diagnostics = {**internals, "elapsed_s": time.time() - t0}
        # 更新后的累积缓存写回 ctx（调用方持有，纯内存状态；不进
        # ApplyResult.diagnostics——那会被 dump 进 per-case JSON，Tensor 不可序列化）
        ctx.diagnostics["alphaedit_cache_c"] = cache_c
        return ApplyResult(
            ok=True,
            case_id=case_id,
            layer_deltas=layer_deltas,
            diagnostics=diagnostics,
            weights_backup={k: v.cpu() for k, v in backup.items()},
        )


def _solve_residual(A: torch.Tensor, X: torch.Tensor, B: torch.Tensor) -> float:
    """相对残差 ||A X − B|| / ||B||（KE 内部收集结构里预留未算的槽位）。"""
    b_norm = float(B.norm())
    if b_norm == 0.0:
        return 0.0
    return float((A @ X - B).norm()) / b_norm


def get_project(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    layer: int,
    hparams: AlphaEditHyperParams,
    cache_dir=None,
    force_recompute: bool = False,
) -> torch.Tensor:
    """零空间投影 P = U_small U_smallᵀ（SVD 截断于 nullspace_threshold）。

    缓存查找顺序：cache_dir（ctx.projection_cache，None 时 stats_local_dir()）
    → stats_reuse_dirs()（只读复用 data/stats 的既有 P）。未命中则就地在
    当前权重态下取协方差（layer_stats 查找顺序见 layer_stats.resolve_stats_file）、
    CPU SVD 并把 P 写入 cache_dir（绝不写 KE）。
    缓存布局与 KE evaluate.get_project 逐字节一致，便于直接复用旧缓存文件。
    """
    if cache_dir is None:
        cache_dir = config.stats_local_dir()
    _model_name = model.config._name_or_path.replace("/", "_")
    _layer_name = hparams.rewrite_module_tmp.format(layer)
    _cache_name = (Path(_model_name) / f"{hparams.mom2_dataset}_stats"
                   / f"{_layer_name}_{hparams.mom2_dtype}"
                   f"_nullspaceP_thr{hparams.nullspace_threshold}.pt")
    primary = Path(cache_dir) / _cache_name
    candidates = [primary] if force_recompute else [primary] + [
        Path(d) / _cache_name for d in config.stats_reuse_dirs()
    ]
    for cand in candidates:
        try:
            P = torch.load(cand, map_location="cpu")
            print(f"[get_project] loaded cached nullspace P: {cand.name}"
                  + ("" if cand == primary else f" (readonly reuse: {cand})"))
            return P
        except (OSError, EOFError, RuntimeError):
            continue

    cov = get_cov(
        model,
        tok,
        _layer_name,
        hparams.mom2_dataset,
        hparams.mom2_n_samples,
        hparams.mom2_dtype,
        force_recompute=force_recompute,
    ).cpu()
    U, S, _ = torch.linalg.svd(cov, full_matrices=False)
    threshold = hparams.nullspace_threshold
    small_singular_indices = (S < threshold).nonzero(as_tuple=True)[0]
    print(len(small_singular_indices))
    P = U[:, small_singular_indices] @ U[:, small_singular_indices].T
    try:
        primary.parent.mkdir(parents=True, exist_ok=True)
        torch.save(P.contiguous(), primary)
        print(f"[get_project] cached nullspace P -> {primary}")
    except OSError:
        pass
    return P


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
    stats 查找顺序 = config.stats_local_dir() → stats_reuse_dirs()（layer_stats 内实现）。
    KE 的 COV_CACHE 模块全局已删。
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
