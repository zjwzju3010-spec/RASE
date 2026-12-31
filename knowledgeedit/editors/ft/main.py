"""FT 骨干——自 editors/ft/main.py 移植并按新契约清洗。

相对 KE 的清洗点（详见 docs/port_notes_backbones.md）：
- 请求归一经 normalize_request（扁平 target_new；兼容 KE 嵌套 {"str": ...}）；
- FT 不使用上下文模板（ctx.templates 被忽略，与 KE 一致）；
- 事务性：execute（训练循环）失败恢复已写层并 raise；apply_edit 捕获异常
  →恢复→返回 ok=False；
- ApplyResult.layer_deltas = {layer(int): ΔW(fp32, CPU)}，来自执行结束时
  weights − weights_copy（fp16 差值升 fp32）；
- ApplyResult.diagnostics 携带逐步 loss 曲线与有效 weight decay。
- copy / return_orig_weights 参数随新契约移除（weights_backup 字段承担回滚
  备份职责）。
"""
from __future__ import annotations

import time
from copy import deepcopy
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from knowledgeedit.common import nethook
from knowledgeedit.editors.base import ApplyResult, EditorContext, EditRequest

from .hparams import FTHyperParams


def normalize_request(request) -> Dict:
    """EditRequest / KE 风格 dict → 扁平内部 dict（不修改调用方对象）。"""
    if isinstance(request, dict):
        target = request.get("target_new")
        if isinstance(target, dict):  # KE 嵌套 {"str": ...}
            target = target.get("str")
        return {
            "case_id": request.get("case_id"),
            "prompt": request["prompt"],
            "subject": request["subject"],
            "target_new": target,
        }
    # EditRequest（knowledgeedit.editors.base）
    return {
        "case_id": request.case_id,
        "prompt": request.prompt,
        "subject": request.subject,
        "target_new": request.target_new,
    }


class FTEditor:
    """FT 单步编辑器（统一契约；限定层全参数微调）。"""

    name = "ft"

    def apply_edit(
        self,
        model: AutoModelForCausalLM,
        tok: AutoTokenizer,
        requests: List[EditRequest],
        hparams: FTHyperParams,
        ctx: EditorContext,
    ) -> ApplyResult:
        t0 = time.time()
        case_id = getattr(requests[0], "case_id", None) if requests else None

        # Retrieve weights that user desires to change（写前备份，供事务回滚）
        weights = {
            n: p
            for n, p in model.named_parameters()
            for layer in hparams.layers
            if hparams.rewrite_module_tmp.format(layer) in n
        }
        backup = {k: v.detach().clone() for k, v in weights.items()}
        # 参数名 → 层号（ApplyResult.layer_deltas 以层为键）
        name_to_layer = {}
        for layer in hparams.layers:
            token = hparams.rewrite_module_tmp.format(layer)
            for n in weights:
                if token in n:
                    name_to_layer[n] = layer

        diag: Dict[str, Any] = {}
        try:
            deltas = execute_ft(model, tok, requests, hparams, diagnostics=diag)
        except BaseException as e:  # noqa: BLE001
            with torch.no_grad():
                for k, v in weights.items():
                    v[...] = backup[k]
            return ApplyResult(
                ok=False,
                case_id=case_id,
                diagnostics={"error": repr(e), "phase": "execute_ft", **diag},
                weights_backup={k: v.cpu() for k, v in backup.items()},
            )

        layer_deltas: Dict[int, torch.Tensor] = {}
        try:
            with torch.no_grad():
                for w_name, upd_matrix in deltas.items():
                    w = nethook.get_parameter(model, w_name)
                    layer_deltas[name_to_layer[w_name]] = upd_matrix.detach().float().cpu()
                    w[...] += upd_matrix

            print(f"New weights successfully inserted into {list(deltas.keys())}")
        except BaseException as e:  # noqa: BLE001
            with torch.no_grad():
                for k, v in weights.items():
                    v[...] = backup[k]
            return ApplyResult(
                ok=False,
                case_id=case_id,
                diagnostics={"error": repr(e), "phase": "write", **diag},
                weights_backup={k: v.cpu() for k, v in backup.items()},
            )

        return ApplyResult(
            ok=True,
            case_id=case_id,
            layer_deltas=layer_deltas,
            diagnostics={**diag, "elapsed_s": time.time() - t0},
            weights_backup={k: v.cpu() for k, v in backup.items()},
        )


def execute_ft(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    requests: List,
    hparams: FTHyperParams,
    diagnostics: Dict | None = None,
    **kwargs: Any,
) -> Dict[str, Tuple[torch.Tensor]]:
    """
    Executes the FT update algorithm for the specified update at the specified layer
    Invariant: model at beginning of function == model at end of function
    （失败路径除外：训练循环抛错前恢复原权重，再向上抛出。）
    """

    # Update target and print info
    requests = [normalize_request(r) for r in deepcopy(requests)]
    for request in requests:
        if not request["target_new"].startswith(" "):
            # Space required for correct tokenization
            request["target_new"] = " " + request["target_new"]
        print(
            f"Executing FT algo for: "
            f"[{request['prompt']}] -> [{request['target_new']}]"
        )

    # Retrieve weights that user desires to change
    weights = {
        n: p
        for n, p in model.named_parameters()
        for layer in hparams.layers
        if hparams.rewrite_module_tmp.format(layer) in n
    }
    # Save old weights for future restoration
    weights_copy = {k: v.detach().clone() for k, v in weights.items()}
    print(f"Weights to be updated: {list(weights.keys())}")
    # fp32 主权重：fp16 梯度直接优化会溢出为 NaN（KE 医疗线教训：fp16 梯度写入
    # 三连 NaN）；前向经 autocast 保持 fp16 计算，梯度/Adam 累积在 fp32 主权重上，
    # 结束时还原原 dtype。orig_dtype 记录还原目标。
    orig_dtype = {k: v.dtype for k, v in weights.items()}
    use_amp = any(dt == torch.float16 for dt in orig_dtype.values())
    if use_amp:
        for v in weights.values():
            v.data = v.data.float()

    loss_history = [] if diagnostics is not None else None
    try:
        # Define inputs
        texts = [r["prompt"].format(r["subject"]) for r in requests]
        targets = [r["target_new"] for r in requests]

        # Configure optimizer / gradients
        wd = (
            hparams.weight_decay
            if not isinstance(hparams.wd_power_law, tuple)
            else (len(requests) ** hparams.wd_power_law[0])
            * np.exp(hparams.wd_power_law[1])
        )
        print(f"Using weight decay of {wd} for {len(requests)} edits")
        opt = torch.optim.Adam(
            [v for _, v in weights.items()],
            lr=hparams.lr,
            weight_decay=wd,
        )
        for name, w in model.named_parameters():
            w.requires_grad = name in weights

        # Update loop: intervene at layers simultaneously
        loss_meter = AverageMeter()
        for it in range(hparams.num_steps):
            print(20 * "=")
            print(f"Epoch: {it}")
            print(20 * "=")
            loss_meter.reset()

            for txt, tgt in zip(
                chunks(texts, hparams.batch_size), chunks(targets, hparams.batch_size)
            ):
                inputs = tok(txt, return_tensors="pt", padding=True).to("cuda")
                target_ids = tok(tgt, return_tensors="pt", padding=True)["input_ids"].to(
                    "cuda"
                )
                last_token_inds = inputs["attention_mask"].sum(dim=1) - 1
                if tok.unk_token_id is not None:
                    loss_mask = torch.ne(target_ids, tok.unk_token_id)
                else:
                    loss_mask = torch.ones_like(target_ids, dtype=torch.bool)

                opt.zero_grad()
                bs = inputs["input_ids"].shape[0]
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    last_logits = model(**inputs).logits[
                        torch.arange(bs), last_token_inds
                    ]
                probs = torch.nn.functional.log_softmax(last_logits.float(), dim=-1)
                loss = -(torch.gather(probs, 1, target_ids) * loss_mask).sum(
                    1
                ) / loss_mask.sum(1)
                loss = loss.mean()
                print(f"Batch loss {loss.item()}")
                loss_meter.update(loss.item(), n=bs)
                if loss_history is not None:
                    loss_history.append(loss.item())

                if loss.item() >= 1e-2:
                    loss.backward()
                    if all(
                        p.grad is None or torch.isfinite(p.grad).all()
                        for p in weights.values()
                    ):
                        torch.nn.utils.clip_grad_norm_(list(weights.values()), 1.0)
                        opt.step()
                    else:
                        print("FT: non-finite gradients, step skipped")
                        opt.zero_grad()

                if type(hparams.norm_constraint) is float:
                    eps = hparams.norm_constraint
                    with torch.no_grad():
                        for k, v in weights.items():
                            v[...] = torch.clamp(
                                v, min=weights_copy[k] - eps, max=weights_copy[k] + eps
                            )

            print(f"Total loss {loss_meter.avg}")

            if loss_meter.avg < 1e-2:
                break

        deltas = {
            k: (weights[k].float() - weights_copy[k].float()).detach() for k in weights
        }
    except BaseException:
        # 事务性：训练循环抛错时恢复进入时的权重状态与 dtype（KE 版本缺此守卫）
        with torch.no_grad():
            for k, v in weights.items():
                v.data = v.data.to(orig_dtype[k])
                v[...] = weights_copy[k]
        raise

    # Restore state of original model
    with torch.no_grad():
        for k, v in weights.items():
            v.data = v.data.to(orig_dtype[k])
            v[...] = weights_copy[k]

    print(f"Deltas successfully computed for {list(weights.keys())}")

    if diagnostics is not None:
        diagnostics["weight_decay_effective"] = wd
        diagnostics["loss_history"] = loss_history
        diagnostics["steps_run"] = len(loss_history)
        diagnostics["fp32_master"] = use_amp

    return deltas


def chunks(arr, n):
    """Yield successive n-sized chunks from arr."""
    chunk = []
    for a in arr:
        chunk.append(a)
        if len(chunk) == n:
            yield chunk
            chunk = []
    if len(chunk) > 0:
        yield chunk


class AverageMeter:
    """Computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
