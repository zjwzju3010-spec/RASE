"""MEMIT 右向量（z）优化——自 editors/memit/compute_z.py 移植。

清洗点（相对 KE 的差异，详见 docs/port_notes_backbones.md）：
- 请求侧统一 normalize_request：EditRequest / KE dict / {"str": ...} 嵌套
  target 全部归一为扁平内部 dict（prompt/subject/target_new/case_id/
  neighbor_subjects）；
- return_details / gradient_steps / early_stop_loss 钩子原样保留（RASE 依赖）；
- MEMIT_GC 开关不再缓存到模块级全局（无模块级可变状态），每次调用直读环境变量。
"""
from __future__ import annotations

import os
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from knowledgeedit.common import nethook
from knowledgeedit.editors.base import fill_template, resolve_subject_carrier
from knowledgeedit.editors.rome import repr_tools

from .hparams import MEMITHyperParams


def normalize_request(request) -> Dict:
    """EditRequest / KE 风格 dict → 扁平内部 dict（不修改调用方对象）。

    内部键：case_id, prompt, subject, target_new(str), neighbor_subjects(list)。
    prompt 统一归一为 `{}` 占位形态（repr/lookup 机械依赖 split("{}") 定位
    subject，见 base.prompt_to_template；字面问句形态在此转换）。
    """
    if isinstance(request, dict):
        target = request.get("target_new")
        if isinstance(target, dict):  # KE 嵌套 {"str": ...}
            target = target.get("str")
        out = {
            "case_id": request.get("case_id"),
            "prompt": request["prompt"],
            "subject": request["subject"],
            "target_new": target,
            "neighbor_subjects": list(request.get("neighbor_subjects", []) or []),
            "optimization_role": request.get("optimization_role", "main"),
        }
    else:
        # EditRequest（knowledgeedit.editors.base）
        out = {
            "case_id": request.case_id,
            "prompt": request.prompt,
            "subject": request.subject,
            "target_new": request.target_new,
            "neighbor_subjects": list(request.neighbor_subjects or []),
            "optimization_role": getattr(request, "optimization_role", "main"),
        }
    out["prompt"], out["subject"], out["prompt_mode"] = resolve_subject_carrier(
        out["prompt"], out["subject"])
    return out


# ── Gradient Consistency Regularization ──


def _gc_enabled() -> bool:
    return os.environ.get("MEMIT_GC", "0") == "1"


def _apply_gc(delta: torch.Tensor, grad_history: list) -> torch.Tensor:
    """
    Scale delta dimensions by gradient consistency over the last few steps.
    Dimensions with consistently-aligned gradients are preserved;
    dimensions with oscillating gradients are shrunk.
    """
    if len(grad_history) < 2:
        return delta

    # Use last 5 steps (or fewer if not enough history)
    recent = grad_history[-5:]
    n = len(recent)

    # Compute pairwise cosine similarity between consecutive gradient steps
    # For each dimension independently: how consistent is the gradient sign/direction?
    consistency = torch.ones(delta.shape[0], device=delta.device)

    for i in range(n - 1):
        g1 = recent[i].flatten()
        g2 = recent[i + 1].flatten()
        # Element-wise: did the gradient point in the same direction?
        same_sign = (g1.sign() == g2.sign()).float()
        consistency = consistency * (0.5 + 0.5 * same_sign)  # geometric mean over steps

    # Normalize: overall consistency ∈ [0.5^(n-1), 1]
    consistency = consistency ** (1.0 / (n - 1))

    # Scale delta: consistent dims → full strength, oscillating dims → weaker
    alpha = float(os.environ.get("MEMIT_GC_ALPHA", "0.5"))
    scale = 1.0 - alpha * (1.0 - consistency)
    scale = scale.to(delta.device)

    return delta * scale


def compute_z(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    request,
    hparams: MEMITHyperParams,
    layer: int,
    context_templates: List[str],
    init_delta: torch.Tensor = None,
    return_delta: bool = False,
    return_details: bool = False,
    gradient_steps: int = 3,
    early_stop_loss: float = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes the value (right) vector for the rank-1 update.
    Runs a simple optimization procedure.

    request 接受 EditRequest 或 KE 风格 dict（经 normalize_request 归一）。
    return_details=True 时返回 dict（target/anchor/delta/initial_delta/
    gradient/steps）——RASE 共识线依赖该钩子，签名与 KE 完全一致。
    """
    request = normalize_request(request)

    device = next(model.parameters()).device
    if hparams.v_num_grad_steps < 1 or gradient_steps < 1:
        raise ValueError("Optimization step counts must be positive")
    # Get model parameters
    lm_w, ln_f = (
        nethook.get_module(model, f"{hparams.lm_head_module}").weight.T,
        nethook.get_module(model, hparams.ln_f_module),
    )
    try:
        lm_b = nethook.get_parameter(model, f"{hparams.lm_head_module}.bias")
    except LookupError as _:
        lm_b = next(model.parameters()).new_zeros(model.config.vocab_size)

    print("Computing right vector (v)")

    # Tokenize target into list of int token IDs
    target_ids = tok(request["target_new"], return_tensors="pt",
                     add_special_tokens=not return_details).to(device)[
        "input_ids"
    ][0]

    if not return_details and len(target_ids) and (target_ids[0] == tok.bos_token_id or target_ids[0] == tok.unk_token_id):
        target_ids = target_ids[1:]
    if not len(target_ids):
        raise ValueError("Editing target must contain at least one token")
    # Compile list of rewriting and KL x/y pairs
    rewriting_prompts, kl_prompts = [
        context.format(request["prompt"]) + tok.decode(target_ids[:-1])
        for context_types in context_templates
        for context in context_types
    ], ["{} is a"]
    all_prompts = rewriting_prompts + kl_prompts

    input_tok = tok(
        [fill_template(prompt, request["subject"]) for prompt in all_prompts],
        return_tensors="pt",
        padding=True,
    ).to(device)

    if return_details:
        # Preserve target token boundaries instead of decoding and retokenizing.
        bases = [context.format(request["prompt"])
                 for group in context_templates for context in group]
        rows = [tok(fill_template(prompt, request["subject"]))["input_ids"] + target_ids[:-1].tolist()
                for prompt in bases]
        rows += [tok(fill_template(prompt, request["subject"]))["input_ids"] for prompt in kl_prompts]
        if tok.padding_side != "right":
            raise ValueError("Hidden-state optimization requires right padding")
        input_tok = tok.pad({"input_ids": rows}, padding=True, return_tensors="pt").to(device)
        all_prompts = bases + kl_prompts

    # Compute rewriting targets
    rewriting_targets = torch.tensor(-100, device=device).repeat(
        len(rewriting_prompts), *input_tok["input_ids"].shape[1:]
    )
    for i in range(len(rewriting_prompts)):
        ex_len = input_tok["attention_mask"][i].sum()
        rewriting_targets[i, ex_len - len(target_ids) : ex_len] = target_ids

    # Compute indices of the tokens where the fact is looked up
    lookup_idxs = [
        find_fact_lookup_idx(
            prompt, request["subject"], tok, hparams.fact_token, verbose=(i == 0)
        )
        for i, prompt in enumerate(all_prompts)
    ]

    # Finalize rewrite and loss layers
    loss_layer = max(hparams.v_loss_layer, layer)
    print(f"Rewrite layer is {layer}")
    print(f"Tying optimization objective to {loss_layer}")

    # Set up an optimization over a latent vector that, when output at the
    # rewrite layer, i.e. hypothesized fact lookup location, will induce the
    # target token to be predicted at the final layer.
    if hasattr(model.config, 'n_embd'):
        d_dim = model.config.n_embd
    elif hasattr(model.config, 'hidden_size'):
        d_dim = model.config.hidden_size
    else:
        raise NotImplementedError

    # Momentum: initialize from accumulated delta direction instead of zeros
    if return_details and init_delta is not None and init_delta.shape != (d_dim,):
        raise ValueError("Consensus dimension must match the edited hidden state")
    if init_delta is not None and init_delta.shape[0] == d_dim:
        # Scale momentum influence: lower = more optimizer freedom
        momentum_scale = 1.0 if return_details else float(os.environ.get("MOMENTUM_SCALE", "0.3"))
        init_delta = init_delta * momentum_scale
        # Clamp to prevent outlier accumulation but preserve typical range.
        init_norm = init_delta.norm()
        clamp_max = float(os.environ.get("MEMIT_INIT_CLAMP", "4.0"))
        if not return_details and init_norm > clamp_max:
            init_delta = init_delta * (clamp_max / init_norm)
        delta = init_delta.detach().clone().to(device=device, dtype=torch.float32).requires_grad_(True)
    else:
        delta = torch.zeros((d_dim,), requires_grad=True, device=device)
    initial_delta = delta.detach().clone()
    target_init, kl_distr_init = None, None

    # Inserts new "delta" variable at the appropriate part of the computation
    def edit_output_fn(cur_out, cur_layer):
        nonlocal target_init

        # Qwen3/Llama decoder layers return a bare [batch, seq, hidden] tensor,
        # while GPT-J/GPT2/ChatGLM3 wrap it in a tuple. Normalize to tuple form,
        # then restore the original form on the way out.
        was_tuple_input = isinstance(cur_out, tuple)
        if not was_tuple_input:
            cur_out = (cur_out,)

        # ChatGLM3 uses [seq, batch, hidden] format; normalize to [batch, seq, hidden]
        if getattr(model.config, "model_type", "") == "chatglm":
            cur_out = (cur_out[0].transpose(0, 1).contiguous(),) + cur_out[1:]
            is_transposed = True
        else:
            is_transposed = False

        if cur_layer == hparams.layer_module_tmp.format(layer):
            # Store initial value of the vector of interest
            if target_init is None:
                print("Recording initial value of v*")
                # Initial value is recorded for the clean sentence
                target_init = cur_out[0][0, lookup_idxs[0]].detach().clone()

            # Add intervened delta
            for i, idx in enumerate(lookup_idxs):

                cur_out[0][i, idx, :] += delta

        # Transpose back for ChatGLM3 [batch, seq, hidden] → [seq, batch, hidden]
        if is_transposed:
            cur_out = (cur_out[0].transpose(0, 1).contiguous(),) + cur_out[1:]
        # Unwrap back to the bare tensor form that the hooked layer returned.
        if was_tuple_input:
            return cur_out
        return cur_out[0]

    # Optimizer
    opt = torch.optim.Adam([delta], lr=hparams.v_lr)
    nethook.set_requires_grad(False, model)

    # ── GC: track gradient history ──
    grad_history = [] if _gc_enabled() and not return_details else None
    direction_gradients = []
    completed_steps = 0

    # Execute optimization
    for it in range(hparams.v_num_grad_steps):
        opt.zero_grad()

        # Forward propagation
        with nethook.TraceDict(
            module=model,
            layers=[
                hparams.layer_module_tmp.format(loss_layer),
                hparams.layer_module_tmp.format(layer),
            ],
            retain_input=False,
            retain_output=True,
            edit_output=edit_output_fn,
        ) as tr:
            logits = model(**input_tok).logits

            # Compute distribution for KL divergence
            kl_logits = torch.stack(
                [
                    logits[i - len(kl_prompts), idx, :]
                    for i, idx in enumerate(lookup_idxs[-len(kl_prompts) :])
                ],
                dim=0,
            )
            kl_log_probs = torch.nn.functional.log_softmax(kl_logits, dim=1)
            if kl_distr_init is None:
                kl_distr_init = kl_log_probs.detach().clone()

        # Compute loss on rewriting targets
        # The hooked loss-layer output may be a bare [batch, seq, hidden] tensor
        # (Qwen3/Llama) or wrapped in a tuple (GPT-J/ChatGLM3). Unwrap the tuple
        # form without slicing the batch dimension off a bare tensor.
        _loss_out = tr[hparams.layer_module_tmp.format(loss_layer)].output
        if isinstance(_loss_out, tuple):
            _loss_out = _loss_out[0]
        output = _loss_out
        if getattr(model.config, "model_type", "") == "chatglm":
            output = torch.transpose(output, 0, 1)
        full_repr = output[:len(rewriting_prompts)]

        log_probs = torch.log_softmax(ln_f(full_repr) @ lm_w.to(full_repr.device) + lm_b.to(full_repr.device), dim=2)
        loss = torch.gather(
            log_probs,
            2,
            torch.where(rewriting_targets != -100, rewriting_targets, 0).unsqueeze(2).to(log_probs.device),
        ).squeeze(2)
        mask = (rewriting_targets != -100).float()

        # Aggregate total losses
        nll_loss_each = -(loss * mask.to(loss.device)).sum(1) / target_ids.size(0)
        nll_loss = nll_loss_each.mean()
        kl_loss = hparams.kl_factor * torch.nn.functional.kl_div(
            kl_distr_init, kl_log_probs, log_target=True, reduction="batchmean"
        )
        weight_decay = hparams.v_weight_decay * (
            torch.norm(delta) / torch.norm(target_init).square().clamp_min(1e-12)
        )
        # weight_decay = hparams.v_weight_decay * torch.norm(delta) ** 2
        loss = nll_loss + kl_loss.to(nll_loss.device) + weight_decay.to(nll_loss.device)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite hidden-state optimization loss")
        print(
            f"loss {np.round(loss.item(), 3)} = {np.round(nll_loss.item(), 3)} + {np.round(kl_loss.item(), 3)} + {np.round(weight_decay.item(), 3)} "
            f"avg prob of [{request['target_new']}] "
            f"{torch.exp(-nll_loss_each).mean().item()}"
        )
        if not return_details and loss < 5e-2:
            break
        if return_details and early_stop_loss is not None and it >= gradient_steps and loss < early_stop_loss:
            break

        # Backpropagate
        loss.backward()
        if not torch.isfinite(delta.grad).all():
            raise FloatingPointError("Non-finite hidden-state gradient")
        if return_details and it < gradient_steps:
            direction_gradients.append(delta.grad.detach().clone())
        opt.step()
        completed_steps += 1

        # ── GC: record gradient ──
        if grad_history is not None and delta.grad is not None:
            grad_history.append(delta.grad.detach().clone())

        # Project within L2 ball
        max_norm = hparams.clamp_norm_factor * target_init.norm()
        if delta.norm() > max_norm:
            with torch.no_grad():
                delta[...] = delta * max_norm / delta.norm()

    # ── GC: apply gradient consistency scaling ──
    if grad_history is not None and len(grad_history) >= 2:
        delta = _apply_gc(delta, grad_history)

    target = (target_init + delta).detach()
    print(
        f"Init norm {target_init.norm()} | Delta norm {delta.norm()} | Target norm {target.norm()}"
    )

    # Return both target and delta for downstream use (e.g., momentum tracking)
    if return_details:
        return {"target": target, "anchor": target_init.detach(),
                "delta": delta.detach(), "initial_delta": initial_delta,
                "gradient": torch.stack(direction_gradients).mean(0),
                "steps": completed_steps}
    if return_delta or os.environ.get("MEMIT_RETURN_DELTA", "0") == "1":
        return target, delta.detach()
    return target


def get_module_input_output_at_words(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    layer: int,
    context_templates: List[str],
    words: List[str],
    module_template: str,
    fact_token_strategy: str,
) -> Tuple[torch.Tensor]:
    """
    Retrieves detached representations for a word at the input and
    output of a particular layer module.
    """

    word_repr_args = dict(
        model=model,
        tok=tok,
        layer=layer,
        module_template=module_template,
    )
    if "subject_" in fact_token_strategy and fact_token_strategy.index("subject_") == 0:
        context_info = dict(
            context_templates=context_templates,
            words=words,
        )
        subtoken = fact_token_strategy[len("subject_") :]
        l_input, l_output = repr_tools.get_reprs_at_word_tokens(
            track="both", subtoken=subtoken, **context_info, **word_repr_args
        )
    elif fact_token_strategy == "last":
        raise Exception("This is definitely bugged, fix it.")
        context_info = dict(
            contexts=[
                tmp[i].format(words[i]) for i, tmp in enumerate(context_templates)
            ],
            idxs=[000000],
        )
        l_input, l_output = repr_tools.get_reprs_at_idxs(
            track="both", **context_info, **word_repr_args
        )
    else:
        raise ValueError(f"fact_token={fact_token_strategy} not recognized")

    return l_input.detach(), l_output.detach()


def find_fact_lookup_idx(
    prompt: str,
    subject: str,
    tok: AutoTokenizer,
    fact_token_strategy: str,
    verbose=True,
) -> int:
    """
    Computes hypothesized fact lookup index given a sentence and subject.
    """

    ret = None
    if fact_token_strategy == "last":
        ret = -1
    elif (
        "subject_" in fact_token_strategy and fact_token_strategy.index("subject_") == 0
    ):
        ret = repr_tools.get_words_idxs_in_templates(
            tok=tok,
            context_templates=[prompt],
            words=[subject],
            subtoken=fact_token_strategy[len("subject_") :],
        )[0][0]
    else:
        raise ValueError(f"fact_token={fact_token_strategy} not recognized")

    sentence = fill_template(prompt, subject)
    if verbose:
        print(
            f"Lookup index found: {ret} | Sentence: {sentence} | Token:",
            tok.decode(tok(sentence)["input_ids"][ret]),
        )

    return ret
