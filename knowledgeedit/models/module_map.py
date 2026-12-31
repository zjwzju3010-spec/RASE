"""Model loading and module naming for LLaMA3-8B and Qwen2-7B."""
from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from knowledgeedit.common import config


def load_model_and_tok(model_name: str, fp16: bool = True):
    """Load model and tokenizer from local models_root or HuggingFace Hub."""
    resolved = config.model_path(model_name)
    is_local = isinstance(resolved, Path)
    kwargs = {"trust_remote_code": True, "local_files_only": is_local}
    tok = AutoTokenizer.from_pretrained(str(resolved), **kwargs)
    model = AutoModelForCausalLM.from_pretrained(
        str(resolved),
        torch_dtype=torch.float16 if fp16 else torch.float32,
        **kwargs,
    )
    model.eval().cuda()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


def n_layers(model) -> int:
    cfg = model.config
    return int(getattr(cfg, "num_hidden_layers", 0) or getattr(cfg, "n_layer", 0))


def module_map(model, layer: int, tracker: str) -> tuple[str, bool]:
    """Return (module_name, need_transpose) for a transformer layer sub-module."""
    arch = (getattr(model.config, "model_type", "") or "").lower()
    if arch in ("qwen2", "llama"):
        return f"model.layers.{layer}.{tracker}", False
    raise ValueError(f"Unsupported model architecture: {arch} (supported: llama, qwen2)")


def get_module(model, name: str):
    obj = model
    for part in name.split("."):
        obj = getattr(obj, part)
    return obj


def updown_projection(model, layer: int):
    up_name, _ = module_map(model, layer, "mlp.up_proj")
    down_name, _ = module_map(model, layer, "mlp.down_proj")
    return get_module(model, up_name), get_module(model, down_name)
