"""ROME 左向量（u）计算——自 editors/rome/compute_u.py 移植。

清洗点：
- inv_mom2_cache 模块级全局删除（每次调用经 layer_stats 磁盘缓存解析协方差，
  跨调用复用不变——npz 命中即读）；mom2_adjustment=false 的配置（Qwen2/Llama3
  ROME 配置）完全不触达此处；
- KE 的 hparams.stats_dir 路径不再使用：协方差查找走
  config.stats_local_dir() → stats_reuse_dirs()（layer_stats 内实现）。
"""
from typing import Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from knowledgeedit.editors.base import fill_template
from knowledgeedit.editors.rome import repr_tools

from .hparams import ROMEHyperParams
from .layer_stats import layer_stats


def get_inv_cov(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    layer_name: str,
    mom2_dataset: str,
    mom2_n_samples: str,
    mom2_dtype: str,
    stats_dir=None,
) -> torch.Tensor:
    """
    Retrieves covariance statistics, then computes the algebraic inverse.
    （KE 的进程级 inv_mom2_cache 已删：npz 磁盘缓存承担持久复用。）
    """

    model_name = model.config._name_or_path.replace("/", "_")

    print(
        f"Retrieving inverse covariance statistics for {model_name} @ {layer_name}. "
        f"The result will be computed from the cached second moment."
    )
    stat = layer_stats(
        model,
        tok,
        layer_name,
        mom2_dataset,
        to_collect=["mom2"],
        sample_size=mom2_n_samples,
        precision=mom2_dtype,
        stats_dir=stats_dir,
    )
    return torch.inverse(
        stat.mom2.moment().to("cuda")
    ).float()  # Cast back to float32


def compute_u(
    model: AutoModelForCausalLM,
    tok: AutoTokenizer,
    request: Dict,
    hparams: ROMEHyperParams,
    layer: int,
    context_templates: List[str],
) -> torch.Tensor:
    """
    Computes the right vector used in constructing the rank-1 update matrix.
    """

    print("Computing left vector (u)...")

    # Compute projection token
    word_repr_args = dict(
        model=model,
        tok=tok,
        layer=layer,
        module_template=hparams.rewrite_module_tmp,
        track="in",
    )
    if "subject_" in hparams.fact_token and hparams.fact_token.index("subject_") == 0:
        word = request["subject"]
        print(f"Selected u projection object {word}")

        cur_repr = repr_tools.get_reprs_at_word_tokens(
            context_templates=[
                templ.format(request["prompt"]) for templ in context_templates
            ],
            words=[word for _ in range(len(context_templates))],
            subtoken=hparams.fact_token[len("subject_") :],
            **word_repr_args,
        ).mean(0)

    elif hparams.fact_token == "last":
        # Heuristic to choose last word. Not a huge deal if there's a minor
        # edge case (e.g. multi-token word) because the function below will
        # take the last token.
        cur_repr = repr_tools.get_reprs_at_idxs(
            contexts=[
                templ.format(fill_template(request["prompt"], request["subject"]))
                for templ in context_templates
            ],
            idxs=[[-1] for _ in range(len(context_templates))],
            **word_repr_args,
        ).mean(0)
        print("Selected u projection token with last token")
    else:
        raise ValueError(f"fact_token={hparams.fact_token} not recognized")

    # Apply inverse second moment adjustment
    u = cur_repr
    if hparams.mom2_adjustment:
        u = get_inv_cov(
            model,
            tok,
            hparams.rewrite_module_tmp.format(layer),
            hparams.mom2_dataset,
            hparams.mom2_n_samples,
            hparams.mom2_dtype,
        ) @ u.unsqueeze(1)
        u = u.squeeze()

    return u / u.norm()
