"""ROME/MEMIT/AlphaEdit 共用的协方差统计收集——自 editors/rome/layer_stats.py 移植。

清洗点（数据路径，详见 docs/port_notes_backbones.md）：
- KE 的 STATS_DIR / DATA_DIR 常量（utils/globals.py 模块级）全部删除；
- stats npz 查找顺序 = stats_dir（显式给定，KE 原语义）→
  knowledgeedit/common/config.stats_local_dir() → stats_reuse_dirs()（只读复用
  data/stats）；未命中时在 stats_local_dir()（本仓库）就地计算并落盘；
- 统计语料（attribute_snippets.json / stat_corpora/*.jsonl）从
  config.data_dir() 读取（KE 读 DATA_DIR）；
- CLI 的 layer 名构造改走 models/module_map.module_map（不再硬编码
  "model.layers.{i}.mlp.down_proj"）；
- stats_dir 由位置参数第 4 位移到末尾关键字参数（新契约下 ds_name/to_collect
  升级为位置参数 4/5；新仓库调用方一律用关键字）。
"""
import argparse
from pathlib import Path
import torch
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from knowledgeedit.common import config
from knowledgeedit.common.nethook import Trace, set_requires_grad
from knowledgeedit.common.runningstats import (
    CombinedStat,
    Mean,
    NormMean,
    SecondMoment,
    tally,
)
from knowledgeedit.models.module_map import module_map

from .tok_dataset import (
    TokenizedDataset,
    dict_to_,
    flatten_masked_batch,
    length_collation,
)

STAT_TYPES = {
    "mom2": SecondMoment,
    "mean": Mean,
    "norm_mean": NormMean,
}


def resolve_stats_file(stats_dir, file_extension: str):
    """解析 stats npz 路径。

    返回 (filename, writable)：命中 reuse 目录（只读）时 writable=False；
    未命中时返回本仓库 stats_local_dir() 下的路径（writable=True）。
    stats_dir 显式给定时不做查找（KE 原语义：该目录既读也写）。
    """
    if stats_dir is not None:
        return Path(stats_dir) / file_extension, True
    local = config.stats_local_dir()
    for d in [local, *config.stats_reuse_dirs()]:
        p = Path(d) / file_extension
        if p.exists():
            return p, False
    return local / file_extension, True


def main():
    """
    Command-line utility to precompute cached stats.
    """
    parser = argparse.ArgumentParser(description="ROME Statistics Collector")

    def aa(*args, **kwargs):
        parser.add_argument(*args, **kwargs)

    aa("--model_name", required=True,
       help="模型短名（经 knowledgeedit.common.config.model_path 解析本地权重）")
    aa("--dataset", default="wikipedia", choices=["wikitext", "wikipedia"])
    aa("--layers", default=[4, 5, 6, 7, 8], type=lambda x: list(map(int, x.split(","))))
    aa("--to_collect", default=["mom2"], type=lambda x: x.split(","))
    aa("--sample_size", default=100000, type=lambda x: None if x == "all" else int(x))
    aa("--batch_tokens", default=None, type=lambda x: None if x == "any" else int(x))
    aa("--precision", default="float32", choices=["float64", "float32", "float16"])
    aa("--stats_dir", default=None,
       help="缺省 = stats_local_dir() → stats_reuse_dirs() 查找顺序")
    aa("--download", default=1, type=int, choices=[0, 1])
    args = parser.parse_args()

    from knowledgeedit.models.loader import load_model_and_tok

    model, tokenizer = load_model_and_tok(args.model_name)
    set_requires_grad(False, model)

    for layer_num in args.layers:
        print(
            f"Computing stats for layer {layer_num} of {args.model_name} "
            f'over {args.sample_size or "all"} samples of {args.dataset}. '
            "Note, the statistics are collected over the inputs to the second MLP layer, "
            "or equivalently the outputs of the first MLP layer."
        )
        # 层名由 module_map 权威构造（KE 版本此处硬编码 f"model.layers.{i}.mlp.down_proj"）
        layer_name, _ = module_map(model, layer_num, "mlp.down_proj")
        layer_stats(
            model,
            tokenizer,
            layer_name,
            args.dataset,
            args.to_collect,
            sample_size=args.sample_size,
            precision=args.precision,
            batch_tokens=args.batch_tokens,
            download=args.download,
            stats_dir=args.stats_dir,
        )


def layer_stats(
    model,
    tokenizer,
    layer_name,
    ds_name,
    to_collect,
    model_name=None,
    sample_size=None,
    precision=None,
    batch_tokens=None,
    download=True,
    progress=tqdm,
    force_recompute=False,
    hparams=None,
    stats_dir=None,
):
    """
    Function to load or compute cached stats.
    """

    def get_ds():
        # A corpus must match its cache label; never substitute legal text for Wikipedia.
        import json as _json
        if ds_name == "legal":
            _snippets = _json.loads((config.data_dir() / "attribute_snippets.json").read_text())
            _texts = [s["text"] if isinstance(s, dict) else s
                      for item in _snippets for s in item.get("samples", [])]
        else:
            corpus_path = config.data_dir() / "stat_corpora" / f"{ds_name}.jsonl"
            if not corpus_path.exists():
                raise FileNotFoundError(
                    f"Missing actual {ds_name} corpus: {corpus_path}. "
                    "Place the corpus under data_dir()/stat_corpora/ (KE 复用请走 "
                    "stats_reuse_dirs 的 npz 缓存，语料本身不自动回退)。"
                    "no automatic fallback corpus is provided.")
            with corpus_path.open() as handle:
                _texts = [_json.loads(line)["text"] for line in handle if line.strip()]
        raw_ds = {"train": [{"text": t} for t in _texts]}
        if hasattr(model.config, 'n_positions'):
            maxlen = model.config.n_positions
        elif hasattr(model.config, 'max_sequence_length'):
            maxlen = model.config.max_sequence_length
        elif hasattr(model.config, 'max_position_embeddings'):
            maxlen = model.config.max_position_embeddings
        elif hasattr(model.config, 'seq_length'):
            maxlen = model.config.seq_length
        else:
            raise NotImplementedError

        if hasattr(model.config, 'model_type') and 'mistral' in model.config.model_type:
            if hasattr(model.config, 'sliding_window') and model.config.sliding_window:
                maxlen = model.config.sliding_window or 4096
            else:
                maxlen = 4096
        if hasattr(model.config, 'model_type') and 'qwen2' in model.config.model_type:
            maxlen = 4096

        if batch_tokens is not None and batch_tokens < maxlen:
            maxlen = batch_tokens
        return TokenizedDataset(raw_ds["train"], tokenizer, maxlen=maxlen)

    # Continue with computation of statistics
    batch_size = 1  # Examine this many dataset texts at once
    if hasattr(model.config, 'n_positions'):
        npos = model.config.n_positions
    elif hasattr(model.config, 'max_sequence_length'):
        npos = model.config.max_sequence_length
    elif hasattr(model.config, 'max_position_embeddings'):
        npos = model.config.max_position_embeddings
    elif hasattr(model.config, 'seq_length'):
        npos = model.config.seq_length
    else:
        raise NotImplementedError

    if hasattr(model.config, 'model_type') and 'mistral' in model.config.model_type:
        if hasattr(model.config, 'sliding_window') and model.config.sliding_window:
            npos = model.config.sliding_window or 4096
        else:
            npos = 4096
    if hasattr(model.config, 'model_type') and 'qwen2' in model.config.model_type:
            npos = 4096

    if batch_tokens is None:
        batch_tokens = npos * 3  # Sort and divide into batches with this many tokens
    if precision is None:
        precision = "float64"
    dtype = getattr(torch, precision)
    size_suffix = "" if sample_size is None else f"_{sample_size}"
    if batch_tokens < npos:
        size_suffix = "_t{batch_tokens}" + size_suffix
    if model_name is None:
        model_name = model.config._name_or_path.rsplit("/")[-1]

    file_extension = f"{model_name}/{ds_name}_stats/{layer_name}_{precision}_{'-'.join(sorted(to_collect))}{size_suffix}.npz"
    filename, _writable = resolve_stats_file(stats_dir, file_extension)

    print(f"Computing Cov locally....")

    ds = get_ds() if force_recompute or not filename.exists() else None
    if progress is None:
        progress = lambda x: x

    stat = CombinedStat(**{k: STAT_TYPES[k]() for k in to_collect})
    loader = tally(
        stat,
        ds,
        cache=(filename if not force_recompute else None),
        sample_size=sample_size,
        batch_size=batch_size,
        collate_fn=length_collation(batch_tokens),
        pin_memory=True,
        random_sample=1,
        num_workers=2,
    )
    batch_count = -(-(sample_size or len(ds)) // batch_size)
    with torch.no_grad():
        for batch_group in progress(loader, total=batch_count):
            for batch in batch_group:
                batch = dict_to_(batch, "cuda")
                with Trace(
                    model, layer_name, retain_input=True, retain_output=False, stop=True
                ) as tr:
                    model(**batch)
                feats = flatten_masked_batch(tr.input, batch["attention_mask"])
                feats = feats.to(dtype=dtype)
                stat.add(feats)
    return stat


if __name__ == "__main__":
    main()
