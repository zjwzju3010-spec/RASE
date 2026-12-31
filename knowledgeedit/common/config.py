"""Repository path configuration loaded from globals.yml with environment overrides."""
from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_GLOBALS = REPO_ROOT / "globals.yml"


@lru_cache(maxsize=1)
def load_globals(path: str | Path | None = None) -> dict:
    p = Path(path) if path else Path(os.environ.get("RASE_GLOBALS", DEFAULT_GLOBALS))
    cfg = {}
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
    cfg.setdefault("data_dir", "data")
    cfg.setdefault("results_dir", "results")
    cfg.setdefault("models_root", "models")
    cfg.setdefault("stats_dir", "data/stats")
    cfg.setdefault("stats_reuse_dirs", [])

    if os.environ.get("RASE_MODELS_DIR"):
        cfg["models_root"] = os.environ["RASE_MODELS_DIR"]
    if os.environ.get("RASE_STATS_DIR"):
        cfg["stats_dir"] = os.environ["RASE_STATS_DIR"]

    for key in ("data_dir", "results_dir", "models_root", "stats_dir"):
        val = Path(cfg[key]).expanduser()
        cfg[key] = str(val if val.is_absolute() else (REPO_ROOT / val))
    cfg["repo_root"] = str(REPO_ROOT)
    return cfg


def data_dir() -> Path:
    return Path(load_globals()["data_dir"])


def results_dir() -> Path:
    return Path(load_globals()["results_dir"])


def models_root() -> Path:
    return Path(load_globals()["models_root"])


def model_path(model_name: str) -> Path | str:
    """Resolve local model folder under models_root, or fall back to HuggingFace repo ID."""
    local = models_root() / model_name
    if local.exists():
        return local
    hf_map = {
        "Meta-Llama-3-8B": "meta-llama/Meta-Llama-3-8B",
        "Qwen2-7B": "Qwen/Qwen2-7B",
    }
    return hf_map.get(model_name, model_name)


def frozen_dir() -> Path:
    override = os.environ.get("RASE_DATASET_DIR")
    if override:
        path = Path(override).expanduser()
        return path if path.is_absolute() else REPO_ROOT / path
    return data_dir() / "law_ku"


def stats_local_dir() -> Path:
    p = Path(load_globals()["stats_dir"])
    p.mkdir(parents=True, exist_ok=True)
    return p


def stats_reuse_dirs() -> list[Path]:
    return [Path(p).expanduser() for p in load_globals().get("stats_reuse_dirs", [])]
