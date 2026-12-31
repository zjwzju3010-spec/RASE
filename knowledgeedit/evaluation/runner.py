"""Shared evaluation request builder, neighbor index, and editor factory."""
from __future__ import annotations

import importlib
from dataclasses import dataclass

from knowledgeedit.common import config
from knowledgeedit.dataset.loaders import EditCase, FrozenDataset
from knowledgeedit.editors.base import CascadePair, EditRequest, EditorContext
from knowledgeedit.models.templates import get_template_set

__all__ = ["RunConfig", "build_request", "neighbor_index", "create_editor_and_context"]

METHOD_EDITOR = {
    "memit": ("knowledgeedit.editors.memit.main", "MemitEditor", "MEMITHyperParams"),
    "alphaedit": ("knowledgeedit.editors.alphaedit.main", "AlphaEditEditor", "AlphaEditHyperParams"),
    "rome": ("knowledgeedit.editors.rome.main", "RomeEditor", "ROMEHyperParams"),
    "ft": ("knowledgeedit.editors.ft.main", "FTEditor", "FTHyperParams"),
    "rase": ("knowledgeedit.editors.rase.main", "RASEEditor", "RASEHyperParams"),
    "lyaplock": ("knowledgeedit.editors.lyaplock.main", "LyaplockEditor", "LyapLockHyperParams"),
}


@dataclass
class RunConfig:
    model_name: str
    method: str
    hparams_path: str
    seed: int = 42
    templates: str = "plain"
    wrapper: str | None = None


def _import_dotted(name: str):
    module_path, _, attr = name.rpartition(".")
    return getattr(importlib.import_module(module_path), attr)


def neighbor_index(ds: FrozenDataset) -> dict[str, list[str]]:
    """Build undirected one-hop adjacency over canonical knowledge units."""
    adj: dict[str, list[str]] = {}
    for e in ds.edges_by_id.values():
        if e.get("relation_type") == "normative_hierarchy":
            continue
        s, t = e["source"], e["target"]
        if not e.get("editor_visible", True) or any(
            not ds.units_by_id.get(u, {}).get("editor_visible", True) for u in (s, t)
        ):
            continue
        adj.setdefault(s, [])
        if t not in adj[s]:
            adj[s].append(t)
        adj.setdefault(t, [])
        if s not in adj[t]:
            adj[t].append(s)
    return adj


def build_request(ds: FrozenDataset, case: EditCase, adj: dict[str, list[str]]) -> EditRequest:
    """Assemble an editor-visible request with strictly training-only cascade probes."""
    casc = ds.cascade_pairs_for(case.case_id, "train")
    cascade_train = [
        CascadePair(
            prompt=r["prompt"],
            subject=r["subject"],
            target_new=r["target_new"],
            target_old=r["target_old"],
            edge_id=r["edge_id"],
            relation_type=(ds.edges_by_id.get(r["edge_id"]) or {}).get("relation_type", ""),
            mechanism_code=(ds.edges_by_id.get(r["edge_id"]) or {}).get("mechanism_code"),
            hop=r.get("hop", 1),
        )
        for r in casc
    ]
    nbr_ids = adj.get(case.unit_id, [])
    nbr_subjects = [ds.case_by_unit[n].rewrite.subject for n in nbr_ids if n in ds.case_by_unit]
    return EditRequest(
        case_id=case.case_id,
        prompt=case.rewrite.prompt,
        subject=case.rewrite.subject,
        target_new=case.rewrite.target_new,
        target_old=case.rewrite.target_old,
        cascade_train=cascade_train,
        neighbor_ids=list(nbr_ids),
        neighbor_subjects=nbr_subjects,
        unit_id=case.unit_id,
    )


def create_editor_and_context(cfg: RunConfig, model, tok):
    mod, editor_cls, hp_cls = METHOD_EDITOR[cfg.method]
    editor = _import_dotted(f"{mod}.{editor_cls}")()
    hparams = _import_dotted(f"knowledgeedit.editors.{cfg.method}.hparams.{hp_cls}").from_json(cfg.hparams_path)

    cov_provider = None
    if cfg.method == "rase":
        from knowledgeedit.editors.rase.cov_backend import CovSolver
        from knowledgeedit.editors.rase.history_direction import HistoryDirectionSolver
        base_cov = CovSolver(model=model, tok=tok, hparams=hparams)
        cov_provider = (
            HistoryDirectionSolver(base_cov, strength=hparams.history_key_strength)
            if (hparams.use_history_key and hparams.history_key_strength > 0)
            else base_cov
        )

    consensus = None
    if cfg.method == "rase":
        from knowledgeedit.editors.rase.consensus import ConsensusState
        consensus = ConsensusState(beta=hparams.consensus_beta, mode=hparams.consensus_mode)

    prune = None
    if cfg.wrapper == "prune":
        from knowledgeedit.wrappers.prune import PruneState
        prune = PruneState(module_tracker=getattr(hparams, "rewrite_module_tmp", "mlp.down_proj"), mode="end_of_sequence")

    lyap = None
    if cfg.method == "lyaplock":
        from knowledgeedit.wrappers.lyaplock import LyapLockState
        lyap = LyapLockState(hparams)

    ctx = EditorContext(
        templates=get_template_set(cfg.templates),
        cov_provider=cov_provider,
        projection_cache=config.stats_local_dir(),
        consensus=consensus,
        prune=prune,
        lyap=lyap,
    )
    return editor, hparams, ctx
