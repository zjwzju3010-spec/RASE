"""RASE: Relation-Aware Sequential Editing."""
from knowledgeedit.editors.rase.consensus import ConsensusState
from knowledgeedit.editors.rase.equations import cascade_residual
from knowledgeedit.editors.rase.history_direction import HistoryDirectionSolver
from knowledgeedit.editors.rase.hparams import RASEHyperParams

__all__ = [
    "RASEEditor",
    "RASEHyperParams",
    "ConsensusState",
    "HistoryDirectionSolver",
    "cascade_residual",
]


def __getattr__(name: str):
    if name == "RASEEditor":
        from knowledgeedit.editors.rase.main import RASEEditor
        return RASEEditor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
