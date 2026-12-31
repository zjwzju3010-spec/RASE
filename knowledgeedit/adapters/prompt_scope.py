"""Per-forward prompt boundaries; never expose candidate text to retrieval."""
from contextvars import ContextVar
from contextlib import contextmanager

_spans=ContextVar('editing_prompt_spans',default=None)

def get_spans():
    return _spans.get()

@contextmanager
def prompt_spans(value):
    token=_spans.set(value)
    try:yield
    finally:_spans.reset(token)
