"""Cross-process locks for preprocessing shared by two GPU workers."""
from contextlib import contextmanager
import fcntl


@contextmanager
def cache_lock(path):
    with path.with_suffix(path.suffix+'.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        try:yield
        finally:fcntl.flock(handle,fcntl.LOCK_UN)
