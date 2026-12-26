"""Core building blocks: storage, detection, colour, embeddings and matching."""

import functools
import threading


def load_once(function):
    """Run a slow loading function only once and remember its result.

    If a page needs a model while the background warm-up (app/common.py) is
    still loading it, the page waits for it instead of loading a second copy.
    """
    lock = threading.RLock()
    cached = functools.lru_cache(maxsize=1)(function)

    @functools.wraps(function)
    def wrapper():
        with lock:
            return cached()

    return wrapper
