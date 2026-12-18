"""Clear messages when an optional dependency is missing."""
import importlib
import sys

_EXTRA = {"torch": "seg", "torchvision": "seg", "PIL": "seg", "gemmi": "sim", "matplotlib": "plot"}


def require(*modules):
    """Import optional modules, or stop with the name of the extra that provides them."""
    out = []
    for name in modules:
        try:
            out.append(importlib.import_module(name))
        except ImportError:
            extra = _EXTRA.get(name.split(".")[0], "all")
            sys.exit(f"error: this step needs '{name.split('.')[0]}', which is not installed.\n"
                     f"       Install it with:  pip install \"ed-pattern-indexer[{extra}]\"")
    return out[0] if len(out) == 1 else out
