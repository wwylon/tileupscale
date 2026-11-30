"""Deprecated alias for :mod:`tileupscale`.

``import upscale`` keeps working (with a DeprecationWarning) so code written before
0.7 does not break. Every ``upscale.<sub>`` module resolves to ``tileupscale.<sub>``.
Use ``import tileupscale`` in new code.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
import warnings

import tileupscale as _pkg
from tileupscale import *  # noqa: F401,F403
from tileupscale import __all__  # noqa: F401

warnings.warn(
    "The 'upscale' package was renamed to 'tileupscale'; import tileupscale instead.",
    DeprecationWarning,
    stacklevel=2,
)


class _AliasFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Map ``upscale.x.y`` imports onto the already-importable ``tileupscale.x.y``."""

    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith("upscale.") and fullname != "upscale.__main__":
            return importlib.util.spec_from_loader(fullname, self)
        return None

    def create_module(self, spec):
        return importlib.import_module("tileupscale" + spec.name[len("upscale"):])

    def exec_module(self, module):
        pass


if not any(isinstance(f, _AliasFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _AliasFinder())

__path__ = [__import__("os").path.dirname(__file__)]  # only __main__ lives here


def __getattr__(name: str):
    """Forward anything not re-exported above (e.g. the version) to tileupscale."""
    return getattr(_pkg, name)
