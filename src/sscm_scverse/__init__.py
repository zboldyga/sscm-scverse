"""Scverse (`anndata`, `fast-array-utils`, `scanpy`, `squidpy`) runtime bridge (`sscm_scverse`)."""

from __future__ import annotations

__version__ = "1.0.0"

from ._bridge import (
    TESTED_VERSION_BANDS,
    enable,
    register_anndata,
    register_fast_array_utils,
    register_scanpy,
    register_squidpy,
)

__all__ = [
    "TESTED_VERSION_BANDS",
    "__version__",
    "enable",
    "register_anndata",
    "register_fast_array_utils",
    "register_scanpy",
    "register_squidpy",
]
