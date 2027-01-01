"""Scverse (`anndata`, `fast-array-utils`, `scanpy`, `squidpy`) runtime dispatch & I/O registration helpers.

Calling `sscm_scverse.enable()` dynamically registers `@singledispatch`, in-place compaction,
slot-aliasing protection, spatial autocorrelation, and `IOSpec("sscm_matrix", "1.0.0")` hooks on
upstream releases of `fast-array-utils`, `anndata`, `scanpy`, and (when installed) `squidpy`.

Whenever an upstream package already natively registers `SSCMMatrix` or `"sscm_matrix"`, the corresponding
hook acts as a benign no-op so upstream implementations take precedence cleanly.
"""

from __future__ import annotations

import importlib.metadata
import inspect
import math
import re
import sys
import warnings
import weakref
from collections.abc import Mapping
from contextlib import suppress
from functools import wraps
from importlib.util import find_spec
from types import MappingProxyType
from typing import Any

import numpy as np
import scipy.sparse as sp

import sscm
from sscm import SSCMMatrix
from sscm.io import ENCODING_TYPE, ENCODING_VERSION, read_elem, read_rows, write_elem

TESTED_VERSION_BANDS: dict[str, tuple[tuple[int, int], tuple[int, int]]] = {
    "anndata": ((0, 11), (0, 15)),
    "fast_array_utils": ((1, 2), (2, 0)),
    "scanpy": ((1, 10), (1, 15)),
    "squidpy": ((1, 4), (2, 0)),
}

_DIST_NAMES: dict[str, str] = {
    "anndata": "anndata",
    "fast_array_utils": "fast-array-utils",
    "scanpy": "scanpy",
    "squidpy": "squidpy",
}

_REGISTERED: set[str] = set()
_WARNED_VERSIONS: set[tuple[str, str]] = set()
_WARNED_HOOKS: set[str] = set()
_HOOK_FAILURES: dict[str, str] = {}
_OWNED_HOOKS: weakref.WeakSet[Any] = weakref.WeakSet()
_VER_RE = re.compile(r"^\s*v?(\d+)\.(\d+)")


def _warn_hook_failure(hook_name: str, exc: BaseException) -> None:
    """Emit a one-time `RuntimeWarning` when an optional internal upstream sub-hook fails to bind."""
    detail = f"{type(exc).__name__}: {exc}"
    _HOOK_FAILURES[hook_name] = detail
    if hook_name in _WARNED_HOOKS:
        return
    _WARNED_HOOKS.add(hook_name)
    warnings.warn(
        f"sscm-scverse failed to bind sub-hook {hook_name!r} ({detail}); "
        "operations relying on this hook may fall back to dense or CSR materialization.",
        RuntimeWarning,
        stacklevel=3,
    )


def _chunk_bytes(default: int) -> int:
    """Byte budget for a transient streaming chunk (bounded by physical RAM / active decode limit)."""
    limit = sscm.get_decode_limit()
    if limit is None:
        return default
    cap = sscm.available_memory() if limit == "auto" else limit
    if cap is None:
        return default
    return max(min(default, cap // 8), 1 << 12)


def _mark_owned(fn: Any) -> Any:
    if fn is not None:
        with suppress(Exception):
            fn._sscm_scverse_hook = True
        with suppress(TypeError):
            _OWNED_HOOKS.add(fn)
    return fn


def _is_sscm_bridge_fn(fn: Any) -> bool:
    """Return `True` if `fn` was registered or wrapped by `sscm_scverse` (or legacy `sscm.scverse`)."""
    seen: set[int] = set()
    cur = fn
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        try:
            if cur in _OWNED_HOOKS:
                return True
        except TypeError:
            pass
        if getattr(cur, "_sscm_scverse_hook", False) or getattr(cur, "_sscm_wrapped", False):
            return True
        mod = getattr(cur, "__module__", "") or ""
        if mod == "sscm" or mod.startswith(("sscm.", "sscm_scverse")):
            return True
        nxt = getattr(cur, "__wrapped__", None)
        if nxt is None:
            nxt = getattr(cur, "func", getattr(cur, "callback", None))
        cur = nxt if nxt is not cur else None
    return False


def _has_native_dispatch(singledisp_fn: Any, cls: type = SSCMMatrix) -> bool:
    """Return `True` iff `cls` is directly in `singledisp_fn.registry` from upstream (not `sscm_scverse`/`sscm`)."""
    reg = getattr(singledisp_fn, "registry", None)
    if not isinstance(reg, Mapping) or cls not in reg:
        return False
    return not _is_sscm_bridge_fn(reg[cls])


def _mapping_has_native_iospec(mapping: Any, spec: Any) -> bool:
    if not isinstance(mapping, Mapping):
        return False
    for k, v in mapping.items():
        parts = k if isinstance(k, tuple) else (k,)
        if any(
            p == spec or getattr(p, "encoding_type", None) == ENCODING_TYPE for p in parts
        ) and not _is_sscm_bridge_fn(v):
            return True
    return False


def _mapping_has_native_type(mapping: Any, target_cls: type) -> bool:
    if not isinstance(mapping, Mapping):
        return False
    for k, v in mapping.items():
        parts = k if isinstance(k, tuple) else (k,)
        if target_cls in parts and not _is_sscm_bridge_fn(v):
            return True
    return False


def _parse_major_minor(ver_str: str) -> tuple[int, int] | None:
    m = _VER_RE.match(ver_str)
    if m is None:
        return None
    return int(m.group(1)), int(m.group(2))


def _resolve_package_version(pkg_key: str, mod: Any = None) -> str | None:
    sys_mod = sys.modules.get(pkg_key)
    if mod is not None and (mod is not sys_mod or getattr(mod, "__file__", None) is None):
        # Explicitly supplied mock/module or synthetic module: inspect `__version__` directly
        ver_attr = getattr(mod, "__version__", None)
        return ver_attr if (isinstance(ver_attr, str) and ver_attr) else None
    if mod is None:
        mod = sys_mod
    dist = _DIST_NAMES.get(pkg_key, pkg_key)
    try:
        return importlib.metadata.version(dist)
    except Exception:
        if mod is not None:
            ver_attr = getattr(mod, "__version__", None)
            if isinstance(ver_attr, str) and ver_attr:
                return ver_attr
        return None


def _check_version_band(pkg_key: str, mod: Any = None) -> None:
    """Emit a one-time `RuntimeWarning` when an upstream package is newer than `TESTED_VERSION_BANDS`."""
    band = TESTED_VERSION_BANDS.get(pkg_key)
    if band is None:
        return
    ver_str = _resolve_package_version(pkg_key, mod)
    if not ver_str:
        return
    parsed = _parse_major_minor(ver_str)
    if parsed is None:
        return
    lo, hi = band
    if parsed >= hi and (pkg_key, ver_str) not in _WARNED_VERSIONS:
        _WARNED_VERSIONS.add((pkg_key, ver_str))
        dist = _DIST_NAMES.get(pkg_key, pkg_key)
        warnings.warn(
            f"{dist} version {ver_str!r} is newer than the tested version band "
            f"(>={lo[0]}.{lo[1]},<{hi[0]}.{hi[1]}) for sscm-scverse; attempting runtime registration gracefully.",
            RuntimeWarning,
            stacklevel=3,
        )


def _resolve_spatial_methods() -> tuple[Any, Any] | None:
    """Import `(morans_i, prepare_spatial_graph)` from `sscm_methods` when installed."""
    if find_spec("sscm_methods") is None:
        return None
    try:
        from sscm_methods import morans_i, prepare_spatial_graph
    except ImportError:
        return None
    return morans_i, prepare_spatial_graph


def _register_anndata_iospec(SSCMMatrixView: Any = None) -> None:
    """Register `IOSpec('sscm_matrix', '1.0.0')` handlers using `sscm.io` unless natively registered."""
    import h5py
    import zarr
    from anndata._io.specs.registry import _REGISTRY, IOSpec

    _check_version_band("anndata", sys.modules.get("anndata"))
    spec = IOSpec(ENCODING_TYPE, ENCODING_VERSION)
    if SSCMMatrixView is None:
        ad_views = sys.modules.get("anndata._core.views")
        SSCMMatrixView = getattr(ad_views, "SSCMMatrixView", None)

    methods_mod = sys.modules.get("anndata._io.specs.methods")
    suppress_warn = getattr(methods_mod, "suppress_autoshard_warning", lambda fn: fn)

    write_map = getattr(_REGISTRY, "write", None)
    if not _mapping_has_native_type(write_map, SSCMMatrix):

        @suppress_warn
        def _write_sscm(f, k: str, v: SSCMMatrix, *, _writer, dataset_kwargs=MappingProxyType({})):
            del _writer, dataset_kwargs
            write_elem(f, k, v)

        _mark_owned(_write_sscm)
        _mark_owned(_REGISTRY.register_write(h5py.Group, SSCMMatrix, spec)(_write_sscm))
        _mark_owned(_REGISTRY.register_write(zarr.Group, SSCMMatrix, spec)(_write_sscm))
        if SSCMMatrixView is not None and not _mapping_has_native_type(write_map, SSCMMatrixView):
            _mark_owned(_REGISTRY.register_write(h5py.Group, SSCMMatrixView, spec)(_write_sscm))
            _mark_owned(_REGISTRY.register_write(zarr.Group, SSCMMatrixView, spec)(_write_sscm))
        if isinstance(write_map, Mapping):
            for wk, wv in write_map.items():
                wparts = wk if isinstance(wk, tuple) else (wk,)
                if SSCMMatrix in wparts or (SSCMMatrixView is not None and SSCMMatrixView in wparts):
                    _mark_owned(wv)

    read_map = getattr(_REGISTRY, "read", None)
    if not _mapping_has_native_iospec(read_map, spec):

        def _read_sscm(elem, *, _reader) -> SSCMMatrix:
            del _reader
            return read_elem(elem)

        _mark_owned(_read_sscm)
        _mark_owned(_REGISTRY.register_read(zarr.Group, spec)(_read_sscm))
        _mark_owned(_REGISTRY.register_read(h5py.Group, spec)(_read_sscm))
        if isinstance(read_map, Mapping):
            for rk, rv in read_map.items():
                rparts = rk if isinstance(rk, tuple) else (rk,)
                if spec in rparts:
                    _mark_owned(rv)

    rp_map = getattr(_REGISTRY, "read_partial", None)
    if not _mapping_has_native_iospec(rp_map, spec):

        def _read_sscm_partial(elem, *, items=None, indices=(slice(None), slice(None))):
            del items
            idx = indices if isinstance(indices, tuple) else (indices, slice(None))
            rows = idx[0] if len(idx) >= 1 else slice(None)
            cols = idx[1] if len(idx) >= 2 else slice(None)
            if bool(elem.attrs.get("transposed", False)):
                mat = read_elem(elem)
                return mat[rows, cols]
            scalar_row = isinstance(rows, int | np.integer) and not isinstance(rows, bool)
            row_sel = [int(rows)] if scalar_row else rows
            sub = read_rows(elem, row_sel, elem_path="")
            if scalar_row:
                return sub[0, cols]
            if not (isinstance(cols, slice) and cols == slice(None)):
                sub = sub[:, cols]
                return sub.copy() if isinstance(sub, SSCMMatrix) else sub
            return sub

        _mark_owned(_read_sscm_partial)
        _mark_owned(_REGISTRY.register_read_partial(zarr.Group, spec)(_read_sscm_partial))
        _mark_owned(_REGISTRY.register_read_partial(h5py.Group, spec)(_read_sscm_partial))
        if isinstance(rp_map, Mapping):
            for rpk, rpv in rp_map.items():
                rpparts = rpk if isinstance(rpk, tuple) else (rpk,)
                if spec in rpparts:
                    _mark_owned(rpv)


class _AnnDataIOSpecHook:
    """One-shot post-import hook ensuring `anndata._io.specs.methods` binds `sscm.io` `IOSpec` helpers."""

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if fullname != "anndata._io.specs.methods":
            return None
        with suppress(ValueError):
            sys.meta_path.remove(self)
        for finder in list(sys.meta_path):
            find_fn = getattr(finder, "find_spec", None)
            if find_fn is None:
                continue
            real_spec = find_fn(fullname, path, target)
            if real_spec is not None:
                if real_spec.loader is not None and hasattr(real_spec.loader, "exec_module"):
                    orig_exec = real_spec.loader.exec_module

                    def _exec_and_patch(module: Any, _orig: Any = orig_exec) -> None:
                        _orig(module)
                        _register_anndata_iospec()

                    real_spec.loader.exec_module = _exec_and_patch  # type: ignore[method-assign]
                return real_spec
        return None


def _install_anndata_iospec_hook() -> None:
    """Install `_AnnDataIOSpecHook` on `sys.meta_path` or immediately register if `anndata` is already loaded."""
    if "anndata._io.specs.methods" in sys.modules:
        _register_anndata_iospec()
    elif not any(type(f).__name__ == "_AnnDataIOSpecHook" for f in sys.meta_path):
        sys.meta_path.insert(0, _AnnDataIOSpecHook())


def register_fast_array_utils() -> bool:
    """Register `SSCMMatrix` with `fast-array-utils` `conv` and `stats` functions."""
    if "fast_array_utils" in _REGISTERED:
        return True
    if not find_spec("fast_array_utils"):
        return False

    import fast_array_utils as _fau
    import fast_array_utils.stats as _fau_stats
    import fast_array_utils.stats._mean_var as _fau_mv
    from fast_array_utils.conv._to_dense import to_dense_
    from fast_array_utils.stats._generic_ops import _dtype_kw, generic_op
    from fast_array_utils.stats._is_constant import is_constant_
    from fast_array_utils.stats._power import _power

    _check_version_band("fast_array_utils", _fau)
    has_native_fau = _has_native_dispatch(to_dense_) and _has_native_dispatch(generic_op)

    if SSCMMatrix not in to_dense_.registry:

        @to_dense_.register(SSCMMatrix)
        def _to_dense_sscm(x: SSCMMatrix, /, *, order: str = "K", to_cpu_memory: bool = False) -> np.ndarray:
            del to_cpu_memory
            return x.toarray(order="F" if order == "F" else "C")

        _mark_owned(_to_dense_sscm)

    if SSCMMatrix not in generic_op.registry:

        @generic_op.register(SSCMMatrix)
        def _generic_op_sscm(
            x: SSCMMatrix,
            /,
            op: str,
            *,
            axis: int | None = None,
            dtype: Any = None,
            keep_cupy_as_array: bool = False,
        ):
            del keep_cupy_as_array
            return getattr(x, op)(axis=axis, **_dtype_kw(dtype, op))  # type: ignore[arg-type]

        _mark_owned(_generic_op_sscm)

    if SSCMMatrix not in is_constant_.registry:

        @is_constant_.register(SSCMMatrix)
        def _is_constant_sscm(a: SSCMMatrix, /, *, axis: int | None = None):
            if axis is None:
                return bool(a.shape[0] == 0 or a.shape[1] == 0 or a.max() == a.min())
            if a.shape[axis] <= 1:
                return np.ones(a.shape[1 - axis], dtype=np.bool_)
            return a.max(axis=axis) == a.min(axis=axis)

        _mark_owned(_is_constant_sscm)

    if SSCMMatrix not in _power.registry:

        @_power.register(SSCMMatrix)
        def _power_sscm(x: SSCMMatrix, n: int, /, dtype: Any = None) -> SSCMMatrix:
            return x.power(n, dtype=dtype)

        _mark_owned(_power_sscm)

    orig_mv = getattr(_fau_mv, "mean_var_", None)
    if (
        orig_mv is not None
        and not hasattr(orig_mv, "registry")
        and not has_native_fau
        and not getattr(orig_mv, "_sscm_wrapped", False)
    ):

        @wraps(orig_mv)
        def _mean_var_sscm_aware(x, /, *, axis: int | None = None, correction: int = 0):
            if isinstance(x, SSCMMatrix):
                return x.mean_var(axis=axis, correction=correction)
            return orig_mv(x, axis=axis, correction=correction)

        _mean_var_sscm_aware._sscm_wrapped = True  # type: ignore[attr-defined]
        _mark_owned(_mean_var_sscm_aware)
        _fau_mv.mean_var_ = _mean_var_sscm_aware  # type: ignore[attr-defined]
        if hasattr(_fau_stats, "mean_var_"):
            _fau_stats.mean_var_ = _mean_var_sscm_aware  # type: ignore[attr-defined]
    elif orig_mv is not None and hasattr(orig_mv, "registry") and SSCMMatrix not in orig_mv.registry:

        @orig_mv.register(SSCMMatrix)
        def _mean_var_sd(x: SSCMMatrix, /, axis: int | None = None, correction: int = 0):
            return x.mean_var(axis=axis, correction=correction)

        _mark_owned(_mean_var_sd)

    _REGISTERED.add("fast_array_utils")
    return True


def _compact_anndata_sscm_inplace(adata: Any, *, codec_preset: Any = None) -> None:
    """Ensure `adata.X`, `adata.layers`, and `adata.raw.X` hold self-owned compacted `SSCMMatrix` buffers."""
    try:
        x = adata.X
        if isinstance(x, SSCMMatrix) and (codec_preset is not None or x.is_view or type(x) is not SSCMMatrix):
            adata.X = SSCMMatrix.copy(x, codec_preset=codec_preset)
    except Exception:
        pass
    try:
        for k in list(adata.layers.keys()):
            v = adata.layers[k]
            if isinstance(v, SSCMMatrix) and (codec_preset is not None or v.is_view or type(v) is not SSCMMatrix):
                adata.layers[k] = SSCMMatrix.copy(v, codec_preset=codec_preset)
    except Exception:
        pass
    try:
        raw = adata.raw
        if raw is not None and getattr(raw, "_X", None) is not None:
            rx = raw._X
            if isinstance(rx, SSCMMatrix) and (codec_preset is not None or rx.is_view or type(rx) is not SSCMMatrix):
                raw._X = SSCMMatrix.copy(rx, codec_preset=codec_preset)
    except Exception:
        pass


def register_anndata() -> bool:
    """Register `SSCMMatrix` views, indexing, slot isolation, compaction, equality, and `IOSpec` with `anndata`."""
    if "anndata" in _REGISTERED:
        return True
    if not find_spec("anndata"):
        return False

    import anndata as _ad
    import anndata._core.index as _ad_index
    import anndata._core.views as _ad_views
    import anndata.utils as _ad_utils
    from anndata import AnnData
    from anndata._core.merge import equal
    from anndata._core.views import _ViewMixin, as_view

    _check_version_band("anndata", _ad)

    asarray = _ad_utils.asarray
    to_df = getattr(_ad_utils, "to_df", None)
    _ensure_numpy_idx = getattr(_ad_index, "_ensure_numpy_idx", lambda fn: fn)
    _sub_disp = getattr(_ad_index, "_subset_dispatch", getattr(_ad_index, "_subset", None))
    _as_view_disp = getattr(_ad_views, "_as_view_dispatch", as_view)

    has_native_ad = (
        _has_native_dispatch(_as_view_disp)
        and (_sub_disp is None or _has_native_dispatch(_sub_disp))
        and _has_native_dispatch(equal)
        and _has_native_dispatch(asarray)
    )

    if hasattr(_as_view_disp, "registry") and SSCMMatrix not in _as_view_disp.registry:

        class SSCMMatrixView(_ViewMixin, SSCMMatrix):
            def copy(self, *, codec_preset: Any = None) -> SSCMMatrix:
                return SSCMMatrix.copy(self, codec_preset=codec_preset)

        @_as_view_disp.register(SSCMMatrix)
        def _as_view_sscm(mtx: SSCMMatrix, view_args, **kwargs):
            del kwargs
            return SSCMMatrixView(mtx, view_args=view_args)

        _mark_owned(_as_view_sscm)
    else:
        SSCMMatrixView = getattr(
            _ad_views,
            "SSCMMatrixView",
            type(as_view(SSCMMatrix(np.zeros((1, 1), dtype=np.uint32)), (None, "X"))),
        )  # type: ignore[assignment]

    if not has_native_ad:
        try:
            import anndata.typing as _ad_typing

            for attr_name in (
                "_XDataType",
                "_ArrayDataStructureTypes",
                "XDataType",
                "XDataArray",
                "ArrayDataStructureTypes",
                "InMemoryArrayOrScalarType",
                "InMemoryArray",
                "AlignedArray",
                "Storable",
                "RWAble",
            ):
                cur_t = getattr(_ad_typing, attr_name, None)
                if cur_t is not None:
                    val_t = getattr(cur_t, "__value__", cur_t)
                    if "SSCMMatrix" not in str(val_t):
                        with suppress(TypeError):
                            setattr(_ad_typing, attr_name, val_t | SSCMMatrix)
            orig_in_mem = getattr(_ad_typing, "_is_in_memory", None)
            if orig_in_mem is not None and not getattr(orig_in_mem, "_sscm_wrapped", False):

                def _is_in_memory_sscm(a: object, /) -> bool:
                    return isinstance(a, SSCMMatrix) or bool(orig_in_mem(a))

                _is_in_memory_sscm._sscm_wrapped = True  # type: ignore[attr-defined]
                _mark_owned(_is_in_memory_sscm)
                _ad_typing._is_in_memory = _is_in_memory_sscm  # type: ignore[attr-defined]
        except Exception as exc:
            _warn_hook_failure("anndata.typing", exc)

    if _sub_disp is not None and hasattr(_sub_disp, "registry") and SSCMMatrix not in _sub_disp.registry:

        @_ensure_numpy_idx
        def _subset_sscm(a: SSCMMatrix, subset_idx):
            if len(subset_idx) == 1:
                return a[subset_idx[0]]
            rows, cols = subset_idx
            return a.slice_rect(rows, cols)

        _mark_owned(_subset_sscm)
        _sub_disp.register(SSCMMatrix)(_subset_sscm)

    if SSCMMatrix not in equal.registry:

        @equal.register(SSCMMatrix)
        def _equal_sscm(a: SSCMMatrix, b) -> bool:
            if a.shape != getattr(b, "shape", None):
                return False
            if not a.has_offset and (not isinstance(b, SSCMMatrix) or not b.has_offset):
                return bool(equal(a.tocsr(), b.tocsr() if isinstance(b, SSCMMatrix) else b))
            return bool(np.array_equal(a.toarray(), asarray(b), equal_nan=True))

        _mark_owned(_equal_sscm)

    if SSCMMatrix not in asarray.registry:

        @asarray.register(SSCMMatrix)
        def _asarray_sscm(x: SSCMMatrix) -> np.ndarray:
            return x.toarray()

        _mark_owned(_asarray_sscm)

    if to_df is not None and hasattr(to_df, "registry") and SSCMMatrix not in to_df.registry:

        @to_df.register(SSCMMatrix)
        def _to_df_sscm(obj: SSCMMatrix, index=None, columns=None):
            import pandas as pd

            if obj.has_offset:
                return pd.DataFrame(obj.toarray(), index=index, columns=columns)
            return to_df(obj.tocsr(), index=index, columns=columns)

        _mark_owned(_to_df_sscm)
    elif to_df is None and not has_native_ad and not getattr(AnnData.to_df, "_sscm_wrapped", False):
        _orig_ad_to_df = AnnData.to_df

        @wraps(_orig_ad_to_df)
        def _ad_to_df_sscm(self: AnnData, layer: str | None = None):
            import pandas as pd

            x = self.layers[layer] if layer is not None else self.X
            if isinstance(x, SSCMMatrix):
                return pd.DataFrame(x.toarray(), index=self.obs_names, columns=self.var_names)
            return _orig_ad_to_df(self, layer=layer)

        _ad_to_df_sscm._sscm_wrapped = True  # type: ignore[attr-defined]
        _mark_owned(_ad_to_df_sscm)
        AnnData.to_df = _ad_to_df_sscm  # type: ignore[method-assign]

    if not has_native_ad:
        for method_name in ("_inplace_subset_obs", "_inplace_subset_var"):
            orig_sub = getattr(AnnData, method_name, None)
            if orig_sub is not None and not getattr(orig_sub, "_sscm_wrapped", False):

                def _make_sub_wrapper(fn):
                    @wraps(fn)
                    def _wrapped(self: AnnData, index):
                        res = fn(self, index)
                        _compact_anndata_sscm_inplace(self)
                        return res

                    _wrapped._sscm_wrapped = True  # type: ignore[attr-defined]
                    _mark_owned(_wrapped)
                    return _wrapped

                setattr(AnnData, method_name, _make_sub_wrapper(orig_sub))

    # Isolate `adata.layers[key] = mtx` and `adata.X = mtx` via `O(1)` `mtx.shallow_copy()` so shared
    # `Store` slots (`adata.layers["counts"] = adata.X`) never suffer cross-slot in-place pipeline mutation.
    try:
        import anndata._core.aligned_mapping as _ad_am

        _am_targets: list[Any] = []
        _actual_mixin = getattr(_ad_am, "AlignedActualMixin", None)
        if _actual_mixin is not None and "__setitem__" in _actual_mixin.__dict__:
            _am_targets.append(_actual_mixin)
        for _cls_name in ("Layers", "LayersBase", "AxisArrays"):
            _cls_cand = getattr(_ad_am, _cls_name, None)
            if _cls_cand is not None and "__setitem__" in _cls_cand.__dict__:
                _am_targets.append(_cls_cand)
        if not _am_targets:
            _layers_cls = getattr(_ad_am, "Layers", None)
            if _layers_cls is not None and hasattr(_layers_cls, "__setitem__"):
                _am_targets.append(_layers_cls)

        for _am_cls in _am_targets:
            _orig_setitem = _am_cls.__setitem__
            if not getattr(_orig_setitem, "_sscm_wrapped", False):

                def _make_am_setitem(fn):
                    @wraps(fn)
                    def _am_setitem_sscm(self, key, value):
                        if type(value) is SSCMMatrix:
                            value = value.shallow_copy()
                        return fn(self, key, value)

                    _am_setitem_sscm._sscm_wrapped = True  # type: ignore[attr-defined]
                    _mark_owned(_am_setitem_sscm)
                    return _am_setitem_sscm

                _am_cls.__setitem__ = _make_am_setitem(_orig_setitem)  # type: ignore[method-assign]
        if not _am_targets:
            _warn_hook_failure(
                "anndata.layers.__setitem__",
                AttributeError("No AlignedMapping class with __setitem__ found in anndata._core.aligned_mapping"),
            )
    except Exception as exc:
        _warn_hook_failure("anndata.layers.__setitem__", exc)

    orig_x_prop = AnnData.__dict__.get("X")
    if (
        isinstance(orig_x_prop, property)
        and orig_x_prop.fset is not None
        and not getattr(orig_x_prop.fset, "_sscm_wrapped", False)
    ):
        _orig_x_fset = orig_x_prop.fset

        @wraps(_orig_x_fset)
        def _x_fset_sscm(self: AnnData, value: Any) -> None:
            if type(value) is SSCMMatrix:
                value = value.shallow_copy()
            _orig_x_fset(self, value)

        _x_fset_sscm._sscm_wrapped = True  # type: ignore[attr-defined]
        _mark_owned(_x_fset_sscm)
        AnnData.X = property(orig_x_prop.fget, _x_fset_sscm, orig_x_prop.fdel, orig_x_prop.__doc__)  # type: ignore[assignment]

    _register_anndata_iospec(SSCMMatrixView)
    _REGISTERED.add("anndata")
    return True


def _aggregate_sscm_impl(
    data: SSCMMatrix,
    by: Any,
    func: Any,
    *,
    mask: np.ndarray | None = None,
    dof: int = 1,
) -> dict[str, np.ndarray]:
    """Native C11 `group_reduce` / `group_mean_var` backend for `scanpy.get.aggregate`."""
    from sklearn.utils.sparsefuncs import csc_median_axis_0

    assert dof >= 0
    codes_raw = np.asarray(by.codes)
    keep = codes_raw >= 0
    if mask is not None:
        keep = keep & np.asarray(mask, dtype=np.bool_)
    n_groups = len(by.categories)
    codes = np.where(keep, codes_raw, -1).astype(np.int32, copy=False)
    group_counts = np.bincount(codes_raw[keep], minlength=n_groups)

    funcs = {func} if isinstance(func, str) else set(func)
    allowed = {"count_nonzero", "sum", "mean", "var", "median"}
    if unknown := (funcs - allowed):
        raise ValueError(f"func {unknown} is not one of {allowed}")

    result: dict[str, np.ndarray] = {}
    if "sum" in funcs:
        s = data.group_reduce(codes, n_groups, nnz=False, sum=True, sumsq=False)["sum"]
        if np.issubdtype(data.dtype, np.integer) or data.dtype == np.bool_:
            s = s.astype(np.int64)
        result["sum"] = s
    if "mean" in funcs and "var" not in funcs:
        s_m = (
            result["sum"]
            if "sum" in result
            else data.group_reduce(codes, n_groups, nnz=False, sum=True, sumsq=False)["sum"]
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            result["mean"] = s_m / group_counts[:, None]
    if "count_nonzero" in funcs:
        result["count_nonzero"] = data.group_reduce(codes, n_groups, nnz=True, sum=False, sumsq=False)["nnz"]
    if "var" in funcs:
        mean_, var_, _ = data.group_mean_var(codes, n_groups, correction=0)
        if dof != 0:
            denom = np.where(group_counts > dof, group_counts - dof, np.nan)
            which_nan = np.isnan(denom)
            if which_nan.any():
                warnings.warn(
                    f"Group counts matches dof, resulting var for groups {by.categories[which_nan].to_list()} will be nan",
                    RuntimeWarning,
                    stacklevel=2,
                )
            var_ = var_ * (group_counts / denom)[:, np.newaxis]
        result["var"] = var_
        if "mean" in funcs:
            result["mean"] = mean_
    if "median" in funcs:
        C = data.shape[1]
        if data.has_offset:
            medians = []
            for g in range(n_groups):
                if group_counts[g] == 0:
                    medians.append(np.full(C, np.nan, dtype=np.float64))
                else:
                    medians.append(np.median(data[codes == g].toarray(), axis=0).astype(np.float64, copy=False))
            result["median"] = np.array(medians, dtype=np.float64)
        else:
            may_have_nonfinite = not bool(data.guarantees_finite_values)
            if may_have_nonfinite:
                if "sum" in result and "count_nonzero" in result:
                    gnnz = result["count_nonzero"]
                    gsum = result["sum"]
                else:
                    red_m = data.group_reduce(
                        codes,
                        n_groups,
                        nnz=("count_nonzero" not in result),
                        sum=("sum" not in result),
                        sumsq=False,
                    )
                    gnnz = result["count_nonzero"] if "count_nonzero" in result else red_m["nnz"]
                    gsum = result["sum"] if "sum" in result else red_m["sum"]
                nonfinite_gc = (group_counts[:, None] > 0) & (~np.isfinite(gsum))
            else:
                gnnz = (
                    result["count_nonzero"]
                    if "count_nonzero" in result
                    else data.group_reduce(codes, n_groups, nnz=True, sum=False, sumsq=False)["nnz"]
                )
                nonfinite_gc = None

            need_nnz = ((group_counts + 1) // 2)[:, None]
            active_gc = (group_counts[:, None] > 0) & (gnnz >= need_nnz)
            if nonfinite_gc is not None:
                active_gc = active_gc | nonfinite_gc
            med_out = np.zeros((n_groups, C), dtype=np.float64)
            if np.any(group_counts == 0):
                med_out[group_counts == 0] = np.nan
            active_cols = np.flatnonzero(active_gc.any(axis=0)).astype(np.int64)
            if len(active_cols) > 0:
                n_rows = data.shape[0]
                elem_b = max(int(data.dtype.itemsize), 4)
                lim = sscm.get_decode_limit()
                sub_act = data[:, active_cols]
                if isinstance(lim, int) and n_rows * elem_b > lim:
                    for g in range(n_groups):
                        k_loc = np.flatnonzero(active_gc[g, active_cols])
                        if len(k_loc) > 0:
                            sub_csc = sub_act[codes == g][:, k_loc].tocsc()
                            med_g = csc_median_axis_0(sub_csc)
                            if nonfinite_gc is not None and np.any(nonfinite_gc[g, active_cols[k_loc]]):
                                n_g = int(group_counts[g])
                                for jj in np.flatnonzero(nonfinite_gc[g, active_cols[k_loc]]):
                                    p0, p1 = int(sub_csc.indptr[jj]), int(sub_csc.indptr[jj + 1])
                                    nz_vals = sub_csc.data[p0:p1].astype(np.float64, copy=False)
                                    if np.isnan(nz_vals).any():
                                        med_g[jj] = np.nan
                                    else:
                                        full_col = np.zeros(n_g, dtype=np.float64)
                                        full_col[: len(nz_vals)] = nz_vals
                                        med_g[jj] = float(np.median(full_col))
                            med_out[g, active_cols[k_loc]] = med_g
                else:
                    c_bytes = _chunk_bytes(32 << 20)
                    budget = min(c_bytes, lim) if isinstance(lim, int) else c_bytes
                    slab_w = max(1, min(len(active_cols), 256, budget // max(n_rows * elem_b, 1)))
                    g_rows_list = [np.flatnonzero(codes == g) for g in range(n_groups)]
                    slabs = sub_act.column_slabs(slab_w)
                    max_b = max(len(sel) for sel in slabs)
                    flat_slab_buf = np.empty(n_rows * max_b, dtype=data.dtype)
                    for sel_loc in slabs:
                        b_len = len(sel_loc)
                        slab_cols = active_cols[sel_loc]
                        view_buf = flat_slab_buf[: n_rows * b_len].reshape(n_rows, b_len)
                        data[:, slab_cols].toarray(out=view_buf)
                        for g in range(n_groups):
                            k_loc = np.flatnonzero(active_gc[g, slab_cols])
                            if len(k_loc) > 0:
                                med_out[g, slab_cols[k_loc]] = np.median(
                                    view_buf[g_rows_list[g]][:, k_loc], axis=0
                                ).astype(np.float64, copy=False)
            result["median"] = med_out
    return result


_mark_owned(_aggregate_sscm_impl)


def register_scanpy() -> bool:
    """Register `SSCMMatrix` with Scanpy's `@singledispatch` preprocessing, aggregation, and spatial functions."""
    if "scanpy" in _REGISTERED:
        return True
    if not find_spec("scanpy"):
        return False

    from operator import mul, truediv

    import scanpy as _sc
    import scanpy._compat as _sc_compat
    from scanpy._utils import _check_op, axis_mul_or_truediv, axis_nnz, check_nonnegative_integers
    from scanpy.get._aggregated import _aggregate
    from scanpy.preprocessing._highly_variable_genes import clip_square_sum
    from scanpy.preprocessing._qc import check_ns, top_segment_proportions
    from scanpy.preprocessing._simple import log1p

    _check_version_band("scanpy", _sc)
    has_native_sc = getattr(_sc_compat, "SSCMMatrix", None) is SSCMMatrix or (
        _has_native_dispatch(axis_mul_or_truediv) and _has_native_dispatch(log1p)
    )

    if SSCMMatrix not in axis_mul_or_truediv.registry:

        @axis_mul_or_truediv.register(SSCMMatrix)
        def _axis_mul_div_sscm(
            x: SSCMMatrix,
            /,
            scaling_array: np.ndarray,
            axis: int,
            op,
            *,
            allow_divide_by_zero: bool = True,
            out: SSCMMatrix | None = None,
        ) -> SSCMMatrix:
            _check_op(op)
            if out is not None and out is not x:
                raise ValueError("`out` must be None or identical to `x`.")
            s = np.ravel(np.asarray(scaling_array))
            if not allow_divide_by_zero and op is truediv:
                s = np.where(s == 0, 1, s)
            bcast = s[None, :] if axis else s[:, None]
            if out is not None:
                if op is mul:
                    x *= bcast
                else:
                    x /= bcast
                return x
            return (x * bcast) if op is mul else (x / bcast)

        _mark_owned(_axis_mul_div_sscm)

    if SSCMMatrix not in axis_nnz.registry:

        @axis_nnz.register(SSCMMatrix)
        def _axis_nnz_sscm(x: SSCMMatrix, /, axis: int) -> np.ndarray:
            return x.axis_nnz(axis=axis)

        _mark_owned(_axis_nnz_sscm)

    if SSCMMatrix not in check_nonnegative_integers.registry:

        @check_nonnegative_integers.register(SSCMMatrix)
        def _check_nonneg_int_sscm(x: SSCMMatrix, /) -> bool:
            return x.is_nonnegative_integer()

        _mark_owned(_check_nonneg_int_sscm)

    if SSCMMatrix not in clip_square_sum.registry:

        @clip_square_sum.register(SSCMMatrix)
        def _clip_sq_sscm(data_batch: SSCMMatrix, clip_val: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            groups = np.zeros(data_batch.shape[0], dtype=np.int32)
            res = data_batch.group_reduce(groups, 1, clip_hi=np.ravel(clip_val), nnz=False, sum=True, sumsq=True)
            return res["sumsq"][0], res["sum"][0]

        _mark_owned(_clip_sq_sscm)

    if SSCMMatrix not in top_segment_proportions.registry:

        @check_ns
        def _top_seg_sscm(mtx: SSCMMatrix, ns) -> np.ndarray:
            ns_sorted = np.sort(np.asarray(list(ns), dtype=np.int64))
            with np.errstate(divide="ignore", invalid="ignore"):
                return mtx.row_topn_sums(ns_sorted) / mtx.sum(axis=1, dtype=np.float64)[:, None]

        _mark_owned(_top_seg_sscm)
        top_segment_proportions.register(SSCMMatrix)(_top_seg_sscm)

    if SSCMMatrix not in log1p.registry:

        @log1p.register(SSCMMatrix)
        def _log1p_sscm(x: SSCMMatrix, *, base: float | None = None, copy: bool = False) -> SSCMMatrix:
            out = None if copy else x
            x_log = np.log1p(x, out=out)
            return x_log if base is None else np.divide(x_log, np.log(base), out=out)

        _mark_owned(_log1p_sscm)

    if SSCMMatrix not in _aggregate.registry:
        _aggregate.register(SSCMMatrix)(_aggregate_sscm_impl)

    try:
        from scanpy.preprocessing._scale import clip as _sc_clip, clip_array as _sc_clip_arr, scale as _sc_scale

        if SSCMMatrix not in _sc_clip.registry:

            @_sc_clip.register(SSCMMatrix)
            def _clip_sscm(x: SSCMMatrix, *, max_value: float, zero_center: bool = True):
                if not zero_center and not x.has_offset and float(max_value) >= 0.0:
                    return x.clip(-math.inf, max_value)
                return _sc_clip_arr(x.toarray(), max_value=max_value, zero_center=zero_center)

            _mark_owned(_clip_sscm)

        if SSCMMatrix not in _sc_scale.registry:

            @_sc_scale.register(SSCMMatrix)
            def _scale_sscm(
                x: SSCMMatrix,
                *,
                zero_center: Any = True,
                max_value: float | None = None,
                copy: bool = False,
                return_mean_std: bool = False,
                mask: np.ndarray | None = None,
                mask_obs: np.ndarray | None = None,
                **kwargs: Any,
            ):
                del kwargs
                if type(zero_center).__name__ == "Default":
                    zc_cfg = getattr(getattr(getattr(_sc.settings, "preset", None), "scale", None), "zero_center", True)
                    if zc_cfg is None:
                        raise TypeError("scale() missing 1 required keyword argument: 'zero_center'")
                    zc = bool(zc_cfg)
                else:
                    zc = bool(zero_center)

                eff_mask = mask if mask is not None else mask_obs
                if eff_mask is not None:
                    m_bool = np.asarray(eff_mask, dtype=np.bool_)
                    if not bool(m_bool.all()):
                        arr = x.toarray()
                        if np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.bool_:
                            arr = arr.astype(np.float64)
                        else:
                            arr = arr.copy()
                        mean, var = x[m_bool].mean_var(axis=0, correction=1)
                        std = np.sqrt(var)
                        std[std == 0] = 1.0
                        sub = arr[m_bool]
                        if zc:
                            sub = sub - mean
                        sub = sub / std
                        if max_value is not None:
                            sub = _sc_clip_arr(sub, max_value=max_value, zero_center=zc)
                        arr[m_bool] = sub
                        return (arr, mean, std) if return_mean_std else arr

                x_work = x.shallow_copy() if copy else x
                if np.issubdtype(x_work.dtype, np.integer) or x_work.dtype == np.bool_:
                    x_work = x_work.astype(np.float64)

                mean, var = x_work.mean_var(axis=0, correction=1)
                std = np.sqrt(var)
                std[std == 0] = 1.0

                if zc:
                    x_scaled: Any = (x_work - mean) / std
                elif not copy and max_value is None:
                    x_work /= std[None, :]
                    x_scaled = x_work
                else:
                    x_scaled = x_work / std[None, :]

                if max_value is not None:
                    x_scaled = _sc_clip(x_scaled, max_value=max_value, zero_center=zc)

                return (x_scaled, mean, std) if return_mean_std else x_scaled

            _mark_owned(_scale_sscm)
    except Exception as exc:
        _warn_hook_failure("scanpy.pp.scale", exc)

    try:
        from scanpy.metrics._common import _resolve_vals
        from scanpy.metrics._morans_i import morans_i as _sc_morans_i

        has_native_moran = has_native_sc or (
            hasattr(_resolve_vals, "registry") and _has_native_dispatch(_resolve_vals)
        )
        spatial_methods = _resolve_spatial_methods()
        if not has_native_moran and spatial_methods is not None:
            _sscm_morans_i, _ = spatial_methods
            if hasattr(_resolve_vals, "registry") and SSCMMatrix not in _resolve_vals.registry:

                @_resolve_vals.register(SSCMMatrix)
                def _resolve_sscm_vals(val: SSCMMatrix) -> SSCMMatrix:
                    return val

                _mark_owned(_resolve_sscm_vals)

            for _csr_cls in (sp.csr_matrix, sp.csr_array):
                orig_csr_moran = _sc_morans_i.dispatch(_csr_cls)
                if orig_csr_moran is not None and not getattr(orig_csr_moran, "_sscm_wrapped", False):

                    def _make_csr_morans_wrapper(fn, moran_fn=_sscm_morans_i):
                        @wraps(fn)
                        def _csr_morans_i_sscm(graph, /, vals):
                            if isinstance(vals, SSCMMatrix):
                                if graph.shape[0] != graph.shape[1]:
                                    raise AssertionError("`g` should be a square adjacency matrix")
                                if vals.shape[1] != graph.shape[0]:
                                    raise AssertionError(
                                        f"Graph shape {graph.shape} does not match vals shape {vals.shape} along axis 1"
                                    )
                                x_obs_var = vals.T
                                res = moran_fn(x_obs_var, graph, row_normalize=False)
                                n_obs, n_var = x_obs_var.shape
                                if n_var > 0:
                                    if n_obs <= 1:
                                        n_const = n_var
                                    else:
                                        s0 = (
                                            float(np.asarray(graph.data, dtype=np.float64).sum())
                                            if graph.nnz > 0
                                            else 0.0
                                        )
                                        finite_vals = bool(x_obs_var.guarantees_finite_values)
                                        if (
                                            graph.nnz > 0
                                            and s0 != 0.0
                                            and math.isfinite(s0)
                                            and finite_vals
                                            and bool(np.all(np.isfinite(graph.data)))
                                            and bool(np.all(np.isfinite(res) | np.isnan(res)))
                                        ):
                                            n_const = int(np.sum(np.isnan(res)))
                                        else:
                                            n_const = int(np.sum(x_obs_var.max(axis=0) == x_obs_var.min(axis=0)))
                                    if n_const > 0:
                                        warnings.warn(
                                            f"{n_const} variables were constant, will return nan for these.",
                                            UserWarning,
                                            stacklevel=2,
                                        )
                                return res
                            return fn(graph, vals)

                        _csr_morans_i_sscm._sscm_wrapped = True  # type: ignore[attr-defined]
                        _mark_owned(_csr_morans_i_sscm)
                        return _csr_morans_i_sscm

                    _sc_morans_i.register(_csr_cls)(_make_csr_morans_wrapper(orig_csr_moran))
    except Exception as exc:
        _warn_hook_failure("scanpy.metrics.morans_i", exc)

    if not has_native_sc:
        try:
            import scanpy.preprocessing._pca as _sc_pca_mod

            orig_pca = _sc_pca_mod.pca
            if not getattr(orig_pca, "_sscm_wrapped", False):

                @wraps(orig_pca)
                def _pca_sscm_wrapper(data, n_comps: int | None = None, **kwargs):
                    from anndata import AnnData as _AnnData

                    chunked = bool(kwargs.get("chunked", False))
                    if not chunked:
                        layer = kwargs.get("layer")
                        obsm = kwargs.get("obsm")
                        x_cand = (
                            (
                                data.obsm[obsm]
                                if obsm is not None
                                else (data.layers[layer] if layer is not None else data.X)
                            )
                            if isinstance(data, _AnnData)
                            else data
                        )
                        if isinstance(x_cand, SSCMMatrix):
                            from sscm.linalg import pca as _sscm_pca

                            is_ad = isinstance(data, _AnnData)
                            copy_flag = bool(kwargs.get("copy", False))
                            zero_center = bool(kwargs.get("zero_center", True))
                            dtype = kwargs.get("dtype", "float32")
                            key_added = kwargs.get("key_added")
                            random_state = kwargs.get("random_state", kwargs.get("rng", 0))
                            svd_solver = kwargs.get("svd_solver")
                            return_info = bool(kwargs.get("return_info", False))

                            adata = (data.copy() if copy_flag else data) if is_ad else _AnnData(data)
                            mask_var_in = kwargs.get("mask_var", kwargs.get("mask"))
                            use_hvg = kwargs.get("use_highly_variable")
                            mask_arr: np.ndarray | None = None
                            mask_param: str | np.ndarray | None = None
                            if use_hvg is True or (
                                use_hvg is None and mask_var_in is None and "highly_variable" in adata.var
                            ):
                                if "highly_variable" in adata.var:
                                    mask_param = "highly_variable"
                                    mask_arr = np.asarray(adata.var["highly_variable"], dtype=np.bool_)
                            elif isinstance(mask_var_in, str) and mask_var_in in adata.var:
                                mask_param = mask_var_in
                                mask_arr = np.asarray(adata.var[mask_var_in], dtype=np.bool_)
                            elif isinstance(mask_var_in, np.ndarray):
                                mask_param = mask_var_in
                                mask_arr = np.asarray(mask_var_in, dtype=np.bool_)

                            x_run = (
                                adata.obsm[obsm]
                                if obsm is not None
                                else (adata.layers[layer] if layer is not None else adata.X)
                            )
                            if mask_arr is not None:
                                x_run = x_run[:, mask_arr]

                            if n_comps is None:
                                min_d = min(x_run.shape[0], x_run.shape[1])
                                n_comps = min_d - 1 if min_d <= 50 else 50

                            solv = "auto" if svd_solver in (None, "auto") else str(svd_solver)
                            if solv == "full":
                                solv = "covariance_eigh" if zero_center else "arpack"
                            elif solv not in ("covariance_eigh", "arpack", "randomized"):
                                solv = "arpack" if zero_center else "randomized"

                            res = _sscm_pca(
                                x_run,
                                n_components=int(n_comps),
                                zero_center=zero_center,
                                svd_solver=solv,  # type: ignore[arg-type]
                                random_state=random_state,
                                dtype=dtype,
                            )
                            if not is_ad:
                                if return_info:
                                    return res.X_pca, res.components, res.variance_ratio, res.variance
                                return res.X_pca

                            key_obsm = "X_pca" if key_added is None else key_added
                            key_varm = "PCs" if key_added is None else key_added
                            key_uns = "pca" if key_added is None else key_added
                            adata.obsm[key_obsm] = res.X_pca
                            if obsm is None:
                                if mask_arr is not None:
                                    pcs = np.zeros((adata.n_vars, int(n_comps)), dtype=res.components.dtype)
                                    pcs[mask_arr] = res.components.T
                                    adata.varm[key_varm] = pcs
                                else:
                                    adata.varm[key_varm] = res.components.T
                            params: dict[str, Any] = {
                                "zero_center": zero_center,
                                "use_highly_variable": mask_param == "highly_variable",
                            }
                            if mask_param is not None:
                                params["mask_var"] = mask_param
                            if layer is not None:
                                params["layer"] = layer
                            adata.uns[key_uns] = {
                                "params": params,
                                "variance": res.variance,
                                "variance_ratio": res.variance_ratio,
                            }
                            if obsm is not None:
                                adata.uns[key_uns]["components"] = res.components.T
                            return adata if copy_flag else None
                    return orig_pca(data, n_comps=n_comps, **kwargs)

                _pca_sscm_wrapper._sscm_wrapped = True  # type: ignore[attr-defined]
                _mark_owned(_pca_sscm_wrapper)
                _sc_pca_mod.pca = _pca_sscm_wrapper
                _sc.pp.pca = _pca_sscm_wrapper
                _sc.tl.pca = _pca_sscm_wrapper
        except Exception as exc:
            _warn_hook_failure("scanpy.pp.pca", exc)

        try:
            from scanpy.tools._rank_genes_groups import _RankGenes

            orig_basic = getattr(_RankGenes, "_basic_stats", None)
            if (
                orig_basic is not None
                and not getattr(orig_basic, "_sscm_wrapped", False)
                and "exponentiate_values" not in inspect.signature(orig_basic).parameters
            ):
                from fast_array_utils.stats import mean_var as _fau_mean_var

                @wraps(orig_basic)
                def _basic_stats_sscm(self: Any, *args: Any, **kwargs: Any) -> None:
                    if not isinstance(self.X, SSCMMatrix) or args or kwargs:
                        return orig_basic(self, *args, **kwargs)
                    n_genes = self.X.shape[1]
                    n_groups = self.groups_masks_obs.shape[0]
                    self.means = np.zeros((n_groups, n_genes))
                    self.vars = np.zeros((n_groups, n_genes))
                    self.pts = np.zeros((n_groups, n_genes)) if self.comp_pts else None
                    if self.ireference is None:
                        self.means_rest = np.zeros((n_groups, n_genes))
                        self.vars_rest = np.zeros((n_groups, n_genes))
                        self.pts_rest = np.zeros((n_groups, n_genes)) if self.comp_pts else None
                    else:
                        mask_rest = self.groups_masks_obs[self.ireference]
                        x_rest = self.X[mask_rest]
                        self.means[self.ireference], self.vars[self.ireference] = _fau_mean_var(
                            x_rest, axis=0, correction=1
                        )
                        del x_rest
                    for group_index, mask_obs in enumerate(self.groups_masks_obs):
                        x_mask = self.X[mask_obs]
                        if self.comp_pts:
                            self.pts[group_index] = x_mask.axis_nnz(axis=0) / x_mask.shape[0]
                        if self.ireference is not None and group_index == self.ireference:
                            continue
                        self.means[group_index], self.vars[group_index] = _fau_mean_var(
                            x_mask, axis=0, correction=1
                        )
                        if self.ireference is None:
                            mask_rest = ~mask_obs
                            x_rest = self.X[mask_rest]
                            self.means_rest[group_index], self.vars_rest[group_index] = _fau_mean_var(
                                x_rest, axis=0, correction=1
                            )
                            if self.comp_pts:
                                self.pts_rest[group_index] = x_rest.axis_nnz(axis=0) / x_rest.shape[0]
                            del x_rest

                _basic_stats_sscm._sscm_wrapped = True  # type: ignore[attr-defined]
                _mark_owned(_basic_stats_sscm)
                _RankGenes._basic_stats = _basic_stats_sscm  # type: ignore[method-assign]

            orig_wcx = getattr(_RankGenes, "wilcoxon", None)
            if orig_wcx is not None and not getattr(orig_wcx, "_sscm_wrapped", False):
                from scanpy.tools._rank_genes_groups import _tiecorrect as _sc_tiecorrect, rankdata as _sc_rankdata

                @wraps(orig_wcx)
                def _wilcoxon_sscm(self: Any, *, tie_correct: bool):
                    if not isinstance(self.X, SSCMMatrix):
                        yield from orig_wcx(self, tie_correct=tie_correct)
                        return
                    from scipy import stats

                    if self.means is None:
                        self._basic_stats()

                    try:
                        from sscm_methods import wilcoxon as _sscm_wilcoxon
                    except ImportError:
                        orig_x: SSCMMatrix = self.X
                        n_genes = orig_x.shape[1]
                        elem_b = max(int(orig_x.dtype.itemsize), 4)
                        c_budget = _chunk_bytes(80 << 20)
                        if self.ireference is not None:
                            scores = np.zeros(n_genes, dtype=np.float64)
                            tc_coef: np.ndarray | float = np.zeros(n_genes, dtype=np.float64) if tie_correct else 1.0
                            mask_obs_rest = self.groups_masks_obs[self.ireference]
                            m_active = int(np.count_nonzero(mask_obs_rest))
                            x_rest = orig_x[mask_obs_rest]
                            for group_index, mask_obs in enumerate(self.groups_masks_obs):
                                if group_index == self.ireference:
                                    continue
                                n_active = int(np.count_nonzero(mask_obs))
                                n_pair = max(n_active + m_active, 1)
                                max_chunk = max(1, min(10_000_000 // n_pair, c_budget // (2 * n_pair * elem_b)))
                                x_grp = orig_x[mask_obs]
                                for left in range(0, n_genes, max_chunk):
                                    right = min(left + max_chunk, n_genes)
                                    pair_blk = np.vstack(
                                        (x_grp[:, left:right].toarray(), x_rest[:, left:right].toarray())
                                    )
                                    ranks = _sc_rankdata(pair_blk)
                                    scores[left:right] = ranks[0:n_active, :].sum(axis=0)
                                    if tie_correct and isinstance(tc_coef, np.ndarray):
                                        tc_coef[left:right] = _sc_tiecorrect(ranks)
                                std_dev = np.sqrt(
                                    tc_coef * n_active * m_active * (n_active + m_active + 1) / 12.0
                                )
                                with np.errstate(divide="ignore", invalid="ignore"):
                                    z_grp = (scores - (n_active * ((n_active + m_active + 1) / 2.0))) / std_dev
                                z_grp[np.isnan(z_grp)] = 0.0
                                pvals = 2.0 * stats.distributions.norm.sf(np.abs(z_grp))
                                yield group_index, z_grp, pvals
                        else:
                            n_groups = self.groups_masks_obs.shape[0]
                            scores_all = np.zeros((n_groups, n_genes), dtype=np.float64)
                            n_cells = orig_x.shape[0]
                            tc_all = np.zeros((n_groups, n_genes), dtype=np.float64) if tie_correct else None
                            max_chunk = max(
                                1, min(10_000_000 // max(n_cells, 1), c_budget // max(n_cells * elem_b, 1))
                            )
                            for left in range(0, n_genes, max_chunk):
                                right = min(left + max_chunk, n_genes)
                                ranks = _sc_rankdata(orig_x[:, left:right].toarray())
                                if tc_all is not None:
                                    tc_all[:, left:right] = _sc_tiecorrect(ranks)
                                for group_index, mask_obs in enumerate(self.groups_masks_obs):
                                    scores_all[group_index, left:right] = ranks[mask_obs, :].sum(axis=0)
                            for group_index, mask_obs in enumerate(self.groups_masks_obs):
                                n_active = int(np.count_nonzero(mask_obs))
                                coef = tc_all[group_index] if tc_all is not None else 1.0
                                std_dev = np.sqrt(coef * n_active * (n_cells - n_active) * (n_cells + 1) / 12.0)
                                with np.errstate(divide="ignore", invalid="ignore"):
                                    scores_all[group_index, :] = (
                                        scores_all[group_index, :] - (n_active * (n_cells + 1) / 2.0)
                                    ) / std_dev
                                scores_all[group_index, np.isnan(scores_all[group_index])] = 0.0
                                pvals = 2.0 * stats.distributions.norm.sf(np.abs(scores_all[group_index, :]))
                                yield group_index, scores_all[group_index], pvals
                        return

                    x_mat: SSCMMatrix = self.X.copy() if self.X.is_transposed else self.X
                    masks = np.asarray(self.groups_masks_obs, dtype=np.bool_)
                    n_groups, n_obs = masks.shape
                    if n_groups == 0:
                        return

                    # Fast disjoint-partition path via native C11 `sscm_methods.wilcoxon`
                    cover = masks.sum(axis=0)
                    if bool(np.all(cover <= 1)):
                        if self.ireference is None:
                            has_unsel = bool(np.any(cover == 0))
                            k_call = n_groups + (1 if has_unsel else 0)
                            gid = np.full(n_obs, n_groups if has_unsel else -1, dtype=np.int32)
                            for g_i in range(n_groups):
                                gid[masks[g_i]] = g_i
                            z_all = _sscm_wilcoxon(
                                x_mat, gid, k_call, ref_group=-1, tie_correct=bool(tie_correct), rank_dtype="view"
                            )
                            for group_index in range(n_groups):
                                scores = z_all[group_index].copy()
                                scores[np.isnan(scores)] = 0.0
                                pvals = 2.0 * stats.distributions.norm.sf(np.abs(scores))
                                yield group_index, scores, pvals
                            return
                        else:
                            ref_idx = int(self.ireference)
                            gid = np.full(n_obs, -1, dtype=np.int32)
                            for g_i in range(n_groups):
                                gid[masks[g_i]] = g_i
                            z_all = _sscm_wilcoxon(
                                x_mat,
                                gid,
                                n_groups,
                                ref_group=ref_idx,
                                tie_correct=bool(tie_correct),
                                rank_dtype="view",
                            )
                            for group_index in range(n_groups):
                                if group_index == ref_idx:
                                    continue
                                scores = z_all[group_index].copy()
                                scores[np.isnan(scores)] = 0.0
                                pvals = 2.0 * stats.distributions.norm.sf(np.abs(scores))
                                yield group_index, scores, pvals
                            return

                    # Fallback for overlapping group masks: evaluate each pair separately
                    for group_index, mask_obs in enumerate(masks):
                        if self.ireference is not None and group_index == self.ireference:
                            continue
                        mask_other = masks[int(self.ireference)] if self.ireference is not None else ~mask_obs
                        gid = np.full(n_obs, -1, dtype=np.int32)
                        gid[mask_other] = 1
                        gid[mask_obs] = 0
                        z_pair = _sscm_wilcoxon(
                            x_mat, gid, 2, ref_group=1, tie_correct=bool(tie_correct), rank_dtype="view"
                        )
                        scores = z_pair[0].copy()
                        scores[np.isnan(scores)] = 0.0
                        pvals = 2.0 * stats.distributions.norm.sf(np.abs(scores))
                        yield group_index, scores, pvals

                _wilcoxon_sscm._sscm_wrapped = True  # type: ignore[attr-defined]
                _mark_owned(_wilcoxon_sscm)
                _RankGenes.wilcoxon = _wilcoxon_sscm  # type: ignore[method-assign]
        except Exception as exc:
            _warn_hook_failure("scanpy.tl.rank_genes_groups", exc)

    _REGISTERED.add("scanpy")
    return True


def _adjust_pvalues(pvals: np.ndarray, method: str | None) -> np.ndarray:
    """Multiple-testing adjustment matching Squidpy (`fdr_bh`, `bonferroni`, etc.)."""
    if method is None:
        return pvals
    out = np.full_like(pvals, np.nan, dtype=np.float64)
    valid = np.isfinite(pvals)
    m = int(np.sum(valid))
    if m == 0:
        return out
    pv = pvals[valid]
    try:
        from statsmodels.stats.multitest import multipletests

        _, p_adj, _, _ = multipletests(pv, alpha=0.05, method=method)
        out[valid] = p_adj
        return out
    except ImportError:
        pass

    if method == "fdr_bh":
        order = np.argsort(pv)
        ranked = pv[order] * (float(m) / np.arange(1, m + 1, dtype=np.float64))
        ranked = np.minimum.accumulate(ranked[::-1])[::-1]
        adj = np.empty_like(pv)
        adj[order] = np.clip(ranked, 0.0, 1.0)
        out[valid] = adj
        return out
    if method == "bonferroni":
        out[valid] = np.clip(pv * float(m), 0.0, 1.0)
        return out
    raise ValueError(f"Unsupported corr_method={method!r} without statsmodels installed")


def _moran_normality_variance(w_csr: sp.csr_matrix, n: int) -> float:
    """Exact Cliff & Ord analytic normality variance `Var_N(I)` matching Squidpy `_analytic_pval`."""
    if n <= 2 or w_csr.nnz == 0:
        return float("nan")
    s0 = float(np.sum(w_csr.data, dtype=np.float64))
    if s0 == 0.0:
        return float("nan")
    w_sum_sym = w_csr + w_csr.T
    s1 = 0.5 * float(np.sum(w_sum_sym.data.astype(np.float64) ** 2))
    r_sum = np.asarray(w_csr.sum(axis=1), dtype=np.float64).ravel()
    c_sum = np.asarray(w_csr.sum(axis=0), dtype=np.float64).ravel()
    s2 = float(np.sum((r_sum + c_sum) ** 2))
    s0_sq = s0 * s0
    e_i = -1.0 / float(n - 1)
    v_num = float(n * n) * s1 - float(n) * s2 + 3.0 * s0_sq
    v_den = float(n * n - 1) * s0_sq
    return max(0.0, (v_num / v_den) - (e_i * e_i))


def register_squidpy() -> bool:
    """Register `SSCMMatrix` spatial autocorrelation dispatch with `squidpy` (`squidpy.gr.spatial_autocorr`).

    Safe no-op returning `False` when `squidpy` is not installed.
    """
    if "squidpy" in _REGISTERED:
        return True
    if not find_spec("squidpy"):
        return False

    try:
        import squidpy as _sq
        import squidpy.gr as _sq_gr
    except ImportError:
        return False

    _check_version_band("squidpy", _sq)

    orig_autocorr = getattr(_sq_gr, "spatial_autocorr", None)
    if orig_autocorr is None:
        return False
    try:
        import squidpy._compat as _sq_compat

        has_native_sscm = getattr(_sq_compat, "SSCMMatrix", None) is SSCMMatrix
    except ImportError:
        has_native_sscm = False
    if has_native_sscm or _has_native_dispatch(orig_autocorr) or getattr(orig_autocorr, "_sscm_wrapped", False):
        _REGISTERED.add("squidpy")
        return True

    @wraps(orig_autocorr)
    def _spatial_autocorr_sscm(
        adata,
        connectivity_key: str = "spatial_connectivities",
        genes=None,
        mode: str = "moran",
        transformation: bool = True,
        n_perms: int | None = None,
        two_tailed: bool = False,
        corr_method: str | None = "fdr_bh",
        attr: str = "X",
        layer: str | None = None,
        use_raw: bool = False,
        copy: bool = False,
        **kwargs,
    ):
        src_ad = adata.raw if (use_raw and adata.raw is not None) else adata
        mat = src_ad.X if (use_raw or layer is None) else adata.layers[layer] if attr == "X" else None
        if attr != "X" or not isinstance(mat, SSCMMatrix):
            return orig_autocorr(
                adata,
                connectivity_key=connectivity_key,
                genes=genes,
                mode=mode,
                transformation=transformation,
                n_perms=n_perms,
                two_tailed=two_tailed,
                corr_method=corr_method,
                attr=attr,
                layer=layer,
                use_raw=use_raw,
                copy=copy,
                **kwargs,
            )

        if connectivity_key not in adata.obsp:
            raise KeyError(f"Spatial connectivity key {connectivity_key!r} not found in adata.obsp")

        var_names = src_ad.var_names
        if genes is None:
            if "highly_variable" in src_ad.var:
                hvg_mask = np.asarray(src_ad.var["highly_variable"], dtype=np.bool_)
                gene_list = var_names[hvg_mask].tolist()
                x_sel = mat[:, hvg_mask]
            else:
                gene_list = var_names.tolist()
                x_sel = mat
        else:
            gene_arr = [genes] if isinstance(genes, str) else list(genes)
            col_idx = var_names.get_indexer(gene_arr)
            if np.any(col_idx < 0):
                missing = [gene_arr[i] for i in np.flatnonzero(col_idx < 0)]
                raise KeyError(f"Genes not found in var_names: {missing}")
            gene_list = [str(g) for g in gene_arr]
            x_sel = mat[:, col_idx]

        spatial_methods = _resolve_spatial_methods() if (mode == "moran" and n_perms is None) else None
        if spatial_methods is not None:
            import pandas as pd
            from scipy.stats import norm

            _sscm_morans_i, _prepare_spatial_graph = spatial_methods
            w_csr = _prepare_spatial_graph(
                adata.obsp[connectivity_key],
                x_sel.shape[0],
                row_normalize=bool(transformation),
            )
            scores = _sscm_morans_i(x_sel, w_csr, row_normalize=False)
            n_obs = x_sel.shape[0]
            e_i = -1.0 / float(n_obs - 1) if n_obs > 1 else np.nan
            var_norm = _moran_normality_variance(w_csr, n_obs)
            std_norm = np.sqrt(var_norm) if (np.isfinite(var_norm) and var_norm > 0.0) else np.nan

            with np.errstate(divide="ignore", invalid="ignore"):
                z_scores = (scores - e_i) / std_norm
            if two_tailed:
                pvals = 2.0 * norm.sf(np.abs(z_scores))
            else:
                pvals = np.where(z_scores >= 0.0, norm.sf(z_scores), norm.cdf(z_scores))

            df = pd.DataFrame(
                {"I": scores, "pval_norm": pvals, "var_norm": np.full(len(gene_list), var_norm, dtype=np.float64)},
                index=pd.Index(gene_list),
            )
            if corr_method is not None:
                df[f"pval_norm_{corr_method}"] = _adjust_pvalues(pvals, corr_method)
            df = df.sort_values(by=["I", "pval_norm"], ascending=[False, True])

            if copy:
                return df
            adata.uns["moranI"] = df
            return None

        # Fallback for Geary's C, explicit permutation mode, or missing sscm_methods
        from anndata import AnnData as _AnnData

        tmp_ad = _AnnData(
            X=x_sel.tocsr(),
            obs=adata.obs.copy(),
            var=src_ad.var.loc[gene_list].copy(),
            obsp={connectivity_key: adata.obsp[connectivity_key]},
        )
        res_df = orig_autocorr(
            tmp_ad,
            connectivity_key=connectivity_key,
            genes=gene_list,
            mode=mode,
            transformation=transformation,
            n_perms=n_perms,
            two_tailed=two_tailed,
            corr_method=corr_method,
            attr=attr,
            layer=None,
            use_raw=False,
            copy=True,
            **kwargs,
        )
        if copy:
            return res_df
        key_out = "moranI" if mode == "moran" else "gearyC"
        adata.uns[key_out] = res_df
        return None

    _spatial_autocorr_sscm._sscm_wrapped = True  # type: ignore[attr-defined]
    _mark_owned(_spatial_autocorr_sscm)
    _sq_gr.spatial_autocorr = _spatial_autocorr_sscm
    try:
        import squidpy.gr._autocorr as _sq_ac_mod

        if hasattr(_sq_ac_mod, "spatial_autocorr"):
            _sq_ac_mod.spatial_autocorr = _spatial_autocorr_sscm
    except Exception as exc:
        _warn_hook_failure("squidpy.gr._autocorr.spatial_autocorr", exc)

    _REGISTERED.add("squidpy")
    return True


def enable() -> dict[str, bool]:
    """Enable `sscm-scverse` runtime hooks and `IOSpec('sscm_matrix', '1.0.0')` across installed Scverse libraries."""
    _install_anndata_iospec_hook()
    status = {
        "fast_array_utils": register_fast_array_utils(),
        "anndata": register_anndata(),
        "scanpy": register_scanpy(),
    }
    if register_squidpy():
        status["squidpy"] = True
    return status


_install_anndata_iospec_hook()
