"""Unit tests for `sscm_scverse` runtime bridge, version-band warnings, native-support no-op guards,
negative `clip` preservation, and `adata.layers['counts'] = adata.X` slot isolation.
"""

from __future__ import annotations

import ast
import os
import types
import warnings
from functools import singledispatch
from pathlib import Path

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")

import numpy as np
import pytest
import scipy.sparse as sp

import sscm
import sscm_scverse
from sscm_scverse._bridge import (
    _HOOK_FAILURES,
    _WARNED_HOOKS,
    _WARNED_VERSIONS,
    _check_version_band,
    _has_native_dispatch,
    _warn_hook_failure,
)


def test_exports_and_zero_private_sscm_accesses_ast() -> None:
    """Ensure `sscm_scverse` exports only public API symbols and contains zero private `sscm._*` accesses."""
    assert sscm_scverse.__all__ == [
        "TESTED_VERSION_BANDS",
        "__version__",
        "enable",
        "register_anndata",
        "register_fast_array_utils",
        "register_scanpy",
        "register_squidpy",
    ]
    for name in vars(sscm_scverse):
        if name.startswith("_") and not (name.startswith("__") and name.endswith("__")):
            assert name == "_bridge", f"Unexpected private binding {name!r} on top-level sscm_scverse"

    pkg_dir = Path(sscm_scverse.__file__).resolve().parent
    forbidden_attrs = {
        "_T",
        "_pipe",
        "_multi",
        "_store",
        "_row_idx",
        "_col_idx",
        "_slice_rect",
        "_assign_from",
        "_core_view",
        "_tile_grouped_col_slabs",
        "_ops_guarantee_nonneg_finite",
        "_vec_all_finite",
        "_prepare_spatial_graph",
    }
    for py_file in pkg_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("sscm._"), (
                    f"Forbidden private sscm module import {node.module} in {py_file.name}"
                )
            elif isinstance(node, ast.Attribute):
                assert node.attr not in forbidden_attrs, (
                    f"Forbidden private attribute access .{node.attr} in {py_file.name}"
                )


def test_version_band_one_time_runtime_warning() -> None:
    saved = set(_WARNED_VERSIONS)
    try:
        _WARNED_VERSIONS.clear()
        fake_ad = types.ModuleType("anndata")
        fake_ad.__version__ = "0.99.0"  # type: ignore[attr-defined]
        fake_ad.__file__ = "/fake/anndata/__init__.py"

        with pytest.warns(RuntimeWarning, match="newer than the tested version band"):
            _check_version_band("anndata", fake_ad)

        # Second call for the same version must NOT re-emit the warning
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            _check_version_band("anndata", fake_ad)
        assert len(rec) == 0

        # Within-band version emits zero warnings
        in_band_sc = types.ModuleType("scanpy")
        in_band_sc.__version__ = "1.11.2"  # type: ignore[attr-defined]
        in_band_sc.__file__ = "/fake/scanpy/__init__.py"
        with warnings.catch_warnings(record=True) as rec2:
            warnings.simplefilter("always")
            _check_version_band("scanpy", in_band_sc)
        assert len(rec2) == 0
    finally:
        _WARNED_VERSIONS.clear()
        _WARNED_VERSIONS.update(saved)


def test_hook_failure_emits_one_time_runtime_warning_and_live_hooks_are_clean() -> None:
    """Ensure sub-hook binding errors emit a one-time `RuntimeWarning`, and verify live Scverse hooks bound cleanly."""
    pytest.importorskip("anndata")
    pytest.importorskip("fast_array_utils")
    pytest.importorskip("scanpy")

    with warnings.catch_warnings(record=True) as live_warns:
        warnings.simplefilter("always", RuntimeWarning)
        status = sscm_scverse.enable()
        _check_version_band("anndata")
        _check_version_band("fast_array_utils")
        _check_version_band("scanpy")

    assert status["anndata"] is True
    assert status["fast_array_utils"] is True
    assert status["scanpy"] is True
    assert _HOOK_FAILURES == {}, f"Unexpected sub-hook registration failures: {_HOOK_FAILURES}"
    runtime_msgs = [str(w.message) for w in live_warns if issubclass(w.category, RuntimeWarning)]
    assert runtime_msgs == [], f"Unexpected RuntimeWarnings on installed Scverse stack: {runtime_msgs}"

    saved_hooks = set(_WARNED_HOOKS)
    saved_failures = dict(_HOOK_FAILURES)
    try:
        with pytest.warns(RuntimeWarning, match=r"failed to bind sub-hook 'synthetic\.hook'"):
            _warn_hook_failure("synthetic.hook", AttributeError("missing_symbol"))
        assert _HOOK_FAILURES["synthetic.hook"] == "AttributeError: missing_symbol"

        with warnings.catch_warnings(record=True) as repeat_warns:
            warnings.simplefilter("always")
            _warn_hook_failure("synthetic.hook", AttributeError("missing_symbol"))
        assert len(repeat_warns) == 0
    finally:
        _WARNED_HOOKS.clear()
        _WARNED_HOOKS.update(saved_hooks)
        _HOOK_FAILURES.clear()
        _HOOK_FAILURES.update(saved_failures)


def test_native_upstream_dispatch_is_noop() -> None:
    @singledispatch
    def upstream_op(x):
        return ("default", x)

    def native_upstream_sscm_handler(x):
        return ("upstream_native", x)

    native_upstream_sscm_handler.__module__ = "anndata._core.views"
    upstream_op.register(sscm.SSCMMatrix)(native_upstream_sscm_handler)

    assert _has_native_dispatch(upstream_op) is True


def test_clip_preserves_negative_scaled_entries_and_layers_aliasing() -> None:
    ad = pytest.importorskip("anndata")
    sc = pytest.importorskip("scanpy")
    sscm_scverse.enable()

    counts = np.array([[0, 2, 10], [4, 0, 1], [1, 5, 0]], dtype=np.int32)
    mat = sscm.SSCMMatrix(sp.csr_matrix(counts), dtype=np.float32)

    # 1. Negative scaled entries with `zero_center=False` must NOT be clamped to 0.0!
    neg_mat = mat * np.array([-1.0, 2.0, -3.0], dtype=np.float32)[None, :]
    from scanpy.preprocessing._scale import clip as sc_clip

    clipped = sc_clip(neg_mat, max_value=3.0, zero_center=False)
    expected = np.clip(neg_mat.toarray(), -np.inf, 3.0)
    np.testing.assert_allclose(clipped.toarray(), expected, rtol=1e-6, atol=1e-6)
    assert float(clipped.toarray()[0, 2]) == pytest.approx(-30.0)

    # 2. `adata.layers["counts"] = adata.X` followed by normalize_total & log1p leaves `layers["counts"]` untouched!
    adata = ad.AnnData(X=sscm.SSCMMatrix(sp.csr_matrix(counts), dtype=np.float32))
    adata.layers["counts"] = adata.X
    assert adata.layers["counts"] is not adata.X
    assert adata.layers["counts"].store is adata.X.store

    sc.pp.normalize_total(adata, target_sum=100.0)
    sc.pp.log1p(adata)

    assert adata.layers["counts"].store is adata.X.store
    np.testing.assert_array_equal(adata.layers["counts"].toarray(), counts.astype(np.float32))
    assert not np.allclose(adata.X.toarray(), counts.astype(np.float32))


def test_scanpy_wilcoxon_fallback_when_sscm_methods_uninstalled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `sc.tl.rank_genes_groups(..., method='wilcoxon')` falls back cleanly when `sscm-methods` is uninstalled."""
    import sys

    ad = pytest.importorskip("anndata")
    pd = pytest.importorskip("pandas")
    sc = pytest.importorskip("scanpy")
    sscm_scverse.enable()

    rng = np.random.default_rng(202612)
    n_obs, n_var = 90, 24
    counts = rng.poisson(1.4, size=(n_obs, n_var)).astype(np.int32)
    counts[:30, :4] += 6
    counts[30:60, 4:8] += 5
    csr = sp.csr_matrix(counts, dtype=np.float32)
    obs = pd.DataFrame(
        {"grp": pd.Categorical(["g0"] * 30 + ["g1"] * 30 + ["g2"] * 30)},
        index=[f"cell_{i}" for i in range(n_obs)],
    )
    var = pd.DataFrame(index=[f"gene_{j}" for j in range(n_var)])

    adata_sscm = ad.AnnData(X=sscm.SSCMMatrix(csr, dtype=np.float32), obs=obs.copy(), var=var.copy())
    sc.pp.normalize_total(adata_sscm, target_sum=1e4)
    sc.pp.log1p(adata_sscm)
    adata_csr = ad.AnnData(X=adata_sscm.X.tocsr(), obs=obs.copy(), var=var.copy())

    monkeypatch.setitem(sys.modules, "sscm_methods", None)

    for reference in ("rest", "g0"):
        for tie_correct in (True, False):
            ad_ref = adata_csr.copy()
            ad_got = adata_sscm.copy()
            assert isinstance(ad_got.X, sscm.SSCMMatrix)
            sc.tl.rank_genes_groups(
                ad_ref, groupby="grp", reference=reference, method="wilcoxon", tie_correct=tie_correct
            )
            sc.tl.rank_genes_groups(
                ad_got, groupby="grp", reference=reference, method="wilcoxon", tie_correct=tie_correct
            )
            assert isinstance(ad_got.X, sscm.SSCMMatrix)
            groups = ["g0", "g1", "g2"] if reference == "rest" else ["g1", "g2"]
            for g in groups:
                np.testing.assert_allclose(
                    ad_got.uns["rank_genes_groups"]["scores"][g],
                    ad_ref.uns["rank_genes_groups"]["scores"][g],
                    rtol=1e-12,
                    atol=1e-12,
                )
                np.testing.assert_allclose(
                    ad_got.uns["rank_genes_groups"]["pvals"][g],
                    ad_ref.uns["rank_genes_groups"]["pvals"][g],
                    rtol=1e-12,
                    atol=1e-12,
                )

