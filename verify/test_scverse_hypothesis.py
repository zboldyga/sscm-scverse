"""Standalone Hypothesis property-based verification suite for `sscm-scverse` (AnnData `h5ad`/`zarr` IOSpec & Scanpy dispatch)."""

from __future__ import annotations

from pathlib import Path
import tempfile

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

hypothesis = pytest.importorskip("hypothesis")
from hypothesis import given, settings  # noqa: E402
from hypothesis import strategies as st  # noqa: E402

import sscm  # noqa: E402
import sscm_scverse  # noqa: E402


@settings(max_examples=30, deadline=None)
@given(
    n_rows=st.integers(min_value=5, max_value=64),
    n_cols=st.integers(min_value=3, max_value=32),
    fmt=st.sampled_from(["h5ad", "zarr"]),
    seed=st.integers(min_value=0, max_value=10000),
)
def test_scverse_anndata_roundtrip_hypothesis(n_rows: int, n_cols: int, fmt: str, seed: int) -> None:
    sscm_scverse.enable()
    rng = np.random.default_rng(seed)
    raw = (rng.random((n_rows, n_cols)) < 0.25).astype(np.uint32) * rng.integers(1, 15, size=(n_rows, n_cols), dtype=np.uint32)
    mat = sscm.SSCMMatrix(sp.csr_matrix(raw), tile_height=4)
    ora = mat.toarray()

    adata = ad.AnnData(X=mat)
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / f"case.{fmt}"
        if fmt == "h5ad":
            adata.write_h5ad(out)
            reloaded = ad.read_h5ad(out)
        else:
            adata.write_zarr(out)
            reloaded = ad.read_zarr(out)
        assert isinstance(reloaded.X, sscm.SSCMMatrix)
        np.testing.assert_allclose(reloaded.X.toarray(), ora, rtol=0.0, atol=0.0)
        sub = reloaded[::2, ::-1]
        np.testing.assert_allclose(np.asarray(sub.X.toarray()), ora[::2, ::-1], rtol=0.0, atol=0.0)
