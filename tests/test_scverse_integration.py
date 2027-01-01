from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import sscm
import sscm_scverse

fau = pytest.importorskip("fast_array_utils")
ad = pytest.importorskip("anndata")
sc = pytest.importorskip("scanpy")


def test_enable_idempotent() -> None:
    assert not hasattr(sscm_scverse, "register_all")
    status1 = sscm_scverse.enable()
    status2 = sscm_scverse.enable()
    assert status1 == {"fast_array_utils": True, "anndata": True, "scanpy": True}
    assert status2 == status1


def test_end_to_end_scverse_workflow(tmp_path: Path) -> None:
    sscm_scverse.enable()
    rng = np.random.default_rng(77)
    rates = np.full((120, 64), 0.3, dtype=np.float64)
    rates[:40, :16] = 6.0
    rates[40:80, 16:32] = 7.0
    rates[80:, 32:48] = 8.0
    counts = rng.poisson(rates).astype(np.int32)

    csr = sp.csr_matrix(counts, dtype=np.float32)
    raw_mat = sscm.SSCMMatrix(csr)
    mat = raw_mat.astype(np.float32)

    obs = pd.DataFrame(
        {"cluster": pd.Categorical(["c0"] * 40 + ["c1"] * 40 + ["c2"] * 40)},
        index=[f"cell_{i}" for i in range(120)],
    )
    var = pd.DataFrame(index=[f"gene_{j}" for j in range(64)])

    adata = ad.AnnData(X=mat, obs=obs.copy(), var=var.copy(), layers={"counts": raw_mat})
    adata_ref = ad.AnnData(X=csr.copy(), obs=obs.copy(), var=var.copy(), layers={"counts": csr.astype(np.uint32)})

    # fast-array-utils stats
    m_sscm, v_sscm = fau.stats.mean_var(adata.X, axis=0, correction=1)
    m_ref, v_ref = fau.stats.mean_var(adata_ref.X, axis=0, correction=1)
    np.testing.assert_allclose(m_sscm, m_ref, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(v_sscm, v_ref, rtol=1e-6, atol=1e-7)

    # Scanpy pipeline under tight decode_limit (never materializes full CSR/dense!)
    with sscm.decode_limit(8192):
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        sc.pp.highly_variable_genes(adata, n_top_genes=32)
        sc.tl.rank_genes_groups(adata, "cluster", method="wilcoxon", tie_correct=True)
        sc.pp.scale(adata, zero_center=True)
        assert isinstance(adata.X, sscm.SSCMMatrix)
        assert adata.X.has_offset
        assert adata.X.store is adata.layers["counts"].store
        sc.pp.pca(adata, n_comps=4, svd_solver="covariance_eigh")

    sc.pp.normalize_total(adata_ref, target_sum=1e4)
    sc.pp.log1p(adata_ref)
    sc.pp.highly_variable_genes(adata_ref, n_top_genes=32)
    sc.tl.rank_genes_groups(adata_ref, "cluster", method="wilcoxon", tie_correct=True)
    with pytest.warns(UserWarning):
        sc.pp.scale(adata_ref, zero_center=True)
    sc.pp.pca(adata_ref, n_comps=4, svd_solver="covariance_eigh")

    np.testing.assert_array_equal(
        adata.var["highly_variable"].to_numpy(),
        adata_ref.var["highly_variable"].to_numpy(),
    )
    np.testing.assert_allclose(
        adata.uns["pca"]["variance"], adata_ref.uns["pca"]["variance"], rtol=1e-4, atol=1e-5
    )

    # Round-trip to .h5ad and .zarr
    h5 = tmp_path / "pipeline.h5ad"
    zr = tmp_path / "pipeline.zarr"
    adata.write_h5ad(h5)
    adata.write_zarr(zr)

    rt_h5 = ad.read_h5ad(h5)
    rt_zr = ad.read_zarr(zr)
    assert isinstance(rt_h5.X, sscm.SSCMMatrix)
    assert isinstance(rt_zr.X, sscm.SSCMMatrix)
    np.testing.assert_allclose(rt_h5.X.toarray(), adata_ref.X, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(rt_zr.X.toarray(), adata_ref.X, rtol=1e-5, atol=1e-5)
