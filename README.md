# `sscm-scverse`

Runtime dispatch and HDF5/Zarr `IOSpec` integration connecting [`sscm`](https://github.com/zboldyga/sscm) (`SSCMMatrix`) with `anndata`, `fast-array-utils`, `scanpy`, and `squidpy`. See the main [`sscm` repository](https://github.com/zboldyga/sscm) for an overview of the SSCM format and compute engine.

## Installation & Usage

```bash
pip install "sscm[io]" "sscm-scverse[scverse]"
```

```python
import anndata as ad
import scanpy as sc
import sscm
import sscm_scverse

sscm_scverse.enable()

# Load raw integer counts into an SSCM-backed AnnData
adata = sscm.read("raw_counts.h5ad")
adata.layers["counts"] = adata.X

sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000)
sc.pp.scale(adata, zero_center=True)
sc.pp.pca(adata, n_comps=30)

adata.write_h5ad("atlas_sscm.h5ad")
reloaded = ad.read_h5ad("atlas_sscm.h5ad")
```

## API Documentation

See the [`sscm-scverse` API & Dispatch Reference](https://github.com/zboldyga/sscm-scverse/blob/main/docs/api.md) for all registration functions (`enable`, `register_anndata`, `register_fast_array_utils`, `register_scanpy`, `register_squidpy`), accelerated `Scanpy` / `Squidpy` operations, and tested version bands.

## Contributions and Feedback

This project does not accept external code contributions or pull requests. Feedback, questions, bug reports, and critique from the scientific community are nonetheless deeply valued and appreciated; opening a [GitHub Issue](https://github.com/zboldyga/sscm-scverse/issues) is the best way to ask questions or start a conversation.

## License

Distributed under the [BSD 3-Clause License](https://github.com/zboldyga/sscm-scverse/blob/main/LICENSE).
