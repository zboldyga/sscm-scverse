# `sscm-scverse` API & Dispatch Reference

Complete reference for `sscm_scverse` (`v0.1.0`), connecting [`sscm`](https://github.com/zboldyga/sscm) (`SSCMMatrix`) with `anndata`, `fast-array-utils`, `scanpy`, and `squidpy`.

---

## Public Registration Functions

### `sscm_scverse.enable() -> dict[str, bool]`

Register all available `SSCMMatrix` `@singledispatch` handlers, slot-isolation hooks, and `IOSpec("sscm_matrix", "1.0.0")` persistence readers/writers across installed `scverse` libraries.

- **Idempotent:** Safe to call multiple times; returns a dictionary mapping each probed library (`"fast_array_utils"`, `"anndata"`, `"scanpy"`, and `"squidpy"` when installed) to `True` if registered.
- **Import-order resilience:** Importing `sscm_scverse` before `anndata` also installs a lightweight import hook so `ad.read_h5ad` and `ad.read_zarr` recognize `IOSpec("sscm_matrix", "1.0.0")` automatically.
- **Upstream deference:** Any dispatch point where an upstream `scverse` release already registers native `SSCMMatrix` support becomes a no-op so upstream implementations take precedence.

---

### `sscm_scverse.register_anndata() -> bool`

Register `anndata` integration hooks only (`True` if `anndata` is installed and registered, else `False`):

- **HDF5 & Zarr `IOSpec("sscm_matrix", "1.0.0")`:** Enables `adata.write_h5ad(...)`, `adata.write_zarr(...)`, `ad.read_h5ad(...)`, and `ad.read_zarr(...)` to persist and reload `SSCMMatrix` stores and lazy transformation pipelines directly, deduplicating shared `Store` buffers across `adata.X` and `adata.layers`.
- **2D View Slicing & Compaction:** Registers zero-copy `adata[obs_idx, var_idx]` view indexing on `SSCMMatrix` and compacts sliced views into self-owned `Store`s on `.copy()` without CSR intermediates.
- **Layer Aliasing Isolation:** Ensures assigning `adata.layers["counts"] = adata.X` followed by in-place preprocessing on `adata.X` leaves `adata.layers["counts"]` untouched while continuing to share the same underlying `sscm.Store`.

---

### `sscm_scverse.register_fast_array_utils() -> bool`

Register `SSCMMatrix` with `fast_array_utils.stats` and `fast_array_utils.conv` (`mean_var`, `sum`, `min`, `max`, `is_constant`, elementwise powers, and `to_dense`). Returns `True` if `fast-array-utils` is installed.

---

### `sscm_scverse.register_scanpy() -> bool`

Register `SSCMMatrix` with `scanpy` preprocessing, aggregation, differential expression, and spatial metrics (`True` if `scanpy` is installed):

| Scanpy Function | Behavior on `SSCMMatrix` |
|---|---|
| `sc.pp.calculate_qc_metrics` | Computes cell/gene totals, `nnz`, and top-segment proportions directly on compressed tiles without materializing CSR. |
| `sc.pp.normalize_total` | Appends per-cell library-size scale factors lazily (`0 B` new count storage). |
| `sc.pp.log1p` | Appends lazy `log1p` (including optional `base=`) to the `SSCMMatrix` pipeline. |
| `sc.pp.highly_variable_genes` | Evaluates exact moments (`seurat`, `cell_ranger`, and clipped `seurat_v3` `group_reduce`) directly on compressed tiles. |
| `sc.pp.scale` | With `zero_center=True`, attaches an algebraic `LowRankOffset` instead of densifying `N x G`; with `zero_center=False`, scales columns lazily (and clips lazily when `max_value` is set). |
| `sc.pp.pca` / `sc.tl.pca` | Dispatches centered and uncentered PCA over compressed tiles and structured offsets without dense materialization. |
| `sc.get.aggregate` | Evaluates grouped `sum`, `mean`, `var`, and `count_nonzero` via single-pass `SSCMMatrix.group_reduce`. |
| `sc.tl.rank_genes_groups(..., method="wilcoxon")` | Delegates to `sscm_methods.wilcoxon` when `sscm-methods` is installed, or streams compressed slabs cleanly when `sscm-methods` is absent. |
| `sc.metrics.morans_i` | Delegates to `sscm_methods.morans_i` when `sscm-methods` is installed. |

---

### `sscm_scverse.register_squidpy() -> bool`

Register `SSCMMatrix` dispatch for `squidpy.gr.spatial_autocorr` (`mode="moran"` and `mode="geary"` when `squidpy` and `sscm-methods` are installed). Returns `True` if `squidpy` is installed.

---

## Constants

### `sscm_scverse.TESTED_VERSION_BANDS`

Read-only dictionary mapping `"anndata"`, `"fast_array_utils"`, `"scanpy"`, and `"squidpy"` to tested `(min_inclusive, max_exclusive)` `(major, minor)` version tuples:

- `anndata`: `0.11 <= version < 0.14`
- `fast-array-utils`: `1.2 <= version < 2.0`
- `scanpy`: `1.10 <= version < 1.14`
- `squidpy`: `1.4 <= version < 2.0`

When a newer untested minor/major version is detected, `sscm_scverse` emits a one-time `RuntimeWarning` and attempts registration gracefully.

---

## Usage Examples

### End-to-End `Scanpy` Pipeline Without CSR/Dense Inflation

```python
import anndata as ad
import scanpy as sc
import sscm
import sscm_scverse

sscm_scverse.enable()

# Convert a raw-count .h5ad on read (or pass an AnnData whose .X is an SSCMMatrix)
adata = sscm.read("raw_counts.h5ad")
adata.layers["counts"] = adata.X

sc.pp.calculate_qc_metrics(adata, inplace=True)
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.pp.highly_variable_genes(adata, n_top_genes=2000)
sc.pp.scale(adata, zero_center=True)
sc.pp.pca(adata, n_comps=30)

# Raw counts and centered/scaled X still share the same compressed Store
assert adata.X.store is adata.layers["counts"].store

adata.write_h5ad("processed_sscm.h5ad")
reloaded = ad.read_h5ad("processed_sscm.h5ad")
```

### Converting a Downloaded `.h5ad` Whose `.X` Is Already Float-Normalized

SSCM stores non-negative integer counts and derives floating-point transformations lazily. When working with a public `.h5ad` where `adata.X` already contains fractional floats and raw integer counts reside in `layers["counts"]`, build the `SSCMMatrix` from the raw count layer:

```python
import anndata as ad
import sscm
import sscm_scverse

sscm_scverse.enable()

adata = ad.read_h5ad("public_dataset.h5ad")
adata.X = sscm.SSCMMatrix(adata.layers["counts"])
adata.layers["counts"] = adata.X
```
