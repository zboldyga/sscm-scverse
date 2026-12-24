# `sscm-scverse`

Runtime `@singledispatch`, `IOSpec("sscm_matrix", "1.0.0")`, compaction, and spatial autocorrelation integration connecting `sscm.SSCMMatrix` with the Scverse ecosystem (`anndata`, `fast-array-utils`, `scanpy`, and `squidpy`):

```python
import sscm_scverse

sscm_scverse.enable()
```

- Automatically installs a one-shot `anndata` `IOSpec("sscm_matrix", "1.0.0")` import hook when `import sscm_scverse` runs before `import anndata`.
- Checks upstream package versions against tested version bands (`anndata` `0.11..<0.14`, `fast-array-utils` `1.2..<2.0`, `scanpy` `1.10..<1.14`, `squidpy` `1.4..<2.0`), emitting a one-time `RuntimeWarning` on newer untested majors/minors while attempting registration gracefully.
- Automatically becomes a benign no-op for any hook that an upstream package already registers natively for `SSCMMatrix` or `"sscm_matrix"`.
