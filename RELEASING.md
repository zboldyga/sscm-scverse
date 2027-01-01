# Versioning & Release Process (`sscm-scverse`)

Internal release checklist for `sscm-scverse`.

## 1. Version Locations

Update both locations together on every release `<X.Y.Z>`:

- `pyproject.toml` → `version = "<X.Y.Z>"` (and check `sscm>=...` dependency floor if a newer `sscm` release is required)
- `src/sscm_scverse/__init__.py` → `__version__ = "<X.Y.Z>"`

*(Do not alter `"1.0.0"` in `IOSpec("sscm_matrix", "1.0.0")` inside `_bridge.py`; that string identifies the wire container specification version, not the Python package version.)*

## 2. Verification & Build

`sscm-scverse` is pure Python and builds a single universal wheel (`py3-none-any.whl`) plus source distribution (`.tar.gz`):

```bash
pytest -q tests
python -m pip install --upgrade build twine
python -m build
twine check dist/*
```

## 3. Publishing to PyPI & GitHub

1. **Publish `sscm` first:** Ensure the required `sscm` version is already live on [pypi.org](https://pypi.org).
2. **Configure Trusted Publishing on PyPI** (<https://pypi.org/manage/account/publishing/>):
   - PyPI Project Name: `sscm-scverse`
   - Owner: `zboldyga`
   - Repository: `sscm-scverse`
   - Workflow filename: `release.yml`
   - Environment name: `pypi`
3. **Dry-run (optional):** Trigger `.github/workflows/release.yml` via **Actions → Run workflow** (`workflow_dispatch`).
4. **Tag and publish the GitHub Release** (triggers `release.yml` to publish to PyPI):
   ```bash
   git tag -a v0.1.0 -m "sscm-scverse v0.1.0"
   git push origin v0.1.0
   ```
