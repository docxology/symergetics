# Verification — symergetics

Run these checks from a clean checkout:

```bash
uv run --locked --python 3.13 --extra scientific --extra test pytest tests/ -q
uv run --locked --python 3.13 --extra scientific --extra test python -m unittest discover -s paper/validation -p test_validate_paper.py
```

| Surface | Verified by |
| --- | --- |
| Tests | CI (`.github/workflows/verify.yml`) runs tests with an 85% coverage floor, paper validation, renderer regressions, manuscript asset checks, and package build verification. |
| Repository standard | `scripts/check_compliance.py --root .` from the docxology public repository standard tooling |
| Manuscript sources | every section listed in `docs/manuscript/config.yaml` exists, is non-empty, and contains no unresolved placeholders |
| Versioning | version `1.4.0` is aligned across `pyproject.toml`, `CITATION.cff`, `CHANGELOG.md`, and package metadata where present |

## Expected results

All commands above pass from a clean checkout. Record exact command output when
changing results, figures, or manuscript claims.
