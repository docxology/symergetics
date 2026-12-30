# Verification — symergetics

Run these checks locally from a clean checkout with uv and Python 3.13.
Record the revision and results of each check actually run.

The [package](../.github/workflows/verify.yml) and [suite](../.github/workflows/suite.yml)
workflows were reactivated on 2026-12-30 UTC. [Suite run 52699066149](https://github.com/docxology/symergetics/actions/runs/52699066149)
on `0c53d6c5fe8e` stopped before any suite checks because the runner lacked
`ffmpeg`. See [issue #46](https://github.com/docxology/symergetics/issues/46).
Check both workflow results and the full suite receipt for the exact revision
before reporting hosted verification.

```bash
export MPLBACKEND=Agg
proof=$(mktemp -d)
uv run --locked --python 3.13 --extra scientific --extra test python -m pytest tests/ -q
uv run --locked --python 3.13 --extra scientific --extra test python -m unittest discover -s paper/validation -p test_validate_paper.py
uv run --locked --python 3.13 --extra scientific --with reportlab --with markdown --with pyyaml --with pypdf python -m unittest discover -s paper/render -p test_renderer.py
uv run --locked --python 3.13 --extra scientific python paper/validation/validate_paper.py --paper-dir paper --output "$proof/validation.md"
uv run --locked --python 3.13 --extra scientific python paper/validation/check_images.py --paper-dir paper --output "$proof/images.md"
uv build --python 3.13 --wheel --sdist --out-dir "$proof/distributions"
```

The build creates distributions. For isolated installed-wheel checks, the
source rebuild, and the separate three-repository browser gate, follow
[complete suite verification](synergetics-suite.md#complete-suite-verification).
Keep the reports and distributions in `$proof` with the recorded results.

| Surface | Verified by |
| --- | --- |
| Tests | The full pytest command enforces the 85% package coverage floor. The other commands check paper validation, rendering, assets and packaging separately. |
| Repository standard | `scripts/check_compliance.py --root .` from the docxology public repository standard tooling |
| Manuscript sources | every section listed in `docs/manuscript/config.yaml` exists, is non-empty, and contains no unresolved placeholders |
| Versioning | development version `2026.12.29` is aligned across `pyproject.toml`, `CITATION.cff`, `CHANGELOG.md`, and package metadata where present |

## Expected results

Each required command must exit successfully. Record exact command output when
changing results, figures, or manuscript claims.
