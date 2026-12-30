# Testing

The [package workflow](../../.github/workflows/verify.yml) defines an 85%
coverage floor, paper validation, renderer regressions, manuscript asset checks
and package build verification. Consult [verification](../verification.md) for
hosted availability and the full local checks.

Run the local test checks with:

```bash
uv run --locked --python 3.13 --extra scientific --extra test pytest tests/ -q
uv run --locked --python 3.13 --extra scientific --extra test python -m unittest discover -s paper/validation -p test_validate_paper.py
```

Keep tests deterministic, offline, and based on real files or crafted temporary fixtures.
