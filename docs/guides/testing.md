# Testing

CI (`.github/workflows/verify.yml`) runs tests with an 85% coverage floor, paper validation, renderer regressions, manuscript asset checks, and package build verification.

Run the local test checks with:

```bash
uv run --locked --python 3.13 --extra scientific --extra test pytest tests/ -q
uv run --locked --python 3.13 --extra scientific --extra test python -m unittest discover -s paper/validation -p test_validate_paper.py
```

Keep tests deterministic, offline, and based on real files or crafted temporary fixtures.
