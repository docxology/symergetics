# Getting started

Python implementation of Buckminster Fuller's Synergetics: exact rational arithmetic, quadray/IVM coordinates, polyhedra, number-pattern experiments, and multi-backend visualization.

## Install and run local checks

```bash
uv sync --locked --python 3.13 --extra scientific --extra test
```

## Verification

```bash
uv run --locked --python 3.13 --extra scientific --extra test pytest tests/ -q
uv run --locked --python 3.13 --extra scientific --extra test python -m unittest discover -s paper/validation -p test_validate_paper.py
```

Inspect [../verification.md](../verification.md) for what each check proves and
[../repository-standard.md](../repository-standard.md) for the repository
contract. See [../README.md](../README.md) for the documentation front door.
