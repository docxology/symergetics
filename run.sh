#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
uv run --locked --python 3.13 --extra scientific --extra test pytest tests/ -q
uv run --locked --python 3.13 --extra scientific --extra test python -m unittest discover -s paper/validation -p test_validate_paper.py
