#!/usr/bin/env bash
set -uo pipefail

ruff_status=0
uv run --locked --python 3.13 ruff check --fix python/refactor notebooks/ tests/ || ruff_status=$?
if ((ruff_status > 1)); then
    exit "$ruff_status"
fi

uv run --locked --python 3.13 blue python/refactor notebooks/ tests/
