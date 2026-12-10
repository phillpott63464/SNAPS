#!/usr/bin/env bash

uv run --locked --python 3.13 ruff check --fix python/refactor notebooks/ tests/
uv run --locked --python 3.13 blue python/refactor notebooks/ tests/
