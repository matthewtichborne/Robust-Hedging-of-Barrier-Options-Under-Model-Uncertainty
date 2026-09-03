#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"

.venv/bin/python -m pytest
.venv/bin/python -m ruff check .
.venv/bin/python -m ruff format --check .
.venv/bin/python -m mypy src
.venv/bin/robust-hedging validate-gbm \
  --paths 100000 \
  --steps 21 \
  --seed 20260827 \
  --maximum-standard-errors 4
.venv/bin/robust-hedging validate-phase-one \
  --paths 30000 \
  --max-steps 126 \
  --seed 20260828 \
  --maximum-standard-errors 4
.venv/bin/robust-hedging validate-phase-two \
  --paths 30000 \
  --max-steps 252 \
  --seed 20260902
.venv/bin/robust-hedging validate-heston \
  --paths 30000 \
  --max-steps 252 \
  --seed 20260903
.venv/bin/robust-hedging validate-bates \
  --paths 30000 \
  --steps 63 \
  --seed 20260904
.venv/bin/robust-hedging validate-regime \
  --paths 30000 \
  --steps 63 \
  --seed 20260905
.venv/bin/robust-hedging validate-minimum-variance \
  --training-paths 20000 \
  --selection-paths 10000 \
  --evaluation-paths 20000 \
  --steps 63
.venv/bin/robust-hedging validate-nominal-neural \
  --training-paths 2048 \
  --evaluation-paths 5000 \
  --steps 21 \
  --updates 120
.venv/bin/robust-hedging validate-robust-neural \
  --evaluation-paths 5000 \
  --steps 21 \
  --updates 120
.venv/bin/robust-hedging run-development-study \
  --training-paths-per-environment 256 \
  --minibatch-per-environment 64 \
  --evaluation-paths 2000
