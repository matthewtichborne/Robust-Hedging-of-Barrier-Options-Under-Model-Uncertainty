.PHONY: test lint typecheck validate-gbm validate-phase-one reproduce-smoke

test:
	.venv/bin/python -m pytest

lint:
	.venv/bin/python -m ruff check .
	.venv/bin/python -m ruff format --check .

typecheck:
	.venv/bin/python -m mypy src

validate-gbm:
	.venv/bin/robust-hedging validate-gbm --paths 100000 --steps 21 --seed 20260827

validate-phase-one:
	.venv/bin/robust-hedging validate-phase-one --paths 30000 --max-steps 126 --seed 20260828

reproduce-smoke:
	./scripts/reproduce.sh
