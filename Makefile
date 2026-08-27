.PHONY: test lint typecheck validate-gbm reproduce-smoke

test:
	.venv/bin/python -m pytest

lint:
	.venv/bin/python -m ruff check .
	.venv/bin/python -m ruff format --check .

typecheck:
	.venv/bin/python -m mypy src

validate-gbm:
	.venv/bin/robust-hedging validate-gbm --paths 100000 --steps 21 --seed 20260827

reproduce-smoke:
	./scripts/reproduce.sh
