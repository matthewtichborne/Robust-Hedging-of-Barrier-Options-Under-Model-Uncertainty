.PHONY: test lint typecheck validate-gbm validate-phase-one validate-phase-two validate-heston validate-bates validate-regime validate-minimum-variance validate-nominal-neural validate-robust-neural run-development-study reproduce-smoke paper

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

validate-phase-two:
	.venv/bin/robust-hedging validate-phase-two --paths 30000 --max-steps 252 --seed 20260902

validate-heston:
	.venv/bin/robust-hedging validate-heston --paths 30000 --max-steps 252 --seed 20260903

validate-bates:
	.venv/bin/robust-hedging validate-bates --paths 30000 --steps 63 --seed 20260904

validate-regime:
	.venv/bin/robust-hedging validate-regime --paths 30000 --steps 63 --seed 20260905

validate-minimum-variance:
	.venv/bin/robust-hedging validate-minimum-variance --training-paths 20000 --selection-paths 10000 --evaluation-paths 20000 --steps 63

validate-nominal-neural:
	.venv/bin/robust-hedging validate-nominal-neural --training-paths 2048 --evaluation-paths 5000 --steps 21 --updates 120

validate-robust-neural:
	.venv/bin/robust-hedging validate-robust-neural --evaluation-paths 5000 --steps 21 --updates 120

run-development-study:
	.venv/bin/robust-hedging run-development-study --training-paths-per-environment 256 --minibatch-per-environment 64 --evaluation-paths 2000

reproduce-smoke:
	./scripts/reproduce.sh

paper:
	.venv/bin/robust-hedging build-report
