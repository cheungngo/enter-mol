.PHONY: install test test-opt lint verify api web report clean

install:
	pip install -e ".[api,dev]"

test:
	python3 -m pytest

test-opt:
	python3 -O -m pytest

verify:
	python3 -m entermol.cli.main verify-ledger
	python3 -m pytest
	python3 -O -m pytest

api:
	uvicorn entermol.api.main:app --reload --host 0.0.0.0 --port 8000

web:
	pnpm --filter @entermol/web dev

report:
	python3 -m entermol.cli.main report --period "2025-2026"

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache build dist *.egg-info
