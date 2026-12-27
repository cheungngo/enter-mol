.PHONY: install test test-opt lint verify verify-v02 api web report clean

install:
	python3 -m pip install -e ".[api,dev]"

test:
	python3 -m pytest

test-opt:
	python3 -O -m pytest

verify:
	python3 -m entermol.cli.main verify-ledger --strict
	python3 -m pytest
	python3 -O -m pytest

verify-v02:
	python3 -m entermol.cli.main verify-ledger --strict
	python3 -m entermol.cli.main registry validate
	python3 -m entermol.cli.main evidence audit --all
	python3 -m entermol.cli.main benchmark validate-manifests
	python3 -m entermol.cli.main license audit --all
	python3 -m pytest
	python3 -O -m pytest
	python3 -m entermol.cli.main report --period "2025-2026" --format html --output reports/observatory-2026.html

api:
	uvicorn entermol.api.main:app --reload --host 0.0.0.0 --port 8000

web:
	pnpm --filter @entermol/web dev

report:
	python3 -m entermol.cli.main report --period "2025-2026"

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache build dist *.egg-info reports
