.PHONY: verify test test-opt trace invariance

verify:
	python3 -m entermol.cli.main verify-ledger --strict

test:
	python3 -m pytest

test-opt:
	python3 -O -m pytest

trace:
	python3 -m entermol.cli.main trace

invariance:
	python3 -m entermol.cli.main invariance audit --contract registry/invariance.yaml
