.PHONY: install run-all update-batch test serve

PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest

install:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -e ".[dev]"

run-all:
	$(PYTHON) -m ngindex run-all --max-hotspots 90 --pixel-size 20

update-batch:
	$(PYTHON) -m ngindex update-batch --batch-size 15

test:
	$(PYTEST) -v

serve:
	$(PYTHON) -m uvicorn ngindex.api.server:app --host 0.0.0.0 --port 8765
