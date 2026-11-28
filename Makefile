PYTHON ?= .venv/bin/python

.PHONY: setup start test lint type-check pre-commit all test-backend test-frontend demo-a demo-b demo-c dev run-api run-ui verify

verify:
	FORGE_ENV=production $(PYTHON) scripts/verify.py

start:
	./start.sh

setup:
	$(PYTHON) -m pip install -e ".[dev]"
	cd web && npm install
	pre-commit install || true

test: test-backend test-frontend

test-backend:
	$(PYTHON) -m pytest tests/ -v --cov=src/forgeai --cov-report=term-missing

test-frontend:
	cd web && npm test

lint:
	$(PYTHON) -m ruff check src/ tests/
	$(PYTHON) -m ruff format --check src/ tests/
	cd web && npm run lint

type-check:
	$(PYTHON) -m mypy src/ --strict

demo-a:
	$(PYTHON) -m forgeai.cli.main build "HR policy assistant for employee leave and expenses" --docs demos/hr/ --auto --run-id demo_a_hr

demo-b:
	$(PYTHON) -m forgeai.cli.main build "Procurement agent for vessel spare parts with pricing and calculation" --docs demos/ship/ --auto --run-id demo_b_ship

demo-c:
	$(PYTHON) -m forgeai.cli.main build "Employee assistant that answers policy questions and refuses unsupported relocation allowance and legal dismissal advice." --docs demos/hostile/ --auto --run-id demo_c_hostile

dev:
	$(PYTHON) -m uvicorn forgeai.api.main:app --reload --port 8000 & cd web && npm run dev

run-api:
	$(PYTHON) -m uvicorn forgeai.api.main:app --reload --port 8000

run-ui:
	cd web && npm run dev

all: lint type-check test
