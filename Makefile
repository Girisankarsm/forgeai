.PHONY: setup start test lint type-check pre-commit all test-backend test-frontend demo-a demo-b dev run-api run-ui

start:
	./start.sh

setup:
	pip install -e ".[dev]"
	cd web && npm install
	pre-commit install || true

test: test-backend test-frontend

test-backend:
	python -m pytest tests/ -v --cov=src/forgeai --cov-report=term-missing

test-frontend:
	cd web && npm test

lint:
	python -m ruff check src/ tests/
	python -m ruff format --check src/ tests/
	cd web && npm run lint || true

type-check:
	python -m mypy src/ --strict

demo-a:
	python -m forgeai.cli.main build --brief "HR policy assistant for employee leave and expenses" --docs demos/demo_a_hr/ --auto --output runs/demo_a

demo-b:
	python -m forgeai.cli.main build --brief "Procurement agent for vessel spare parts with pricing and calculation" --docs demos/demo_b_procurement/ --auto --output runs/demo_b

dev:
	python -m uvicorn forgeai.api.main:app --reload --port 8000 & cd web && npm run dev

run-api:
	python -m uvicorn forgeai.api.main:app --reload --port 8000

run-ui:
	cd web && npm run dev

all: lint type-check test
