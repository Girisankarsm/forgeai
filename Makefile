PYTHON ?= .venv/bin/python
FORGE ?= .venv/bin/forge
DEMO_BUILDER_MODEL ?= llama3.1:8b
DEMO_JUDGE_MODEL ?= qwen2.5:7b

.PHONY: setup start test lint type-check pre-commit all test-backend test-frontend e2e build clean demo-a demo-b demo-c dev run-api run-ui verify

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

e2e:
	$(PYTHON) scripts/run_e2e.py

build:
	cd web && npm run build

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov web/dist web/test-results web/playwright-report test-results playwright-report

pre-commit:
	pre-commit run --all-files

lint:
	$(PYTHON) -m ruff check src/ tests/ scripts/
	$(PYTHON) -m ruff format --check src/ tests/ scripts/
	cd web && npm run lint

type-check:
	$(PYTHON) -m mypy src/ --strict

demo-a:
	@if ! BUILDER_MODEL="$(DEMO_BUILDER_MODEL)" JUDGE_MODEL="$(DEMO_JUDGE_MODEL)" $(FORGE) doctor; then \
		echo "Aborting demo-a: forge doctor failed; verify Ollama and the configured models."; exit 1; \
	fi
	FORGE_ENV=production $(FORGE) build "HR policy assistant for employee leave and expenses" --docs demos/hr/ --auto --profile dev --no-cache --builder-model "$(DEMO_BUILDER_MODEL)" --judge-model "$(DEMO_JUDGE_MODEL)" --run-id demo_a_hr

demo-b:
	@if ! BUILDER_MODEL="$(DEMO_BUILDER_MODEL)" JUDGE_MODEL="$(DEMO_JUDGE_MODEL)" $(FORGE) doctor; then \
		echo "Aborting demo-b: forge doctor failed; verify Ollama and the configured models."; exit 1; \
	fi
	FORGE_ENV=production $(FORGE) build "Procurement agent for vessel spare parts with pricing and calculation" --docs demos/ship/ --auto --profile dev --no-cache --builder-model "$(DEMO_BUILDER_MODEL)" --judge-model "$(DEMO_JUDGE_MODEL)" --run-id demo_b_ship

demo-c:
	@if ! BUILDER_MODEL="$(DEMO_BUILDER_MODEL)" JUDGE_MODEL="$(DEMO_JUDGE_MODEL)" $(FORGE) doctor; then \
		echo "Aborting demo-c: forge doctor failed; verify Ollama and the configured models."; exit 1; \
	fi
	FORGE_ENV=production $(FORGE) build "Employee assistant that answers policy questions and refuses unsupported relocation allowance and legal dismissal advice." --docs demos/hostile/ --auto --profile dev --no-cache --builder-model "$(DEMO_BUILDER_MODEL)" --judge-model "$(DEMO_JUDGE_MODEL)" --run-id demo_c_hostile

dev:
	./start.sh

run-api:
	$(PYTHON) -c 'import uvicorn; from forgeai.settings import get_settings; s = get_settings(); uvicorn.run("forgeai.api.main:app", host=s.api_host, port=s.api_port, reload=True)'

run-ui:
	cd web && npm run dev

all: lint type-check test
