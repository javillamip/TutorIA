.PHONY: install run-app run-sim test test-unit test-integration test-audits test-smoke lint format clean

# Virtual environment paths
VENV := .venv
BIN := $(VENV)/bin
PYTHON := $(BIN)/python
PIP := $(BIN)/pip
PYTEST := PYTHONPATH=. $(BIN)/pytest
STREAMLIT := $(BIN)/streamlit
RUFF := $(BIN)/ruff

# Install dependencies and testing tools
install:
	python3 -m venv $(VENV)
	$(PIP) install -r requirements.txt
	$(PIP) install pytest ruff

# Lint (no changes made, CI-safe)
lint:
	$(RUFF) check .

# Auto-fix lint issues and format
format:
	$(RUFF) format .
	$(RUFF) check --fix .

# Launch the Streamlit Dashboard
run:
	$(STREAMLIT) run src/ui/app.py

# Extract curriculum DAG
extract-dag:
	$(PYTHON) src/scripts/extract_dag.py

# Run the simulation background runner
run-sim:
	$(PYTHON) src/simulation_runner.py

# Run standard unit tests (non-UI, no real API calls/cost)
test-unit:
	$(PYTEST) tests/ --ignore=tests/test_ui_app.py --ignore=tests/test_ui_live_chat.py --ignore=tests/test_ui_audit_dashboard.py --ignore=tests/test_ui_simulations.py --ignore=tests/test_conversation_smoke.py -v

# Run Streamlit UI tests (require separate process to avoid streamlit module shadowing)
test-ui:
	$(PYTEST) tests/test_ui_app.py tests/test_ui_live_chat.py tests/test_ui_audit_dashboard.py tests/test_ui_simulations.py tests/test_ui_components.py -v

# Run integration tests
test-integration:
	$(PYTEST) src/simulation/test_integration.py -v

# Run the automated student simulation audits (Gaslighter, Adversarial, etc.)
test-audits:
	$(PYTEST) src/simulation/audits/ -v || [ $$? -eq 5 ]

# Cheap, fast smoke test that drives the real Orchestrator through a few scripted turns.
# Needs a real API key (CHEAP_MODE forced on) - not run in CI, run this locally before a PR.
test-smoke:
	CHEAP_MODE=true $(PYTEST) tests/test_conversation_smoke.py -v

# Run all tests
test-all: test-unit test-ui test-integration test-audits

# Run default tests (unit + UI)
test: test-unit test-ui

# Run tests with coverage (>60% requirement)
test-cov:
	$(PYTEST) --cov=src tests/ --ignore=tests/test_conversation_smoke.py tests/test_ui_app.py tests/test_ui_live_chat.py tests/test_ui_audit_dashboard.py tests/test_ui_simulations.py src/simulation/test_integration.py -v --cov-report=term-missing --cov-fail-under=60

# Clean up caches and virtual environments
clean:
	rm -rf $(VENV)
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +

out: test run