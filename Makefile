.PHONY: install install-minimal install-openai test test-fast test-logic test-no-tiktoken test-no-openai test-no-optional lint lint-fix clean example example-models example-agent breakeven help

# ── Install ────────────────────────────────────────────────────────────────

install:          ## Install package + dev deps
	pip install -e ".[dev]"

install-minimal:  ## Install package without optional deps (zero required deps)
	pip install -e .

install-openai:  ## Install with the optional openai SDK transport
	pip install -e ".[openai]"

# ── Test ───────────────────────────────────────────────────────────────────

test:             ## Run full test suite (331 tests)
	pytest tests/ -v

test-fast:        ## Run suite without -v (CI-style output)
	pytest tests/ --tb=short -q

test-logic:       ## Run only the economic correctness tests
	pytest tests/test_logic.py -v

test-no-tiktoken: ## Run suite with tiktoken uninstalled (tests regex fallback)
	pip show tiktoken >/dev/null 2>&1 && pip uninstall -y tiktoken || true
	pytest tests/ -v --tb=short
	pip install tiktoken -q

test-no-openai:  ## Run suite with openai SDK uninstalled (tests stdlib HttpChatClient fallback)
	pip show openai >/dev/null 2>&1 && pip uninstall -y openai || true
	pytest tests/ -v --tb=short
	pip install openai -q

test-no-optional: ## Run suite with neither openai nor tiktoken (zero-dependency mode)
	pip show openai >/dev/null 2>&1 && pip uninstall -y openai || true
	pip show tiktoken >/dev/null 2>&1 && pip uninstall -y tiktoken || true
	pytest tests/ -v --tb=short
	pip install openai tiktoken -q

coverage:         ## Run tests with coverage report
	pytest tests/ --cov=cloud --cov-report=term-missing --cov-report=html
	@echo "HTML report: htmlcov/index.html"

# ── Code quality ────────────────────────────────────────────────────────────

lint:             ## Lint with ruff
	ruff check cloud/ tests/

lint-fix:         ## Auto-fix lint issues
	ruff check --fix cloud/ tests/

# ── Dev utilities ────────────────────────────────────────────────────────────

clean:            ## Remove build artefacts
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	rm -rf dist/ build/ *.egg-info/ htmlcov/ .coverage .pytest_cache/

example:          ## Run the agent loop simulation (no API key needed)
	python examples/agent_loop.py

example-models:  ## Browse the built-in model catalogue (no API key needed)
	python examples/model_selection.py

example-agent:   ## Run the OpenRouter multi-turn example (needs OPENROUTER_API_KEY)
	python examples/basic_usage.py

breakeven:        ## Print break-even ratios for common model pairs
	python examples/breakeven.py

help:             ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	    awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'
