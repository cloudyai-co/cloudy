.PHONY: install test test-fast test-no-tiktoken lint clean help

# ── Install ────────────────────────────────────────────────────────────────────

install:          ## Install package + dev deps
	pip install -e ".[dev]"

install-minimal:  ## Install package without optional deps
	pip install -e .

# ── Test ───────────────────────────────────────────────────────────────────────

test:             ## Run full test suite (103 tests)
	pytest tests/ -v

test-fast:        ## Run suite without -v (CI-style output)
	pytest tests/ --tb=short -q

test-logic:       ## Run only the economic correctness tests
	pytest tests/test_logic.py -v

test-no-tiktoken: ## Run suite with tiktoken uninstalled (tests regex fallback)
	pip show tiktoken >/dev/null 2>&1 && pip uninstall -y tiktoken || true
	pytest tests/ -v --tb=short
	pip install tiktoken -q

coverage:         ## Run tests with coverage report
	pytest tests/ --cov=cloud --cov-report=term-missing --cov-report=html
	@echo "HTML report: htmlcov/index.html"

# ── Code quality ───────────────────────────────────────────────────────────────

lint:             ## Lint with ruff
	ruff check cloud/ tests/

lint-fix:         ## Auto-fix lint issues
	ruff check --fix cloud/ tests/

# ── Dev utilities ──────────────────────────────────────────────────────────────

clean:            ## Remove build artefacts
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	rm -rf dist/ build/ *.egg-info/ htmlcov/ .coverage .pytest_cache/

example:          ## Run the agent loop simulation (no API key needed)
	python examples/agent_loop.py

breakeven:        ## Print break-even ratios for common model pairs
	python -c "
	from cloud.cost_simulator import CostSimulator
	from cloud.models import ModelConfig, ModelTier
	pairs = [
	    ('Opus \$$15', 'Haiku \$$0.80', 15.0, 0.80),
	    ('Sonnet \$$3', 'Haiku \$$0.80', 3.0, 0.80),
	    ('Generic \$$5', 'Generic \$$1', 5.0, 1.0),
	    ('Generic \$$3', 'Generic \$$1', 3.0, 1.0),
	]
	print(f'{'Strong model':20s} {'Cheap model':20s} {'Threshold':>10s}')
	print('-' * 55)
	for sname, cname, ps, pc in pairs:
	    s = ModelConfig('s', ModelTier.STRONG, ps, ps*5)
	    c = ModelConfig('c', ModelTier.CHEAP,  pc, pc*5)
	    t = CostSimulator.break_even_history(s, c)
	    ts = f'{t:.2f}' if t != float('inf') else 'never switch'
	    print(f'{sname:20s} {cname:20s} {ts:>10s}')
	"

help:             ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
	    awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'
