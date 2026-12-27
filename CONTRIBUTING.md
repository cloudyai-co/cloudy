# Contributing to Cloud

Thank you for helping make Cloud better. This document explains how to contribute code, bug reports, and documentation.

---

## Ground rules

1. **The formula is sacred.** Cloud's value guarantee rests on the break-even math in `cost_simulator.py`. Any change to that file needs a hand-verified arithmetic example in the PR description. We will not merge routing logic changes without proof they are economically correct.

2. **Tests first.** Every change needs a test. If you are fixing a bug, add a test that reproduces the bug before fixing it. If you are adding a feature, add tests that cover the new behaviour.

3. **No breaking the green build.** All existing tests must pass (331 at the 0.2.0 baseline). Run `make test` before opening a PR.

4. **Document your reasoning.** Cloud is a library where the *why* matters as much as the *what*. Module-level docstrings, inline comments on non-obvious math, and clear test names are all required.

---

## Setup

```bash
git clone https://github.com/cloudyai-co/cloudy
cd cloudy
pip install -e ".[dev]"   # installs package + pytest + tiktoken + openai + ruff
make test                  # should show 331 passed
```

---

## Project layout

```
cloud/
├── cloud/               # Library source — one concern per file
│   ├── router.py        # Entry point — CloudRouter + messages/chat proxies
│   ├── providers.py     # Provider presets, base-URL inference, API key resolution
│   ├── catalog.py       # BUILTIN_MODELS snapshot, ModelCatalog, live /models discovery
│   ├── transport.py     # OpenAI-compatible request building + stdlib HttpChatClient
│   ├── messages.py      # OpenAI-style ↔ messages-style conversion
│   ├── responses.py     # CloudResponse, CloudStream, Usage extraction
│   ├── cost_simulator.py  ← most important file; touch this carefully
│   ├── session.py       # Thread-safe state store
│   ├── token_counter.py # Local counting chain (tiktoken → regex)
│   ├── compaction.py    # Compaction detection
│   ├── estimator.py     # Output-length heuristic
│   ├── models.py        # Data classes
│   └── exceptions.py    # Custom exception hierarchy
└── tests/
    ├── conftest.py              # Shared fixtures (strong, cheap, router, mock_client, gateway)
    ├── fake_gateway.py          # Local OpenAI-compatible HTTP server (no external network)
    ├── test_cost_simulator.py   # Formula unit tests
    ├── test_logic.py            # Economic correctness end-to-end
    ├── test_session.py          # Session state management
    ├── test_token_counter.py    # Local token counting + estimator
    ├── test_router.py           # Routing, model selection, compatibility, OpenAI surface
    ├── test_providers.py        # Provider presets, inference, keys
    ├── test_catalog.py          # Built-in snapshot, OpenRouter parsing, discovery
    ├── test_messages.py         # Message normalization
    ├── test_responses.py        # Response/stream/usage normalization
    ├── test_transport.py        # Request building, client detection, stdlib HTTP client
    ├── test_gateway_integration.py  # End-to-end through the local fake gateway
    ├── test_models.py           # ModelConfig helpers, ModelTier, audit dict
    ├── test_exceptions.py       # Exception hierarchy
    └── test_packaging.py        # No anthropic import, no eager SDK import, no import-time I/O
```

---

## What makes a good PR

### Bug fixes

1. Add a failing test that reproduces the bug
2. Fix the bug
3. Confirm the test now passes and no other tests regressed

### New features

Good candidates:
- New compaction detection heuristic
- New output-length estimation pattern
- Alternative session backends (Redis, DynamoDB, …)
- Async support (`AsyncCloudRouter`)
- New provider presets in `cloud/providers.py` (any OpenAI-compatible gateway)
- Model catalogue entries (`cloud/catalog.py`) — remember the catalogue is a snapshot; live discovery via `/models` is preferred for OpenRouter
- Transport adapters (e.g. native Gemini / Responses API)

For each feature PR:
- Add at minimum one test per new public method
- Update the relevant docstring
- If it affects the routing decision, add a case to `test_logic.py`

### Cost-formula changes

If you believe the formula can be improved:
1. Write out the alternative math by hand with real numbers
2. Explain the economic assumption it makes or relaxes
3. Add tests to `test_cost_simulator.py` and `test_logic.py` that prove the new formula is correct
4. Include a comparison table: original cost vs new formula cost for at least 3 realistic session profiles

---

## Test conventions

- **Fixture reuse**: use the fixtures in `conftest.py` (`strong`, `cheap`, `router`, `mock_client`, `gateway`) rather than defining local ones
- **Naming**: `test_<what>_<condition>_<expected>` — e.g. `test_large_h_many_small_n_always_pins`
- **Arithmetic tests**: when verifying a cost calculation, include the hand-calculation in a docstring above the assertion
- **No real API calls**: mock the client or use `tests/fake_gateway.py` (a local `127.0.0.1` OpenAI-compatible server); tests must run offline

### Running subsets

```bash
make test                     # all 331
make test-logic               # 42 economic-correctness tests only
pytest tests/test_logic.py::TestCostArithmetic -v   # one class
pytest -k "compaction" -v     # keyword filter
make coverage                 # HTML coverage report
```

---

## Code style

- Python 3.9+ compatible (no `match`, no `|` union syntax in annotations)
- Type hints on all public functions
- `from __future__ import annotations` at the top of every file
- 4-space indentation, max line length 100
- Docstrings on every public class and method

We use `ruff` for linting:

```bash
make lint       # check
make lint-fix   # auto-fix safe issues
```

---

## Commit messages

```
<type>: <short description>

<body — optional, explain WHY not WHAT>
```

Types: `fix`, `feat`, `test`, `docs`, `refactor`, `chore`

Examples:
```
fix: compaction detector false-positive on short sessions
feat: add AsyncCloudRouter for asyncio-based agent loops
test: add zero-output edge case to TestNeverSwitchRegimes
docs: document the price-ratio invariant in cost_simulator
```

---

## Opening a PR

1. Fork the repo and create a branch: `git checkout -b feat/your-feature`
2. Make your changes
3. Run `make test` — all tests must pass
4. Run `make lint`
5. Open a PR with:
   - What changed and why
   - How to test it manually (if applicable)
   - For formula changes: the hand-verified arithmetic

---

## Questions?

Open a GitHub Discussion or file an issue. We respond quickly.
