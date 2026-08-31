# Changelog

All notable changes to Cloud are documented here.  
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).  
Versioning follows [Semantic Versioning](https://semver.org/).

---

## [Unreleased]

### Planned
- `AsyncCloudRouter` — async/await support for asyncio agent loops
- OpenAI model catalogue entries
- Prometheus metrics exporter (`/metrics` endpoint)
- Streaming token-count correction (update session after stream closes with actual token counts)

---

## [0.1.0] — 2025-08-30

### Added

**Core router**
- `CloudRouter` — drop-in replacement for `anthropic.Anthropic`; same `messages.create` / `messages.stream` interface
- `model=cloud.AUTO` sentinel — tells the router to pick the model; explicit model strings bypass routing entirely
- `session_id` kwarg — groups turns together for history tracking across calls
- `compaction=True` kwarg — signals a context reset, opening the free-switch window without penalty
- `response._cloud` audit dict — attached to every routed response with full decision breakdown

**Decision pipeline (zero added latency)**
- `CostSimulator` — implements the exact break-even formula: H/N ratio test + output-savings test
- `SessionStateManager` — thread-safe in-process session store with TTL eviction
- `TokenCounter` — three-tier fallback: Anthropic SDK → tiktoken → regex heuristic
- `CompactionDetector` — detects resets via explicit flag, keyword scan, or token-count drop
- `OutputEstimator` — zero-latency heuristic output-length scoring from prompt patterns

**Model catalogue**
- Built-in pricing for `claude-opus-4-{6,7,8}`, `claude-sonnet-4-6`, `claude-haiku-4-5-20251001`
- `model_configs` parameter for custom / overridden pricing
- `base_url` parameter for LiteLLM / Ollama / custom proxy support

**Session helpers**
- `router.session_stats(id)` — per-session snapshot (H, cost, model, turn count)
- `router.all_session_stats()` — snapshot of all live sessions
- `router.reset_session(id)` — programmatic compaction signal
- `router.delete_session(id)` — manual eviction
- `router.break_even_ratio()` — returns the H/N threshold for the configured model pair

**Test suite — 103 tests**
- `test_cost_simulator.py` — 13 tests: formula correctness, cost arithmetic
- `test_session.py` — 15 tests: state management, compaction, TTL, thread safety
- `test_token_counter.py` — 15 tests: counting accuracy, mock leakage guard
- `test_router.py` — 20 tests: integration with mock client, audit trail
- `test_logic.py` — 40 tests: economic correctness, realistic 20-turn agent simulation

**Developer experience**
- `Makefile` with `test`, `test-logic`, `coverage`, `lint`, `breakeven`, and `clean` targets
- GitHub Actions CI: Python 3.9–3.12 matrix + tiktoken-free regression run
- `CONTRIBUTING.md` with formula-change protocol
- `examples/basic_usage.py` and `examples/agent_loop.py`
- `examples/redis_session.py` — persistent session backend template

---

[Unreleased]: https://github.com/cloudyai/cloud/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/cloudyai/cloud/releases/tag/v0.1.0
