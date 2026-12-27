# Changelog

All notable changes to Cloud are documented here.  
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).  
Versioning follows [Semantic Versioning](https://semver.org/).

---

## [Unreleased]

### Planned
- `AsyncCloudRouter` — async/await support for asyncio agent loops
- Prometheus metrics exporter (`/metrics` endpoint)
- Multi-candidate model pools (evaluate several cheap models per turn)
- Native Gemini / Responses API transports (OpenAI-compatible endpoint is supported today)

---

## [0.2.0] — 2026-12-27

### Added

**Provider-agnostic transport (OpenRouter + any OpenAI-compatible gateway)**
- `provider=` presets in `cloud/providers.py`: `openrouter` (default), `openai`, `gemini`, `groq`, `together`, `fireworks`, `deepseek`, `mistral`, `xai`, `perplexity`, `cerebras`, `sambanova`, `nebius`, `ollama`, `lmstudio`, `vllm`, `litellm` — plus `base_url=` for any custom OpenAI-compatible endpoint
- OpenRouter defaults: `https://openrouter.ai/api/v1`, `OPENROUTER_API_KEY`, attribution headers (`HTTP-Referer`, `X-Title`), live pricing from the public `/api/v1/models` catalogue
- Zero-dependency standard-library transport `cloud.transport.HttpChatClient` (JSON + Server-Sent-Events streaming + per-thread keep-alive + retries on transient errors); Cloud automatically uses `openai.OpenAI` when the optional `openai` extra is installed
- `client=` injection for any OpenAI-compatible (`chat.completions.create`) or messages-style (`messages.create`) client, with `client_style=` override
- `router.chat.completions.create(...)` OpenAI-native surface alongside the original `router.messages.create(...)`
- `CloudResponse` unified wrapper exposing both messages-style (`.content[0].text`, `.usage.input_tokens`) and OpenAI-style (`.choices[0].message.content`, `.usage.prompt_tokens`) access; `.raw` returns the untouched provider response
- `CloudStream` with `.text_stream`, `.get_final_message()`, context-manager support, and session/audit accounting from actual gateway usage when the stream completes
- Message normalization (`cloud/messages.py`): OpenAI-style messages, Claude-style content blocks (`text`, `tool_use`, `tool_result`, `image`), `system=` → system message, `stop_sequences` → `stop`, `max_tokens` → `max_completion_tokens` for OpenAI, and gateway-specific kwargs forwarded through `extra_body` (OpenRouter `provider`, `transforms`, `reasoning`, …)

**Model catalogue and selection**
- `cloud/catalog.py`: `BUILTIN_MODELS` snapshot of 44 cross-vendor OpenRouter models (USD / 1M tokens, 2026-12) plus legacy direct-provider Claude IDs, `ModelCatalog`, `parse_gateway_models`, and `ModelCatalog.refresh_from_gateway`
- `discover_models=True` at construction and `router.refresh_models()` for live pricing, context length and cache-read prices — never called on the routing hot path
- `router.available_models(tier=..., search=...)`, `router.get_model(id)`, `router.set_models(strong_model=..., cheap_model=...)`, `router.count_tokens(...)`
- Unique `/<suffix>` model resolution (`"gpt-6.3-astra"` resolves to `"openai/gpt-6.3-astra"` in the catalogue while the gateway receives the caller's exact ID)
- `CLOUD_PROVIDER`, `CLOUD_API_KEY`, `CLOUD_STRONG_MODEL`, `CLOUD_CHEAP_MODEL` environment variables
- `ModelTier.GENERAL` for discovered / unclassified models
- `ProviderError` exception with `status_code`, `body` and `provider` attributes

### Changed
- `CloudRouter` defaults are now OpenRouter models from different vendors: `openai/gpt-6.3-astra` (strong) and `google/gemini-3.8-flash` (cheap)
- `TokenCounter` is local-only (tiktoken → regex fallback). The remote SDK `count_tokens` round-trip was removed from the hot path; `client=` / `anthropic_client=` args are accepted for compatibility and ignored
- Routed responses are wrapped in `CloudResponse`; explicit `model=` calls still return the raw client response (no `_cloud` audit dict, as before)
- Session eviction is throttled (at most once per `min(ttl, 60s)`) instead of scanning every session on every turn
- `router.messages.count_tokens(...)` returns `TokenCount(input_tokens=...)` computed locally
- `pyproject.toml`: version 0.2.0, `requires-python = ">=3.10"` (Python 3.9 is EOL and no longer available on GitHub's `ubuntu-latest` runners), zero required dependencies, optional extras `openai`, `fast`, `dev`; ruff configuration added; repository URLs point to `cloudyai-co/cloudy`
- CI workflow upgraded to Node 24-based `actions/checkout@v7` and `actions/setup-python@v7`; matrix runs Python 3.10–3.13 plus a zero-dependency job
- Examples updated for OpenRouter / OpenAI-compatible gateways; added `examples/model_selection.py`

### Fixed
- **Break-even formula sign error** in `CostSimulator.should_switch` / `CostSimulator.break_even_history`: when `Pc <= r` (the cheap model's full input price is at or below the strong model's cache-read price) and `Ps > Pc`, the input-cost inequality `H·(Pc − r) < N·(Ps − Pc)` holds for every `H >= 0`, so switching must be allowed (threshold = ∞). Previously this branch set `h_over_n_ok = False` ("never switch"), which prevented the router from ever selecting the cheapest models. Hand-verified: strong $15/M input / $75/M output with $1.50/M cache read vs cheap $0.80/M input / $4/M output at H=60,000, N=200, E=300 → stay $0.11550 vs switch $0.04936.
- `CostSimulator` now uses the strong model's declared `cache_read_price_per_1m` when known (falling back to `CACHE_READ_RATIO × Ps`) for stay cost and threshold, instead of assuming 10 % for every provider.
- `compaction=True` was forwarded to the underlying API when an explicit `model=` bypassed routing; Cloud-specific kwargs are now always stripped.
- README threshold for a $2/$1 model pair said 1.11; correct value is 1.25: `(2 − 1) / (1 − 0.1 × 2) = 1 / 0.8`.

### Removed
- `anthropic` runtime dependency, `import anthropic`, `ANTHROPIC_API_KEY` default, and Anthropic-only default models
- Remote `messages.count_tokens` call inside the routing hot path
- Anthropic SDK–specific proxy passthrough for `count_tokens` (now answered locally)

### Tests
- 331 tests (was 109): new suites `test_providers.py` (22), `test_catalog.py` (31), `test_messages.py` (28), `test_responses.py` (32), `test_transport.py` (34), `test_gateway_integration.py` (22), `test_models.py` (13), `test_packaging.py` (4), plus additions to `test_router.py`, `test_token_counter.py`, `test_logic.py` and `test_exceptions.py`
- Offline fake OpenAI-compatible gateway (`tests/fake_gateway.py`) for end-to-end HTTP, streaming and model-discovery tests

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

[Unreleased]: https://github.com/cloudyai-co/cloudy/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/cloudyai-co/cloudy/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/cloudyai-co/cloudy/releases/tag/v0.1.0
