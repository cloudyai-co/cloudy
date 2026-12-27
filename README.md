<div align="center">

# ☁️ Cloud

### The LLM router that actually works in long agentic sessions

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-331%20passing-brightgreen.svg)](#running-tests)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Zero Dependencies](https://img.shields.io/badge/required%20deps-zero-brightgreen.svg)](#install)
[![Providers](https://img.shields.io/badge/providers-OpenRouter%20%2B%20any%20OpenAI--compatible%20gateway-blueviolet.svg)](#providers-and-models)

**Cloud is a provider-agnostic LLM router that sends every API call to the most cost-effective model for your workflow — mathematically, not by guesswork. One gateway, any model, zero added latency.**

Works with **OpenRouter** out of the box and with **any OpenAI-compatible LLM gateway** (OpenAI, Google Gemini, Groq, Together, Fireworks, DeepSeek, Mistral, xAI, Perplexity, Cerebras, SambaNova, Nebius, Ollama, LM Studio, vLLM, LiteLLM, or your own proxy).

[Why Cloud?](#the-problem) · [Quick Start](#quick-start) · [Providers & Models](#providers-and-models) · [How It Works](#how-it-works) · [The Math](#the-math) · [API Reference](#api-reference) · [Contributing](#contributing)

</div>

---

## The Problem

Every other LLM router makes the same mistake: it scores each prompt for "difficulty" and routes easy prompts to cheap models. **In long agentic sessions this makes your bill larger, not smaller.**

Here is why:

```
Turn  1 — Read task          H =      0 tokens  →  Strong  (correct ✓)
Turn  2 — Tool result        H =  2,000 tokens  →  "Easy"  →  Cheap  ✗
Turn  5 — Tool result        H = 12,000 tokens  →  "Easy"  →  Cheap  ✗
Turn 10 — Tool result        H = 35,000 tokens  →  "Easy"  →  Cheap  ✗
Turn 15 — Tool result        H = 62,000 tokens  →  "Easy"  →  Cheap  ✗
```

**KV-cache is per-model.** Every time you switch, the new model has a cold cache and must re-read all 62,000 history tokens at full price. That single "easy" turn at turn 15 costs 62x more than it would if you had stayed put.

There is a second problem with most routers: they hard-code one vendor's model IDs and SDK. Your workflow probably needs more than one vendor — a flagship model for the hard turns and a fast, cheap model from *any* provider for bulk output. Cloud routes across **any model reachable through a single LLM gateway**.

---

## The Solution

Cloud tracks one number: **H** — how many tokens are already in the conversation. Before every API call it runs a break-even formula. If switching doesn't mathematically save money, it doesn't switch.

```
Turn  1 — H =      0  →  H/N = 0.0  <  8.0 threshold  →  SWITCH to Cheap  ✓
Turn  2 — H =    700  →  H/N = 4.7  <  8.0 threshold  →  SWITCH to Cheap  ✓
Turn  3 — H =  1,000  →  H/N = 6.7  <  8.0 threshold  →  SWITCH to Cheap  ✓
Turn  4 — H =  1,300  →  H/N = 8.7  ≥  8.0 threshold  →  PIN on Strong    ✓
Turn  5 — H = 60,000  →  H/N = 400  ≥  8.0 threshold  →  PIN on Strong    ✓
```

> **Core principle: unit of cost = entire session prefix, not just the new prompt.**

---

## Quick Start

### Install

```bash
git clone https://github.com/cloudyai-co/cloudy
cd cloudy
pip install -e .                 # zero required runtime dependencies
# optional extras:
pip install -e ".[openai]"      # official openai SDK transport (recommended)
pip install -e ".[fast]"        # tiktoken for more accurate local token counts
pip install -e ".[dev]"         # tests + lint
```

Cloud needs **no** third-party package to talk to a gateway: when `openai`
is installed Cloud uses `openai.OpenAI`; otherwise it falls back to its own
standard-library HTTP transport (`cloud.HttpChatClient`).

### OpenRouter (default)

```python
import os
import cloud
from cloud import CloudRouter

router = CloudRouter(
    provider="openrouter",                      # default provider
    api_key=os.environ["OPENROUTER_API_KEY"],   # or just set OPENROUTER_API_KEY
    strong_model="openai/gpt-6.3-astra",        # any model on OpenRouter
    cheap_model="google/gemini-3.8-flash",      # any other model on OpenRouter
)

response = router.messages.create(
    model=cloud.AUTO,          # let Cloud decide — don't hardcode a model
    session_id="my-agent",     # this is what lets Cloud track H across turns
    messages=[{"role": "user", "content": "Hello"}],
    max_tokens=1024,
)
print(response.content[0].text)          # messages-style accessor
print(response.choices[0].message.content)  # OpenAI-style accessor
```

### Any other gateway

```python
# First-party OpenAI endpoint
router = CloudRouter(
    provider="openai",
    strong_model="gpt-6.3-astra",
    cheap_model="gpt-5.4-mini",
)

# Local Ollama (no API key required)
router = CloudRouter(provider="ollama", strong_model="llama3.3", cheap_model="phi4")

# Any custom OpenAI-compatible gateway
router = CloudRouter(
    base_url="http://localhost:4000/v1",
    api_key="my-gateway-key",
    strong_model="vendor/strong",
    cheap_model="vendor/cheap",
)
```

`provider=` selects a preset (base URL, key env var, headers, output-token
parameter); `base_url=` works with anything that speaks `POST
{base_url}/chat/completions`.

### OpenAI-native surface

Both surfaces share the same routing pipeline and session state:

```python
response = router.chat.completions.create(
    model=cloud.AUTO,
    session_id="my-agent",
    messages=[{"role": "user", "content": "Hello"}],
    max_tokens=1024,
)
print(response.choices[0].message.content)
```

### Full example

```python
import cloud
from cloud import CloudRouter

router = CloudRouter(
    provider="openrouter",
    strong_model="openai/gpt-6.3-astra",
    cheap_model="google/gemini-3.8-flash",
    log_decisions=True,
)

response = router.messages.create(
    model=cloud.AUTO,
    session_id="my-agent",
    system="You are a helpful coding agent.",
    messages=[{"role": "user", "content": "Hello"}],
    max_tokens=1024,
)

# Every routed response carries a full routing audit trail
d = response._cloud
print(f"Provider: {d['provider']}   Model: {d['selected_model']}")
print(f"Reason:   {d['reason']}")
print(f"H tokens: {d['history_tokens']}  N tokens: {d['new_tokens']}")
print(f"H/N:      {d['h_over_n']:.1f}  threshold: {d['threshold']:.1f}")
print(f"Stay:   ${d['stay_cost_usd']:.6f}   Switch: ${d['switch_cost_usd']:.6f}")
print(f"Actual:  ${d['actual_cost_usd']:.8f} (in={d['actual_input_tokens']}, out={d['actual_output_tokens']})")
```

---

## Providers and Models

### Built-in providers

| `provider=` | Base URL | API key env | Notes |
|---|---|---|---|
| `openrouter` *(default)* | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` | Adds OpenRouter attribution headers; live pricing via `/models` |
| `openai` | `https://api.openai.com/v1` | `OPENAI_API_KEY` | Uses `max_completion_tokens` |
| `gemini` | `https://generativelanguage.googleapis.com/v1beta/openai` | `GEMINI_API_KEY` | Google's OpenAI-compatible endpoint |
| `groq` | `https://api.groq.com/openai/v1` | `GROQ_API_KEY` | |
| `together` | `https://api.together.xyz/v1` | `TOGETHER_API_KEY` | |
| `fireworks` | `https://api.fireworks.ai/inference/v1` | `FIREWORKS_API_KEY` | |
| `deepseek` | `https://api.deepseek.com/v1` | `DEEPSEEK_API_KEY` | |
| `mistral` | `https://api.mistral.ai/v1` | `MISTRAL_API_KEY` | |
| `xai` | `https://api.x.ai/v1` | `XAI_API_KEY` | |
| `perplexity` | `https://api.perplexity.ai` | `PERPLEXITY_API_KEY` | |
| `cerebras` | `https://api.cerebras.ai/v1` | `CEREBRAS_API_KEY` | |
| `sambanova` | `https://api.sambanova.ai/v1` | `SAMBANOVA_API_KEY` | |
| `nebius` | `https://api.studio.nebius.ai/v1` | `NEBIUS_API_KEY` | |
| `ollama` | `http://localhost:11434/v1` | *(none)* | Local |
| `lmstudio` | `http://localhost:1234/v1` | *(none)* | Local |
| `vllm` | `http://localhost:8000/v1` | *(none)* | Local |
| `litellm` | `http://localhost:4000/v1` | `LITELLM_API_KEY` | Optional key |

* Anything else: pass `base_url="https://your-gateway/v1"` (HTTP(S), OpenAI Chat Completions compatible).
* `cloud.providers.list_providers()` returns all preset names; `cloud.PROVIDERS` holds their definitions.
* Environment variables: `CLOUD_PROVIDER`, `CLOUD_API_KEY`, `CLOUD_STRONG_MODEL`, `CLOUD_CHEAP_MODEL`, plus the provider's own `*_API_KEY`.

### Selecting any model for your workflow

Every model is identified by the string your gateway expects (for OpenRouter
that's `vendor/model`, e.g. `openai/gpt-6.3-astra`, `google/gemini-3.8-flash`,
`deepseek/deepseek-v4.1-flash-1214`).

1. **Pick a pair** with `strong_model=` / `cheap_model=` (or `set_models()`
   at runtime). Cloud routes between exactly those two models.
2. **Register unknown models** with `model_configs={...}` — any ID, any prices.
3. **Or discover live pricing** from the gateway:
   `discover_models=True` at construction, or `router.refresh_models()` later.
   OpenRouter's public `/api/v1/models` catalogue returns prompt/completion/cache-read
   prices and context length for hundreds of models, so new releases work without
   a library upgrade.
4. **Browse what is available** with `router.available_models(tier=..., search=...)`
   and `router.get_model(model_id)`.
5. **Bypass routing per call** by passing an explicit `model="vendor/model"`
   instead of `cloud.AUTO`.

```python
# Discover every model the gateway currently offers, then pick any of them
router = CloudRouter(
    provider="openrouter",
    discover_models=True,
    strong_model="openai/gpt-6.3-astra",
    cheap_model="deepseek/deepseek-v4.1-flash-1214",
)

for m in router.available_models(search="flash"):
    print(m.model_id, m.input_price_per_1m, m.output_price_per_1m)

# Change the workflow pair at any time (no network call)
router.set_models(
    strong_model="google/gemini-4-neon",
    cheap_model="qwen/qwen4-35b-a3b",
)

# Force one specific model for a single call (bypasses routing/session state)
answer = router.messages.create(
    model="anthropic/claude-opus-5.6",
    messages=[{"role": "user", "content": "Explain this proof"}],
    max_tokens=2000,
)
```

Model ID resolution is exact first, then by unique `/<suffix>`: if the
catalogue holds `openai/gpt-6.3-astra`, you may pass `"gpt-6.3-astra"` when
talking to a provider that uses bare IDs. The gateway receives exactly the
string you passed.

### Live model discovery

```python
router = CloudRouter(
    provider="openrouter",
    discover_models=True,       # fetched once at construction (only if a model is missing)
    strong_model="openai/gpt-6.2-astra-pro",
    cheap_model="deepseek/deepseek-v4.1-flash-1214",
)

n = router.refresh_models()     # explicit refresh later; returns number of models parsed
print(n, "models available")
```

Discovery is **never** performed on the inference path: it only runs at
construction (when `discover_models=True` and a configured model is not in
the local catalogue) or when you call `refresh_models()`. Explicit
`model_configs` always take precedence over discovered prices.

The built-in catalogue is a **snapshot** of 39 popular OpenRouter models across
16 vendors (USD / 1M tokens, captured 2026-12) plus 5 legacy direct-provider
Claude IDs for backwards compatibility (44 entries total). Treat it as a
convenient offline fallback — call `refresh_models()` for live pricing.

---

## How It Works

### Architecture

```mermaid
flowchart TD
    A["Your Code<br/>router.messages.create / router.chat.completions.create"] -->|"session_id + messages"| B["☁️ CloudRouter"]

    subgraph Pipeline ["Zero-latency decision pipeline — pure Python, no extra I/O"]
        B --> C["SessionStateManager<br/>Load H, cache_warm, turn_count"]
        C --> D["TokenCounter<br/>Count N locally (tiktoken → regex)"]
        D --> E["CompactionDetector<br/>Is the cache already cold?"]
        E --> F["OutputEstimator<br/>Predict E = output tokens"]
        F --> G["CostSimulator<br/>Stay cost vs Switch cost"]
    end

    G -->|"selected model"| H["LLM Gateway<br/>OpenRouter / OpenAI-compatible"]
    H -->|"response"| I["Update SessionState<br/>H += input + output tokens"]
    I -->|"response + _cloud audit dict"| A

    style Pipeline fill:#e8f4f8,stroke:#2196F3,stroke-width:2px
    style H fill:#fff3e0,stroke:#FF9800,stroke-width:2px
    style A fill:#f3e5f5,stroke:#9C27B0,stroke-width:2px
    style G fill:#e8f5e9,stroke:#4CAF50,stroke-width:2px
```

### Routing Decision Flow

```mermaid
flowchart TD
    Start(["New turn arrives"]) --> LoadH["Load H from SessionState"]
    LoadH --> CountN["Count N = new input tokens<br/>tiktoken → regex fallback (local)"]
    CountN --> Compact{"Compaction<br/>detected?"}

    Compact -->|"Yes — cache already cold"| Reset["Reset H = 0<br/>Open free-switch window"]
    Reset --> Estimate
    Compact -->|"No"| Estimate["Estimate E = output tokens<br/>via zero-latency heuristic"]

    Estimate --> Cond1{"H / N  &lt;  threshold?<br/><br/>threshold = (Ps − Pc) / (Pc − r)"}

    Cond1 -->|"No — cold-prefill penalty<br/>exceeds input savings"| PIN(["📌 PIN<br/>Stay on Strong model"])
    Cond1 -->|"Yes — ratio test passes"| Cond2{"output_savings<br/>&gt;<br/>extra_input_cost?"}

    Cond2 -->|"No — output too short<br/>to cover cache miss"| PIN
    Cond2 -->|"Yes — switch proven<br/>cheaper end-to-end"| SWITCH(["🔀 SWITCH<br/>Use Cheap model"])

    PIN --> API["Forward to the LLM gateway"]
    SWITCH --> API
    API --> Update["H += input + output tokens<br/>cost += actual_cost"]

    style PIN fill:#ffebee,stroke:#f44336,stroke-width:2px
    style SWITCH fill:#e8f5e9,stroke:#4CAF50,stroke-width:2px
    style Reset fill:#e3f2fd,stroke:#2196F3,stroke-width:2px
    style Start fill:#fafafa,stroke:#888,stroke-width:1px
```

### Zero added latency — how it is guaranteed

Routing runs before every model call and consists only of in-process Python:
dict lookups, local token counting and arithmetic. Concretely:

* **No remote token counting.** Earlier versions called the provider's
  `count_tokens` endpoint before the first turn. Cloud now counts locally
  with `tiktoken` when installed, otherwise a character heuristic.
  `router.messages.count_tokens()` is local too.
* **No discovery on the hot path.** Model catalogues are loaded once at
  construction (when `discover_models=True`) or on an explicit
  `refresh_models()` call. A normal turn performs exactly **one** HTTP request
  to the gateway and nothing else.
* **No O(sessions) work per turn.** Idle-session eviction is throttled to at
  most once per `min(ttl, 60s)` instead of scanning every session on every
  call.
* **No heavy imports at import time.** `import cloud` imports neither `openai`
  nor any other SDK; optional SDKs are imported once when a router is created.
* **Notifications of actual usage, not extra calls.** OpenAI-compatible
  responses already include token usage; streaming requests ask for usage in
  the final chunk (`stream_options.include_usage`) and update the session
  when the stream finishes.

The test-suite includes explicit guards for these properties
(`tests/test_gateway_integration.py::TestZeroLatency`,
`tests/test_packaging.py`).

---

## The Math

### Why cache economics dominate

When you stay on the strong model, history tokens `H` are served from warm
KV-cache at the cache-read price `r` (per 1M tokens). When you switch, the
new model has a cold cache and must read all `H` tokens at full price `Pc`.

`r` is the strong model's `cache_read_price_per_1m` when the catalogue knows
it (OpenRouter publishes `pricing.input_cache_read` for every model), and
otherwise `10 %` of the strong model's input price (`CostSimulator.CACHE_READ_RATIO`).

```
Cost of STAYING  (warm cache):
  stay_input  = H × r  / 1M  +  N × Ps / 1M
  stay_output = E × Os / 1M

Cost of SWITCHING  (cold cache penalty):
  switch_input  = (H + N) × Pc / 1M       ← pays full rate on ALL of H
  switch_output = E × Oc / 1M
```

### Condition 1 — H/N ratio test

Switching is cheaper on input when:

$$(H + N)\,P_c \;<\; H\,r + N\,P_s \quad\Longleftrightarrow\quad H\,(P_c - r) \;<\; N\,(P_s - P_c)$$

* If `Pc > r`: divide by the positive number `(Pc − r)`:

$$\frac{H}{N} \;<\; \frac{P_s - P_c}{P_c - r}$$

* If `Pc ≤ r`: the left-hand side is ≤ 0. When `Ps > Pc` the right-hand side
  is ≥ 0, so the inequality holds for **every** `H ≥ 0` (threshold = ∞):
  the cheap model's full prefill price is already at or below the strong
  model's cache-read price, so switching is always input-cheaper. When
  `Ps ≤ Pc` it never holds (threshold = 0).

| Symbol | Meaning |
|--------|---------|
| `H` | History tokens in context (served from cache on current model) |
| `N` | New tokens in this turn's input |
| `Ps` | Strong model input price (USD / 1M tokens) |
| `Pc` | Cheap model input price (USD / 1M tokens) |
| `r` | Strong model cache-read price (USD / 1M tokens) |
| `E` | Estimated output tokens |

### Condition 2 — Output savings test

Switch only if **both** conditions hold:

$$\text{extra\_input\_cost} \;<\; \text{output\_savings}$$

```
extra_input_cost = switch_input_cost − stay_input_cost
output_savings   = E × (Os − Oc) / 1M
```

Even when `H` is small, switching only makes sense if the output is long enough
that cheap output pricing covers the cold-prefill penalty.

### Worked example — why naive routers fail

```
Model pair: Strong $5/M input, $25/M output  ($0.50/M cached read)
             Cheap  $1/M input,  $5/M output

threshold = (5 − 1) / (1 − 0.10 × 5)
          = 4 / 0.5
          = 8.0

Rule: switch only when H < 8 × N

A typical agentic session at turn 10:
  H = 60,000 tokens  (accumulated context)
  N = 200    tokens  (short tool result)
  H/N = 300 >> 8.0

→ Cloud pins on Strong.  The naive router switches to Cheap.
→ Naive router pays 60,000 × $1/M = $0.060 cold prefill
→ Cloud pays 60,000 × $0.50/M = $0.030 cached read
→ Naive pays 2× more for this single turn.
```

### Real example — Opus vs Haiku: switching is *better*, not worse

```
Strong $15/M input, $75/M output, $1.50/M cache read
Cheap  $0.80/M input, $4/M output
H = 60,000, N = 200, E = 300

stay_input   = 60,000 × $1.50/M + 200 × $15/M = $0.0900 + $0.0030 = $0.0930
switch_input = 60,200 × $0.80/M                                  = $0.04816
stay_output  = 300 × $75/M = $0.0225
switch_output= 300 × $4/M  = $0.0012
stay_total   = $0.1155   >   switch_total = $0.04936  →  SWITCH
```

Because `Pc ($0.80) < r ($1.50)`, the cheap model is cheaper to fully prefill
than the strong model is to read from cache. Switching is always input-cheaper
for every `H`, so condition 1 passes and the output-savings test decides.

> **0.2.0 correction:** versions ≤ 0.1.0 treated `Pc ≤ r` as "never switch",
> which inverted the sign of the inequality and prevented routing to exactly the
> cheapest models. The formula above is the corrected form; see CHANGELOG for
> the hand-verified arithmetic and affected tests.

### The key insight — price ratio drives threshold

For a pair with positive denominator, the threshold depends only on the
**price ratio** (`Ps / Pc`) and the cache-read ratio, not on absolute prices.

| Strong / Cheap ($/1M input) | Cache read `r` | Threshold | Switch if |
|---|---|---|---|
| $15 / $0.80 (Opus-like / Haiku-like) | $1.50 | ∞ | **Always** (Pc < r) |
| $15 / $2.00 | $1.50 | 26.0 | H < 26 × N |
| $8 / $0.825 (GPT-like / Flash-like) | $0.40 | 16.88 | H < 16.88 × N |
| $5 / $1.00 | $0.50 | 8.0 | H < 8 × N |
| $3 / $1.00 | $0.30 | 2.86 | H < 2.86 × N |
| $2 / $1.00 | $0.20 | 1.25 | H < 1.25 × N |

---

## Cost Comparison — Cloud vs Naive Router

### 20-turn coding agent session

| Turn | Action | H tokens | Cloud | Naive | ∆ |
|------|--------|----------|-------|---|------|
| 1 | Task + codebase context | 0 | Strong $0.075 | Strong $0.075 | — |
| 2–4 | Tool calls (3 turns) | 7,000 | **Strong** pinned | ~~Cheap~~ ⚠️ | Naive pays 2× cold prefill |
| 5–10 | Tool calls (6 turns) | 12,000 | **Strong** pinned | ~~Cheap~~ ⚠️ | Naive pays 3× cold prefill |
| 11–15 | Tool calls (5 turns) | 35,000 | **Strong** pinned | ~~Cheap~~ ⚠️ | Naive pays 6× cold prefill |
| 16 | **Compaction** ← free window | 0* | **Cheap** ✓ | Cheap ✓ | Tie |
| 17–19 | Short tool calls | 500 | **Cheap** ✓ | Cheap ✓ | Tie |
| 20 | Write full file (2500 tokens) | 1,500 | **Cheap** ✓ | Cheap ✓ | Tie |

> ⚠️ Naive router switches to Cheap but pays full cold-prefill on the entire history every single turn.  
> \* Cloud resets H at compaction — the only free switch window.

### Cache economics visualised

```mermaid
flowchart LR
    subgraph Stay ["✅  STAY on Strong  (turn 10, H = 35,000)"]
        S1["History: 35,000 tokens<br/>Cache-read @ 0.10 × $5/M<br/>= $0.0175"]
        S2["New input: 200 tokens<br/>Full rate @ $5/M<br/>= $0.0010"]
        S3["Output: 100 tokens<br/>@ $25/M = $0.0025"]
        S1 & S2 & S3 --> ST["Turn total: $0.0210"]
    end

    subgraph Switch ["❌  SWITCH to Cheap  (same turn — naive router)"]
        W1["History: 35,000 tokens<br/>Cold prefill @ $1/M<br/>= $0.0350  ← penalty"]
        W2["New input: 200 tokens<br/>@ $1/M = $0.0002"]
        W3["Output: 100 tokens<br/>@ $5/M = $0.0005"]
        W1 & W2 & W3 --> WT["Turn total: $0.0357  ← 1.7× more expensive"]
    end

    style Stay fill:#e8f5e9,stroke:#4CAF50,stroke-width:2px
    style Switch fill:#ffebee,stroke:#f44336,stroke-width:2px
    style ST fill:#c8e6c9,stroke:#388E3C,stroke-width:2px
    style WT fill:#ffcdd2,stroke:#c62828,stroke-width:2px
```

---

## Compaction — The Free Switch Window

When an agentic framework compacts context (summarises history, clears memory, starts fresh), the KV-cache is already invalidated. There is no switching penalty. This is Cloud's primary switch opportunity.

```mermaid
sequenceDiagram
    participant Agent
    participant Cloud
    participant API

    Agent->>Cloud: Turns 1..N (H grows to 80k tokens)
    Note over Cloud: H/N far exceeds threshold<br/>→ PIN on Strong every turn

    Note over Agent: Context window approaching limit.<br/>Framework compacts conversation.

    Agent->>Cloud: Turn N+1  (compaction=True)
    Note over Cloud: Cache already cold — no penalty<br/>H reset to 0<br/>Compare bare turn cost only

    Cloud->>API: Route to Cheap model (if cheaper on bare cost)
    API-->>Cloud: Response
    Cloud-->>Agent: response  +  _cloud audit dict
    Note over Agent: Back to growing H on Cheap model
```

### Three ways to signal compaction

```python
# 1. Explicit flag — most reliable
router.messages.create(..., compaction=True)

# 2. Programmatic reset before the next turn
router.reset_session("my-session")

# 3. Automatic — Cloud detects it from:
#    • Keywords: "conversation summary", "context reset", "history summarized"
#    • Token-count drop: new H < 50% of previous H
```

---

## Failure Modes Cloud Avoids

```mermaid
flowchart LR
    subgraph Wrong["❌  Naive per-prompt router"]
        W1["Score prompt difficulty"] --> W2["Short prompt = easy = Cheap"]
        W2 --> W3["Cold prefill on entire history"]
        W3 --> W4["Bill doubles or triples"]
    end

    subgraph Right["✅  Cloud session-aware router"]
        R1["Load H from session state"] --> R2{"H/N &lt; threshold?"}
        R2 -->|"No — history dominates"| R3["📌 PIN on Strong"]
        R2 -->|"Yes — ratio passes"| R4{"Output savings<br/>&gt; cache-miss penalty?"}
        R4 -->|"No — not worth it"| R3
        R4 -->|"Yes — proven cheaper"| R5["🔀 SWITCH to Cheap"]
    end

    style Wrong fill:#ffebee,stroke:#f44336,stroke-width:2px
    style Right fill:#e8f5e9,stroke:#4CAF50,stroke-width:2px
    style W4 fill:#ffcdd2,stroke:#c62828,stroke-width:1px
    style R5 fill:#c8e6c9,stroke:#388E3C,stroke-width:1px
```

| Failure mode | Naive router | Cloud |
|---|---|---|
| **Cache invalidation tax** | Ignored entirely | Central to every decision |
| **Per-prompt difficulty scoring** | Primary signal | Not used alone |
| **"Cheap = cheaper bill"** | Always assumed | Verified with math |
| **Mid-session switches on tool calls** | Common | Never (once H > threshold × N) |
| **Compaction opportunities** | Never exploited | Detected three ways |
| **Equal or similar priced models** | May switch needlessly | Threshold → 0, never switches |
| **Cheap model below strong cache-read price** | Wrongly never switches | Correctly treated as always input-cheaper |
| **Vendor lock-in** | Hardcoded model IDs / SDK | Any model via any OpenAI-compatible gateway |

---

## Component Reference

```mermaid
classDiagram
    class CloudRouter {
        +messages _MessagesProxy
        +chat _ChatProxy
        +strong_model str
        +cheap_model str
        +provider str
        +base_url str
        +session_stats(id) dict
        +all_session_stats() list
        +reset_session(id)
        +delete_session(id)
        +break_even_ratio() float
        +available_models(tier, search) list
        +get_model(id) ModelConfig
        +refresh_models(timeout) int
        +set_models(strong_model, cheap_model)
        +count_tokens(messages, system) TokenCount
        -_decide(session_id, kwargs) RoutingDecision
        -_route(**kwargs) CloudResponse
        -_route_stream(**kwargs) CloudStream
    }

    class ModelCatalog {
        +resolve(model_id) ModelConfig
        +require(model_id) ModelConfig
        +list(tier, search) list
        +register(config)
        +update(configs)
        +refresh_from_gateway(provider, api_key) int
    }

    class ProviderConfig {
        +name str
        +base_url str
        +api_key_env str
        +default_headers dict
        +max_tokens_param str
        +requires_api_key bool
    }

    class SessionStateManager {
        +get_or_create(id) SessionState
        +update_after_turn(id, ...) None
        +mark_compaction(id) None
        +stats(id) dict
        +all_stats() list
    }

    class CostSimulator {
        +should_switch(...) RoutingDecision
        +break_even_history(strong, cheap) float
        -_decide_at_compaction(...) RoutingDecision
        +CACHE_READ_RATIO float
    }

    class TokenCounter {
        +count_messages(msgs, system) int
        +count_last_turn(msgs) int
        +count_text(text) int
    }

    class CompactionDetector {
        +detect(msgs, prev_H, flag) bool
        +is_cold_start(msgs) bool
        +TOKEN_DROP_THRESHOLD float
    }

    class OutputEstimator {
        +estimate(msgs, max_tokens) int
    }

    class CloudResponse {
        +content list
        +choices list
        +usage Usage
        +text str
        +raw Any
        +_cloud dict
    }

    class CloudStream {
        +text_stream Iterator
        +get_final_message() CloudResponse
        +close()
    }

    class SessionState {
        +session_id str
        +history_tokens int
        +current_model_id str
        +cache_warm bool
        +is_compaction_point bool
        +turn_count int
        +total_cost_usd float
        +mark_compaction() None
        +clear_compaction_flag() None
    }

    class RoutingDecision {
        +selected_model str
        +reason str
        +stay_cost_usd float
        +switch_cost_usd float
        +h_over_n float
        +threshold float
        +extra_input_cost float
        +output_savings float
        +switched bool
        +to_dict() dict
    }

    CloudRouter --> ModelCatalog
    CloudRouter --> ProviderConfig
    CloudRouter --> SessionStateManager
    CloudRouter --> CostSimulator
    CloudRouter --> TokenCounter
    CloudRouter --> CompactionDetector
    CloudRouter --> OutputEstimator
    CloudRouter --> CloudResponse
    CloudRouter --> CloudStream
    SessionStateManager --> SessionState
    CostSimulator --> RoutingDecision
```

---

## API Reference

### `CloudRouter`

```python
CloudRouter(
    api_key: str | None = None,          # falls back to provider env var, then CLOUD_API_KEY
    strong_model: str | None = None,     # CLOUD_STRONG_MODEL or "openai/gpt-6.3-astra"
    cheap_model: str | None = None,      # CLOUD_CHEAP_MODEL or "google/gemini-3.8-flash"
    model_configs: dict | None = None,   # add/override ModelConfig pricing
    session_ttl_seconds: int = 3600,     # idle session eviction
    log_decisions: bool = False,         # INFO-level decision logging
    anthropic_client = None,             # deprecated alias for client=
    base_url: str | None = None,         # any OpenAI-compatible gateway URL
    provider: str | None = None,         # "openrouter", "openai", "ollama", ...
    client = None,                       # inject openai.OpenAI / HttpChatClient / custom client
    discover_models: bool = False,       # fetch live /models pricing at init if needed
    timeout: float = 600.0,              # per-request timeout (default transport)
    max_retries: int = 2,                # transient-error retries (default transport)
    default_headers: dict | None = None, # extra HTTP headers
    client_style: str | None = None,     # force "openai" or "messages" (tests / custom clients)
)
```

### Calling the router

| Call | Purpose |
|---|---|
| `router.messages.create(**kwargs)` | Messages-style surface (same as 0.1.0) |
| `router.messages.stream(**kwargs)` | Streaming alias (always streams) |
| `router.messages.count_tokens(**kwargs)` | Local-only token count → `TokenCount(input_tokens=...)` |
| `router.chat.completions.create(**kwargs)` | OpenAI-native surface; `stream=True` returns a `CloudStream` |

Both `create` surfaces accept the routing kwargs below, plus any Chat
Completions parameter (`temperature`, `tools`, `tool_choice`, `response_format`,
`extra_body`, ...) and gateway-specific extras (e.g. OpenRouter's `provider`,
`transforms`, `reasoning`) which are forwarded in the request body.

| Extra kwarg | Type | Default | Purpose |
|---|---|---|---|
| `session_id` | `str` | `"default"` | Groups turns into one session for H tracking |
| `model` | `str` | `cloud.AUTO` | Use `cloud.AUTO` to let Cloud decide; any other string bypasses routing |
| `compaction` | `bool` | `False` | Signal a context reset — opens free-switch window |

Messages may be OpenAI-style (`role`/`content`, `tool_calls`, `role: "tool"`)
or messages-style content blocks (`text`, `tool_use`, `tool_result`, `image`);
`system=` is prepended as a system message. See `cloud/messages.py`.

### `response._cloud` — audit dict

```python
{
  "selected_model":       "google/gemini-3.8-flash",
  "provider":             "openrouter",
  "reason":               "SWITCH — H/N=0.0 < threshold=16.9 ...",
  "switched":             True,
  "stay_cost_usd":        0.00407200,
  "switch_cost_usd":      0.00041992,
  "projected_savings_usd": 0.00365208,
  "history_tokens":       0,
  "new_tokens":           9,
  "estimated_output_tokens": 100,
  "h_over_n":             0.0,
  "threshold":            16.88,
  "extra_input_cost_usd": -0.00006457,
  "output_savings_usd":   0.00358750,
  "latency_ms":           341.2,
  "actual_input_tokens":  12,
  "actual_output_tokens": 3,
  "actual_cost_usd":      0.00001930,
}
```

### Response object (`CloudResponse`)

Every routed response is wrapped in `CloudResponse`, which exposes both
dialects:

```python
response.text                          # assistant text (convenience)
response.content[0].text               # messages-style blocks (TextBlock / ToolUseBlock)
response.choices[0].message.content    # OpenAI-style choices
response.usage.input_tokens            # == response.usage.prompt_tokens
response.usage.output_tokens           # == response.usage.completion_tokens
response.usage.cached_input_tokens     # from prompt_tokens_details.cached_tokens
response.raw                           # untouched object from the SDK / gateway
response._cloud                        # routing audit dict
```

Explicit-model calls (`model="vendor/model"`) bypass routing and return the
raw client response unchanged, with no `_cloud` audit dict (same as 0.1.0).

### Streaming

```python
stream = router.chat.completions.create(
    model=cloud.AUTO,
    session_id="my-agent",
    messages=[{"role": "user", "content": "Write a haiku"}],
    max_tokens=200,
    stream=True,                      # or use router.messages.stream(...)
)

for delta in stream.text_stream:
    print(delta, end="")

final = stream.get_final_message()    # assembled CloudResponse
print(final.usage)
print(stream._cloud)                 # updated with actual usage after the stream ends
```

Session state and `_cloud` are finalized when the stream is exhausted, closed
or its context manager exits. If the gateway does not report usage in the
stream, Cloud falls back to the local pre-call estimates.

### Session & model helpers

```python
router.session_stats("my-agent")     # → dict with H, cost, turn_count, model
router.all_session_stats()           # → list of dicts for all live sessions
router.reset_session("my-agent")     # signal compaction — resets H
router.delete_session("my-agent")    # remove session from memory
router.break_even_ratio()            # → float, e.g. 8.0 for a 5:1 price pair (inf = always eligible)

router.available_models()                              # → list[ModelConfig], cheapest first
router.available_models(tier=ModelTier.CHEAP)
router.available_models(search="deepseek")
router.get_model("deepseek/deepseek-v4.1-flash")       # → ModelConfig | None
router.refresh_models()                                # → int, pulls live pricing from /models
router.set_models(strong_model=..., cheap_model=...)   # change pair at runtime
router.count_tokens(messages=[...], system="...")      # → TokenCount (local)
```

### Exceptions

All inherit from `cloud.CloudError`:

| Exception | When |
|---|---|
| `ModelNotFoundError` | Model ID is not in the catalogue (and discovery did not find it) |
| `ConfigurationError` | Unknown provider, missing API key, bad client/style |
| `ProviderError` | Gateway returned an error / could not be reached (built-in HTTP transport); carries `status_code`, `body`, `provider` |
| `SessionError` | Invalid session operations |
| `RoutingError` | Router could not produce a valid decision |

With the `openai` SDK installed, SDK-level errors (`openai.APIError` subclasses)
are raised unchanged; the built-in `HttpChatClient` raises `ProviderError`.

---

## Configuration

### Custom model pricing

```python
from cloud import CloudRouter, ModelConfig, ModelTier

router = CloudRouter(
    provider="openrouter",
    model_configs={
        # Override a built-in model's price (e.g. negotiated rate)
        "openai/gpt-6.3-astra": ModelConfig(
            model_id="openai/gpt-6.3-astra",
            tier=ModelTier.STRONG,
            input_price_per_1m=6.00,
            output_price_per_1m=30.00,
            cache_read_price_per_1m=0.30,
        ),
        # Add any custom / local / fine-tuned model
        "my-local-llm": ModelConfig(
            model_id="my-local-llm",
            tier=ModelTier.CHEAP,
            input_price_per_1m=0.10,
            output_price_per_1m=0.40,
        ),
    },
    strong_model="openai/gpt-6.3-astra",
    cheap_model="my-local-llm",
    base_url="http://localhost:4000/v1",    # LiteLLM / Ollama / vLLM / custom proxy
)
```

### Environment variables

| Variable | Purpose |
|---|---|
| `CLOUD_PROVIDER` | Default provider when `provider=` is not passed |
| `CLOUD_API_KEY` | Generic API key fallback |
| `CLOUD_STRONG_MODEL` | Default `strong_model` |
| `CLOUD_CHEAP_MODEL` | Default `cheap_model` |
| `OPENROUTER_API_KEY` | API key for the default OpenRouter provider (also selects OpenRouter if present) |
| `OPENAI_API_KEY` | API key for the `openai` preset (selects it when no OpenRouter key is set) |
| `<PROVIDER>_API_KEY` | Key for each preset (`GROQ_API_KEY`, `DEEPSEEK_API_KEY`, ...) |

### Persistent sessions (Redis example)

```python
from cloud.session import SessionStateManager
from cloud.models import SessionState
import redis, json

class RedisSessionManager(SessionStateManager):
    def __init__(self, redis_url, **kwargs):
        super().__init__(**kwargs)
        self._r = redis.from_url(redis_url)

    def get_or_create(self, session_id):
        raw = self._r.get(f"cloud:session:{session_id}")
        if raw:
            return SessionState(**json.loads(raw))
        return super().get_or_create(session_id)

    def update_after_turn(self, session_id, **kwargs):
        super().update_after_turn(session_id, **kwargs)
        state = self._sessions.get(session_id)
        if state:
            self._r.setex(
                f"cloud:session:{session_id}", 3600,
                json.dumps(state.__dict__),
            )

router = CloudRouter()   # OpenRouter by default
router._sessions = RedisSessionManager(
    redis_url="redis://localhost:6379",
    default_model_id=router.strong_model,
)
```

### Migrating from 0.1.0 (Anthropic-only)

* `import anthropic` and the `anthropic` package dependency are **gone**.
  `ANTHROPIC_API_KEY` is no longer read.
* `CloudRouter(api_key=...)` now targets **OpenRouter** by default. Use
  `provider=` or `base_url=` to target another gateway.
* `anthropic_client=` is still accepted as a deprecated alias for `client=`;
  messages-style clients (`client.messages.create` / `client.messages.stream`)
  still work.
* `router.messages.create(...)` and `response.content[0].text` keep working.
  Responses are wrapped in `CloudResponse` (the original object is
  `response.raw`).
* `BUILTIN_MODELS` keeps the legacy Claude IDs alongside the new cross-vendor
  snapshot; call `router.refresh_models()` for live pricing.
* `break_even_ratio()` returning `inf` now means "no upper bound — switching is
  input-cheaper for every H" (it used to be treated as "never switch" for
  `Pc <= cache-read`; see The Math).

---

## Project Structure

```
cloud/
├── cloud/
│   ├── __init__.py          # Public API — CloudRouter, AUTO, ModelConfig …
│   ├── router.py            # CloudRouter + messages/chat proxies
│   ├── providers.py         # Provider presets, base-URL inference, key resolution
│   ├── catalog.py           # BUILTIN_MODELS snapshot, ModelCatalog, /models discovery
│   ├── transport.py         # OpenAI-compatible request building + stdlib HttpChatClient
│   ├── messages.py          # OpenAI-style ↔ messages-style conversion
│   ├── responses.py         # CloudResponse, CloudStream, Usage, text/usage extraction
│   ├── session.py           # SessionStateManager — thread-safe, TTL eviction
│   ├── cost_simulator.py    # The break-even formula — the only rule that matters
│   ├── token_counter.py     # Local counting: tiktoken → regex fallback
│   ├── compaction.py        # Compaction detection (flag / keyword / token drop)
│   ├── estimator.py         # Zero-latency output-length heuristic
│   ├── models.py            # ModelConfig, SessionState, RoutingDecision
│   └── exceptions.py        # Custom exception hierarchy (+ ProviderError)
├── tests/
│   ├── conftest.py
│   ├── fake_gateway.py            # Local OpenAI-compatible HTTP server for offline tests
│   ├── test_cost_simulator.py     # 13 tests — formula correctness
│   ├── test_logic.py              # 42 tests — economic correctness end-to-end
│   ├── test_session.py            # 16 tests — state management + thread safety
│   ├── test_token_counter.py      # 25 tests — local counting accuracy
│   ├── test_router.py             # 40 tests — routing, model selection, compatibility
│   ├── test_providers.py          # 22 tests — presets, inference, key resolution
│   ├── test_catalog.py            # 31 tests — snapshot, parsing, discovery
│   ├── test_messages.py           # 28 tests — message normalization
│   ├── test_responses.py          # 32 tests — response/stream/usage normalization
│   ├── test_transport.py          # 34 tests — request building, client detection, HTTP client
│   ├── test_gateway_integration.py # 22 tests — end-to-end against local gateway
│   ├── test_models.py             # 13 tests — ModelConfig cost helpers, state
│   ├── test_exceptions.py         # 9 tests — exception hierarchy
│   └── test_packaging.py          # 4 tests — no anthropic import, no eager SDK import
├── examples/
│   ├── basic_usage.py       # Multi-turn OpenRouter example
│   ├── agent_loop.py        # 7-turn offline coding agent simulation
│   ├── model_selection.py   # Browse / register / pick models (offline)
│   ├── breakeven.py         # Break-even threshold table for common pairs
│   └── redis_session.py     # Persistent session backend template
├── pyproject.toml
└── README.md
```

---

## Running Tests

```bash
pip install -e ".[dev]"
pytest tests/ -v
# 331 tests, ~8 s
```

Test coverage by file:

| File | Tests | What it covers |
|---|---|---|
| `test_cost_simulator.py` | 13 | Break-even formula, cost arithmetic, compaction math |
| `test_logic.py` | 42 | Economic correctness, realistic simulations, edge cases, formula correction |
| `test_session.py` | 16 | State CRUD, compaction, TTL eviction, thread safety |
| `test_token_counter.py` | 25 | Local counting accuracy, OpenAI/messages-style content, no remote calls |
| `test_router.py` | 40 | Routing, sessions, audit trail, model selection, OpenAI surface, compatibility |
| `test_providers.py` | 22 | Provider presets, URL inference, env/key resolution |
| `test_catalog.py` | 31 | Built-in snapshot, OpenRouter payload parsing, resolution, refresh |
| `test_messages.py` | 28 | Message normalization, tool calls/results, images |
| `test_responses.py` | 32 | CloudResponse/CloudStream, usage/text extraction |
| `test_transport.py` | 34 | Request building, client detection, stdlib HTTP client vs local server, SDK factory |
| `test_gateway_integration.py` | 22 | Full router → local HTTP gateway: routing, discovery, streaming, zero-latency |
| `test_models.py` | 13 | ModelConfig cost helpers, ModelTier, state, audit dict |
| `test_exceptions.py` | 9 | Exception hierarchy, ProviderError |
| `test_packaging.py` | 4 | No anthropic import anywhere, no eager SDK imports, no import-time network |

All tests run offline: HTTP tests use a local `ThreadingHTTPServer` fake
gateway on `127.0.0.1`; SDK-specific tests are skipped when `openai` is not
installed (the zero-dependency `HttpChatClient` path covers the rest).

---

## Success Metric

Cloud wins if:

```
Total_Session_Cost_With_Cloud  <  Total_Session_Cost_On_Strong_Only
```

Not:

```
Cost_Per_Turn_With_Cheap  <  Cost_Per_Turn_With_Strong   ← this is the wrong metric
```

---

## Contributing

Pull requests are welcome! Please:

1. **Fork** the repo and create a feature branch
2. **Write tests first** — every change needs a test in the relevant `test_*.py` file
3. **Run the full suite** — all tests must pass (`pytest tests/ -v`)
4. **Check the math** — for any change to `cost_simulator.py`, include a hand-verified arithmetic example in the PR description
5. **Keep the formula sacred** — Cloud's correctness guarantee rests on the break-even formula. Document any deviation clearly.

```bash
git clone https://github.com/cloudyai-co/cloudy
cd cloudy
pip install -e ".[dev]"
pytest tests/ -v
```

---

## License

MIT © cloudyai
