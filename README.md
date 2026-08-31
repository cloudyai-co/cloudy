<div align="center">

# ☁️ Cloud

### The LLM router that actually works in long agentic sessions

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/tests-103%20passing-brightgreen.svg)](#running-tests)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Zero Dependencies](https://img.shields.io/badge/extra%20deps-zero-brightgreen.svg)](#install)

**Cloud is a drop-in replacement for `anthropic.Anthropic` that routes every API call to the most cost-effective model — mathematically proven, not guessed.**

[Why Cloud?](#the-problem) · [Quick Start](#quick-start) · [How It Works](#how-it-works) · [The Math](#the-math) · [API Reference](#api-reference) · [Contributing](#contributing)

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
pip install anthropic
pip install tiktoken        # optional — improves token count accuracy
git clone https://github.com/cloudyai/cloud
cd cloud && pip install -e .
```

### Two-line change from the vanilla SDK

```python
# Before
import anthropic
client = anthropic.Anthropic(api_key="sk-ant-...")

# After — that's it
import cloud
client = cloud.CloudRouter(api_key="sk-ant-...")
```

### Full example

```python
import cloud
from cloud import CloudRouter

router = CloudRouter(
    api_key="sk-ant-...",
    strong_model="claude-opus-4-6",
    cheap_model="claude-haiku-4-5-20251001",
    log_decisions=True,
)

# Use exactly like the Anthropic SDK — just add session_id and model=cloud.AUTO
response = router.messages.create(
    model=cloud.AUTO,          # let Cloud decide — don't hardcode a model
    session_id="my-agent",     # this is what lets Cloud track H across turns
    messages=[{"role": "user", "content": "Hello"}],
    max_tokens=1024,
)

print(response.content[0].text)

# Every response carries a full routing audit trail
d = response._cloud
print(f"Model:   {d['selected_model']}")
print(f"Reason:  {d['reason']}")
print(f"H tokens:{d['history_tokens']}  N tokens:{d['new_tokens']}")
print(f"H/N:     {d['h_over_n']:.1f}  threshold:{d['threshold']:.1f}")
print(f"Stay:   ${d['stay_cost_usd']:.6f}   Switch: ${d['switch_cost_usd']:.6f}")
```

---

## How It Works

### Architecture

```mermaid
flowchart TD
    A["Your Code<br/>router.messages.create"] -->|"session_id + messages"| B["☁️ CloudRouter"]

    subgraph Pipeline ["Zero-latency decision pipeline — pure Python, no extra I/O"]
        B --> C["SessionStateManager<br/>Load H, cache_warm, turn_count"]
        C --> D["TokenCounter<br/>Count N = new input tokens"]
        D --> E["CompactionDetector<br/>Is the cache already cold?"]
        E --> F["OutputEstimator<br/>Predict E = output tokens"]
        F --> G["CostSimulator<br/>Stay cost vs Switch cost"]
    end

    G -->|"selected model"| H["Anthropic API"]
    H -->|"response"| I["Update SessionState<br/>H += N + output_tokens"]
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
    LoadH --> CountN["Count N = new input tokens<br/>SDK → tiktoken → regex fallback"]
    CountN --> Compact{"Compaction<br/>detected?"}

    Compact -->|"Yes — cache already cold"| Reset["Reset H = 0<br/>Open free-switch window"]
    Reset --> Estimate
    Compact -->|"No"| Estimate["Estimate E = output tokens<br/>via zero-latency heuristic"]

    Estimate --> Cond1{"H / N  &lt;  threshold?<br/><br/>threshold = (Ps − Pc) / (Pc − 0.1·Ps)"}

    Cond1 -->|"No — cold-prefill penalty<br/>exceeds input savings"| PIN(["📌 PIN<br/>Stay on Strong model"])
    Cond1 -->|"Yes — ratio test passes"| Cond2{"output_savings<br/>&gt;<br/>extra_input_cost?"}

    Cond2 -->|"No — output too short<br/>to cover cache miss"| PIN
    Cond2 -->|"Yes — switch proven<br/>cheaper end-to-end"| SWITCH(["🔀 SWITCH<br/>Use Cheap model"])

    PIN --> API["Forward to Anthropic API"]
    SWITCH --> API
    API --> Update["H += N + actual_output_tokens<br/>cost += actual_cost"]

    style PIN fill:#ffebee,stroke:#f44336,stroke-width:2px
    style SWITCH fill:#e8f5e9,stroke:#4CAF50,stroke-width:2px
    style Reset fill:#e3f2fd,stroke:#2196F3,stroke-width:2px
    style Start fill:#fafafa,stroke:#888,stroke-width:1px
```

---

## The Math

### Why cache economics dominate

When you stay on the strong model, history tokens `H` are served from warm KV-cache at ~10% of the normal rate. When you switch, the new model has a cold cache and must read all `H` tokens at full price `Pc`.

```
Cost of STAYING  (warm cache):
  stay_input  = H × 0.10 × Ps / 1M  +  N × Ps / 1M
  stay_output = E × Os / 1M

Cost of SWITCHING  (cold cache penalty):
  switch_input  = (H + N) × Pc / 1M       ← pays full rate on ALL of H
  switch_output = E × Oc / 1M
```

### Condition 1 — H/N ratio test

Switch only if:

$$\frac{H}{N} \;<\; \frac{P_s - P_c}{P_c - 0.10 \cdot P_s}$$

| Symbol | Meaning |
|--------|---------|
| `H` | History tokens in context (served from cache on current model) |
| `N` | New tokens in this turn's input |
| `Ps` | Strong model input price (USD / 1M tokens) |
| `Pc` | Cheap model input price (USD / 1M tokens) |

### Condition 2 — Output savings test

Switch only if **both** conditions hold:

$$\text{extra\_input\_cost} \;<\; \text{output\_savings}$$

```
extra_input_cost = switch_input_cost − stay_input_cost
output_savings   = E × (Os − Oc) / 1M
```

Even when `H` is small, switching only makes sense if the output is long enough that cheap output pricing covers the cold-prefill penalty.

### Worked example — why naive routers fail

```
Model pair: Strong $5/M input, $25/M output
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

### The key insight — price ratio drives threshold

The threshold depends only on the **price ratio** (Ps/Pc), not absolute prices.  
Any 5:1 price pair gives threshold = 8.0, any 3:1 pair gives ≈ 2.86.

| Price pair | Ratio | Threshold | Switch if H < |
|---|---|---|---|
| $15 / $0.80 (Opus/Haiku) | 18.75:1 | ∞ | **Never** (denominator negative) |
| $5 / $1 | 5:1 | 8.0 | H < 8 × N |
| $3 / $1 | 3:1 | 2.86 | H < 2.86 × N |
| $2 / $1 | 2:1 | 1.11 | H < 1.11 × N |

> **Opus vs Haiku on real pricing:** the 10%-cache-read rate of Opus ($1.50/M) exceeds Haiku's full input price ($0.80/M). Switching is **never** beneficial regardless of session length — this is the edge case naive routers always miss.

---

## Cost Comparison — Cloud vs Naive Router

### 20-turn coding agent session

| Turn | Action | H tokens | Cloud | Naive | ∆ |
|------|--------|----------|-------|-------|---|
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
| **Equal or similar priced models** | May switch needlessly | Threshold → ∞, never switches |

---

## Component Reference

```mermaid
classDiagram
    class CloudRouter {
        +messages _MessagesProxy
        +strong_model str
        +cheap_model str
        +session_stats(id) dict
        +all_session_stats() list
        +reset_session(id)
        +delete_session(id)
        +break_even_ratio() float
        -_decide(session_id, kwargs) RoutingDecision
        -_route(**kwargs) Response
        -_route_stream(**kwargs) Stream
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

    CloudRouter --> SessionStateManager
    CloudRouter --> CostSimulator
    CloudRouter --> TokenCounter
    CloudRouter --> CompactionDetector
    CloudRouter --> OutputEstimator
    SessionStateManager --> SessionState
    CostSimulator --> RoutingDecision
```

---

## API Reference

### `CloudRouter`

```python
CloudRouter(
    api_key: str | None = None,          # falls back to ANTHROPIC_API_KEY
    strong_model: str = "claude-opus-4-6",
    cheap_model: str = "claude-haiku-4-5-20251001",
    model_configs: dict | None = None,   # add/override model pricing
    session_ttl_seconds: int = 3600,     # idle session eviction
    log_decisions: bool = False,         # INFO-level decision logging
    anthropic_client = None,             # share an existing client
    base_url: str | None = None,         # custom endpoint (e.g. LiteLLM)
)
```

### `router.messages.create`

Identical to `anthropic.messages.create` plus two extra kwargs:

| Extra kwarg | Type | Default | Purpose |
|---|---|---|---|
| `session_id` | `str` | `"default"` | Groups turns into one session for H tracking |
| `model` | `str` | `cloud.AUTO` | Use `cloud.AUTO` to let Cloud decide |
| `compaction` | `bool` | `False` | Signal a context reset — opens free-switch window |

### `response._cloud` — audit dict

```python
{
  "selected_model":       "claude-opus-4-6",
  "reason":               "PIN — H/N=300.0 ≥ threshold=8.0 ...",
  "switched":             False,
  "stay_cost_usd":        0.00312,
  "switch_cost_usd":      0.00614,
  "projected_savings_usd":0.0,
  "history_tokens":       60000,
  "new_tokens":           200,
  "estimated_output_tokens": 50,
  "h_over_n":             300.0,
  "threshold":            8.0,
  "extra_input_cost_usd": 0.00180,
  "output_savings_usd":   0.00020,
  "latency_ms":           341.2,
  "actual_input_tokens":  200,
  "actual_output_tokens": 48,
  "actual_cost_usd":      0.00312,
}
```

### Session helpers

```python
router.session_stats("my-agent")     # → dict with H, cost, turn_count, model
router.all_session_stats()           # → list of dicts for all live sessions
router.reset_session("my-agent")     # signal compaction — resets H
router.delete_session("my-agent")    # remove session from memory
router.break_even_ratio()            # → float, e.g. 8.0 for 5:1 price pair
```

---

## Configuration

### Custom model pricing

```python
from cloud import CloudRouter, ModelConfig, ModelTier

router = CloudRouter(
    model_configs={
        # Override a built-in model's price
        "claude-opus-4-6": ModelConfig(
            model_id="claude-opus-4-6",
            tier=ModelTier.STRONG,
            input_price_per_1m=12.00,    # your negotiated rate
            output_price_per_1m=60.00,
        ),
        # Add a custom / local model
        "my-local-llm": ModelConfig(
            model_id="my-local-llm",
            tier=ModelTier.CHEAP,
            input_price_per_1m=0.10,
            output_price_per_1m=0.40,
        ),
    },
    strong_model="claude-opus-4-6",
    cheap_model="my-local-llm",
    base_url="http://localhost:4000",    # LiteLLM / Ollama / custom proxy
)
```

### Built-in model catalogue

| Model | Tier | Input $/1M | Output $/1M |
|---|---|---|---|
| `claude-opus-4-8` | Strong | $15.00 | $75.00 |
| `claude-opus-4-7` | Strong | $15.00 | $75.00 |
| `claude-opus-4-6` | Strong | $15.00 | $75.00 |
| `claude-sonnet-4-6` | Strong | $3.00 | $15.00 |
| `claude-haiku-4-5-20251001` | Cheap | $0.80 | $4.00 |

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

router = CloudRouter(
    # inject your custom store
    anthropic_client=...,
)
router._sessions = RedisSessionManager(
    redis_url="redis://localhost:6379",
    default_model_id="claude-opus-4-6",
)
```

---

## Project Structure

```
cloud/
├── cloud/
│   ├── __init__.py          # Public API — CloudRouter, AUTO, ModelConfig …
│   ├── router.py            # CloudRouter + _MessagesProxy (drop-in client)
│   ├── session.py           # SessionStateManager — thread-safe, TTL eviction
│   ├── cost_simulator.py    # The break-even formula — the only rule that matters
│   ├── token_counter.py     # SDK → tiktoken → regex fallback chain
│   ├── compaction.py        # Compaction detection (flag / keyword / token drop)
│   ├── estimator.py         # Zero-latency output-length heuristic
│   └── models.py            # ModelConfig, SessionState, RoutingDecision
├── tests/
│   ├── test_cost_simulator.py   # 13 tests — formula correctness
│   ├── test_session.py          # 15 tests — state management + thread safety
│   ├── test_token_counter.py    # 15 tests — counting accuracy + mock leakage
│   ├── test_router.py           # 20 tests — integration with mock client
│   └── test_logic.py            # 40 tests — economic correctness end-to-end
├── examples/
│   ├── basic_usage.py       # Simple multi-turn example
│   └── agent_loop.py        # 20-turn coding agent simulation
├── pyproject.toml
└── README.md
```

---

## Running Tests

```bash
pip install pytest tiktoken
pytest tests/ -v
# 103 tests, ~0.8 s
```

Test coverage by file:

| File | Tests | What it covers |
|---|---|---|
| `test_cost_simulator.py` | 13 | Break-even formula, cost arithmetic, compaction math |
| `test_session.py` | 15 | State CRUD, compaction, TTL eviction, thread safety |
| `test_token_counter.py` | 15 | Counting accuracy, system prompts, mock leakage guard |
| `test_router.py` | 20 | Integration: routing, session tracking, audit trail |
| `test_logic.py` | 40 | Economic correctness, realistic simulations, edge cases |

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
3. **Run the full suite** — all 103 tests must pass
4. **Check the math** — for any change to `cost_simulator.py`, include a hand-verified arithmetic example in the PR description
5. **Keep the formula sacred** — Cloud's correctness guarantee rests on the break-even formula. Document any deviation clearly.

```bash
git clone https://github.com/cloudyai/cloud
cd cloud
pip install -e ".[dev]"
pytest tests/ -v
```

---

## License

MIT © cloudyai
