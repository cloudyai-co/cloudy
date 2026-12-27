"""
examples/agent_loop.py
────────────────────────────────────────────────────────────────────────────
Simulated agentic coding assistant — demonstrates why per-prompt routing
is broken and how Cloud fixes it.

This example is fully offline: it injects a tiny fake OpenAI-compatible
client (``chat.completions.create``) and makes no network calls.

The pattern:
  • Turn 1:   Read task description          (~500 tok in,  ~200 tok out)
  • Turn 2-N: Tool calls + short replies     (~200 tok in,   ~50 tok out) ×N
  • Turn N+1: Context compaction             (H resets → free switch window)
  • Turn N+2: Write final file               (~300 tok in, ~2000 tok out)

With naive routing (difficulty-score each prompt):
  → turns 2-N look "easy" → route to the cheap model
  → but H grows to 60k+ by turn 5
  → each cheap call pays full cold-prefill on 60k tokens
  → total bill is 2-3× more than staying on the strong model

With Cloud:
  → turns 2-N: H/N >> threshold → PIN on Strong
  → compaction at turn N: H resets, free switch window
  → final file write (large output): switch to Cheap
"""

from __future__ import annotations

import textwrap
from types import SimpleNamespace

import cloud
from cloud import CloudRouter
from cloud.cost_simulator import CostSimulator
from cloud.models import ModelConfig, ModelTier

# ─────────────────────────────────────────────────────────────────────────────
# Model configs using the $5/$1 example from the spec
# (break-even = H < 8 × N with the default 10 % cache-read assumption)
# ─────────────────────────────────────────────────────────────────────────────

STRONG = ModelConfig("strong-5", ModelTier.STRONG, 5.0, 25.0)
CHEAP  = ModelConfig("cheap-1",  ModelTier.CHEAP,  1.0,  5.0)

print(f"Break-even ratio: {CostSimulator.break_even_history(STRONG, CHEAP):.1f}×")
print("  → only switch when H < 8 × N\n")


# ─────────────────────────────────────────────────────────────────────────────
# Fake OpenAI-compatible client (no network, no API key needed)
# ─────────────────────────────────────────────────────────────────────────────

class FakeCompletions:
    def __init__(self, usage_per_call):
        self._usage = list(usage_per_call)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        in_tok, out_tok = self._usage.pop(0)
        model = kwargs["model"]
        return {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "model": model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": f"[mock response from {model}]"},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": in_tok,
                "completion_tokens": out_tok,
                "total_tokens": in_tok + out_tok,
            },
        }


fake_client = SimpleNamespace(
    chat=SimpleNamespace(
        completions=FakeCompletions([
            (500, 200),    # Turn 1: read task
            (200, 50),     # Turn 2: tool result
            (200, 50),     # Turn 3: tool result
            (200, 50),     # Turn 4: tool result
            (200, 50),     # Turn 5: tool result
            (20, 10),      # Turn 6: compaction summary (H resets → free switch)
            (300, 2000),   # Turn 7: write file (small H, big output → switches)
        ])
    )
)

router = CloudRouter(
    strong_model=STRONG.model_id,
    cheap_model=CHEAP.model_id,
    model_configs={STRONG.model_id: STRONG, CHEAP.model_id: CHEAP},
    client=fake_client,
    log_decisions=False,
)

SESSION = "coding-agent"
conversation: list = []

turns = [
    # (user_text, note, compaction)
    ("Implement a Python B-tree with insert, delete, search.", "task description", False),
    ("[tool_result] file tree read: /src/btree/", "tool call", False),
    ("[tool_result] existing btree.py contents (empty)", "tool call", False),
    ("[tool_result] test suite found at /tests/", "tool call", False),
    ("[tool_result] lint passed with 0 errors", "tool call", False),
    ("[compaction] Conversation summary: B-tree module still empty; tests ready.", "compaction", True),
    ("Write the complete btree.py implementation now.", "file write — large output", False),
]

print("─── Simulated agentic session ────────────────────────────────────────")
print(f"{'Turn':>4}  {'Model':>12}  {'H':>7}  {'N':>5}  {'Switch':>6}  Note")
print("─" * 70)

naive_cost = 0.0   # naive: always switch to cheap when prompt looks easy
for i, (text, note, compaction) in enumerate(turns, 1):
    conversation.append({"role": "user", "content": text})

    resp = router.messages.create(
        model=cloud.AUTO,
        session_id=SESSION,
        messages=conversation,
        max_tokens=3000,
        compaction=compaction,
    )
    d = resp._cloud
    conversation.append({"role": "assistant", "content": f"[mock turn {i}]"})

    model_short = d["selected_model"].replace("strong-", "S·").replace("cheap-", "C·")
    switched = "YES ✓" if d["switched"] else "no"

    print(
        f"{i:>4}  {model_short:>12}  {d['history_tokens']:>7}  "
        f"{d['new_tokens']:>5}  {switched:>6}  {note}"
    )

    # Naive cost: would have switched to cheap on every "tool call" turn
    in_tok = d.get("actual_input_tokens", d["new_tokens"])
    out_tok = d.get("actual_output_tokens", 100)
    h = d["history_tokens"]
    naive_model = CHEAP if note == "tool call" else STRONG
    naive_cost += (
        (h + in_tok) * naive_model.input_price_per_token
        + out_tok * naive_model.output_price_per_token
    )

stats = router.session_stats(SESSION)
print()
print(f"Cloud total cost (tracked):  ${stats['total_cost_usd']:.6f}")
print(f"Naive router cost (estimate): ${naive_cost:.6f}")
print()
print(textwrap.dedent("""
    Key insight
    ───────────
    On turns 2-5 the naive router sees "easy" tool-call prompts and
    switches to Cheap.  But H grows quickly — so each cheap call pays
    full cold-prefill on the whole history, costing MORE than staying
    on Strong with a warm cache.

    Cloud pins to Strong until a compaction point or a genuinely large
    output turn where the output savings outweigh the cache-miss penalty.
"""))
