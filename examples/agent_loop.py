"""
examples/agent_loop.py
────────────────────────────────────────────────────────────────────────────
Simulated agentic coding assistant — demonstrates why per-prompt routing
is broken and how Cloud fixes it.

The pattern:
  • Turn 1:   Read task description          (~500 tok in,  ~200 tok out)
  • Turn 2-N: Tool calls + short replies     (~200 tok in,   ~50 tok out) ×N
  • Turn N+1: Write final file               (~300 tok in, ~2000 tok out)

With naive routing (difficulty-score each prompt):
  → turns 2-N look "easy" → route to Haiku
  → but H grows to 60k+ by turn 5
  → each Haiku call pays full cold-prefill on 60k tokens
  → total bill is 2-3× more than staying on Opus

With Cloud:
  → turns 2-N: H/N >> threshold → PIN on Opus
  → compaction at turn M: H resets, free switch window
  → turn N+1 (file write, large output): switch to Haiku
"""

from __future__ import annotations

import os
import textwrap
from unittest.mock import MagicMock

import cloud
from cloud import CloudRouter
from cloud.models import ModelConfig, ModelTier
from cloud.cost_simulator import CostSimulator

# ─────────────────────────────────────────────────────────────────────────────
# Model configs using the $5/$1 example from the spec
# (breakeven = H < 8 × N)
# ─────────────────────────────────────────────────────────────────────────────

STRONG = ModelConfig("strong-5", ModelTier.STRONG, 5.0, 25.0)
CHEAP  = ModelConfig("cheap-1",  ModelTier.CHEAP,  1.0,  5.0)

print(f"Break-even ratio: {CostSimulator.break_even_history(STRONG, CHEAP):.1f}×")
print(f"  → only switch when H < 8 × N\n")

# ─────────────────────────────────────────────────────────────────────────────
# Simulate session without real API calls
# ─────────────────────────────────────────────────────────────────────────────

mock_client = MagicMock()

def make_response(model, in_tok, out_tok):
    r = MagicMock()
    r.model = model
    r.usage = MagicMock(input_tokens=in_tok, output_tokens=out_tok)
    r.content = [MagicMock(type="text", text=f"[mock response from {model}]")]
    return r

mock_client.messages.create.side_effect = [
    make_response(STRONG.model_id, 500,  200),   # Turn 1: read task
    make_response(STRONG.model_id, 200,   50),   # Turn 2: tool result
    make_response(STRONG.model_id, 200,   50),   # Turn 3: tool result
    make_response(STRONG.model_id, 200,   50),   # Turn 4: tool result
    make_response(STRONG.model_id, 200,   50),   # Turn 5: tool result
    make_response(CHEAP.model_id,  300, 2000),   # Turn 6: write file (switched)
]

router = CloudRouter(
    strong_model=STRONG.model_id,
    cheap_model=CHEAP.model_id,
    model_configs={STRONG.model_id: STRONG, CHEAP.model_id: CHEAP},
    anthropic_client=mock_client,
    log_decisions=False,
)

SESSION = "coding-agent"
conversation: list = []

turns = [
    # (user_text, note, expected_output_tokens)
    ("Implement a Python B-tree with insert, delete, search.", "task description", 200),
    ("[tool_result] file tree read: /src/btree/", "tool call", 50),
    ("[tool_result] existing btree.py contents (empty)", "tool call", 50),
    ("[tool_result] test suite found at /tests/", "tool call", 50),
    ("[tool_result] lint passed with 0 errors", "tool call", 50),
    ("Write the complete btree.py implementation now.", "file write — large output", 2000),
]

print("─── Simulated agentic session ────────────────────────────────────────")
print(f"{'Turn':>4}  {'Model':>12}  {'H':>7}  {'N':>5}  {'Switch':>6}  Note")
print("─" * 70)

naive_cost  = 0.0   # naive: always switch cheap when prompt looks easy
cloud_cost  = 0.0

for i, (text, note, _est_out) in enumerate(turns, 1):
    conversation.append({"role": "user", "content": text})

    resp = router.messages.create(
        model=cloud.AUTO,
        session_id=SESSION,
        messages=conversation,
        max_tokens=3000,
    )
    d = resp._cloud
    conversation.append({"role": "assistant", "content": f"[mock turn {i}]"})

    model_short = d["selected_model"].replace("strong-", "S·").replace("cheap-", "C·")
    switched    = "YES ✓" if d["switched"] else "no"

    print(
        f"{i:>4}  {model_short:>12}  {d['history_tokens']:>7}  "
        f"{d['new_tokens']:>5}  {switched:>6}  {note}"
    )

    cloud_cost += d.get("actual_cost_usd", d["stay_cost_usd"])

    # Naive cost: would have switched to cheap on turns 2-5
    in_tok  = d.get("actual_input_tokens", d["new_tokens"])
    out_tok = d.get("actual_output_tokens", 100)
    h       = d["history_tokens"]
    naive_model = CHEAP if note == "tool call" else STRONG
    naive_cost += (
        (h + in_tok) * naive_model.input_price_per_token +
        out_tok      * naive_model.output_price_per_token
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
    switches to Cheap.  But H ≈ 60k by then — so each cheap call pays
    full cold-prefill on 60k tokens, costing MORE than staying on Strong.

    Cloud pins to Strong until a compaction point or a genuinely large
    output turn where the output savings outweigh the cache-miss penalty.
"""))
