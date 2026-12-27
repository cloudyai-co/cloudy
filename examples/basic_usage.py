"""
examples/basic_usage.py
────────────────────────────────────────────────────────────────────────────
Minimal Cloud router example using OpenRouter (or any OpenAI-compatible gateway).

Run:
    set OPENROUTER_API_KEY=sk-or-...
    python examples/basic_usage.py
"""

import os

import cloud
from cloud import CloudRouter

# ── Setup ─────────────────────────────────────────────────────────────────────

router = CloudRouter(
    provider="openrouter",                     # default; or "openai", "groq", "ollama", ...
    api_key=os.environ.get("OPENROUTER_API_KEY"),  # or rely on the env var alone
    strong_model="openai/gpt-6.3-astra",       # pinned by default
    cheap_model="google/gemini-3.8-flash",     # used only when math says so
    log_decisions=True,                        # emit routing decisions to logger
)

ratio = router.break_even_ratio()
print(f"Break-even H/N ratio: {ratio:.1f}")
print(f"  → switch only if history < {ratio:.0f}× new tokens\n")

# Any catalogue model can be chosen for a workflow:
print("Some cheap models available:")
for model in router.available_models(search="flash")[:5]:
    print(f"  {model.model_id:42s} ${model.input_price_per_1m:.3f}/M in  ${model.output_price_per_1m:.3f}/M out")
print()

# ── Single turn ───────────────────────────────────────────────────────────────

response = router.messages.create(
    model=cloud.AUTO,           # let Cloud decide — do NOT hardcode a model
    session_id="demo-session",  # links turns together for H tracking
    messages=[
        {"role": "user", "content": "Explain prompt caching in one paragraph."}
    ],
    max_tokens=300,
)

print("Response (messages-style):", response.content[0].text)
print("Response (OpenAI-style):  ", response.choices[0].message.content)
print("Usage:", response.usage)
print()
print("Routing decision:", response._cloud)

# ── Multi-turn agent loop ─────────────────────────────────────────────────────

SESSION = "agent-loop-demo"
conversation: list = []

turns = [
    "What is the capital of France?",
    "What is the population of that city?",
    "Write a 500-word travel guide about it.",      # longer output → may switch
    "Summarise your travel guide in one sentence.",
]

print("\n── Multi-turn loop ──────────────────────────────────")
for user_text in turns:
    conversation.append({"role": "user", "content": user_text})

    resp = router.messages.create(
        model=cloud.AUTO,
        session_id=SESSION,
        messages=conversation,
        max_tokens=1024,
    )
    assistant_text = resp.content[0].text
    conversation.append({"role": "assistant", "content": assistant_text})

    d = resp._cloud
    print(
        f"[turn {len(conversation)//2}] "
        f"model={d['selected_model']:26s} | "
        f"H={d['history_tokens']:>6} | "
        f"N={d['new_tokens']:>4} | "
        f"switched={d['switched']} | "
        f"reason={d['reason'][:60]}"
    )

stats = router.session_stats(SESSION)
print(f"\nSession total cost: ${stats['total_cost_usd']:.6f}")
print(f"Turns: {stats['turn_count']}")
