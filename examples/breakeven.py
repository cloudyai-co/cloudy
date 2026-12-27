"""
examples/breakeven.py
────────────────────────────────────────────────────────────────────────────
Print the H/N break-even threshold for common model pairs.

Run:
    python examples/breakeven.py
"""

from __future__ import annotations

from cloud import BUILTIN_MODELS, CostSimulator, ModelConfig, ModelTier

PAIRS = [
    # Built-in OpenRouter snapshot entries (uses their published cache-read prices)
    (BUILTIN_MODELS["openai/gpt-6.3-astra"], BUILTIN_MODELS["google/gemini-3.8-flash"]),
    (BUILTIN_MODELS["openai/gpt-6.3-astra"], BUILTIN_MODELS["deepseek/deepseek-v4.1-flash"]),
    # Generic pairs (default 10 % cache-read assumption)
    (ModelConfig("strong", ModelTier.STRONG, 15.0, 75.0), ModelConfig("cheap", ModelTier.CHEAP, 2.00, 10.0)),
    (ModelConfig("strong", ModelTier.STRONG, 5.0, 25.0), ModelConfig("cheap", ModelTier.CHEAP, 1.00, 5.0)),
    (ModelConfig("strong", ModelTier.STRONG, 3.0, 12.0), ModelConfig("cheap", ModelTier.CHEAP, 1.00, 4.0)),
    (ModelConfig("strong", ModelTier.STRONG, 2.0, 8.0), ModelConfig("cheap", ModelTier.CHEAP, 1.00, 4.0)),
]

print(f"{'Strong model':40s} {'Cheap model':34s} {'Threshold':>10s}")
print("-" * 88)
for strong, cheap in PAIRS:
    threshold = CostSimulator.break_even_history(strong, cheap)
    shown = "always" if threshold == float("inf") else f"{threshold:.2f}"
    print(f"{strong.model_id:40s} {cheap.model_id:34s} {shown:>10s}")
