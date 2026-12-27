"""
examples/model_selection.py
────────────────────────────────────────────────────────────────────────────
Browse the built-in model catalogue, register any model from any gateway,
and pick the models your workflow needs.

Works fully offline — no API key or network required.

To load live pricing for every model a gateway offers::

    from cloud import CloudRouter
    router = CloudRouter(provider="openrouter", api_key="sk-or-...", discover_models=True)
    for m in router.available_models(search="deepseek"):
        print(m.model_id, m.input_price_per_1m, m.output_price_per_1m)
"""

from __future__ import annotations

import sys

from cloud import BUILTIN_MODELS, ModelCatalog, ModelConfig, ModelTier

catalog = ModelCatalog(BUILTIN_MODELS)
print(f"{len(catalog)} built-in models\n")

print("Strong tier (cheapest input price first):")
for m in catalog.list(tier=ModelTier.STRONG)[:8]:
    print(f"  {m.model_id:42s} ${m.input_price_per_1m:>8.3f} in  ${m.output_price_per_1m:>8.3f} out")

print("\nCheap tier (cheapest input price first):")
for m in catalog.list(tier=ModelTier.CHEAP)[:8]:
    print(f"  {m.model_id:42s} ${m.input_price_per_1m:>8.3f} in  ${m.output_price_per_1m:>8.3f} out")

# ── Register any custom model (fine-tune, private deployment, new release) ──
custom = ModelConfig(
    model_id="my-org/my-finetune",
    tier=ModelTier.CHEAP,
    input_price_per_1m=0.05,
    output_price_per_1m=0.20,
    cache_read_price_per_1m=0.005,
    context_window=128_000,
)
catalog.register(custom)

# Unique suffix lookup: "my-finetune" resolves to "my-org/my-finetune"
resolved = catalog.resolve("my-finetune")
print(f"\nResolved suffix 'my-finetune' → {resolved.model_id} (${resolved.input_price_per_1m}/M in)")

# ── Optional live refresh from OpenRouter's public catalogue ─────────────────
if "--refresh" in sys.argv:
    from cloud.providers import get_provider

    live = ModelCatalog()
    count = live.refresh_from_gateway(get_provider("openrouter"), timeout=15.0)
    print(f"\nFetched {count} live models from OpenRouter")
    for m in live.list(search="deepseek")[:5]:
        print(f"  {m.model_id:42s} ${m.input_price_per_1m:>8.3f} in  ${m.output_price_per_1m:>8.3f} out")
