"""
cloud/catalog.py
─────────────────────────────────────────────────────────────────────────────
Model catalogue: built-in snapshot, custom registrations and live discovery.

The built-in catalogue is a *snapshot* of popular OpenRouter model IDs and
their list prices (USD per 1M tokens, captured 2026-12).  Prices and model
names change constantly, so the catalogue is deliberately not the only source
of truth:

  • Pass ``model_configs={...}`` to add or override any model (any ID works).
  • Call ``router.refresh_models()`` (or construct with ``discover_models=True``)
    to pull live pricing from the gateway's ``/models`` endpoint.  OpenRouter's
    public catalogue includes ``pricing.prompt``, ``pricing.completion`` and
    ``pricing.input_cache_read`` for every listed model.
  • Model IDs are resolved exactly first, then by unique ``/<suffix>`` match so
    direct providers can use bare IDs such as ``"gpt-6.3-astra"`` while the
    catalogue stores them as ``"openai/gpt-6.3-astra"``.

Discovery only ever runs when explicitly requested (at construction or via
``refresh_models()``) — never on the per-call routing path — so routing adds
zero network latency.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import urllib.error
import urllib.request
from dataclasses import replace
from typing import Any, Callable, Dict, List, Mapping, Optional

from .exceptions import ModelNotFoundError, ProviderError
from .models import ModelConfig, ModelTier
from .providers import ProviderConfig

logger = logging.getLogger("cloud")

#: Signature of the injectable HTTP fetcher used by discovery:
#: ``fetcher(url, headers, timeout) -> decoded JSON payload``.
Fetcher = Callable[[str, Dict[str, str], float], Any]


# ─────────────────────────────────────────────────────────────────────────────
# Built-in catalogue (snapshot — use refresh_models() for live pricing)
# ─────────────────────────────────────────────────────────────────────────────
# Model IDs use OpenRouter slugs (``vendor/model``); any other gateway ID can
# be added with ``model_configs`` or discovered live.

BUILTIN_MODELS: Dict[str, ModelConfig] = {
    # ── Strong tier ──────────────────────────────────────────────────────────
    "openai/gpt-6.3-astra": ModelConfig(
        model_id="openai/gpt-6.3-astra",
        tier=ModelTier.STRONG,
        input_price_per_1m=8.00,
        output_price_per_1m=40.00,
        cache_read_price_per_1m=0.40,
        context_window=1_050_000,
    ),
    "openai/gpt-6.2-sol-pro": ModelConfig(
        model_id="openai/gpt-6.2-sol-pro",
        tier=ModelTier.STRONG,
        input_price_per_1m=2.00,
        output_price_per_1m=10.00,
        cache_read_price_per_1m=0.10,
        context_window=1_050_000,
    ),
    "anthropic/claude-opus-5.6": ModelConfig(
        model_id="anthropic/claude-opus-5.6",
        tier=ModelTier.STRONG,
        input_price_per_1m=4.00,
        output_price_per_1m=20.00,
        cache_read_price_per_1m=0.20,
        context_window=1_000_000,
    ),
    "anthropic/claude-sonnet-5.6": ModelConfig(
        model_id="anthropic/claude-sonnet-5.6",
        tier=ModelTier.STRONG,
        input_price_per_1m=2.00,
        output_price_per_1m=10.00,
        cache_read_price_per_1m=0.10,
        context_window=1_000_000,
    ),
    "google/gemini-4-neon": ModelConfig(
        model_id="google/gemini-4-neon",
        tier=ModelTier.STRONG,
        input_price_per_1m=3.00,
        output_price_per_1m=15.00,
        cache_read_price_per_1m=0.15,
        context_window=1_048_576,
    ),
    "google/gemini-4-carbon": ModelConfig(
        model_id="google/gemini-4-carbon",
        tier=ModelTier.STRONG,
        input_price_per_1m=4.00,
        output_price_per_1m=20.00,
        cache_read_price_per_1m=0.20,
        context_window=1_048_576,
    ),
    "x-ai/grok-4.7": ModelConfig(
        model_id="x-ai/grok-4.7",
        tier=ModelTier.STRONG,
        input_price_per_1m=2.00,
        output_price_per_1m=6.00,
        cache_read_price_per_1m=0.50,
        context_window=500_000,
    ),
    "deepseek/deepseek-v4-pro": ModelConfig(
        model_id="deepseek/deepseek-v4-pro",
        tier=ModelTier.STRONG,
        input_price_per_1m=0.89,
        output_price_per_1m=1.5069,
        cache_read_price_per_1m=0.20,
        context_window=1_048_576,
    ),
    "qwen/qwen3.8-max-prime": ModelConfig(
        model_id="qwen/qwen3.8-max-prime",
        tier=ModelTier.STRONG,
        input_price_per_1m=4.00,
        output_price_per_1m=12.00,
        cache_read_price_per_1m=0.50,
        context_window=1_000_000,
    ),
    "z-ai/glm-5.4": ModelConfig(
        model_id="z-ai/glm-5.4",
        tier=ModelTier.STRONG,
        input_price_per_1m=1.40,
        output_price_per_1m=4.40,
        cache_read_price_per_1m=0.26,
        context_window=1_048_576,
    ),
    "moonshotai/kimi-k3.1-pro": ModelConfig(
        model_id="moonshotai/kimi-k3.1-pro",
        tier=ModelTier.STRONG,
        input_price_per_1m=0.30,
        output_price_per_1m=8.00,
        cache_read_price_per_1m=0.15,
        context_window=1_048_576,
    ),
    "minimax/minimax-m4": ModelConfig(
        model_id="minimax/minimax-m4",
        tier=ModelTier.STRONG,
        input_price_per_1m=0.80,
        output_price_per_1m=3.10,
        cache_read_price_per_1m=0.05,
        context_window=1_048_576,
    ),
    "mistralai/mistral-large-4-0": ModelConfig(
        model_id="mistralai/mistral-large-4-0",
        tier=ModelTier.STRONG,
        input_price_per_1m=0.70,
        output_price_per_1m=2.10,
        cache_read_price_per_1m=0.07,
        context_window=1_048_576,
    ),
    "amazon/ergo-1.0": ModelConfig(
        model_id="amazon/ergo-1.0",
        tier=ModelTier.STRONG,
        input_price_per_1m=1.00,
        output_price_per_1m=3.00,
        cache_read_price_per_1m=0.03,
        context_window=1_048_576,
    ),
    "meta/muse-spark-open": ModelConfig(
        model_id="meta/muse-spark-open",
        tier=ModelTier.STRONG,
        input_price_per_1m=1.25,
        output_price_per_1m=4.25,
        cache_read_price_per_1m=0.15,
        context_window=1_048_576,
    ),
    "cohere/command-a-plus": ModelConfig(
        model_id="cohere/command-a-plus",
        tier=ModelTier.STRONG,
        input_price_per_1m=0.30,
        output_price_per_1m=1.50,
        cache_read_price_per_1m=0.15,
        context_window=192_000,
    ),

    # ── Cheap tier ───────────────────────────────────────────────────────────
    "openai/gpt-6.1-terra": ModelConfig(
        model_id="openai/gpt-6.1-terra",
        tier=ModelTier.CHEAP,
        input_price_per_1m=1.00,
        output_price_per_1m=5.00,
        cache_read_price_per_1m=0.05,
        context_window=1_050_000,
    ),
    "openai/gpt-6-luna": ModelConfig(
        model_id="openai/gpt-6-luna",
        tier=ModelTier.CHEAP,
        input_price_per_1m=0.10,
        output_price_per_1m=0.50,
        cache_read_price_per_1m=0.01,
        context_window=1_050_000,
    ),
    "openai/gpt-5.4-mini": ModelConfig(
        model_id="openai/gpt-5.4-mini",
        tier=ModelTier.CHEAP,
        input_price_per_1m=0.75,
        output_price_per_1m=4.50,
        cache_read_price_per_1m=0.075,
        context_window=400_000,
    ),
    "openai/gpt-5.4-nano": ModelConfig(
        model_id="openai/gpt-5.4-nano",
        tier=ModelTier.CHEAP,
        input_price_per_1m=0.20,
        output_price_per_1m=1.25,
        cache_read_price_per_1m=0.02,
        context_window=400_000,
    ),
    "anthropic/claude-haiku-5.5": ModelConfig(
        model_id="anthropic/claude-haiku-5.5",
        tier=ModelTier.CHEAP,
        input_price_per_1m=0.10,
        output_price_per_1m=0.50,
        cache_read_price_per_1m=0.01,
        context_window=1_000_000,
    ),
    "google/gemini-3.1-flash-lite": ModelConfig(
        model_id="google/gemini-3.1-flash-lite",
        tier=ModelTier.CHEAP,
        input_price_per_1m=0.25,
        output_price_per_1m=1.50,
        cache_read_price_per_1m=0.025,
        context_window=1_048_576,
    ),
    "google/gemini-3.5-flash-lite": ModelConfig(
        model_id="google/gemini-3.5-flash-lite",
        tier=ModelTier.CHEAP,
        input_price_per_1m=0.30,
        output_price_per_1m=2.50,
        cache_read_price_per_1m=0.03,
        context_window=1_048_576,
    ),
    "google/gemini-3.8-flash": ModelConfig(
        model_id="google/gemini-3.8-flash",
        tier=ModelTier.CHEAP,
        input_price_per_1m=0.825,
        output_price_per_1m=4.125,
        cache_read_price_per_1m=0.0825,
        context_window=1_048_576,
    ),
    "google/gemma-4-31b-it": ModelConfig(
        model_id="google/gemma-4-31b-it",
        tier=ModelTier.CHEAP,
        input_price_per_1m=0.069,
        output_price_per_1m=0.116,
        cache_read_price_per_1m=0.034,
        context_window=262_144,
    ),
    "deepseek/deepseek-v4.1-flash": ModelConfig(
        model_id="deepseek/deepseek-v4.1-flash",
        tier=ModelTier.CHEAP,
        input_price_per_1m=0.05,
        output_price_per_1m=0.24,
        cache_read_price_per_1m=0.018,
        context_window=1_048_576,
    ),
    "deepseek/deepseek-v4.1-flash-1214": ModelConfig(
        model_id="deepseek/deepseek-v4.1-flash-1214",
        tier=ModelTier.CHEAP,
        input_price_per_1m=0.02,
        output_price_per_1m=0.10,
        cache_read_price_per_1m=0.018,
        context_window=1_048_576,
    ),
    "qwen/qwen4-35b-a3b": ModelConfig(
        model_id="qwen/qwen4-35b-a3b",
        tier=ModelTier.CHEAP,
        input_price_per_1m=0.02,
        output_price_per_1m=0.15,
        context_window=1_048_576,
    ),
    "qwen/qwen3.7-flash": ModelConfig(
        model_id="qwen/qwen3.7-flash",
        tier=ModelTier.CHEAP,
        input_price_per_1m=0.03,
        output_price_per_1m=0.13,
        cache_read_price_per_1m=0.006,
        context_window=1_000_000,
    ),
    "mistralai/mistral-5-nano": ModelConfig(
        model_id="mistralai/mistral-5-nano",
        tier=ModelTier.CHEAP,
        input_price_per_1m=0.042,
        output_price_per_1m=0.12,
        cache_read_price_per_1m=0.005,
        context_window=1_048_576,
    ),
    "mistralai/mistral-5-flash": ModelConfig(
        model_id="mistralai/mistral-5-flash",
        tier=ModelTier.CHEAP,
        input_price_per_1m=0.084,
        output_price_per_1m=0.24,
        cache_read_price_per_1m=0.01,
        context_window=1_048_576,
    ),
    "meta/muse-ember": ModelConfig(
        model_id="meta/muse-ember",
        tier=ModelTier.CHEAP,
        input_price_per_1m=0.10,
        output_price_per_1m=0.50,
        cache_read_price_per_1m=0.004,
        context_window=1_048_576,
    ),
    "z-ai/glm-5.3-flash": ModelConfig(
        model_id="z-ai/glm-5.3-flash",
        tier=ModelTier.CHEAP,
        input_price_per_1m=0.075,
        output_price_per_1m=0.25,
        cache_read_price_per_1m=0.015,
        context_window=1_048_576,
    ),
    "minimax/minimax-m3.1-flash": ModelConfig(
        model_id="minimax/minimax-m3.1-flash",
        tier=ModelTier.CHEAP,
        input_price_per_1m=0.15,
        output_price_per_1m=0.60,
        cache_read_price_per_1m=0.015,
        context_window=1_048_576,
    ),
    "nvidia/nemotron-3.5-lightning": ModelConfig(
        model_id="nvidia/nemotron-3.5-lightning",
        tier=ModelTier.CHEAP,
        input_price_per_1m=0.025,
        output_price_per_1m=0.10,
        cache_read_price_per_1m=0.005,
        context_window=262_144,
    ),
    "amazon/nova-micro-v1": ModelConfig(
        model_id="amazon/nova-micro-v1",
        tier=ModelTier.CHEAP,
        input_price_per_1m=0.035,
        output_price_per_1m=0.14,
        context_window=128_000,
    ),
    "meta-llama/llama-3.3-70b-instruct": ModelConfig(
        model_id="meta-llama/llama-3.3-70b-instruct",
        tier=ModelTier.CHEAP,
        input_price_per_1m=0.59,
        output_price_per_1m=0.79,
        cache_read_price_per_1m=0.295,
        context_window=131_072,
    ),
    "microsoft/phi-4": ModelConfig(
        model_id="microsoft/phi-4",
        tier=ModelTier.CHEAP,
        input_price_per_1m=0.07,
        output_price_per_1m=0.14,
        context_window=16_384,
    ),
    "cohere/command-r7b-12-2024": ModelConfig(
        model_id="cohere/command-r7b-12-2024",
        tier=ModelTier.CHEAP,
        input_price_per_1m=0.0375,
        output_price_per_1m=0.15,
        context_window=128_000,
    ),

    # ── Legacy direct-provider IDs (kept for backwards compatibility) ───────
    "claude-opus-4-8": ModelConfig(
        model_id="claude-opus-4-8",
        tier=ModelTier.STRONG,
        input_price_per_1m=15.00,
        output_price_per_1m=75.00,
        cache_write_price_per_1m=18.75,
        cache_read_price_per_1m=1.50,
    ),
    "claude-opus-4-7": ModelConfig(
        model_id="claude-opus-4-7",
        tier=ModelTier.STRONG,
        input_price_per_1m=15.00,
        output_price_per_1m=75.00,
        cache_write_price_per_1m=18.75,
        cache_read_price_per_1m=1.50,
    ),
    "claude-opus-4-6": ModelConfig(
        model_id="claude-opus-4-6",
        tier=ModelTier.STRONG,
        input_price_per_1m=15.00,
        output_price_per_1m=75.00,
        cache_write_price_per_1m=18.75,
        cache_read_price_per_1m=1.50,
    ),
    "claude-sonnet-4-6": ModelConfig(
        model_id="claude-sonnet-4-6",
        tier=ModelTier.STRONG,
        input_price_per_1m=3.00,
        output_price_per_1m=15.00,
        cache_write_price_per_1m=3.75,
        cache_read_price_per_1m=0.30,
    ),
    "claude-haiku-4-5-20251001": ModelConfig(
        model_id="claude-haiku-4-5-20251001",
        tier=ModelTier.CHEAP,
        input_price_per_1m=0.80,
        output_price_per_1m=4.00,
        cache_write_price_per_1m=1.00,
        cache_read_price_per_1m=0.08,
    ),
}


# ─────────────────────────────────────────────────────────────────────────────
# Gateway payload parsing
# ─────────────────────────────────────────────────────────────────────────────

def _to_float(value: Any) -> Optional[float]:
    """Best-effort conversion of a gateway price field to float."""
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result):   # NaN / inf
        return None
    return result


def _is_text_model(item: Mapping[str, Any]) -> bool:
    """False for models that only produce images / audio / video."""
    architecture = item.get("architecture")
    if not isinstance(architecture, Mapping):
        return True
    outputs = architecture.get("output_modalities")
    if isinstance(outputs, (list, tuple)) and outputs:
        return "text" in outputs
    return True


def parse_gateway_models(
    payload: Any,
    *,
    default_tier: ModelTier = ModelTier.GENERAL,
) -> Dict[str, ModelConfig]:
    """
    Parse a gateway ``/models`` payload into ``ModelConfig`` objects.

    Understands OpenRouter's catalogue (``data[].pricing.prompt`` /
    ``pricing.completion`` / ``pricing.input_cache_read`` in USD per token)
    and tolerates plain OpenAI-style listings (which carry no pricing and are
    therefore skipped, because Cloud cannot route on unknown prices).

    Returns a dict keyed by model ID.
    """
    items: Any = payload
    if isinstance(payload, Mapping):
        items = payload.get("data")
        if items is None:
            items = payload.get("models")
    if not isinstance(items, (list, tuple)):
        return {}

    out: Dict[str, ModelConfig] = {}
    for item in items:
        if not isinstance(item, Mapping):
            continue
        model_id = item.get("id")
        if not isinstance(model_id, str) or not model_id:
            continue
        pricing = item.get("pricing")
        if not isinstance(pricing, Mapping):
            continue
        prompt = _to_float(pricing.get("prompt"))
        completion = _to_float(pricing.get("completion"))
        if prompt is None or completion is None:
            continue
        if prompt < 0 or completion < 0:
            continue
        if not _is_text_model(item):
            continue

        cache_read = _to_float(pricing.get("input_cache_read"))
        cache_write = _to_float(pricing.get("input_cache_write"))

        ctx = item.get("context_length")
        if not isinstance(ctx, int) or ctx <= 0:
            top = item.get("top_provider")
            ctx = top.get("context_length") if isinstance(top, Mapping) else None
        if not isinstance(ctx, int) or ctx <= 0:
            ctx = 200_000

        out[model_id] = ModelConfig(
            model_id=model_id,
            tier=default_tier,
            input_price_per_1m=round(prompt * 1_000_000, 9),
            output_price_per_1m=round(completion * 1_000_000, 9),
            cache_write_price_per_1m=round(cache_write * 1_000_000, 9) if cache_write and cache_write > 0 else 0.0,
            cache_read_price_per_1m=round(cache_read * 1_000_000, 9) if cache_read and cache_read > 0 else 0.0,
            context_window=ctx,
        )
    return out


def _default_fetcher(url: str, headers: Dict[str, str], timeout: float) -> Any:
    """GET *url* and decode JSON using only the standard library."""
    request = urllib.request.Request(
        url,
        headers={"Accept": "application/json", "User-Agent": "cloud-router", **headers},
        method="GET",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read().decode("utf-8")
    return json.loads(raw)


# ─────────────────────────────────────────────────────────────────────────────
# ModelCatalog
# ─────────────────────────────────────────────────────────────────────────────

class ModelCatalog:
    """
    Thread-safe collection of :class:`ModelConfig` objects.

    Resolution order for a model ID:
      1. exact match (``"openai/gpt-6.3-astra"``)
      2. unique suffix match after a ``/`` (``"gpt-6.3-astra"`` → the entry
         above), returned with ``model_id`` set to the requested ID so the
         gateway receives exactly what the caller asked for.
    """

    def __init__(self, models: Optional[Mapping[str, ModelConfig]] = None) -> None:
        self._lock = threading.RLock()
        self._models: Dict[str, ModelConfig] = dict(models or {})

    # ── container protocol ─────────────────────────────────────────────────
    def __len__(self) -> int:
        with self._lock:
            return len(self._models)

    def __contains__(self, model_id: object) -> bool:
        return isinstance(model_id, str) and self.resolve(model_id) is not None

    # ── reads ──────────────────────────────────────────────────────────────
    def get(self, model_id: str) -> Optional[ModelConfig]:
        """Exact-match lookup (no suffix matching)."""
        with self._lock:
            return self._models.get(model_id)

    def resolve(self, model_id: str) -> Optional[ModelConfig]:
        """Exact lookup, then unique ``/<suffix>`` match."""
        with self._lock:
            cfg = self._models.get(model_id)
            if cfg is not None:
                return cfg
            suffix = "/" + model_id
            matches = [c for k, c in self._models.items() if k.endswith(suffix)]
        if len(matches) == 1:
            return replace(matches[0], model_id=model_id)
        return None

    def require(self, model_id: str) -> ModelConfig:
        """Like :meth:`resolve` but raises :class:`ModelNotFoundError`."""
        cfg = self.resolve(model_id)
        if cfg is None:
            raise ModelNotFoundError(
                f"Model '{model_id}' not found in model catalogue. "
                f"Add it via the `model_configs` parameter, or construct with "
                f"discover_models=True / call router.refresh_models() to pull "
                f"live pricing from the gateway."
            )
        return cfg

    def ids(self) -> List[str]:
        with self._lock:
            return sorted(self._models)

    def list(
        self,
        tier: Optional[ModelTier] = None,
        search: Optional[str] = None,
    ) -> List[ModelConfig]:
        """
        Return catalogue entries, optionally filtered by tier and/or a
        case-insensitive substring of the model ID.

        Sorted by input price ascending (cheapest first), then model ID.
        """
        with self._lock:
            items = list(self._models.values())
        if tier is not None:
            items = [m for m in items if m.tier == tier]
        if search:
            needle = search.lower()
            items = [m for m in items if needle in m.model_id.lower()]
        return sorted(items, key=lambda m: (m.input_price_per_1m, m.model_id))

    # ── writes ─────────────────────────────────────────────────────────────
    def register(self, config: ModelConfig) -> None:
        """Add or replace a single model configuration."""
        with self._lock:
            self._models[config.model_id] = config

    def update(self, configs: Mapping[str, ModelConfig]) -> None:
        """Add or replace several model configurations."""
        with self._lock:
            self._models.update(configs)

    # ── discovery ──────────────────────────────────────────────────────────
    def refresh_from_gateway(
        self,
        provider: ProviderConfig,
        api_key: str = "",
        timeout: float = 10.0,
        fetcher: Optional[Fetcher] = None,
        tier: ModelTier = ModelTier.GENERAL,
    ) -> int:
        """
        Fetch ``{provider.base_url}/models`` and merge any priced models into
        this catalogue.  Returns the number of models parsed.

        This is an explicit I/O operation (construction time or manual
        refresh) — it is never called from the routing hot path.
        """
        url = provider.models_url()
        headers: Dict[str, str] = dict(provider.default_headers)
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        do_fetch = fetcher or _default_fetcher
        try:
            payload = do_fetch(url, headers, timeout)
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:500]
            except Exception:   # pragma: no cover - defensive
                pass
            raise ProviderError(
                f"Failed to fetch model catalogue from {url}: HTTP {exc.code} {detail}".strip(),
                status_code=exc.code,
                body=detail or None,
                provider=provider.name,
            ) from exc
        except (urllib.error.URLError, OSError, ValueError) as exc:
            raise ProviderError(
                f"Failed to fetch model catalogue from {url}: {exc}",
                provider=provider.name,
            ) from exc

        parsed = parse_gateway_models(payload, default_tier=tier)
        if parsed:
            self.update(parsed)
        return len(parsed)

    def discover_from_payload(
        self,
        payload: Any,
        *,
        tier: ModelTier = ModelTier.GENERAL,
        overwrite: bool = True,
    ) -> List[ModelConfig]:
        """
        Merge models from an already-fetched gateway payload (offline helper,
        useful for tests and for caching a catalogue on disk).
        """
        parsed = parse_gateway_models(payload, default_tier=tier)
        with self._lock:
            for mid, cfg in parsed.items():
                if overwrite or mid not in self._models:
                    self._models[mid] = cfg
        return list(parsed.values())
