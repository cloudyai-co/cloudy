"""
tests/test_catalog.py
Model catalogue: built-in snapshot, gateway payload parsing, resolution,
tier/search filtering and explicit discovery.  No network calls (fetchers
are injected).
"""

from __future__ import annotations

import urllib.error

import pytest

from cloud.catalog import (
    BUILTIN_MODELS,
    ModelCatalog,
    parse_gateway_models,
)
from cloud.exceptions import ModelNotFoundError, ProviderError
from cloud.models import ModelConfig, ModelTier
from cloud.providers import ProviderConfig, get_provider


def _openrouter_payload():
    return {
        "data": [
            {
                "id": "acme/strong",
                "pricing": {
                    "prompt": "0.000003",
                    "completion": "0.000015",
                    "input_cache_read": "0.0000003",
                },
                "context_length": 200_000,
                "architecture": {"output_modalities": ["text"]},
            },
            {
                "id": "acme/cheap",
                "pricing": {"prompt": "0.0000005", "completion": "0.0000015"},
                "context_length": 128_000,
                "architecture": {"output_modalities": ["text"]},
            },
        ]
    }


# ─────────────────────────────────────────────────────────────────────────────
# Built-in snapshot
# ─────────────────────────────────────────────────────────────────────────────

class TestBuiltinCatalogue:
    def test_catalogue_spans_multiple_vendors(self):
        vendors = {mid.split("/")[0] for mid in BUILTIN_MODELS if "/" in mid}
        for vendor in ("openai", "google", "deepseek", "qwen", "mistralai", "x-ai"):
            assert vendor in vendors, f"missing vendor {vendor}"

    def test_not_only_claude_models(self):
        non_claude = [m for m in BUILTIN_MODELS if "claude" not in m]
        assert len(non_claude) >= 20

    def test_all_prices_are_non_negative(self):
        for mid, cfg in BUILTIN_MODELS.items():
            assert cfg.model_id == mid
            assert cfg.input_price_per_1m >= 0
            assert cfg.output_price_per_1m >= 0
            assert cfg.cache_read_price_per_1m >= 0
            assert cfg.context_window > 0

    def test_legacy_claude_ids_kept_for_backwards_compatibility(self):
        assert BUILTIN_MODELS["claude-opus-4-6"].tier is ModelTier.STRONG
        assert BUILTIN_MODELS["claude-haiku-4-5-20251001"].tier is ModelTier.CHEAP

    def test_openrouter_slugs_present(self):
        assert "openai/gpt-6.3-astra" in BUILTIN_MODELS
        assert "google/gemini-3.8-flash" in BUILTIN_MODELS


# ─────────────────────────────────────────────────────────────────────────────
# Gateway payload parsing
# ─────────────────────────────────────────────────────────────────────────────

class TestParseGatewayModels:
    def test_openrouter_prices_converted_to_per_million(self):
        parsed = parse_gateway_models(_openrouter_payload())
        strong = parsed["acme/strong"]
        assert strong.input_price_per_1m == pytest.approx(3.0)
        assert strong.output_price_per_1m == pytest.approx(15.0)
        assert strong.cache_read_price_per_1m == pytest.approx(0.3)
        assert strong.context_window == 200_000
        assert strong.tier is ModelTier.GENERAL

    def test_missing_cache_read_defaults_to_zero(self):
        parsed = parse_gateway_models(_openrouter_payload())
        assert parsed["acme/cheap"].cache_read_price_per_1m == 0.0

    def test_plain_openai_listing_has_no_pricing_and_is_skipped(self):
        payload = {"object": "list", "data": [{"id": "gpt-4o"}, {"id": "gpt-4o-mini"}]}
        assert parse_gateway_models(payload) == {}

    def test_negative_prices_are_skipped(self):
        payload = {"data": [{
            "id": "weird/dynamic",
            "pricing": {"prompt": "-1", "completion": "0.000001"},
        }]}
        assert parse_gateway_models(payload) == {}

    def test_non_numeric_prices_are_skipped(self):
        payload = {"data": [{
            "id": "weird/string",
            "pricing": {"prompt": "n/a", "completion": "0.000001"},
        }]}
        assert parse_gateway_models(payload) == {}

    def test_non_text_output_models_are_skipped(self):
        payload = {"data": [{
            "id": "google/lyria-4",
            "pricing": {"prompt": "0.0000015", "completion": "0.0000075"},
            "architecture": {"output_modalities": ["image"]},
        }]}
        assert parse_gateway_models(payload) == {}

    def test_free_models_are_kept(self):
        payload = {"data": [{
            "id": "acme/free",
            "pricing": {"prompt": "0", "completion": "0"},
        }]}
        parsed = parse_gateway_models(payload)
        assert "acme/free" in parsed
        assert parsed["acme/free"].input_price_per_1m == 0.0

    def test_bad_context_length_falls_back(self):
        payload = {"data": [{
            "id": "acme/m",
            "pricing": {"prompt": "0.000001", "completion": "0.000002"},
            "context_length": None,
        }]}
        parsed = parse_gateway_models(payload)
        assert parsed["acme/m"].context_window == 200_000

    def test_non_list_payload_returns_empty(self):
        assert parse_gateway_models(None) == {}
        assert parse_gateway_models("nope") == {}
        assert parse_gateway_models({"data": "nope"}) == {}

    def test_does_not_mutate_payload(self):
        payload = _openrouter_payload()
        snapshot = repr(payload)
        parse_gateway_models(payload)
        assert repr(payload) == snapshot


# ─────────────────────────────────────────────────────────────────────────────
# ModelCatalog resolution / filtering
# ─────────────────────────────────────────────────────────────────────────────

class TestModelCatalog:
    def _catalog(self):
        return ModelCatalog({
            "openai/gpt-6.3-astra": ModelConfig("openai/gpt-6.3-astra", ModelTier.STRONG, 8.0, 40.0),
            "google/gemini-3.8-flash": ModelConfig("google/gemini-3.8-flash", ModelTier.CHEAP, 0.825, 4.125),
            "deepseek/deepseek-v4.1-flash": ModelConfig("deepseek/deepseek-v4.1-flash", ModelTier.CHEAP, 0.05, 0.24),
        })

    def test_exact_match(self):
        cat = self._catalog()
        cfg = cat.resolve("openai/gpt-6.3-astra")
        assert cfg.input_price_per_1m == 8.0
        assert cfg.model_id == "openai/gpt-6.3-astra"

    def test_unique_suffix_match(self):
        cat = self._catalog()
        cfg = cat.resolve("gpt-6.3-astra")
        assert cfg is not None
        assert cfg.model_id == "gpt-6.3-astra"          # caller's ID is preserved
        assert cfg.input_price_per_1m == 8.0

    def test_suffix_must_match_whole_path_segment(self):
        cat = self._catalog()
        assert cat.resolve("astra") is None
        assert cat.resolve("6.3-astra") is None

    def test_ambiguous_suffix_returns_none(self):
        cat = ModelCatalog({
            "vendor-a/shared": ModelConfig("vendor-a/shared", ModelTier.GENERAL, 1.0, 2.0),
            "vendor-b/shared": ModelConfig("vendor-b/shared", ModelTier.GENERAL, 1.0, 2.0),
        })
        assert cat.resolve("shared") is None
        assert cat.resolve("vendor-a/shared") is not None

    def test_missing_model_raises_model_not_found(self):
        cat = self._catalog()
        with pytest.raises(ModelNotFoundError, match="does-not-exist"):
            cat.require("does-not-exist")

    def test_contains(self):
        cat = self._catalog()
        assert "openai/gpt-6.3-astra" in cat
        assert "gpt-6.3-astra" in cat
        assert "nope" not in cat

    def test_list_sorted_by_input_price(self):
        cat = self._catalog()
        ids = [m.model_id for m in cat.list()]
        assert ids == [
            "deepseek/deepseek-v4.1-flash",
            "google/gemini-3.8-flash",
            "openai/gpt-6.3-astra",
        ]

    def test_list_filters_by_tier(self):
        cat = self._catalog()
        assert [m.model_id for m in cat.list(tier=ModelTier.CHEAP)] == [
            "deepseek/deepseek-v4.1-flash",
            "google/gemini-3.8-flash",
        ]

    def test_list_filters_by_search_case_insensitive(self):
        cat = self._catalog()
        assert [m.model_id for m in cat.list(search="DEEPSEEK")] == ["deepseek/deepseek-v4.1-flash"]

    def test_register_and_update(self):
        cat = ModelCatalog()
        cat.register(ModelConfig("a/b", ModelTier.GENERAL, 1.0, 2.0))
        assert len(cat) == 1
        cat.update({"c/d": ModelConfig("c/d", ModelTier.GENERAL, 3.0, 4.0)})
        assert set(cat.ids()) == {"a/b", "c/d"}
        cat.register(ModelConfig("a/b", ModelTier.GENERAL, 9.0, 9.0))
        assert cat.get("a/b").input_price_per_1m == 9.0

    def test_discover_from_payload_offline(self):
        cat = ModelCatalog()
        added = cat.discover_from_payload(_openrouter_payload(), tier=ModelTier.CHEAP)
        assert {m.model_id for m in added} == {"acme/strong", "acme/cheap"}
        assert cat.get("acme/cheap").tier is ModelTier.CHEAP


# ─────────────────────────────────────────────────────────────────────────────
# Gateway discovery (injected fetcher)
# ─────────────────────────────────────────────────────────────────────────────

class TestRefreshFromGateway:
    def test_fetches_provider_models_url_with_auth(self):
        seen = {}

        def fetcher(url, headers, timeout):
            seen["url"] = url
            seen["headers"] = headers
            seen["timeout"] = timeout
            return _openrouter_payload()

        cat = ModelCatalog()
        count = cat.refresh_from_gateway(
            get_provider("openrouter"), api_key="sk-or-test", timeout=3.0, fetcher=fetcher
        )
        assert count == 2
        assert seen["url"] == "https://openrouter.ai/api/v1/models"
        assert seen["headers"]["Authorization"] == "Bearer sk-or-test"
        assert seen["headers"]["X-Title"] == "Cloud Router"
        assert seen["timeout"] == 3.0
        assert cat.resolve("acme/strong").input_price_per_1m == pytest.approx(3.0)

    def test_custom_base_url_used(self):
        seen = {}

        def fetcher(url, headers, timeout):
            seen["url"] = url
            return _openrouter_payload()

        cat = ModelCatalog()
        cat.refresh_from_gateway(
            ProviderConfig(name="openrouter", base_url="http://127.0.0.1:9999/v1/"),
            fetcher=fetcher,
        )
        assert seen["url"] == "http://127.0.0.1:9999/v1/models"

    def test_http_error_raises_provider_error(self):
        def fetcher(url, headers, timeout):
            raise urllib.error.HTTPError(url, 503, "Unavailable", {}, None)

        with pytest.raises(ProviderError) as exc_info:
            ModelCatalog().refresh_from_gateway(
                get_provider("openrouter"), fetcher=fetcher
            )
        assert exc_info.value.status_code == 503
        assert exc_info.value.provider == "openrouter"

    def test_connection_error_raises_provider_error(self):
        def fetcher(url, headers, timeout):
            raise urllib.error.URLError("connection refused")

        with pytest.raises(ProviderError, match="Failed to fetch model catalogue"):
            ModelCatalog().refresh_from_gateway(
                get_provider("openrouter"), fetcher=fetcher
            )

    def test_unpriced_payload_returns_zero_and_does_not_add(self):
        cat = ModelCatalog()
        count = cat.refresh_from_gateway(
            get_provider("openai"),
            fetcher=lambda url, headers, timeout: {"object": "list", "data": [{"id": "gpt-4o"}]},
        )
        assert count == 0
        assert len(cat) == 0
