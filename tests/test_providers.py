"""
tests/test_providers.py
Provider presets, base-URL inference and API-key resolution.
No network calls.
"""

from __future__ import annotations

import pytest

from cloud.exceptions import ConfigurationError
from cloud.providers import (
    DEFAULT_PROVIDER,
    PROVIDERS,
    ProviderConfig,
    get_provider,
    infer_provider_from_url,
    list_providers,
    resolve_api_key,
    resolve_provider,
)

ENV_KEYS = (
    "CLOUD_PROVIDER",
    "CLOUD_API_KEY",
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
    "DEEPSEEK_API_KEY",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


# ─────────────────────────────────────────────────────────────────────────────
# Presets
# ─────────────────────────────────────────────────────────────────────────────

class TestPresets:
    def test_default_provider_is_openrouter(self):
        assert DEFAULT_PROVIDER == "openrouter"
        cfg = resolve_provider()
        assert cfg.name == "openrouter"
        assert cfg.base_url == "https://openrouter.ai/api/v1"
        assert cfg.api_key_env == "OPENROUTER_API_KEY"

    def test_openrouter_attribution_headers_present(self):
        cfg = get_provider("openrouter")
        assert cfg.default_headers.get("HTTP-Referer") == "https://cloudyai.com"
        assert cfg.default_headers.get("X-Title") == "Cloud Router"

    def test_openai_uses_max_completion_tokens(self):
        cfg = get_provider("openai")
        assert cfg.base_url == "https://api.openai.com/v1"
        assert cfg.max_tokens_param == "max_completion_tokens"

    def test_openrouter_uses_max_tokens(self):
        assert get_provider("openrouter").max_tokens_param == "max_tokens"

    def test_provider_lookup_is_case_insensitive(self):
        assert get_provider("OpenRouter").name == "openrouter"
        assert get_provider("  GROQ ").name == "groq"

    def test_unknown_provider_raises_configuration_error(self):
        with pytest.raises(ConfigurationError, match="Unknown provider 'nope'"):
            get_provider("nope")

    def test_known_gateways_available(self):
        names = list_providers()
        for expected in (
            "openrouter", "openai", "gemini", "groq", "together", "fireworks",
            "deepseek", "mistral", "xai", "perplexity", "cerebras",
            "sambanova", "nebius", "ollama", "lmstudio", "vllm", "litellm",
        ):
            assert expected in names

    def test_local_providers_do_not_require_api_key(self):
        for name in ("ollama", "lmstudio", "vllm", "litellm"):
            assert PROVIDERS[name].requires_api_key is False

    def test_models_url_has_no_double_slash(self):
        cfg = ProviderConfig(name="x", base_url="https://example.com/v1/")
        assert cfg.models_url() == "https://example.com/v1/models"


# ─────────────────────────────────────────────────────────────────────────────
# Base URL inference and overrides
# ─────────────────────────────────────────────────────────────────────────────

class TestResolution:
    def test_explicit_provider_with_base_url_override(self):
        cfg = resolve_provider(provider="openrouter", base_url="http://127.0.0.1:9999/v1/")
        assert cfg.name == "openrouter"
        assert cfg.base_url == "http://127.0.0.1:9999/v1"

    def test_base_url_inference_openrouter(self):
        cfg = resolve_provider(base_url="https://openrouter.ai/api/v1")
        assert cfg.name == "openrouter"

    def test_base_url_inference_groq(self):
        cfg = resolve_provider(base_url="https://api.groq.com/openai/v1")
        assert cfg.name == "groq"

    def test_base_url_inference_ollama(self):
        cfg = resolve_provider(base_url="http://localhost:11434/v1")
        assert cfg.name == "ollama"
        assert cfg.requires_api_key is False

    def test_custom_base_url_becomes_custom_provider(self):
        cfg = resolve_provider(base_url="https://my-gateway.internal/v1")
        assert cfg.name == "custom"
        assert cfg.base_url == "https://my-gateway.internal/v1"
        assert cfg.requires_api_key is False
        assert cfg.api_key_env == "CLOUD_API_KEY"

    def test_infer_unknown_url_returns_none(self):
        assert infer_provider_from_url("https://my-gateway.internal/v1") is None

    def test_env_provider_selected(self, monkeypatch):
        monkeypatch.setenv("CLOUD_PROVIDER", "deepseek")
        cfg = resolve_provider()
        assert cfg.name == "deepseek"

    def test_openrouter_key_env_selects_openrouter(self, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        assert resolve_provider().name == "openrouter"

    def test_openai_key_env_selects_openai_without_openrouter_key(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        assert resolve_provider().name == "openai"


# ─────────────────────────────────────────────────────────────────────────────
# API keys
# ─────────────────────────────────────────────────────────────────────────────

class TestApiKeys:
    def test_explicit_key_wins(self):
        provider = get_provider("openrouter")
        assert resolve_api_key(provider, "explicit", env={"OPENROUTER_API_KEY": "env"}) == "explicit"

    def test_provider_env_var_used(self):
        provider = get_provider("openrouter")
        assert resolve_api_key(provider, None, env={"OPENROUTER_API_KEY": "env-key"}) == "env-key"

    def test_cloud_api_key_fallback(self):
        provider = get_provider("openrouter")
        assert resolve_api_key(provider, None, env={"CLOUD_API_KEY": "cloud-key"}) == "cloud-key"

    def test_missing_key_returns_empty_string(self):
        provider = get_provider("openrouter")
        assert resolve_api_key(provider, None, env={}) == ""
