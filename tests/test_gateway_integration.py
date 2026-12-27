"""
tests/test_gateway_integration.py
End-to-end tests: CloudRouter → local OpenAI-compatible HTTP gateway.

Covers:
  • OpenRouter preset over HTTP (headers, auth, request normalization)
  • live model discovery at construction and explicit refresh (never per call)
  • zero-latency guarantee: one POST per call, no extra network calls,
    local-only token counting
  • both calling surfaces (messages.create, chat.completions.create, stream)
  • explicit model bypass and custom base URLs without API keys
  • optional openai SDK client against the same gateway (skipped if absent)
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from cloud import AUTO, CloudRouter, ModelConfig, ModelTier
from cloud.exceptions import ConfigurationError, ModelNotFoundError
from cloud.responses import CloudStream, wrap_response

MODELS = {
    "acme/strong": ModelConfig(
        "acme/strong", ModelTier.STRONG, 3.0, 15.0, cache_read_price_per_1m=0.3
    ),
    "acme/cheap": ModelConfig(
        "acme/cheap", ModelTier.CHEAP, 0.5, 1.5, cache_read_price_per_1m=0.05
    ),
}


def _close(router: CloudRouter) -> None:
    close = getattr(router.client, "close", None)
    if callable(close):
        close()


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in ("CLOUD_PROVIDER", "CLOUD_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY",
                "CLOUD_STRONG_MODEL", "CLOUD_CHEAP_MODEL"):
        monkeypatch.delenv(key, raising=False)


# ─────────────────────────────────────────────────────────────────────────────
# OpenRouter over HTTP
# ─────────────────────────────────────────────────────────────────────────────

class TestOpenRouterEndToEnd:
    def test_messages_create_roundtrip(self, gateway):
        router = CloudRouter(
            provider="openrouter",
            base_url=gateway.base_url,
            api_key="sk-or-test",
            strong_model="acme/strong",
            cheap_model="acme/cheap",
            model_configs=MODELS,
        )
        try:
            resp = router.messages.create(
                model=AUTO,
                session_id="e2e",
                system="You are concise.",
                messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
                max_tokens=50,
            )
        finally:
            _close(router)

        # Both response dialects are available
        assert resp.text == "echo from acme/cheap"
        assert resp.content[0].text == "echo from acme/cheap"
        assert resp.choices[0].message.content == "echo from acme/cheap"
        assert resp.usage.input_tokens == 9
        assert resp.usage.output_tokens == 4
        assert resp.usage.prompt_tokens == 9
        assert resp.usage.completion_tokens == 4
        assert resp.usage.cached_input_tokens == 2

        # Audit trail keeps all legacy keys and adds provider
        cloud = resp._cloud
        assert cloud["provider"] == "openrouter"
        assert cloud["selected_model"] == "acme/cheap"
        assert cloud["switched"] is True
        assert cloud["actual_input_tokens"] == 9
        assert cloud["actual_output_tokens"] == 4
        # (9-2)*0.5/1M + 2*0.05/1M + 4*1.5/1M = 9.6e-6
        assert cloud["actual_cost_usd"] == pytest.approx(9.6e-6, rel=1e-6)

        post = gateway.posts()[-1]
        assert post["path"] == "/v1/chat/completions"
        assert post["headers"]["authorization"] == "Bearer sk-or-test"
        assert post["headers"]["http-referer"] == "https://cloudyai.com"
        assert post["headers"]["x-title"] == "Cloud Router"
        assert post["body"]["model"] == "acme/cheap"
        assert post["body"]["messages"] == [
            {"role": "system", "content": "You are concise."},
            {"role": "user", "content": "hi"},
        ]
        assert post["body"]["max_tokens"] == 50

    def test_chat_completions_native_surface(self, gateway):
        router = CloudRouter(
            provider="openrouter",
            base_url=gateway.base_url,
            api_key="k",
            strong_model="acme/strong",
            cheap_model="acme/cheap",
            model_configs=MODELS,
        )
        try:
            resp = router.chat.completions.create(
                model=AUTO,
                session_id="native",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=20,
            )
        finally:
            _close(router)
        assert resp.choices[0].message.content == "echo from acme/cheap"
        assert router.session_stats("native")["turn_count"] == 1

    def test_explicit_model_bypasses_routing_and_session(self, gateway):
        router = CloudRouter(
            provider="openrouter",
            base_url=gateway.base_url,
            api_key="k",
            strong_model="acme/strong",
            cheap_model="acme/cheap",
            model_configs=MODELS,
        )
        try:
            resp = router.messages.create(
                model="acme/strong",
                session_id="bypass",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=20,
            )
        finally:
            _close(router)
        assert wrap_response(resp).text == "echo from acme/strong"
        assert wrap_response(resp).choices[0].message.content == "echo from acme/strong"
        assert gateway.posts()[-1]["body"]["model"] == "acme/strong"
        assert router.session_stats("bypass") is None

    def test_openrouter_specific_params_forwarded_to_body(self, gateway):
        router = CloudRouter(
            provider="openrouter",
            base_url=gateway.base_url,
            api_key="k",
            strong_model="acme/strong",
            cheap_model="acme/cheap",
            model_configs=MODELS,
        )
        try:
            router.messages.create(
                model=AUTO,
                session_id="extra",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=20,
                provider={"sort": "throughput", "allow_fallbacks": False},
                transforms=["middle-out"],
            )
        finally:
            _close(router)
        body = gateway.posts()[-1]["body"]
        assert body["provider"] == {"sort": "throughput", "allow_fallbacks": False}
        assert body["transforms"] == ["middle-out"]
        assert "extra_body" not in body

    def test_openai_provider_uses_max_completion_tokens(self, gateway):
        router = CloudRouter(
            provider="openai",
            base_url=gateway.base_url,
            api_key="k",
            strong_model="acme/strong",
            cheap_model="acme/cheap",
            model_configs=MODELS,
        )
        try:
            router.messages.create(
                model=AUTO,
                session_id="openai-param",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=20,
            )
        finally:
            _close(router)
        body = gateway.posts()[-1]["body"]
        assert body["max_completion_tokens"] == 20
        assert "max_tokens" not in body

    def test_unknown_model_without_discovery_raises(self, gateway):
        with pytest.raises(ModelNotFoundError, match="not in catalogue|not found"):
            CloudRouter(
                provider="openrouter",
                base_url=gateway.base_url,
                api_key="k",
                strong_model="nobody/unknown",
                cheap_model="acme/cheap",
                model_configs=MODELS,
            )
        assert gateway.requests == []


# ─────────────────────────────────────────────────────────────────────────────
# Discovery
# ─────────────────────────────────────────────────────────────────────────────

class TestDiscovery:
    def test_discover_models_at_construction_then_no_network_on_calls(self, gateway):
        router = CloudRouter(
            provider="openrouter",
            base_url=gateway.base_url,
            api_key="k",
            strong_model="acme/strong",
            cheap_model="acme/cheap",
            discover_models=True,
        )
        try:
            gets = gateway.gets()
            assert len(gets) == 1
            assert gets[0]["path"] == "/v1/models"
            assert gets[0]["headers"]["authorization"] == "Bearer k"

            # Two inference calls → exactly two POSTs and still one GET.
            for i in range(2):
                resp = router.messages.create(
                    model=AUTO,
                    session_id="disc",
                    messages=[{"role": "user", "content": f"turn {i}"}],
                    max_tokens=20,
                )
                assert resp.model == "acme/cheap"
        finally:
            _close(router)

        assert len(gateway.gets()) == 1
        assert len(gateway.posts()) == 2
        assert router.get_model("acme/strong").input_price_per_1m == pytest.approx(3.0)
        assert router.get_model("acme/cheap").output_price_per_1m == pytest.approx(1.5)
        assert router.get_model("acme/strong").cache_read_price_per_1m == pytest.approx(0.3)

    def test_discover_models_does_not_fetch_when_models_are_builtin(self, gateway):
        router = CloudRouter(
            provider="openrouter",
            base_url=gateway.base_url,
            api_key="k",
            strong_model="openai/gpt-6.3-astra",
            cheap_model="google/gemini-3.8-flash",
            discover_models=True,
        )
        try:
            assert gateway.gets() == []
            assert gateway.posts() == []
        finally:
            _close(router)

    def test_discovery_failure_is_logged_then_model_not_found(self, gateway, caplog):
        gateway.models_status = 500
        with caplog.at_level("WARNING", logger="cloud"):
            with pytest.raises(ModelNotFoundError, match="acme/strong"):
                CloudRouter(
                    provider="openrouter",
                    base_url=gateway.base_url,
                    api_key="k",
                    strong_model="acme/strong",
                    cheap_model="acme/cheap",
                    discover_models=True,
                )
        assert any("model discovery failed" in r.message for r in caplog.records)

    def test_refresh_models_then_set_models(self, gateway):
        gateway.models_payload["data"].append({
            "id": "acme/ultra",
            "pricing": {
                "prompt": "0.0000001",
                "completion": "0.0000005",
                "input_cache_read": "0.00000001",
            },
            "context_length": 1_000_000,
            "architecture": {"output_modalities": ["text"]},
        })

        router = CloudRouter(
            provider="openrouter",
            base_url=gateway.base_url,
            api_key="k",
            strong_model="acme/strong",
            cheap_model="acme/cheap",
            model_configs=MODELS,
        )
        try:
            assert router.get_model("acme/ultra") is None
            count = router.refresh_models()
            assert count == 3
            assert router.get_model("acme/ultra").input_price_per_1m == pytest.approx(0.1)

            router.set_models(cheap_model="acme/ultra")
            assert router.cheap_model == "acme/ultra"
            resp = router.messages.create(
                model=AUTO,
                session_id="refresh",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=20,
            )
            assert resp.model == "acme/ultra"
        finally:
            _close(router)

    def test_custom_model_configs_survive_refresh(self, gateway):
        custom = ModelConfig("acme/cheap", ModelTier.CHEAP, 0.9, 2.7)
        router = CloudRouter(
            provider="openrouter",
            base_url=gateway.base_url,
            api_key="k",
            strong_model="acme/strong",
            cheap_model="acme/cheap",
            model_configs={"acme/strong": MODELS["acme/strong"], "acme/cheap": custom},
        )
        try:
            router.refresh_models()
            assert router.get_model("acme/cheap").input_price_per_1m == pytest.approx(0.9)
        finally:
            _close(router)

    def test_set_models_unknown_raises(self, gateway):
        router = CloudRouter(
            provider="openrouter",
            base_url=gateway.base_url,
            api_key="k",
            strong_model="acme/strong",
            cheap_model="acme/cheap",
            model_configs=MODELS,
        )
        try:
            with pytest.raises(ModelNotFoundError):
                router.set_models(cheap_model="nope/nope")
            assert router.cheap_model == "acme/cheap"
        finally:
            _close(router)


# ─────────────────────────────────────────────────────────────────────────────
# Streaming over HTTP
# ─────────────────────────────────────────────────────────────────────────────

class TestStreaming:
    def test_chat_completions_stream(self, gateway):
        router = CloudRouter(
            provider="openrouter",
            base_url=gateway.base_url,
            api_key="k",
            strong_model="acme/strong",
            cheap_model="acme/cheap",
            model_configs=MODELS,
        )
        try:
            stream = router.chat.completions.create(
                model=AUTO,
                session_id="stream-1",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=20,
                stream=True,
            )
            assert isinstance(stream, CloudStream)
            assert list(stream.text_stream) == ["Hel", "lo"]
            final = stream.get_final_message()
            assert final.text == "Hello"
            assert final.usage.input_tokens == 7
            assert final.usage.output_tokens == 2
            assert stream._cloud["actual_input_tokens"] == 7
            assert stream._cloud["actual_output_tokens"] == 2
            assert stream._cloud["provider"] == "openrouter"
        finally:
            _close(router)

        stats = router.session_stats("stream-1")
        assert stats["turn_count"] == 1
        assert stats["history_tokens"] == 9
        post = gateway.posts()[-1]
        assert post["body"]["stream"] is True
        assert post["body"]["stream_options"] == {"include_usage": True}

    def test_messages_stream(self, gateway):
        router = CloudRouter(
            provider="openrouter",
            base_url=gateway.base_url,
            api_key="k",
            strong_model="acme/strong",
            cheap_model="acme/cheap",
            model_configs=MODELS,
        )
        try:
            stream = router.messages.stream(
                model=AUTO,
                session_id="stream-2",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=20,
            )
            assert isinstance(stream, CloudStream)
            assert "".join(stream.text_stream) == "Hello"
        finally:
            _close(router)
        assert router.session_stats("stream-2")["turn_count"] == 1


# ─────────────────────────────────────────────────────────────────────────────
# Zero-latency guarantees
# ─────────────────────────────────────────────────────────────────────────────

class TestZeroLatency:
    def _fake_openai_client(self):
        client = MagicMock()
        client.chat.completions.create.return_value = {
            "id": "x",
            "model": "acme/cheap",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        }
        return client

    def test_one_client_call_per_turn_and_no_token_count_call(self):
        client = self._fake_openai_client()
        router = CloudRouter(
            strong_model="acme/strong",
            cheap_model="acme/cheap",
            model_configs=MODELS,
            client=client,
            client_style="openai",
        )
        for i in range(3):
            router.messages.create(
                model=AUTO,
                session_id="latency",
                messages=[{"role": "user", "content": f"turn {i}"}],
                max_tokens=20,
            )
        assert client.chat.completions.create.call_count == 3
        assert client.messages.create.call_count == 0

    def test_count_tokens_never_touches_network(self):
        client = self._fake_openai_client()
        router = CloudRouter(
            strong_model="acme/strong",
            cheap_model="acme/cheap",
            model_configs=MODELS,
            client=client,
            client_style="openai",
        )
        count = router.messages.count_tokens(
            model="acme/strong",
            messages=[{"role": "user", "content": "hello world"}],
        )
        assert count.input_tokens > 0
        assert router.count_tokens(messages=[{"role": "user", "content": "hello world"}]).input_tokens > 0
        assert client.chat.completions.create.call_count == 0
        assert client.messages.create.call_count == 0

    def test_routing_decision_does_not_make_extra_requests(self, gateway):
        router = CloudRouter(
            provider="openrouter",
            base_url=gateway.base_url,
            api_key="k",
            strong_model="acme/strong",
            cheap_model="acme/cheap",
            model_configs=MODELS,
        )
        try:
            for i in range(5):
                router.messages.create(
                    model=AUTO,
                    session_id="no-extra",
                    messages=[{"role": "user", "content": f"turn {i}"}],
                    max_tokens=20,
                )
        finally:
            _close(router)
        assert len(gateway.posts()) == 5
        assert gateway.gets() == []


# ─────────────────────────────────────────────────────────────────────────────
# Provider / credential behaviour
# ─────────────────────────────────────────────────────────────────────────────

class TestProviderConfiguration:
    def test_missing_api_key_raises_configuration_error(self):
        with pytest.raises(ConfigurationError, match="OPENROUTER_API_KEY"):
            CloudRouter(provider="openrouter")

    def test_unknown_provider_raises_configuration_error(self):
        with pytest.raises(ConfigurationError, match="Unknown provider"):
            CloudRouter(provider="not-a-provider", api_key="k")

    def test_custom_base_url_works_without_api_key(self, gateway):
        router = CloudRouter(
            base_url=gateway.base_url,
            strong_model="acme/strong",
            cheap_model="acme/cheap",
            model_configs=MODELS,
        )
        try:
            assert router.provider == "custom"
            assert router.base_url == gateway.base_url
            resp = router.messages.create(
                model=AUTO,
                session_id="custom",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=20,
            )
            assert resp.text == "echo from acme/cheap"
        finally:
            _close(router)

    def test_injected_http_client_infers_provider_from_base_url(self, gateway):
        from cloud.transport import HttpChatClient

        client = HttpChatClient(base_url=gateway.base_url, api_key="k")
        router = CloudRouter(
            strong_model="acme/strong",
            cheap_model="acme/cheap",
            model_configs=MODELS,
            client=client,
        )
        try:
            # Localhost on an ephemeral port → custom provider, no key requirement
            assert router.provider == "custom"
            assert router.base_url == gateway.base_url
        finally:
            client.close()

    def test_openai_sdk_client_against_gateway(self, gateway):
        openai = pytest.importorskip("openai")
        sdk_client = openai.OpenAI(api_key="sdk-key", base_url=gateway.base_url, max_retries=0)
        router = CloudRouter(
            strong_model="acme/strong",
            cheap_model="acme/cheap",
            model_configs=MODELS,
            client=sdk_client,
        )
        try:
            resp = router.messages.create(
                model=AUTO,
                session_id="sdk",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=20,
            )
            assert resp.text == "echo from acme/cheap"
            assert resp.choices[0].message.content == "echo from acme/cheap"
            assert resp.usage.input_tokens == 9
            assert resp.usage.cached_input_tokens == 2
            assert resp._cloud["actual_input_tokens"] == 9
        finally:
            sdk_client.close()
