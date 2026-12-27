"""
tests/test_transport.py
Transport layer: OpenAI-compatible request building, client detection,
the zero-dependency HTTP client (against a local fake gateway) and the
optional ``openai`` SDK client factory.

All tests are fully offline: the "gateway" is a ThreadingHTTPServer bound to
127.0.0.1 on an ephemeral port.
"""

from __future__ import annotations

import builtins
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from cloud.exceptions import ConfigurationError, ProviderError
from cloud.providers import get_provider
from cloud.transport import (
    MESSAGES_CLIENT_STYLE,
    OPENAI_CLIENT_STYLE,
    HttpChatClient,
    build_openai_request,
    build_stream_request,
    create_client,
    detect_client_style,
)

# ─────────────────────────────────────────────────────────────────────────────
# Request building
# ─────────────────────────────────────────────────────────────────────────────

class TestBuildOpenAIRequest:
    def test_basic_request(self):
        req = build_openai_request(
            "acme/model",
            {"messages": [{"role": "user", "content": "Hello"}], "max_tokens": 100},
            get_provider("openrouter"),
        )
        assert req["model"] == "acme/model"
        assert req["messages"] == [{"role": "user", "content": "Hello"}]
        assert req["max_tokens"] == 100

    def test_system_prompt_prepended(self):
        req = build_openai_request(
            "m",
            {"system": "Be brief.", "messages": [{"role": "user", "content": "Hi"}]},
        )
        assert req["messages"][0] == {"role": "system", "content": "Be brief."}
        assert req["messages"][1] == {"role": "user", "content": "Hi"}

    def test_messages_style_blocks_normalized(self):
        req = build_openai_request("m", {
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "weather?"}]},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "t1", "name": "get_weather", "input": {"city": "SF"}},
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "72F"},
                ]},
            ],
        })
        roles = [m["role"] for m in req["messages"]]
        assert roles == ["user", "assistant", "tool"]
        assert req["messages"][1]["tool_calls"][0]["function"]["name"] == "get_weather"
        assert req["messages"][2]["tool_call_id"] == "t1"

    def test_max_tokens_mapped_to_max_completion_tokens_for_openai(self):
        req = build_openai_request(
            "gpt-6.3-astra",
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 64},
            get_provider("openai"),
        )
        assert req["max_completion_tokens"] == 64
        assert "max_tokens" not in req

    def test_max_tokens_kept_for_openrouter(self):
        req = build_openai_request(
            "openai/gpt-6.3-astra",
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 64},
            get_provider("openrouter"),
        )
        assert req["max_tokens"] == 64
        assert "max_completion_tokens" not in req

    def test_explicit_max_completion_tokens_wins(self):
        req = build_openai_request(
            "m",
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 10, "max_completion_tokens": 20},
        )
        assert req["max_completion_tokens"] == 20
        assert "max_tokens" not in req

    def test_stop_sequences_mapped_to_stop(self):
        req = build_openai_request(
            "m",
            {"messages": [{"role": "user", "content": "hi"}], "stop_sequences": ["END"]},
        )
        assert req["stop"] == ["END"]
        assert "stop_sequences" not in req

    def test_unknown_params_go_to_extra_body(self):
        req = build_openai_request("m", {
            "messages": [{"role": "user", "content": "hi"}],
            "provider": {"order": ["acme"]},
            "reasoning": {"effort": "high"},
            "temperature": 0.2,
        })
        assert req["temperature"] == 0.2
        assert req["extra_body"] == {
            "provider": {"order": ["acme"]},
            "reasoning": {"effort": "high"},
        }

    def test_explicit_extra_body_merged_with_unknown_params(self):
        req = build_openai_request("m", {
            "messages": [{"role": "user", "content": "hi"}],
            "transforms": ["middle-out"],
            "extra_body": {"provider": {"allow_fallbacks": False}},
        })
        assert req["extra_body"] == {
            "transforms": ["middle-out"],
            "provider": {"allow_fallbacks": False},
        }

    def test_none_values_dropped(self):
        req = build_openai_request("m", {
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": None,
        })
        assert "temperature" not in req

    def test_compaction_never_forwarded(self):
        req = build_openai_request("m", {
            "messages": [{"role": "user", "content": "hi"}],
            "compaction": True,
        })
        assert "compaction" not in req
        assert "compaction" not in req.get("extra_body", {})

    def test_build_stream_request(self):
        req = build_stream_request({"model": "m", "messages": []})
        assert req["stream"] is True
        assert req["stream_options"] == {"include_usage": True}

    def test_build_stream_request_keeps_custom_stream_options(self):
        req = build_stream_request({"model": "m", "messages": [], "stream_options": {"include_usage": False}})
        assert req["stream_options"] == {"include_usage": False}


# ─────────────────────────────────────────────────────────────────────────────
# Client style detection
# ─────────────────────────────────────────────────────────────────────────────

class _OpenAIStyleClient:
    def __init__(self):
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: kw))


class _MessagesStyleClient:
    def __init__(self):
        self.messages = SimpleNamespace(create=lambda **kw: kw)


class TestDetectClientStyle:
    def test_openai_style_object(self):
        assert detect_client_style(_OpenAIStyleClient()) == OPENAI_CLIENT_STYLE

    def test_messages_style_object(self):
        assert detect_client_style(_MessagesStyleClient()) == MESSAGES_CLIENT_STYLE

    def test_http_chat_client_is_openai_style(self):
        client = HttpChatClient(base_url="http://127.0.0.1:1/v1")
        assert detect_client_style(client) == OPENAI_CLIENT_STYLE

    def test_magicmock_with_configured_messages_create(self):
        mock = MagicMock()
        mock.messages.create.return_value = object()
        assert detect_client_style(mock) == MESSAGES_CLIENT_STYLE

    def test_magicmock_with_configured_chat_completions_create(self):
        mock = MagicMock()
        mock.chat.completions.create.return_value = object()
        assert detect_client_style(mock) == OPENAI_CLIENT_STYLE

    def test_bare_magicmock_defaults_to_messages(self):
        assert detect_client_style(MagicMock()) == MESSAGES_CLIENT_STYLE

    def test_invalid_object_raises_configuration_error(self):
        with pytest.raises(ConfigurationError, match="chat.completions.create"):
            detect_client_style(object())

    def test_hint_overrides_detection(self):
        assert detect_client_style(_OpenAIStyleClient(), hint=MESSAGES_CLIENT_STYLE) == MESSAGES_CLIENT_STYLE

    def test_invalid_hint_raises_configuration_error(self):
        with pytest.raises(ConfigurationError, match="Unknown client_style"):
            detect_client_style(_OpenAIStyleClient(), hint="grpc")


# ─────────────────────────────────────────────────────────────────────────────
# HttpChatClient against a local fake gateway
# ─────────────────────────────────────────────────────────────────────────────

class TestHttpChatClient:
    def test_non_streaming_roundtrip(self, gateway):
        client = HttpChatClient(
            base_url=gateway.base_url,
            api_key="test-key",
            default_headers={"X-Cloud-Test": "yes"},
        )
        try:
            resp = client.chat.completions.create(
                model="acme/strong",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=50,
            )
        finally:
            client.close()

        assert resp["id"] == "chatcmpl-test"
        assert resp["choices"][0]["message"]["content"] == "echo from acme/strong"
        assert resp["usage"]["prompt_tokens"] == 9

        seen = gateway.requests[-1]
        assert seen["method"] == "POST"
        assert seen["path"] == "/v1/chat/completions"
        assert seen["headers"]["authorization"] == "Bearer test-key"
        assert seen["headers"]["x-cloud-test"] == "yes"
        assert seen["body"] == {
            "model": "acme/strong",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 50,
        }

    def test_extra_body_flattened_and_extra_headers_sent(self, gateway):
        client = HttpChatClient(base_url=gateway.base_url, api_key="k")
        try:
            client.chat.completions.create(
                model="acme/strong",
                messages=[{"role": "user", "content": "hi"}],
                extra_body={"provider": {"order": ["acme"]}},
                extra_headers={"X-Extra": "1"},
            )
        finally:
            client.close()

        seen = gateway.requests[-1]
        assert seen["body"]["provider"] == {"order": ["acme"]}
        assert "extra_body" not in seen["body"]
        assert seen["headers"]["x-extra"] == "1"

    def test_streaming_sse(self, gateway):
        client = HttpChatClient(base_url=gateway.base_url, api_key="k")
        try:
            stream = client.chat.completions.create(
                model="acme/strong",
                messages=[{"role": "user", "content": "hi"}],
                stream=True,
            )
            chunks = list(stream)
        finally:
            client.close()

        assert len(chunks) == 3
        text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c.get("choices"))
        assert text == "Hello"
        assert chunks[-1]["usage"]["completion_tokens"] == 2

    def test_streaming_early_close_is_safe(self, gateway):
        client = HttpChatClient(base_url=gateway.base_url, api_key="k")
        stream = client.chat.completions.create(
            model="acme/strong",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
        first = next(iter(stream))
        assert first["choices"][0]["delta"]["content"] == "Hel"
        stream.close()
        client.close()

    def test_http_error_raises_provider_error(self, gateway):
        client = HttpChatClient(base_url=gateway.base_url, api_key="k", max_retries=0)
        try:
            with pytest.raises(ProviderError) as exc_info:
                client.chat.completions.create(
                    model="fail",
                    messages=[{"role": "user", "content": "hi"}],
                )
        finally:
            client.close()
        assert exc_info.value.status_code == 404
        assert "model not found" in str(exc_info.value)

    def test_retries_transient_errors(self, gateway, monkeypatch):
        gateway.fail_next = 1
        gateway.error_status = 500
        client = HttpChatClient(base_url=gateway.base_url, api_key="k", max_retries=1)
        monkeypatch.setattr(client, "_sleep", lambda attempt: None)
        try:
            resp = client.chat.completions.create(
                model="acme/strong",
                messages=[{"role": "user", "content": "hi"}],
            )
        finally:
            client.close()
        assert resp["choices"][0]["message"]["content"] == "echo from acme/strong"
        posts = [r for r in gateway.requests if r["method"] == "POST"]
        assert len(posts) == 2

    def test_no_retry_on_4xx(self, gateway, monkeypatch):
        client = HttpChatClient(base_url=gateway.base_url, api_key="k", max_retries=3)
        monkeypatch.setattr(client, "_sleep", lambda attempt: None)
        try:
            with pytest.raises(ProviderError):
                client.chat.completions.create(
                    model="fail",
                    messages=[{"role": "user", "content": "hi"}],
                )
        finally:
            client.close()
        posts = [r for r in gateway.requests if r["method"] == "POST"]
        assert len(posts) == 1

    def test_connection_error_raises_provider_error(self):
        client = HttpChatClient(base_url="http://127.0.0.1:1/v1", api_key="k", max_retries=0, timeout=2.0)
        with pytest.raises(ProviderError, match="Request to"):
            client.chat.completions.create(
                model="m",
                messages=[{"role": "user", "content": "hi"}],
            )
        client.close()

    def test_missing_base_url_raises(self):
        with pytest.raises(ConfigurationError, match="base_url"):
            HttpChatClient(base_url="")


# ─────────────────────────────────────────────────────────────────────────────
# Client factory
# ─────────────────────────────────────────────────────────────────────────────

class TestCreateClient:
    def test_uses_openai_sdk_when_installed(self):
        openai = pytest.importorskip("openai")
        client = create_client(
            get_provider("openrouter"),
            api_key="sk-or-test",
            timeout=30.0,
            max_retries=1,
            default_headers={"X-Extra": "1"},
        )
        try:
            assert isinstance(client, openai.OpenAI)
            assert str(client.base_url).rstrip("/") == "https://openrouter.ai/api/v1"
            assert client.api_key == "sk-or-test"
            assert client.max_retries == 1
        finally:
            client.close()

    def test_openrouter_headers_forwarded_to_sdk(self):
        pytest.importorskip("openai")
        client = create_client(get_provider("openrouter"), api_key="k")
        try:
            headers = dict(client.default_headers)
            assert headers.get("HTTP-Referer") == "https://cloudyai.com"
            assert headers.get("X-Title") == "Cloud Router"
        finally:
            client.close()

    def test_falls_back_to_http_client_when_openai_missing(self, monkeypatch):
        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "openai":
                raise ImportError("no openai installed")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", fake_import)
        client = create_client(get_provider("openrouter"), api_key="k")
        assert isinstance(client, HttpChatClient)
        assert client.base_url == "https://openrouter.ai/api/v1"
        assert client.api_key == "k"
        assert client.default_headers.get("X-Title") == "Cloud Router"
        client.close()
