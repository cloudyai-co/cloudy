"""
tests/test_router.py
Integration tests for CloudRouter using a mock messages-style client.
No real API calls are made.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from cloud import AUTO, CloudRouter
from cloud.exceptions import ConfigurationError, ModelNotFoundError
from cloud.models import ModelConfig, ModelTier
from cloud.responses import CloudStream

# ─────────────────────────────────────────────────────────────────────────────
# Helpers / fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in (
        "CLOUD_PROVIDER", "CLOUD_API_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY",
        "CLOUD_STRONG_MODEL", "CLOUD_CHEAP_MODEL",
    ):
        monkeypatch.delenv(key, raising=False)


def _make_mock_response(model: str, input_tokens: int = 100, output_tokens: int = 50):
    """Return a mock that looks like a messages-style response."""
    resp = MagicMock()
    resp.model = model
    resp.usage = MagicMock(input_tokens=input_tokens, output_tokens=output_tokens)
    resp.content = [MagicMock(type="text", text="Mock response")]
    return resp


def _make_router(strong="claude-opus-4-6", cheap="claude-haiku-4-5-20251001") -> tuple[CloudRouter, MagicMock]:
    """
    Build a CloudRouter with a fully mocked messages-style client.
    Returns (router, mock_client).
    """
    mock_client = MagicMock()
    mock_client.messages.create.return_value = _make_mock_response(strong)

    router = CloudRouter(
        strong_model=strong,
        cheap_model=cheap,
        client=mock_client,
        log_decisions=False,
    )
    return router, mock_client


# ─────────────────────────────────────────────────────────────────────────────
# Basic routing
# ─────────────────────────────────────────────────────────────────────────────

class TestBasicRouting:
    def test_auto_routes_to_cheaper_model_without_history(self):
        """
        H=0 and the cheap model is cheaper on both input and output:
        switching is mathematically cheaper, so AUTO picks the cheap model.
        """
        router, mock_client = _make_router()
        mock_client.messages.create.return_value = _make_mock_response("claude-haiku-4-5-20251001")

        router.messages.create(
            model=AUTO,
            session_id="test-1",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=100,
        )
        call_kwargs = mock_client.messages.create.call_args
        assert call_kwargs.kwargs.get("model") == "claude-haiku-4-5-20251001"

    def test_large_history_pins_to_strong_model(self):
        """
        Once H/N exceeds the break-even threshold the router pins to strong.

        Uses a $5/$25 strong model and $1/$5 cheap model (threshold = 8.0).
        Turn 1 carries a long user message and a long assistant reply
        (usage: 1,000 input + 2,000 output → H = 3,000).  Turn 2 is a short
        turn (N ≈ 6) → H/N ≈ 500 > 8 → PIN on strong.
        """
        from cloud import ModelConfig, ModelTier
        strong = ModelConfig("m-strong", ModelTier.STRONG, 5.0, 25.0)
        cheap = ModelConfig("m-cheap", ModelTier.CHEAP, 1.0, 5.0)

        long_user = "a" * 4000        # ≈ 1,000 tokens
        long_reply = "b" * 8000       # ≈ 2,000 tokens

        mock_client = MagicMock()
        mock_client.messages.create.return_value = _make_mock_response(
            "m-cheap", input_tokens=1_000, output_tokens=2_000
        )
        router = CloudRouter(
            strong_model="m-strong",
            cheap_model="m-cheap",
            model_configs={"m-strong": strong, "m-cheap": cheap},
            client=mock_client,
        )

        router.messages.create(
            model=AUTO, session_id="pin-1",
            messages=[{"role": "user", "content": long_user}],
            max_tokens=100,
        )
        router.messages.create(
            model=AUTO, session_id="pin-1",
            messages=[
                {"role": "user", "content": long_user},
                {"role": "assistant", "content": long_reply},
                {"role": "user", "content": "Continue"},
            ],
            max_tokens=100,
        )
        assert mock_client.messages.create.call_args.kwargs.get("model") == "m-strong"
        assert router.session_stats("pin-1")["turn_count"] == 2

    def test_explicit_model_bypasses_router(self):
        router, mock_client = _make_router()
        mock_client.messages.create.return_value = _make_mock_response("claude-haiku-4-5-20251001")

        router.messages.create(
            model="claude-haiku-4-5-20251001",
            session_id="test-bypass",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=100,
        )
        call_kwargs = mock_client.messages.create.call_args
        assert call_kwargs.kwargs.get("model") == "claude-haiku-4-5-20251001"

    def test_session_id_stripped_from_api_call(self):
        """session_id must not be forwarded to the Anthropic API."""
        router, mock_client = _make_router()
        router.messages.create(
            model=AUTO,
            session_id="strip-me",
            messages=[{"role": "user", "content": "Hi"}],
            max_tokens=50,
        )
        call_kwargs = mock_client.messages.create.call_args.kwargs
        assert "session_id" not in call_kwargs

    def test_compaction_flag_stripped_from_api_call(self):
        router, mock_client = _make_router()
        router.messages.create(
            model=AUTO,
            session_id="compact-test",
            messages=[{"role": "user", "content": "Fresh start"}],
            max_tokens=50,
            compaction=True,
        )
        call_kwargs = mock_client.messages.create.call_args.kwargs
        assert "compaction" not in call_kwargs


# ─────────────────────────────────────────────────────────────────────────────
# Session state tracking
# ─────────────────────────────────────────────────────────────────────────────

class TestSessionTracking:
    def test_turn_count_increments(self):
        router, mock_client = _make_router()
        mock_client.messages.create.return_value = _make_mock_response("claude-opus-4-6")
        sid = "track-1"

        for i in range(3):
            router.messages.create(
                model=AUTO, session_id=sid,
                messages=[{"role": "user", "content": f"Turn {i}"}],
                max_tokens=50,
            )

        stats = router.session_stats(sid)
        assert stats["turn_count"] == 3

    def test_history_tokens_grow(self):
        router, mock_client = _make_router()
        mock_client.messages.create.return_value = _make_mock_response(
            "claude-opus-4-6", input_tokens=200, output_tokens=100
        )
        sid = "track-2"

        router.messages.create(
            model=AUTO, session_id=sid,
            messages=[{"role": "user", "content": "Hello world"}],
            max_tokens=200,
        )
        stats_1 = router.session_stats(sid)

        router.messages.create(
            model=AUTO, session_id=sid,
            messages=[
                {"role": "user", "content": "Hello world"},
                {"role": "assistant", "content": "Hi!"},
                {"role": "user", "content": "Continue"},
            ],
            max_tokens=200,
        )
        stats_2 = router.session_stats(sid)
        assert stats_2["history_tokens"] > stats_1["history_tokens"]

    def test_total_cost_accumulates(self):
        router, mock_client = _make_router()
        mock_client.messages.create.return_value = _make_mock_response(
            "claude-opus-4-6", input_tokens=500, output_tokens=200
        )
        sid = "cost-track"
        for _ in range(3):
            router.messages.create(
                model=AUTO, session_id=sid,
                messages=[{"role": "user", "content": "x"}],
                max_tokens=300,
            )
        stats = router.session_stats(sid)
        assert stats["total_cost_usd"] > 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Response audit trail
# ─────────────────────────────────────────────────────────────────────────────

class TestAuditTrail:
    def test_cloud_dict_attached(self):
        router, mock_client = _make_router()
        mock_client.messages.create.return_value = _make_mock_response("claude-opus-4-6")
        response = router.messages.create(
            model=AUTO, session_id="audit-1",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=100,
        )
        assert hasattr(response, "_cloud")
        assert isinstance(response._cloud, dict)

    def test_cloud_dict_has_required_keys(self):
        router, mock_client = _make_router()
        mock_client.messages.create.return_value = _make_mock_response("claude-opus-4-6")
        response = router.messages.create(
            model=AUTO, session_id="audit-2",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=100,
        )
        required = {
            "selected_model", "reason", "switched",
            "stay_cost_usd", "switch_cost_usd",
            "history_tokens", "new_tokens",
            "latency_ms", "actual_cost_usd",
        }
        assert required.issubset(set(response._cloud.keys()))


# ─────────────────────────────────────────────────────────────────────────────
# Compaction handling
# ─────────────────────────────────────────────────────────────────────────────

class TestCompaction:
    def test_explicit_reset_clears_history(self):
        router, mock_client = _make_router()
        mock_client.messages.create.return_value = _make_mock_response(
            "claude-opus-4-6", input_tokens=1000, output_tokens=500
        )
        sid = "compact-1"

        # Build up some history
        router.messages.create(
            model=AUTO, session_id=sid,
            messages=[{"role": "user", "content": "Build me a large application"}],
            max_tokens=1000,
        )
        stats_before = router.session_stats(sid)
        assert stats_before["history_tokens"] > 0

        # Manual reset
        router.reset_session(sid)
        stats_after = router.session_stats(sid)
        assert stats_after["history_tokens"] == 0
        assert stats_after["is_compaction_pt"] is True

    def test_compaction_flag_in_create_triggers_reset(self):
        router, mock_client = _make_router()
        mock_client.messages.create.return_value = _make_mock_response(
            "claude-opus-4-6", input_tokens=500, output_tokens=200
        )
        sid = "compact-flag"

        router.messages.create(
            model=AUTO, session_id=sid,
            messages=[{"role": "user", "content": "Turn 1"}],
            max_tokens=200,
        )
        router.messages.create(
            model=AUTO, session_id=sid,
            messages=[{"role": "user", "content": "After reset"}],
            max_tokens=200,
            compaction=True,
        )
        # After the compaction turn the flag should be cleared
        stats = router.session_stats(sid)
        assert stats["is_compaction_pt"] is False


# ─────────────────────────────────────────────────────────────────────────────
# Utility methods
# ─────────────────────────────────────────────────────────────────────────────

class TestUtilities:
    def test_delete_session(self):
        router, mock_client = _make_router()
        mock_client.messages.create.return_value = _make_mock_response("claude-opus-4-6")
        router.messages.create(
            model=AUTO, session_id="del-test",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=50,
        )
        router.delete_session("del-test")
        # After delete stats returns a fresh session
        stats = router.session_stats("del-test")
        assert stats is None

    def test_break_even_ratio_positive(self):
        router, _ = _make_router()
        r = router.break_even_ratio()
        # May be inf for real prices; must be > 0
        assert r > 0

    def test_all_session_stats(self):
        router, mock_client = _make_router()
        mock_client.messages.create.return_value = _make_mock_response("claude-opus-4-6")
        for sid in ("a", "b", "c"):
            router.messages.create(
                model=AUTO, session_id=sid,
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=50,
            )
        all_stats = router.all_session_stats()
        assert len(all_stats) >= 3

    def test_model_properties(self):
        router, _ = _make_router()
        assert router.strong_model == "claude-opus-4-6"
        assert router.cheap_model  == "claude-haiku-4-5-20251001"

    def test_unknown_model_raises(self):
        from cloud.exceptions import ModelNotFoundError
        with pytest.raises(ModelNotFoundError, match="not found"):
            CloudRouter(
                strong_model="unknown-model",
                cheap_model="claude-haiku-4-5-20251001",
                client=MagicMock(),
            )


# ─────────────────────────────────────────────────────────────────────────────
# OpenAI-compatible client support
# ─────────────────────────────────────────────────────────────────────────────

def _make_openai_mock(model="acme/cheap", input_tokens=100, output_tokens=50, cached=0):
    client = MagicMock()
    usage = {
        "prompt_tokens": input_tokens,
        "completion_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }
    if cached:
        usage["prompt_tokens_details"] = {"cached_tokens": cached}
    client.chat.completions.create.return_value = {
        "id": "chatcmpl-1",
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "Mock response"},
            "finish_reason": "stop",
        }],
        "usage": usage,
    }
    return client


_ACME_MODELS = {
    "acme/strong": ModelConfig("acme/strong", ModelTier.STRONG, 5.0, 25.0, cache_read_price_per_1m=0.5),
    "acme/cheap": ModelConfig("acme/cheap", ModelTier.CHEAP, 1.0, 5.0, cache_read_price_per_1m=0.1),
}


class TestOpenAIClientStyle:
    def test_openai_style_client_routes_and_normalizes(self):
        client = _make_openai_mock()
        router = CloudRouter(
            strong_model="acme/strong",
            cheap_model="acme/cheap",
            model_configs=_ACME_MODELS,
            client=client,
        )
        resp = router.messages.create(
            model=AUTO,
            session_id="oa-1",
            system="Be brief.",
            messages=[{"role": "user", "content": [{"type": "text", "text": "Hello"}]}],
            max_tokens=50,
        )
        assert resp.text == "Mock response"
        assert resp.content[0].text == "Mock response"
        assert resp.choices[0].message.content == "Mock response"
        assert resp.usage.input_tokens == 100
        assert resp.usage.output_tokens == 50
        assert resp._cloud["selected_model"] == "acme/cheap"
        assert resp._cloud["provider"] == "openrouter"

        kwargs = client.chat.completions.create.call_args.kwargs
        assert kwargs["model"] == "acme/cheap"
        assert kwargs["messages"] == [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hello"},
        ]
        assert kwargs["max_tokens"] == 50
        assert "session_id" not in kwargs
        assert "compaction" not in kwargs

    def test_chat_completions_alias_works(self):
        client = _make_openai_mock()
        router = CloudRouter(
            strong_model="acme/strong",
            cheap_model="acme/cheap",
            model_configs=_ACME_MODELS,
            client=client,
        )
        resp = router.chat.completions.create(
            model=AUTO,
            session_id="oa-2",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=50,
        )
        assert resp.choices[0].message.content == "Mock response"
        assert router.session_stats("oa-2")["turn_count"] == 1

    def test_cached_tokens_reduce_actual_cost(self):
        # cheap: $1/M input, $5/M output, $0.10/M cached read
        # 600 uncached * 1/1M  = 0.0006
        # 400 cached   * 0.1/1M = 0.00004
        # 100 output   * 5/1M  = 0.0005
        # total = 0.00114
        client = _make_openai_mock(input_tokens=1000, output_tokens=100, cached=400)
        router = CloudRouter(
            strong_model="acme/strong",
            cheap_model="acme/cheap",
            model_configs=_ACME_MODELS,
            client=client,
        )
        resp = router.messages.create(
            model=AUTO,
            session_id="oa-cache",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=50,
        )
        assert resp._cloud["actual_cost_usd"] == pytest.approx(0.00114, abs=1e-12)
        assert router.session_stats("oa-cache")["total_cost_usd"] == pytest.approx(0.00114, abs=1e-12)

    def test_streaming_updates_session_with_actual_usage(self):
        client = _make_openai_mock()

        def chunks():
            yield {"choices": [{"delta": {"content": "Hi"}}]}
            yield {"choices": [{"delta": {"content": "!"}}]}
            yield {"choices": [], "usage": {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10}}

        client.chat.completions.create.return_value = chunks()
        router = CloudRouter(
            strong_model="acme/strong",
            cheap_model="acme/cheap",
            model_configs=_ACME_MODELS,
            client=client,
        )
        stream = router.chat.completions.create(
            model=AUTO,
            session_id="oa-stream",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=20,
            stream=True,
        )
        assert isinstance(stream, CloudStream)
        assert list(stream.text_stream) == ["Hi", "!"]
        assert stream._cloud["actual_input_tokens"] == 8
        assert stream._cloud["actual_output_tokens"] == 2
        # 8*1/1M + 2*5/1M = 18e-6
        assert stream._cloud["actual_cost_usd"] == pytest.approx(18e-6, abs=1e-12)
        stats = router.session_stats("oa-stream")
        assert stats["turn_count"] == 1
        assert stats["history_tokens"] == 10
        assert stats["total_cost_usd"] == pytest.approx(18e-6, abs=1e-12)

    def test_streaming_get_final_message(self):
        client = _make_openai_mock()
        client.chat.completions.create.return_value = iter([
            {"choices": [{"delta": {"content": "Hel"}}]},
            {"choices": [{"delta": {"content": "lo"}}]},
        ])
        router = CloudRouter(
            strong_model="acme/strong",
            cheap_model="acme/cheap",
            model_configs=_ACME_MODELS,
            client=client,
        )
        stream = router.chat.completions.create(
            model=AUTO,
            session_id="oa-final",
            messages=[{"role": "user", "content": "Hello"}],
            stream=True,
        )
        final = stream.get_final_message()
        assert final.text == "Hello"
        # no usage chunk → falls back to the local pre-call estimates
        assert final._cloud["actual_input_tokens"] > 0
        assert final._cloud["actual_output_tokens"] == 200
        assert router.session_stats("oa-final")["turn_count"] == 1

    def test_explicit_model_with_stream_bypasses_routing(self):
        client = _make_openai_mock()
        client.chat.completions.create.return_value = iter([])
        router = CloudRouter(
            strong_model="acme/strong",
            cheap_model="acme/cheap",
            model_configs=_ACME_MODELS,
            client=client,
        )
        out = router.chat.completions.create(
            model="acme/strong",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
        )
        assert list(out) == []
        kwargs = client.chat.completions.create.call_args.kwargs
        assert kwargs["model"] == "acme/strong"
        assert kwargs["stream"] is True
        assert router.session_stats("default") is None

    def test_compaction_and_session_id_stripped_on_explicit_model(self):
        client = _make_openai_mock()
        router = CloudRouter(
            strong_model="acme/strong",
            cheap_model="acme/cheap",
            model_configs=_ACME_MODELS,
            client=client,
        )
        router.messages.create(
            model="acme/strong",
            session_id="bypass",
            compaction=True,
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=20,
        )
        kwargs = client.chat.completions.create.call_args.kwargs
        assert "session_id" not in kwargs
        assert "compaction" not in kwargs
        assert kwargs["model"] == "acme/strong"


# ─────────────────────────────────────────────────────────────────────────────
# Model selection
# ─────────────────────────────────────────────────────────────────────────────

class TestModelSelection:
    def test_set_models_changes_cheap_model(self):
        client = _make_openai_mock()
        other = ModelConfig("acme/other", ModelTier.CHEAP, 0.5, 2.0)
        router = CloudRouter(
            strong_model="acme/strong",
            cheap_model="acme/cheap",
            model_configs={**_ACME_MODELS, "acme/other": other},
            client=client,
        )
        router.set_models(cheap_model="acme/other")
        assert router.cheap_model == "acme/other"
        router.messages.create(
            model=AUTO,
            session_id="sel-1",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=20,
        )
        assert client.chat.completions.create.call_args.kwargs["model"] == "acme/other"

    def test_set_models_unknown_raises(self):
        client = _make_openai_mock()
        router = CloudRouter(
            strong_model="acme/strong",
            cheap_model="acme/cheap",
            model_configs=_ACME_MODELS,
            client=client,
        )
        with pytest.raises(ModelNotFoundError):
            router.set_models(cheap_model="acme/missing")
        assert router.cheap_model == "acme/cheap"

    def test_available_models_filters(self):
        client = _make_openai_mock()
        router = CloudRouter(
            strong_model="acme/strong",
            cheap_model="acme/cheap",
            model_configs=_ACME_MODELS,
            client=client,
        )
        all_ids = {m.model_id for m in router.available_models()}
        assert {"acme/strong", "acme/cheap", "openai/gpt-6.3-astra"}.issubset(all_ids)

        cheap_models = router.available_models(tier=ModelTier.CHEAP)
        assert "acme/cheap" in {m.model_id for m in cheap_models}
        assert all(m.tier is ModelTier.CHEAP for m in cheap_models)
        assert "acme/strong" not in {m.model_id for m in cheap_models}

        assert [m.model_id for m in router.available_models(search="acme/")] == [
            "acme/cheap", "acme/strong",
        ]
        assert [m.model_id for m in router.available_models(search="deepseek-v4.1-flash-1214")] == [
            "deepseek/deepseek-v4.1-flash-1214"
        ]

    def test_get_model_resolves_unique_suffix(self):
        client = _make_openai_mock()
        router = CloudRouter(
            strong_model="acme/strong",
            cheap_model="acme/cheap",
            model_configs=_ACME_MODELS,
            client=client,
        )
        cfg = router.get_model("gpt-6.3-astra")
        assert cfg is not None
        assert cfg.model_id == "gpt-6.3-astra"
        assert cfg.input_price_per_1m == 8.0
        assert router.get_model("no-such-model") is None

    def test_model_configs_override_builtin(self):
        client = _make_openai_mock()
        custom = ModelConfig("openai/gpt-6.3-astra", ModelTier.STRONG, 1.23, 4.56)
        router = CloudRouter(
            strong_model="openai/gpt-6.3-astra",
            cheap_model="acme/cheap",
            model_configs={
                "acme/cheap": _ACME_MODELS["acme/cheap"],
                "openai/gpt-6.3-astra": custom,
            },
            client=client,
        )
        assert router.get_model("openai/gpt-6.3-astra").input_price_per_1m == 1.23
        assert router.cheap_model == "acme/cheap"

    def test_env_var_model_defaults(self, monkeypatch):
        monkeypatch.setenv("CLOUD_STRONG_MODEL", "openai/gpt-6.3-astra")
        monkeypatch.setenv("CLOUD_CHEAP_MODEL", "deepseek/deepseek-v4.1-flash")
        router = CloudRouter(client=MagicMock())
        assert router.strong_model == "openai/gpt-6.3-astra"
        assert router.cheap_model == "deepseek/deepseek-v4.1-flash"

    def test_defaults_are_openrouter_models_from_different_vendors(self):
        router = CloudRouter(client=MagicMock())
        assert router.strong_model.startswith("openai/")
        assert router.cheap_model.startswith("google/")
        assert router.provider == "openrouter"

    def test_provider_and_base_url_properties(self):
        router = CloudRouter(
            provider="groq",
            api_key="k",
            strong_model="acme/strong",
            cheap_model="acme/cheap",
            model_configs=_ACME_MODELS,
            client=MagicMock(),
        )
        assert router.provider == "groq"
        assert router.base_url == "https://api.groq.com/openai/v1"


# ─────────────────────────────────────────────────────────────────────────────
# Backwards compatibility
# ─────────────────────────────────────────────────────────────────────────────

class TestBackwardsCompatibility:
    def test_deprecated_anthropic_client_kwarg_still_works(self):
        mock_client = MagicMock()
        mock_client.messages.create.return_value = _make_mock_response("claude-opus-4-6")
        router = CloudRouter(
            strong_model="claude-opus-4-6",
            cheap_model="claude-haiku-4-5-20251001",
            anthropic_client=mock_client,
        )
        resp = router.messages.create(
            model=AUTO,
            session_id="legacy-kwarg",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=50,
        )
        assert resp._cloud["selected_model"] == "claude-haiku-4-5-20251001"
        assert mock_client.messages.create.called

    def test_messages_style_stream_returns_raw_stream(self):
        mock_client = MagicMock()
        sentinel = object()
        mock_client.messages.stream.return_value = sentinel
        router = CloudRouter(
            strong_model="claude-opus-4-6",
            cheap_model="claude-haiku-4-5-20251001",
            client=mock_client,
        )
        out = router.messages.stream(
            model=AUTO,
            session_id="legacy-stream",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=50,
        )
        assert out is sentinel
        assert router.session_stats("legacy-stream")["turn_count"] == 1

    def test_anthropic_client_kwarg_not_required_when_using_client(self):
        client = _make_openai_mock()
        router = CloudRouter(
            strong_model="acme/strong",
            cheap_model="acme/cheap",
            model_configs=_ACME_MODELS,
            client=client,
        )
        assert router.client is client


# ─────────────────────────────────────────────────────────────────────────────
# Configuration & latency
# ─────────────────────────────────────────────────────────────────────────────

class TestConfigurationAndLatency:
    def test_missing_api_key_raises_configuration_error(self, monkeypatch):
        for key in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "CLOUD_API_KEY", "CLOUD_PROVIDER"):
            monkeypatch.delenv(key, raising=False)
        with pytest.raises(ConfigurationError, match="OPENROUTER_API_KEY"):
            CloudRouter()

    def test_injected_client_does_not_require_api_key(self, monkeypatch):
        for key in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "CLOUD_API_KEY", "CLOUD_PROVIDER"):
            monkeypatch.delenv(key, raising=False)
        router = CloudRouter(client=MagicMock())
        assert router.provider == "openrouter"

    def test_unknown_provider_raises(self):
        with pytest.raises(ConfigurationError, match="Unknown provider"):
            CloudRouter(provider="nope", api_key="k")

    def test_count_tokens_is_local_and_never_calls_client(self):
        client = MagicMock()
        router = CloudRouter(
            strong_model="acme/strong",
            cheap_model="acme/cheap",
            model_configs=_ACME_MODELS,
            client=client,
        )
        result = router.messages.count_tokens(
            model="acme/strong",
            messages=[{"role": "user", "content": "hello world"}],
        )
        assert result.input_tokens > 0
        assert client.mock_calls == []

    def test_routing_does_not_use_remote_token_counting(self):
        mock_client = MagicMock()
        mock_client.messages.create.return_value = _make_mock_response("claude-opus-4-6")
        router = CloudRouter(
            strong_model="claude-opus-4-6",
            cheap_model="claude-haiku-4-5-20251001",
            client=mock_client,
        )
        router.messages.create(
            model=AUTO,
            session_id="no-count",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=50,
        )
        assert mock_client.messages.create.call_count == 1
        assert mock_client.messages.count_tokens.call_count == 0
