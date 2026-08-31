"""
tests/test_router.py
Integration tests for CloudRouter using a mock Anthropic client.
No real API calls are made.
"""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch
from cloud import CloudRouter, AUTO
from cloud.models import ModelConfig, ModelTier


# ─────────────────────────────────────────────────────────────────────────────
# Helpers / fixtures
# ─────────────────────────────────────────────────────────────────────────────

def _make_mock_response(model: str, input_tokens: int = 100, output_tokens: int = 50):
    """Return a mock that looks like an anthropic.types.Message."""
    resp = MagicMock()
    resp.model = model
    resp.usage = MagicMock(input_tokens=input_tokens, output_tokens=output_tokens)
    resp.content = [MagicMock(type="text", text="Mock response")]
    return resp


def _make_router(strong="claude-opus-4-6", cheap="claude-haiku-4-5-20251001") -> tuple[CloudRouter, MagicMock]:
    """
    Build a CloudRouter with a fully mocked underlying Anthropic client.
    Returns (router, mock_client).
    """
    mock_client = MagicMock()
    mock_client.messages.create.return_value = _make_mock_response(strong)
    mock_client.messages.count_tokens.return_value = MagicMock(input_tokens=100)

    router = CloudRouter(
        strong_model=strong,
        cheap_model=cheap,
        anthropic_client=mock_client,
        log_decisions=False,
    )
    return router, mock_client


# ─────────────────────────────────────────────────────────────────────────────
# Basic routing
# ─────────────────────────────────────────────────────────────────────────────

class TestBasicRouting:
    def test_auto_routes_to_strong_by_default(self):
        router, mock_client = _make_router()
        mock_client.messages.create.return_value = _make_mock_response("claude-opus-4-6")

        router.messages.create(
            model=AUTO,
            session_id="test-1",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=100,
        )
        call_kwargs = mock_client.messages.create.call_args
        assert call_kwargs.kwargs.get("model") == "claude-opus-4-6"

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
                anthropic_client=MagicMock(),
            )
