"""
tests/test_responses.py
Response normalization: Unified CloudResponse, CloudStream and usage helpers.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from cloud.responses import (
    CloudResponse,
    CloudStream,
    TextBlock,
    ToolUseBlock,
    Usage,
    build_usage,
    extract_delta_text,
    extract_text_from_response,
    extract_tool_calls,
    extract_usage,
    wrap_response,
)

# ─────────────────────────────────────────────────────────────────────────────
# Usage / text extraction
# ─────────────────────────────────────────────────────────────────────────────

class TestExtractUsage:
    def test_openai_style_usage(self):
        raw = {
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 40,
                "total_tokens": 140,
                "prompt_tokens_details": {"cached_tokens": 30},
            }
        }
        assert extract_usage(raw) == (100, 40, 30)

    def test_messages_style_usage(self):
        raw = SimpleNamespace(usage=SimpleNamespace(input_tokens=12, output_tokens=7))
        assert extract_usage(raw) == (12, 7, None)

    def test_missing_usage_returns_none(self):
        assert extract_usage({}) == (None, None, None)
        assert extract_usage(None) == (None, None, None)

    def test_magicmock_usage_values_are_ignored(self):
        raw = MagicMock()
        raw.usage = MagicMock()     # auto-created MagicMock attributes
        assert extract_usage(raw) == (None, None, None)

    def test_build_usage_prefers_openai_totals(self):
        raw = {"usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}
        u = build_usage(raw)
        assert u.input_tokens == 10
        assert u.output_tokens == 5
        assert u.total_tokens == 15
        assert u.prompt_tokens == 10
        assert u.completion_tokens == 5
        assert u.cache_read_input_tokens == 0

    def test_build_usage_computes_total_when_missing(self):
        raw = {"usage": {"prompt_tokens": 10, "completion_tokens": 5}}
        assert build_usage(raw).total_tokens == 15

    def test_build_usage_empty_when_missing(self):
        assert build_usage({}) == Usage()


class TestExtractText:
    def test_openai_dict(self):
        raw = {"choices": [{"message": {"role": "assistant", "content": "Hello"}}]}
        assert extract_text_from_response(raw) == "Hello"

    def test_openai_object(self):
        raw = SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content="Hi there")
        )])
        assert extract_text_from_response(raw) == "Hi there"

    def test_messages_style_dict(self):
        raw = {"content": [{"type": "text", "text": "Hello"}]}
        assert extract_text_from_response(raw) == "Hello"

    def test_messages_style_mock(self):
        raw = MagicMock()
        raw.content = [MagicMock(type="text", text="mock response")]
        assert extract_text_from_response(raw) == "mock response"

    def test_none_content_returns_empty(self):
        raw = {"choices": [{"message": {"content": None}}]}
        assert extract_text_from_response(raw) == ""

    def test_extract_tool_calls(self):
        raw = {"choices": [{"message": {
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "SF"}'}},
                {"id": "c2", "type": "function", "function": {"name": "noop", "arguments": ""}},
            ],
        }}]}
        calls = extract_tool_calls(raw)
        assert calls[0] == {"id": "c1", "name": "get_weather", "input": {"city": "SF"}}
        assert calls[1] == {"id": "c2", "name": "noop", "input": {}}

    def test_extract_tool_calls_bad_json_kept_raw(self):
        raw = {"choices": [{"message": {"tool_calls": [
            {"id": "c1", "function": {"name": "f", "arguments": "{not json"}},
        ]}}]}
        calls = extract_tool_calls(raw)
        assert calls[0]["input"] == {"_raw": "{not json"}


# ─────────────────────────────────────────────────────────────────────────────
# CloudResponse
# ─────────────────────────────────────────────────────────────────────────────

class TestCloudResponse:
    def _openai_raw(self):
        return {
            "id": "chatcmpl-1",
            "model": "acme/strong",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "Hello world"},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
        }

    def test_messages_style_accessor(self):
        resp = CloudResponse(self._openai_raw())
        assert isinstance(resp.content[0], TextBlock)
        assert resp.content[0].type == "text"
        assert resp.content[0].text == "Hello world"

    def test_openai_native_accessor(self):
        resp = CloudResponse(self._openai_raw())
        assert resp.choices[0].message.content == "Hello world"
        assert resp.choices[0].finish_reason == "stop"
        assert resp.choices[0]["message"]["content"] == "Hello world"

    def test_usage_aliases(self):
        resp = CloudResponse(self._openai_raw())
        assert resp.usage.input_tokens == 10
        assert resp.usage.prompt_tokens == 10
        assert resp.usage.output_tokens == 2
        assert resp.usage.completion_tokens == 2
        assert resp.usage.total_tokens == 12

    def test_model_and_id(self):
        resp = CloudResponse(self._openai_raw())
        assert resp.model == "acme/strong"
        assert resp.id == "chatcmpl-1"

    def test_finish_reason(self):
        resp = CloudResponse(self._openai_raw())
        assert resp.finish_reason == "stop"
        assert resp.stop_reason == "stop"

    def test_tool_calls_surface_as_tool_use_blocks(self):
        raw = {"choices": [{"message": {
            "content": "Let me check",
            "tool_calls": [{"id": "c1", "function": {"name": "get_weather", "arguments": '{"city": "SF"}'}}],
        }}]}
        resp = CloudResponse(raw)
        assert isinstance(resp.content[0], TextBlock)
        assert isinstance(resp.content[1], ToolUseBlock)
        assert resp.content[1].name == "get_weather"
        assert resp.content[1].input == {"city": "SF"}

    def test_messages_style_response_compatible(self):
        raw = MagicMock()
        raw.model = "claude-opus-4-6"
        raw.usage = MagicMock(input_tokens=100, output_tokens=50)
        raw.content = [MagicMock(type="text", text="Mock response")]
        resp = CloudResponse(raw)
        assert resp.text == "Mock response"
        assert resp.content[0].text == "Mock response"
        assert resp.usage.input_tokens == 100
        assert resp.usage.output_tokens == 50
        # Synthesized OpenAI-style choices
        assert resp.choices[0].message.content == "Mock response"

    def test_raw_is_untouched(self):
        raw = self._openai_raw()
        resp = CloudResponse(raw)
        assert resp.raw is raw

    def test_unknown_attribute_delegates_to_raw(self):
        raw = SimpleNamespace(custom_field="value")
        assert CloudResponse(raw).custom_field == "value"

    def test_private_attribute_missing_raises(self):
        with pytest.raises(AttributeError):
            CloudResponse({})._does_not_exist

    def test_wrap_response_is_idempotent(self):
        wrapped = wrap_response(self._openai_raw(), {"a": 1})
        assert wrap_response(wrapped) is wrapped
        assert wrapped._cloud == {"a": 1}

    def test_cloud_audit_dict_is_mutable(self):
        resp = wrap_response(self._openai_raw(), {"a": 1})
        resp._cloud["b"] = 2
        assert resp._cloud == {"a": 1, "b": 2}


# ─────────────────────────────────────────────────────────────────────────────
# CloudStream
# ─────────────────────────────────────────────────────────────────────────────

def _chunk(text=None, usage=None, choices_empty=False):
    data = {}
    if choices_empty:
        data["choices"] = []
    elif text is not None:
        data["choices"] = [{"delta": {"content": text}}]
    if usage is not None:
        data["usage"] = usage
    return data


class TestCloudStream:
    def _stream(self, chunks, captured):
        def finalize(usage):
            captured.append(usage)

        return CloudStream(chunks, finalize=finalize, cloud={"selected_model": "m"}, model="m")

    def test_iteration_yields_raw_chunks_and_finalizes_once(self):
        captured = []
        stream = self._stream([_chunk("Hel"), _chunk("lo"), _chunk(choices_empty=True, usage={
            "prompt_tokens": 5, "completion_tokens": 2,
        })], captured)
        chunks = list(stream)
        assert len(chunks) == 3
        assert len(captured) == 1
        assert captured[0].input_tokens == 5
        assert captured[0].output_tokens == 2
        # iterating again does not call finalize twice
        list(stream)
        assert len(captured) == 1

    def test_text_stream(self):
        captured = []
        stream = self._stream([_chunk("Hel"), _chunk("lo")], captured)
        assert list(stream.text_stream) == ["Hel", "lo"]

    def test_get_final_message_assembles_text_and_usage(self):
        captured = []
        stream = self._stream([_chunk("Hello"), _chunk(" world"), _chunk(choices_empty=True, usage={
            "prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9,
        })], captured)
        final = stream.get_final_message()
        assert isinstance(final, CloudResponse)
        assert final.text == "Hello world"
        assert final.usage.input_tokens == 7
        assert final.usage.output_tokens == 2
        assert final._cloud["selected_model"] == "m"

    def test_close_finalizes_with_estimates_if_not_consumed(self):
        captured = []
        stream = self._stream([_chunk("Hello")], captured)
        stream.close()
        assert len(captured) == 1
        assert captured[0] is None

    def test_context_manager_closes_and_finalizes(self):
        captured = []
        raw = MagicMock()
        raw.__iter__ = lambda self: iter([_chunk("x")])
        with self._stream(raw, captured) as stream:
            assert list(stream)
        assert raw.close.called
        assert len(captured) == 1

    def test_extract_delta_text_handles_choices_text_and_messages_delta(self):
        assert extract_delta_text({"choices": [{"delta": {"content": "a"}}]}) == "a"
        assert extract_delta_text({"choices": [{"text": "b"}]}) == "b"
        assert extract_delta_text({"delta": {"text": "c"}}) == "c"
        assert extract_delta_text({"choices": []}) == ""
