"""
tests/test_messages.py
Message normalization: OpenAI-style and messages-style content → OpenAI
Chat Completions format.
"""

from __future__ import annotations

import copy
import json

from cloud.messages import extract_system_text, extract_text, normalize_messages

# ─────────────────────────────────────────────────────────────────────────────
# extract_text
# ─────────────────────────────────────────────────────────────────────────────

class TestExtractText:
    def test_none_returns_empty(self):
        assert extract_text(None) == ""

    def test_string_passthrough(self):
        assert extract_text("hello") == "hello"

    def test_text_blocks(self):
        content = [
            {"type": "text", "text": "Hello"},
            {"type": "text", "text": "world"},
        ]
        assert extract_text(content) == "Hello world"

    def test_openai_text_parts(self):
        content = [{"type": "input_text", "text": "hi"}, {"type": "output_text", "text": "there"}]
        assert extract_text(content) == "hi there"

    def test_tool_use_block_contains_name_and_args(self):
        content = [{"type": "tool_use", "id": "t1", "name": "get_weather", "input": {"city": "SF"}}]
        text = extract_text(content)
        assert "get_weather" in text
        assert "SF" in text

    def test_tool_result_block(self):
        content = [{"type": "tool_result", "tool_use_id": "t1", "content": "72F"}]
        assert extract_text(content) == "72F"

    def test_image_block_marker(self):
        content = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "x"}}]
        assert extract_text(content) == "[image]"

    def test_dict_content_treated_as_single_block(self):
        assert extract_text({"type": "text", "text": "solo"}) == "solo"

    def test_non_dict_block_with_text_attribute(self):
        class Block:
            text = "from-object"

        assert extract_text([Block()]) == "from-object"

    def test_system_text(self):
        assert extract_system_text("sys") == "sys"
        assert extract_system_text([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]) == "a b"
        assert extract_system_text(None) == ""


# ─────────────────────────────────────────────────────────────────────────────
# normalize_messages
# ─────────────────────────────────────────────────────────────────────────────

class TestNormalizeMessages:
    def test_string_messages_pass_through(self):
        msgs = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
            {"role": "user", "content": "Bye"},
        ]
        assert normalize_messages(msgs) == msgs

    def test_system_string_prepended(self):
        out = normalize_messages([{"role": "user", "content": "Hi"}], system="You are helpful.")
        assert out[0] == {"role": "system", "content": "You are helpful."}
        assert out[1] == {"role": "user", "content": "Hi"}

    def test_system_blocks_flattened(self):
        out = normalize_messages(
            [{"role": "user", "content": "Hi"}],
            system=[{"type": "text", "text": "Be"}, {"type": "text", "text": "brief."}],
        )
        assert out[0] == {"role": "system", "content": "Be brief."}

    def test_empty_system_not_added(self):
        out = normalize_messages([{"role": "user", "content": "Hi"}], system="")
        assert out == [{"role": "user", "content": "Hi"}]

    def test_text_block_list_flattened_to_string(self):
        out = normalize_messages([
            {"role": "user", "content": [{"type": "text", "text": "Hello"}, {"type": "text", "text": " world"}]},
        ])
        assert out == [{"role": "user", "content": "Hello world"}]

    def test_tool_use_converted_to_tool_calls(self):
        out = normalize_messages([
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": [
                {"type": "text", "text": "Checking"},
                {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "SF"}},
            ]},
        ])
        assistant = out[1]
        assert assistant["role"] == "assistant"
        assert assistant["content"] == "Checking"
        assert len(assistant["tool_calls"]) == 1
        call = assistant["tool_calls"][0]
        assert call["id"] == "toolu_1"
        assert call["type"] == "function"
        assert call["function"]["name"] == "get_weather"
        assert json.loads(call["function"]["arguments"]) == {"city": "SF"}

    def test_tool_use_without_id_gets_generated_id(self):
        out = normalize_messages([
            {"role": "assistant", "content": [
                {"type": "tool_use", "name": "noop", "input": {}},
            ]},
        ])
        assert out[0]["tool_calls"][0]["id"] == "call_0"

    def test_tool_result_becomes_tool_role_message(self):
        out = normalize_messages([
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "72F and sunny"},
            ]},
        ])
        assert out[1] == {"role": "tool", "tool_call_id": "toolu_1", "content": "72F and sunny"}

    def test_multiple_tool_results_expand_to_multiple_messages(self):
        out = normalize_messages([
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "one"},
                {"type": "tool_result", "tool_use_id": "t2", "content": "two"},
            ]},
        ])
        assert [m["tool_call_id"] for m in out] == ["t1", "t2"]

    def test_tool_result_with_followup_text(self):
        out = normalize_messages([
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "42"},
                {"type": "text", "text": "What does that mean?"},
            ]},
        ])
        assert out[0] == {"role": "tool", "tool_call_id": "t1", "content": "42"}
        assert out[1] == {"role": "user", "content": "What does that mean?"}

    def test_image_base64_converted_to_data_uri(self):
        out = normalize_messages([{
            "role": "user",
            "content": [
                {"type": "text", "text": "What is this?"},
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"},
                },
            ],
        }])
        assert out[0]["content"] == [
            {"type": "text", "text": "What is this?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}},
        ]

    def test_image_url_block_preserved(self):
        out = normalize_messages([{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}},
            ],
        }])
        assert out[0]["content"] == [
            {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
        ]

    def test_openai_multimodal_parts_preserved(self):
        msgs = [{
            "role": "user",
            "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
            ],
        }]
        out = normalize_messages(msgs)
        assert out == msgs

    def test_openai_tool_calls_and_tool_role_preserved(self):
        msgs = [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "w", "arguments": "{}"}},
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
        ]
        out = normalize_messages(msgs)
        assert out == msgs

    def test_name_field_preserved(self):
        out = normalize_messages([{"role": "user", "name": "alice", "content": "hi"}])
        assert out == [{"role": "user", "name": "alice", "content": "hi"}]

    def test_input_is_not_mutated(self):
        msgs = [
            {"role": "user", "content": [{"type": "text", "text": "Hello"}]},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "t1", "name": "f", "input": {"a": 1}},
            ]},
        ]
        snapshot = copy.deepcopy(msgs)
        normalize_messages(msgs, system="s")
        assert msgs == snapshot

    def test_empty_messages_with_system(self):
        assert normalize_messages([], system="sys") == [{"role": "system", "content": "sys"}]

    def test_none_messages_without_system(self):
        assert normalize_messages(None) == []
