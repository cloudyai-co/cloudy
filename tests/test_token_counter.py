"""
tests/test_token_counter.py
"""

import pytest

from cloud.estimator import OutputEstimator
from cloud.token_counter import TokenCounter, _regex_count

# ─────────────────────────────────────────────────────────────────────────────
# TokenCounter
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def counter():
    return TokenCounter()  # local counting only


class TestRegexFallback:
    def test_empty_string(self):
        assert _regex_count("") >= 1  # floor of 1

    def test_short_text(self):
        # "hello world" = 11 chars → ~2-3 tokens
        count = _regex_count("hello world")
        assert 1 <= count <= 5

    def test_long_text(self):
        text = "word " * 1000   # 5000 chars
        count = _regex_count(text)
        assert count > 500  # should be ~1250


class TestCountMessages:
    def test_empty_list(self, counter):
        assert counter.count_messages([]) == 0

    def test_single_user_message(self, counter):
        msgs = [{"role": "user", "content": "Hello, how are you?"}]
        count = counter.count_messages(msgs)
        assert count > 0

    def test_system_adds_tokens(self, counter):
        msgs = [{"role": "user", "content": "Hi"}]
        without = counter.count_messages(msgs)
        with_sys = counter.count_messages(msgs, system="You are a helpful assistant.")
        assert with_sys > without

    def test_list_content(self, counter):
        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is this?"},
                ],
            }
        ]
        count = counter.count_messages(msgs)
        assert count > 0

    def test_multiple_messages(self, counter):
        msgs = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there! How can I help?"},
            {"role": "user", "content": "What is Python?"},
        ]
        count = counter.count_messages(msgs)
        single = counter.count_messages([msgs[0]])
        assert count > single   # more messages → more tokens


class TestCountLastTurn:
    def test_last_turn_less_than_full(self, counter):
        msgs = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi!"},
            {"role": "user", "content": "Tell me about Python"},
        ]
        last = counter.count_last_turn(msgs)
        full = counter.count_messages(msgs)
        assert last < full

    def test_empty_messages(self, counter):
        assert counter.count_last_turn([]) == 0


# ─────────────────────────────────────────────────────────────────────────────
# OutputEstimator
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def est():
    return OutputEstimator()


class TestOutputEstimator:
    def test_file_write_request_is_long(self, est):
        msgs = [{"role": "user", "content": "Write me a full Python file implementing a binary search tree."}]
        estimate = est.estimate(msgs, max_tokens=4096)
        assert estimate >= 600   # should predict at least MEDIUM

    def test_short_confirmation_is_tiny(self, est):
        msgs = [{"role": "user", "content": "yes"}]
        estimate = est.estimate(msgs, max_tokens=4096)
        assert estimate <= 300   # should predict SHORT or TINY

    def test_respects_max_tokens_cap(self, est):
        msgs = [{"role": "user", "content": "Write a complete operating system from scratch with full documentation."}]
        estimate = est.estimate(msgs, max_tokens=100)
        assert estimate <= 100

    def test_returns_positive(self, est):
        msgs = [{"role": "user", "content": ""}]
        assert est.estimate(msgs) > 0

    def test_empty_messages(self, est):
        assert est.estimate([]) > 0

    def test_large_diff_is_long(self, est):
        msgs = [{"role": "user", "content": "Generate a large diff for the migration script"}]
        assert est.estimate(msgs) >= 600

    def test_implement_is_long(self, est):
        msgs = [{"role": "user", "content": "Implement the OAuth2 flow from scratch"}]
        assert est.estimate(msgs) >= 600

    def test_tool_call_is_short(self, est):
        msgs = [{"role": "user", "content": "What is the status of this tool call?"}]
        assert est.estimate(msgs) <= 600


# ─────────────────────────────────────────────────────────────────────────────
# Provider-agnostic, local-only counting
# ─────────────────────────────────────────────────────────────────────────────

class TestLocalOnlyCounting:
    def test_passing_a_client_never_triggers_network_calls(self):
        from unittest.mock import MagicMock

        client = MagicMock()
        counter = TokenCounter(client=client)
        msgs = [{"role": "user", "content": "hello world"}]
        result = counter.count_messages(msgs)
        assert isinstance(result, int) and result > 0
        assert client.mock_calls == []

    def test_deprecated_anthropic_client_kwarg_is_ignored(self):
        from unittest.mock import MagicMock

        client = MagicMock()
        counter = TokenCounter(anthropic_client=client)
        result = counter.count_messages([{"role": "user", "content": "hello"}])
        assert isinstance(result, int) and result > 0
        assert client.mock_calls == []

    def test_count_text_empty_returns_zero(self):
        assert TokenCounter().count_text("") == 0

    def test_count_messages_system_only(self):
        counter = TokenCounter()
        assert counter.count_messages([], system="You are helpful.") > 0
        assert counter.count_messages([], system=None) == 0


class TestProviderAgnosticMessages:
    def test_openai_messages_with_tool_calls_and_tool_role(self):
        counter = TokenCounter()
        msgs = [
            {"role": "user", "content": "What is the weather in SF?"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_1", "type": "function",
                 "function": {"name": "get_weather", "arguments": '{"city": "SF"}'}},
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": "72F and sunny"},
            {"role": "user", "content": "Thanks!"},
        ]
        full = counter.count_messages(msgs)
        without_tool_call = counter.count_messages([msgs[0], msgs[3]])
        assert full > without_tool_call
        assert counter.count_last_turn(msgs) > 0

    def test_messages_style_blocks_counted(self):
        counter = TokenCounter()
        msgs = [
            {"role": "user", "content": [{"type": "text", "text": "Hello " * 50}]},
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": "t1", "name": "search", "input": {"q": "x" * 100}},
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "t1", "content": "result " * 100},
            ]},
        ]
        count = counter.count_messages(msgs)
        assert count > 100
        assert counter.count_last_turn(msgs) > 0

    def test_count_grows_with_openai_content(self):
        counter = TokenCounter()
        short = [{"role": "user", "content": "hi"}]
        long = [{"role": "user", "content": "hi " * 200}]
        assert counter.count_messages(long) > counter.count_messages(short)
