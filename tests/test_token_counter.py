"""
tests/test_token_counter.py
"""

import pytest
from cloud.token_counter import TokenCounter, _regex_count, _tiktoken_count
from cloud.estimator import OutputEstimator


# ─────────────────────────────────────────────────────────────────────────────
# TokenCounter
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def counter():
    return TokenCounter(anthropic_client=None)  # no SDK → local counting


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
