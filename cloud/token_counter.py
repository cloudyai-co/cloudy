"""
cloud/token_counter.py
─────────────────────────────────────────────────────────────────────────────
Pre-call token counting — must run BEFORE the API call so the router can
price each option without adding a network round-trip.

Priority chain
──────────────
1. tiktoken ``cl100k_base``          (≈ ±2 % for English prose)
2. Regex / char-heuristic fallback   (≈ ±10 %, zero dependencies)

The counter is 100 % local and provider-agnostic: it accepts both OpenAI-style
and messages-style (Claude-style) content blocks.  Earlier versions called the
Anthropic SDK's ``messages.count_tokens`` endpoint for exact counts; that
network round-trip has been removed so routing adds zero latency.  The
``anthropic_client`` / ``client`` constructor arguments are still accepted for
backwards compatibility and are intentionally ignored.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from .messages import extract_system_text, extract_text

# ── optional fast path ────────────────────────────────────────────────────────
try:
    import tiktoken as _tiktoken
    _TIKTOKEN_ENC = _tiktoken.get_encoding("cl100k_base")
except Exception:
    _TIKTOKEN_ENC = None  # type: ignore[assignment]


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _regex_count(text: str) -> int:
    """
    ~4 chars per token heuristic — no dependencies, good enough when
    tiktoken is unavailable.
    """
    return max(1, len(text) // 4)


def _tiktoken_count(text: str) -> int:
    if not text:
        return 0
    if _TIKTOKEN_ENC is not None:
        try:
            return len(_TIKTOKEN_ENC.encode(text))
        except Exception:
            pass
    return _regex_count(text)


def _extract_text(content: Any) -> str:
    """Flatten message content (str | list[block] | OpenAI parts) to text."""
    return extract_text(content)


def _message_text(msg: Any) -> str:
    """All text carried by one message, including OpenAI-style tool calls."""
    if not isinstance(msg, dict):
        return extract_text(getattr(msg, "content", msg))
    text = extract_text(msg.get("content", ""))
    tool_calls = msg.get("tool_calls")
    if tool_calls:
        try:
            text = (text + " " + json.dumps(tool_calls, default=str)).strip()
        except (TypeError, ValueError):   # pragma: no cover - defensive
            pass
    return text


# ─────────────────────────────────────────────────────────────────────────────
# Main class
# ─────────────────────────────────────────────────────────────────────────────

class TokenCounter:
    """
    Fast, local token counter for any provider's message list.

    Parameters
    ----------
    anthropic_client / client:
        Deprecated and ignored.  Kept so older constructor calls keep working;
        Cloud never makes a network request to count tokens.
    """

    _PER_MESSAGE_OVERHEAD = 4   # role + delimiter tokens per message

    def __init__(self, anthropic_client: Optional[Any] = None, client: Optional[Any] = None) -> None:
        # Accepted for backwards compatibility only — no remote counting.
        del anthropic_client, client

    # ── public API ────────────────────────────────────────────────────────────

    def count_messages(
        self,
        messages: List[Dict[str, Any]],
        system: Optional[str] = None,
        model: Optional[str] = None,
    ) -> int:
        """
        Return the token count for a full messages list + optional system prompt.

        Purely local: tiktoken when installed, regex heuristic otherwise.
        ``model`` is accepted for signature compatibility and ignored.
        """
        del model
        if not messages:
            system_text = extract_system_text(system)
            return _tiktoken_count(system_text) if system_text else 0

        total = 0
        system_text = extract_system_text(system)
        if system_text:
            total += _tiktoken_count(system_text)

        for msg in messages:
            total += _tiktoken_count(_message_text(msg))
            total += self._PER_MESSAGE_OVERHEAD

        return total

    def count_last_turn(
        self,
        messages: List[Dict[str, Any]],
        system: Optional[str] = None,
    ) -> int:
        """
        Count only the NEW tokens added this turn.

        For mid-session turns this is typically just the last message.
        For the very first turn it's the entire conversation.
        """
        del system
        if not messages:
            return 0
        return _tiktoken_count(_message_text(messages[-1])) + self._PER_MESSAGE_OVERHEAD

    def count_text(self, text: str) -> int:
        """Count tokens in an arbitrary string."""
        return _tiktoken_count(text)
