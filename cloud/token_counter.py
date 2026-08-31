"""
cloud/token_counter.py
─────────────────────────────────────────────────────────────────────────────
Pre-call token counting — must run BEFORE the API call so the router can
price each option without adding a network round-trip.

Priority chain
──────────────
1. Anthropic SDK  messages.count_tokens  (exact, uses the real tokeniser)
2. tiktoken cl100k_base                  (≈ ±2 % for English prose)
3. Regex / char-heuristic fallback       (≈ ±10 %, zero dependencies)

The router uses this to measure both H (history) and N (new tokens).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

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
    if _TIKTOKEN_ENC is not None:
        try:
            return len(_TIKTOKEN_ENC.encode(text))
        except Exception:
            pass
    return _regex_count(text)


def _extract_text(content: Any) -> str:
    """Flatten Anthropic content (str | list[block]) to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for block in content:
            if isinstance(block, dict):
                # text block
                if block.get("type") == "text":
                    parts.append(block.get("text", ""))
                # tool_use / tool_result blocks  →  stringify
                elif block.get("type") in ("tool_use", "tool_result"):
                    parts.append(str(block.get("input", block.get("content", ""))))
        return " ".join(parts)
    return str(content)


# ─────────────────────────────────────────────────────────────────────────────
# Main class
# ─────────────────────────────────────────────────────────────────────────────

class TokenCounter:
    """
    Fast, accurate token counter for Anthropic message lists.

    Parameters
    ----------
    anthropic_client:
        Pass the live ``anthropic.Anthropic()`` instance to enable the
        exact SDK counting path.  If ``None`` the counter falls back to
        tiktoken / regex (still within a few percent).
    """

    _PER_MESSAGE_OVERHEAD = 4   # role + delimiter tokens per message

    def __init__(self, anthropic_client: Optional[Any] = None) -> None:
        self._client = anthropic_client

    # ── public API ────────────────────────────────────────────────────────────

    def count_messages(
        self,
        messages: List[Dict[str, Any]],
        system: Optional[str] = None,
        model: str = "claude-haiku-4-5-20251001",
    ) -> int:
        """
        Return the token count for a full messages list + optional system prompt.

        Uses the Anthropic SDK when available (exact), tiktoken otherwise.
        """
        # ── path 1: exact via SDK ─────────────────────────────────────────
        if self._client is not None and messages:
            try:
                kwargs: Dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                }
                if system:
                    kwargs["system"] = system
                result = self._client.messages.count_tokens(**kwargs)
                tokens = result.input_tokens
                if isinstance(tokens, int) and tokens >= 0:
                    return tokens
            except Exception:
                pass   # fall through to local counting

        # ── path 2/3: local counting ──────────────────────────────────────
        total = 0
        if system:
            total += _tiktoken_count(system)

        for msg in messages:
            total += _tiktoken_count(_extract_text(msg.get("content", "")))
            total += self._PER_MESSAGE_OVERHEAD

        return total

    def count_last_turn(
        self,
        messages: List[Dict[str, Any]],
        system: Optional[str] = None,
    ) -> int:
        """
        Count only the NEW tokens added this turn.

        For mid-session turns this is typically just the last user message.
        For the very first turn it's the entire conversation.
        """
        if not messages:
            return 0
        last = messages[-1]
        n = _tiktoken_count(_extract_text(last.get("content", "")))
        n += self._PER_MESSAGE_OVERHEAD
        return n

    def count_text(self, text: str) -> int:
        """Count tokens in an arbitrary string."""
        return _tiktoken_count(text)
