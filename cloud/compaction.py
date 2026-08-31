"""
cloud/compaction.py
─────────────────────────────────────────────────────────────────────────────
Detects context compaction events — the "free switch" window.

What is compaction?
───────────────────
Many agentic frameworks summarise a long conversation when it approaches
the context limit (e.g. Claude's built-in auto-summarisation, LangChain's
ConversationSummaryMemory, custom rolling-window logic).  After compaction:

  • The KV-cache for the *old* content is already invalidated
  • The router is free to switch models without paying the cache-miss tax

Detection heuristics (applied in priority order)
──────────────────────────────────────────────────
1. Explicit API flag — caller sets ``compaction=True`` in the request.
2. Keyword scan — the first message of the new turn contains phrases like
   "previous conversation summary" or "context was cleared".
3. Token-count drop — if ``H_new < 0.5 × H_prev`` the context shrank,
   which almost always means a compaction occurred.
4. Fresh conversation — 0 or 1 prior messages means cold cache anyway.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List


# ── keyword patterns that signal a context reset ──────────────────────────────
_RESET_PATTERNS: List[re.Pattern[str]] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"conversation\s+summar",
        r"previous\s+conversation",
        r"context\s+(was\s+)?(cleared|reset|compacted|summarized|summarised)",
        r"starting\s+(a\s+)?fresh",
        r"new\s+conversation",
        r"history\s+summarized",
        r"beginning\s+of\s+session",
    ]
]


def _scan_content(content: Any) -> str:
    """Flatten message content to plain lowercase text for pattern matching."""
    if isinstance(content, str):
        return content.lower()
    if isinstance(content, list):
        parts: List[str] = []
        for block in content:
            if isinstance(block, dict):
                parts.append(str(block.get("text", block.get("content", ""))).lower())
        return " ".join(parts)
    return ""


class CompactionDetector:
    """
    Stateless detector — call ``detect()`` before every routing decision.
    """

    #: If history shrinks by more than this fraction it's likely a compaction.
    TOKEN_DROP_THRESHOLD: float = 0.50

    def detect(
        self,
        messages: List[Dict[str, Any]],
        previous_history_tokens: int,
        *,
        explicit_flag: bool = False,
    ) -> bool:
        """
        Return ``True`` if a compaction event is detected.

        Parameters
        ----------
        messages:
            The current turn's message list.
        previous_history_tokens:
            ``H`` from the last turn (``SessionState.history_tokens``).
        explicit_flag:
            Set to ``True`` when the caller's framework signals a reset
            directly (e.g. ``router.messages.create(..., compaction=True)``).
        """
        # ── 1. explicit API flag ───────────────────────────────────────────
        if explicit_flag:
            return True

        # ── 2. fresh conversation (no real history yet) ────────────────────
        if len(messages) <= 1:
            return False     # not a compaction — just a new session

        # ── 3. keyword scan in latest user message ─────────────────────────
        if messages:
            text = _scan_content(messages[0].get("content", ""))
            if any(pat.search(text) for pat in _RESET_PATTERNS):
                return True

        # ── 4. token-count drop heuristic ─────────────────────────────────
        if previous_history_tokens > 2_000:
            # Rough estimate of current history: first N-1 messages
            from .token_counter import TokenCounter
            counter = TokenCounter()
            current_h = counter.count_messages(messages[:-1])   # exclude last user turn
            ratio = current_h / previous_history_tokens
            if ratio < (1.0 - self.TOKEN_DROP_THRESHOLD):
                return True

        return False

    def is_cold_start(self, messages: List[Dict[str, Any]]) -> bool:
        """True when there is effectively no conversation history yet."""
        return len(messages) <= 1
