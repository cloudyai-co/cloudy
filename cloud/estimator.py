"""
cloud/estimator.py
─────────────────────────────────────────────────────────────────────────────
Heuristic output-token estimator — adds ZERO latency (no API call).

The router needs ``E`` (predicted output tokens) to evaluate whether
switching to a cheaper model saves enough on output to cover the
cold-prefill penalty.  Getting this wrong in either direction is cheap:
  • Over-estimate → router correctly avoids switching for short outputs
  • Under-estimate → router may miss a switch opportunity

The estimator works by scoring the last user message against a set of
patterns that correlate with long or short responses, then mapping the
score to a token-count bucket.

Traffic classification (from the spec)
───────────────────────────────────────
Stay on Strong  → tool calls, short instructions, control-flow, ≤ ~300 output tokens
Switch to Cheap → writing full files, drafting docs, large diffs,     ≥ 1500 output tokens
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional


# ─────────────────────────────────────────────────────────────────────────────
# Pattern tables
# ─────────────────────────────────────────────────────────────────────────────

# Each pattern is (regex, score_delta)
_LONG_OUTPUT_PATTERNS: List[tuple[re.Pattern[str], int]] = [
    (re.compile(r"\bwrite\b.{0,30}\bfile\b",                       re.I), +3),
    (re.compile(r"\bcreate\b.{0,30}\b(file|script)\b",             re.I), +3),
    (re.compile(r"\bfull\b.{0,30}\b(implementation|code|script)\b",re.I), +3),
    (re.compile(r"\bcomplete\b.{0,40}\b(implementation|script|code|solution)\b", re.I), +3),
    (re.compile(r"\bcomplete\b.{0,20}\bscript\b",                  re.I), +3),
    (re.compile(r"\bdraft\b.{0,20}\b(doc|document|report|email|letter)\b", re.I), +2),
    (re.compile(r"\blarge\b.{0,20}\bdiff\b",                       re.I), +3),
    (re.compile(r"\brefactor\b",                                   re.I), +2),
    (re.compile(r"\bgenerate\b.{0,30}\bcode\b",                    re.I), +2),
    (re.compile(r"\bwrite\b.{0,20}\btest",                         re.I), +2),
    (re.compile(r"\bimplement\b",                                  re.I), +2),
    (re.compile(r"\bfrom\s+scratch\b",                             re.I), +2),
    (re.compile(r"\bcomprehensive\b",                              re.I), +1),
    (re.compile(r"\bdetailed\b",                                   re.I), +1),
    (re.compile(r"\bexplain\b.{0,20}\bwhy\b",                      re.I), +1),
    (re.compile(r"\bsummarise\b|\bsummarize\b",                    re.I), +1),
    (re.compile(r"\bbuild\b.{0,30}\b(class|module|service|api)\b", re.I), +2),
    (re.compile(r"\bwrite\b.{0,20}\b(function|method|class)\b",    re.I), +2),
]

_SHORT_OUTPUT_PATTERNS: List[tuple[re.Pattern[str], int]] = [
    (re.compile(r"^\s*(yes|no|ok(ay)?|done|confirm|sure)\s*[.!?]?\s*$", re.I), -3),
    (re.compile(r"\btool\s+(call|result|use)\b",       re.I), -2),
    (re.compile(r"\bfunction\s+call\b",                re.I), -2),
    (re.compile(r"\bwhat\s+is\s+the\s+(status|result)\b", re.I), -1),
    (re.compile(r"\bnext\s+step\b",                    re.I), -1),
    (re.compile(r"\bcheck\s+(if|whether)\b",           re.I), -1),
    (re.compile(r"\blist\s+(the\s+)?files?\b",         re.I), -1),
    (re.compile(r"\becho\b",                           re.I), -1),
]

# ─────────────────────────────────────────────────────────────────────────────
# Token buckets (midpoints used for cost arithmetic)
# ─────────────────────────────────────────────────────────────────────────────
_BUCKET_TINY      =   50     # Acknowledgements, confirmations
_BUCKET_SHORT     =  200     # Brief answers, status
_BUCKET_MEDIUM    =  600     # Explanations, partial code
_BUCKET_LONG      = 1_500    # Full files, docs
_BUCKET_VERY_LONG = 3_000    # Large codebases, multi-file output


class OutputEstimator:
    """
    Heuristic output estimator — no network calls, runs in microseconds.
    """

    def estimate(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: Optional[int] = None,
        system: Optional[str] = None,
    ) -> int:
        """
        Estimate output token count for this turn.

        Returns a conservative token estimate capped at ``max_tokens``.
        """
        text = self._last_user_text(messages)
        score = self._score(text)

        # Word-count bonus (long prompts → more context → longer response)
        words = len(text.split())
        if words > 200:
            score += 1
        if words > 500:
            score += 1

        bucket = self._bucket(score)
        cap = max_tokens or 4_096
        return min(bucket, cap)

    # ── helpers ───────────────────────────────────────────────────────────────

    def _last_user_text(self, messages: List[Dict[str, Any]]) -> str:
        for msg in reversed(messages):
            if msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    parts: List[str] = []
                    for block in content:
                        if isinstance(block, dict):
                            parts.append(str(block.get("text", "")))
                    return " ".join(parts)
        return ""

    def _score(self, text: str) -> int:
        score = 0
        for pattern, delta in _LONG_OUTPUT_PATTERNS:
            if pattern.search(text):
                score += delta
        for pattern, delta in _SHORT_OUTPUT_PATTERNS:
            if pattern.search(text):
                score += delta
        return score

    @staticmethod
    def _bucket(score: int) -> int:
        if score >= 5:
            return _BUCKET_VERY_LONG
        if score >= 3:
            return _BUCKET_LONG
        if score >= 1:
            return _BUCKET_MEDIUM
        if score <= -2:
            return _BUCKET_TINY
        if score <= 0:
            return _BUCKET_SHORT
        return _BUCKET_MEDIUM
