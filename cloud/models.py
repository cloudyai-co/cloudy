"""
cloud/models.py
─────────────────────────────────────────────────────────────────────────────
Core data structures used throughout the Cloud router.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional


class ModelTier(Enum):
    STRONG = "strong"
    CHEAP = "cheap"


@dataclass
class ModelConfig:
    """
    Pricing and capability spec for one model.

    Prices are in USD per 1 million tokens.
    """

    model_id: str
    tier: ModelTier
    input_price_per_1m: float   # full (cold) input price
    output_price_per_1m: float
    # Anthropic prompt-cache prices (set 0.0 for non-caching models)
    cache_write_price_per_1m: float = 0.0
    cache_read_price_per_1m: float = 0.0
    context_window: int = 200_000

    # ── derived helpers ───────────────────────────────────────────────────
    @property
    def input_price_per_token(self) -> float:
        return self.input_price_per_1m / 1_000_000

    @property
    def output_price_per_token(self) -> float:
        return self.output_price_per_1m / 1_000_000

    @property
    def cached_read_price_per_token(self) -> float:
        """Effective per-token cost when reading from warm cache (~10 % of full)."""
        if self.cache_read_price_per_1m:
            return self.cache_read_price_per_1m / 1_000_000
        # Default: Anthropic charges ~10 % of input price for cache reads
        return self.input_price_per_1m * 0.10 / 1_000_000


# ─────────────────────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SessionState:
    """
    Complete, mutable state for one agent session.

    The router reads and writes this object on every turn.  All token
    counts are *cumulative* and grow as the conversation continues.
    """

    session_id: str
    current_model_id: str

    # H — total tokens that live in the context window from previous turns
    history_tokens: int = 0
    turn_count: int = 0
    total_cost_usd: float = 0.0

    # True when the current model's KV-cache is warm for this session
    cache_warm: bool = False

    # Set after a compaction event so the NEXT turn can exploit the free window
    is_compaction_point: bool = False
    last_compaction_turn: int = -1

    def mark_compaction(self) -> None:
        """Record that a compaction / summarisation / reset just happened."""
        self.last_compaction_turn = self.turn_count
        self.history_tokens = 0
        self.cache_warm = False
        self.is_compaction_point = True

    def clear_compaction_flag(self) -> None:
        self.is_compaction_point = False


# ─────────────────────────────────────────────────────────────────────────────
# Routing result
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RoutingDecision:
    """
    Full audit record produced by CostSimulator for a single turn.

    Attached to every response object as ``response._cloud``.
    """

    selected_model: str
    reason: str

    # Cost projections (USD) for this single turn
    stay_cost_usd: float
    switch_cost_usd: float

    # Token accounting
    history_tokens: int
    new_tokens: int
    estimated_output_tokens: int

    # Was a model switch actually made?
    switched: bool

    # Intermediates (useful for debugging / logging)
    h_over_n: float = 0.0
    threshold: float = 0.0
    extra_input_cost: float = 0.0
    output_savings: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "selected_model": self.selected_model,
            "reason": self.reason,
            "switched": self.switched,
            "stay_cost_usd": round(self.stay_cost_usd, 8),
            "switch_cost_usd": round(self.switch_cost_usd, 8),
            "projected_savings_usd": round(self.stay_cost_usd - self.switch_cost_usd, 8),
            "history_tokens": self.history_tokens,
            "new_tokens": self.new_tokens,
            "estimated_output_tokens": self.estimated_output_tokens,
            "h_over_n": round(self.h_over_n, 2),
            "threshold": round(self.threshold, 2),
            "extra_input_cost_usd": round(self.extra_input_cost, 8),
            "output_savings_usd": round(self.output_savings, 8),
        }
