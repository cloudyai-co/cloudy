"""
cloud/router.py
─────────────────────────────────────────────────────────────────────────────
CloudRouter — the main entry point.

Drop-in replacement for ``anthropic.Anthropic``.  Wraps the real client
and injects routing logic before every ``messages.create`` call.

Quick start
───────────
    import cloud
    from cloud import CloudRouter

    router = CloudRouter(api_key="sk-ant-...")

    response = router.messages.create(
        model=cloud.AUTO,           # let Cloud decide
        session_id="agent-42",      # tracks H across turns
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=1024,
    )
    print(response.content[0].text)
    print(response._cloud)          # routing decision audit trail

Design goals
────────────
• Zero added latency — all decisions are pure Python with no extra I/O
• Thread-safe — safe for concurrent agent sessions in the same process
• Transparent — every response carries a ``_cloud`` dict with the decision
• Composable — pass a pre-built ``anthropic.Anthropic`` client to share
  connection pools, retry settings, etc.
"""

from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager
from typing import Any, Dict, Generator, Iterator, List, Optional, Union

import anthropic

from .compaction import CompactionDetector
from .cost_simulator import CostSimulator
from .estimator import OutputEstimator
from .exceptions import ModelNotFoundError, RoutingError
from .models import ModelConfig, ModelTier, RoutingDecision
from .session import SessionStateManager
from .token_counter import TokenCounter

logger = logging.getLogger("cloud")

# ─────────────────────────────────────────────────────────────────────────────
# Built-in model catalogue  (prices USD / 1M tokens, mid-2025)
# Add or override via ``model_configs`` constructor parameter
# ─────────────────────────────────────────────────────────────────────────────
BUILTIN_MODELS: Dict[str, ModelConfig] = {
    # ── Strong tier ──────────────────────────────────────────────────────────
    "claude-opus-4-8": ModelConfig(
        model_id="claude-opus-4-8",
        tier=ModelTier.STRONG,
        input_price_per_1m=15.00,
        output_price_per_1m=75.00,
        cache_write_price_per_1m=18.75,
        cache_read_price_per_1m=1.50,
    ),
    "claude-opus-4-7": ModelConfig(
        model_id="claude-opus-4-7",
        tier=ModelTier.STRONG,
        input_price_per_1m=15.00,
        output_price_per_1m=75.00,
        cache_write_price_per_1m=18.75,
        cache_read_price_per_1m=1.50,
    ),
    "claude-opus-4-6": ModelConfig(
        model_id="claude-opus-4-6",
        tier=ModelTier.STRONG,
        input_price_per_1m=15.00,
        output_price_per_1m=75.00,
        cache_write_price_per_1m=18.75,
        cache_read_price_per_1m=1.50,
    ),
    "claude-sonnet-4-6": ModelConfig(
        model_id="claude-sonnet-4-6",
        tier=ModelTier.STRONG,
        input_price_per_1m=3.00,
        output_price_per_1m=15.00,
        cache_write_price_per_1m=3.75,
        cache_read_price_per_1m=0.30,
    ),
    # ── Cheap tier ───────────────────────────────────────────────────────────
    "claude-haiku-4-5-20251001": ModelConfig(
        model_id="claude-haiku-4-5-20251001",
        tier=ModelTier.CHEAP,
        input_price_per_1m=0.80,
        output_price_per_1m=4.00,
        cache_write_price_per_1m=1.00,
        cache_read_price_per_1m=0.08,
    ),
}

# Sentinel value — tells the router to pick the model automatically
AUTO = "auto"


# ─────────────────────────────────────────────────────────────────────────────
# Messages proxy
# ─────────────────────────────────────────────────────────────────────────────

class _MessagesProxy:
    """
    Mimics the ``anthropic.resources.Messages`` interface so callers can
    use ``router.messages.create(...)`` exactly like the vanilla SDK.
    """

    def __init__(self, router: "CloudRouter") -> None:
        self._r = router

    def create(self, **kwargs: Any) -> Any:
        """Routed equivalent of ``anthropic.messages.create``."""
        return self._r._route(**kwargs)

    def stream(self, **kwargs: Any) -> Any:
        """Routed equivalent of ``anthropic.messages.stream``."""
        return self._r._route_stream(**kwargs)

    def count_tokens(self, **kwargs: Any) -> Any:
        """Pass-through to the underlying SDK (no routing needed)."""
        return self._r._client.messages.count_tokens(**kwargs)


# ─────────────────────────────────────────────────────────────────────────────
# Main router
# ─────────────────────────────────────────────────────────────────────────────

class CloudRouter:
    """
    Efficient LLM router for long agentic sessions.

    Parameters
    ----------
    api_key:
        Anthropic API key.  Falls back to ``ANTHROPIC_API_KEY`` env var.
    strong_model:
        Model ID to use for reasoning-heavy turns (pinned by default).
    cheap_model:
        Model ID to use for bulk-output turns when it's cost-effective.
    model_configs:
        Extra or overriding ``ModelConfig`` objects.  Merged with
        ``BUILTIN_MODELS`` (custom entries take precedence).
    session_ttl_seconds:
        Seconds before an idle session is evicted from memory.
    log_decisions:
        If ``True`` every routing decision is emitted at ``INFO`` level.
    anthropic_client:
        Pass a pre-built ``anthropic.Anthropic`` instance to share a
        connection pool / custom retry policy.
    base_url:
        Override the Anthropic API base URL (useful for local proxies /
        LiteLLM).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        strong_model: str = "claude-opus-4-6",
        cheap_model: str = "claude-haiku-4-5-20251001",
        model_configs: Optional[Dict[str, ModelConfig]] = None,
        session_ttl_seconds: int = 3_600,
        log_decisions: bool = False,
        anthropic_client: Optional[anthropic.Anthropic] = None,
        base_url: Optional[str] = None,
    ) -> None:

        # ── Anthropic client ──────────────────────────────────────────────
        if anthropic_client is not None:
            self._client = anthropic_client
        else:
            key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
            client_kwargs: Dict[str, Any] = {"api_key": key}
            if base_url:
                client_kwargs["base_url"] = base_url
            self._client = anthropic.Anthropic(**client_kwargs)

        # ── Model catalogue ───────────────────────────────────────────────
        self._models: Dict[str, ModelConfig] = {
            **BUILTIN_MODELS,
            **(model_configs or {}),
        }
        for mid in (strong_model, cheap_model):
            if mid not in self._models:
                raise ModelNotFoundError(
                    f"Model '{mid}' not found in model catalogue.  "
                    f"Add it via the ``model_configs`` parameter."
                )

        self._strong_id = strong_model
        self._cheap_id  = cheap_model

        # ── Sub-components ────────────────────────────────────────────────
        self._sessions    = SessionStateManager(
            default_model_id=strong_model,
            ttl_seconds=session_ttl_seconds,
        )
        self._counter     = TokenCounter(anthropic_client=self._client)
        self._simulator   = CostSimulator()
        self._compaction  = CompactionDetector()
        self._estimator   = OutputEstimator()
        self._log         = log_decisions

        # ── Public surface (mirrors anthropic.Anthropic) ──────────────────
        self.messages = _MessagesProxy(self)

    # ── Public helpers ────────────────────────────────────────────────────────

    @property
    def strong_model(self) -> str:
        return self._strong_id

    @property
    def cheap_model(self) -> str:
        return self._cheap_id

    def session_stats(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Return current stats for *session_id*, or ``None`` if unknown."""
        return self._sessions.stats(session_id)

    def all_session_stats(self) -> List[Dict[str, Any]]:
        """Snapshot stats for every live session."""
        return self._sessions.all_stats()

    def reset_session(self, session_id: str) -> None:
        """
        Manually signal a context compaction for *session_id*.

        Use this when your framework handles compaction itself and you
        want to give the router the "free switch" window.
        """
        self._sessions.mark_compaction(session_id)

    def delete_session(self, session_id: str) -> None:
        """Remove *session_id* from the in-process store."""
        self._sessions.delete(session_id)

    def break_even_ratio(self) -> float:
        """H/N ratio above which switching is never beneficial."""
        return CostSimulator.break_even_history(
            self._models[self._strong_id],
            self._models[self._cheap_id],
        )

    # ── Core routing ──────────────────────────────────────────────────────────

    def _route(self, **kwargs: Any) -> Any:
        """
        Main routing path for ``messages.create``.

        If ``model`` is not ``AUTO`` the call is forwarded verbatim —
        the router stays out of the way.
        """
        session_id, model_hint, clean_kw = self._peel_cloud_params(kwargs)

        if model_hint != AUTO:
            return self._client.messages.create(model=model_hint, **clean_kw)

        decision, session = self._decide(session_id, clean_kw)
        self._maybe_log(decision)

        t0 = time.monotonic()
        response = self._client.messages.create(
            model=decision.selected_model,
            **clean_kw,
        )
        latency_ms = (time.monotonic() - t0) * 1_000

        # ── account for actual usage ──────────────────────────────────────
        usage = getattr(response, "usage", None)
        in_tok  = getattr(usage, "input_tokens",  decision.new_tokens) if usage else decision.new_tokens
        out_tok = getattr(usage, "output_tokens", decision.estimated_output_tokens) if usage else decision.estimated_output_tokens

        cost = self._compute_cost(decision.selected_model, in_tok, out_tok)

        self._sessions.update_after_turn(
            session_id=session_id,
            new_history_tokens=session.history_tokens + in_tok + out_tok,
            model_used=decision.selected_model,
            cost_usd=cost,
        )

        # Attach transparent audit trail
        response._cloud            = decision.to_dict()
        response._cloud["latency_ms"] = round(latency_ms, 1)
        response._cloud["actual_input_tokens"]  = in_tok
        response._cloud["actual_output_tokens"] = out_tok
        response._cloud["actual_cost_usd"]      = round(cost, 8)

        return response

    def _route_stream(self, **kwargs: Any) -> Any:
        """Routing path for ``messages.stream``."""
        session_id, model_hint, clean_kw = self._peel_cloud_params(kwargs)

        if model_hint != AUTO:
            return self._client.messages.stream(model=model_hint, **clean_kw)

        decision, session = self._decide(session_id, clean_kw)
        self._maybe_log(decision)

        # For streaming we update with estimates immediately; callers that
        # need exact token counts should use the non-streaming path.
        est_cost = self._compute_cost(
            decision.selected_model,
            decision.new_tokens,
            decision.estimated_output_tokens,
        )
        self._sessions.update_after_turn(
            session_id=session_id,
            new_history_tokens=session.history_tokens + decision.new_tokens + decision.estimated_output_tokens,
            model_used=decision.selected_model,
            cost_usd=est_cost,
        )

        return self._client.messages.stream(
            model=decision.selected_model,
            **clean_kw,
        )

    # ── Decision pipeline ─────────────────────────────────────────────────────

    def _decide(
        self,
        session_id: str,
        kwargs: Dict[str, Any],
    ) -> tuple[RoutingDecision, Any]:
        """
        Run the full routing decision pipeline and return
        ``(RoutingDecision, SessionState)``.
        """
        messages   = kwargs.get("messages", [])
        system     = kwargs.get("system")
        max_tokens = kwargs.get("max_tokens", 1_024)
        explicit_compaction = kwargs.pop("compaction", False)

        session = self._sessions.get_or_create(session_id)

        # ── Token counting ────────────────────────────────────────────────
        if session.turn_count == 0:
            # First turn: everything is "new", no cached history
            new_tokens = self._counter.count_messages(messages, system)
            history_tokens = 0
        else:
            new_tokens = self._counter.count_last_turn(messages)
            history_tokens = session.history_tokens

        # ── Compaction detection ──────────────────────────────────────────
        is_compaction = self._compaction.detect(
            messages,
            history_tokens,
            explicit_flag=explicit_compaction,
        )
        if is_compaction:
            self._sessions.mark_compaction(session_id)
            session = self._sessions.get_or_create(session_id)
            history_tokens = 0

        # ── Output estimation ─────────────────────────────────────────────
        est_output = self._estimator.estimate(
            messages=messages,
            max_tokens=max_tokens,
            system=system,
        )

        # ── Cost simulation ───────────────────────────────────────────────
        decision = self._simulator.should_switch(
            strong=self._models[self._strong_id],
            cheap=self._models[self._cheap_id],
            history_tokens=history_tokens,
            new_tokens=new_tokens,
            estimated_output_tokens=est_output,
            is_compaction_point=session.is_compaction_point,
        )

        return decision, session

    # ── Utilities ─────────────────────────────────────────────────────────────

    @staticmethod
    def _peel_cloud_params(
        kwargs: Dict[str, Any],
    ) -> tuple[str, str, Dict[str, Any]]:
        """
        Extract Cloud-specific kwargs that must not be forwarded to the SDK.

        Returns ``(session_id, model_hint, clean_kwargs)``.
        """
        kw = dict(kwargs)
        session_id  = kw.pop("session_id", "default")
        model_hint  = kw.pop("model", AUTO)
        return session_id, model_hint, kw

    def _compute_cost(
        self,
        model_id: str,
        input_tokens: int,
        output_tokens: int,
    ) -> float:
        cfg = self._models.get(model_id)
        if cfg is None:
            return 0.0
        return (
            input_tokens  * cfg.input_price_per_token +
            output_tokens * cfg.output_price_per_token
        )

    def _maybe_log(self, decision: RoutingDecision) -> None:
        if self._log:
            logger.info("cloud: %s", decision.to_dict())
