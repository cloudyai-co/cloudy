"""
cloud/cost_simulator.py
─────────────────────────────────────────────────────────────────────────────
Implements the Cloud routing decision formula exactly as specified.

The Only Rule That Matters
──────────────────────────
Switch to the cheap model ONLY when BOTH conditions hold:

  Condition 1 (H/N ratio test):
      H / N  <  (Ps - Pc) / (Pc - 0.10 * Ps)

  Condition 2 (output-savings test):
      extra_input_cost_from_switch  <  output_savings

Where:
  H   = history tokens in context (already paid on strong model via cache)
  N   = new input tokens this turn
  Ps  = strong model input price  ($/1M tokens)
  Pc  = cheap  model input price  ($/1M tokens)
  Os  = strong model output price ($/1M tokens)
  Oc  = cheap  model output price ($/1M tokens)

Special case — compaction point
────────────────────────────────
After context reset / summarisation the history cache is already cold.
There is no switching penalty, so we compare bare turn cost only.

Why this math is correct
────────────────────────
When staying on the strong model the history H is served from warm cache
at ~10 % of the normal input rate. When switching, the new model has a
cold cache and must re-read H at full rate Pc. That delta is the
"Cache Invalidation Tax" that makes naïve per-prompt routing wrong.
"""

from __future__ import annotations

from typing import Optional

from .models import ModelConfig, RoutingDecision


class CostSimulator:
    """
    Pure, stateless cost calculator.

    Call ``should_switch()`` before every API request.
    """

    #: Fraction of full input price paid for cached tokens (Anthropic prompt cache)
    CACHE_READ_RATIO: float = 0.10

    # ── main entry point ──────────────────────────────────────────────────────

    def should_switch(
        self,
        strong: ModelConfig,
        cheap: ModelConfig,
        history_tokens: int,
        new_tokens: int,
        estimated_output_tokens: int,
        is_compaction_point: bool = False,
    ) -> RoutingDecision:
        """
        Run the stay-vs-switch analysis and return a RoutingDecision.

        Parameters
        ----------
        strong:
            Configuration for the current (pinned) strong model.
        cheap:
            Configuration for the candidate cheap model.
        history_tokens:
            H — tokens already in the context window from prior turns.
        new_tokens:
            N — tokens in this turn's new input.
        estimated_output_tokens:
            Predicted response length for this turn.
        is_compaction_point:
            True when a context compaction just occurred (cache already cold).
        """
        H = max(history_tokens, 0)
        N = max(new_tokens, 1)          # avoid div-by-zero
        E = max(estimated_output_tokens, 1)

        Ps = strong.input_price_per_1m
        Pc = cheap.input_price_per_1m
        Os = strong.output_price_per_1m
        Oc = cheap.output_price_per_1m

        # ── compaction branch — no switching penalty ───────────────────────
        if is_compaction_point:
            return self._decide_at_compaction(strong, cheap, N, E, H)

        # ─────────────────────────────────────────────────────────────────────
        # STAY cost  (history served from warm cache at 10 % rate)
        # ─────────────────────────────────────────────────────────────────────
        cached_history_cost = H * (self.CACHE_READ_RATIO * Ps) / 1_000_000
        stay_input_cost     = cached_history_cost + (N * Ps / 1_000_000)
        stay_output_cost    = E * Os / 1_000_000
        stay_total          = stay_input_cost + stay_output_cost

        # ─────────────────────────────────────────────────────────────────────
        # SWITCH cost  (cold cache — pay full rate on H + N)
        # ─────────────────────────────────────────────────────────────────────
        switch_input_cost  = (H + N) * Pc / 1_000_000
        switch_output_cost = E * Oc / 1_000_000
        switch_total       = switch_input_cost + switch_output_cost

        # ─────────────────────────────────────────────────────────────────────
        # Condition 1: H / N  <  threshold
        # ─────────────────────────────────────────────────────────────────────
        denominator = Pc - (self.CACHE_READ_RATIO * Ps)
        if denominator <= 0:
            # cheap model's full price ≥ strong's cache-read price → never switch
            threshold = float("inf")
            h_over_n_ok = False
        else:
            threshold    = (Ps - Pc) / denominator
            h_over_n_ok  = (H / N) < threshold

        h_over_n = H / N

        # ─────────────────────────────────────────────────────────────────────
        # Condition 2: extra input cost < output savings
        # ─────────────────────────────────────────────────────────────────────
        extra_input_cost = switch_input_cost - stay_input_cost
        output_savings   = E * (Os - Oc) / 1_000_000
        output_ok        = extra_input_cost < output_savings

        # ─────────────────────────────────────────────────────────────────────
        # Final verdict
        # ─────────────────────────────────────────────────────────────────────
        should = h_over_n_ok and output_ok

        if should:
            reason = (
                f"SWITCH — H/N={h_over_n:.1f} < threshold={threshold:.1f}; "
                f"output_savings ${output_savings:.6f} > extra_input ${extra_input_cost:.6f}"
            )
        else:
            parts: list[str] = []
            if not h_over_n_ok:
                parts.append(
                    f"H/N={h_over_n:.1f} ≥ threshold={threshold:.1f} "
                    f"(history too large to absorb cache miss penalty)"
                )
            if not output_ok:
                parts.append(
                    f"output_savings ${output_savings:.6f} ≤ extra_input ${extra_input_cost:.6f} "
                    f"(short output, not worth the cold-prefill tax)"
                )
            reason = "PIN — " + "; ".join(parts)

        return RoutingDecision(
            selected_model=cheap.model_id if should else strong.model_id,
            reason=reason,
            stay_cost_usd=stay_total,
            switch_cost_usd=switch_total,
            history_tokens=H,
            new_tokens=N,
            estimated_output_tokens=E,
            switched=should,
            h_over_n=h_over_n,
            threshold=threshold,
            extra_input_cost=extra_input_cost,
            output_savings=output_savings,
        )

    # ── helpers ───────────────────────────────────────────────────────────────

    def _decide_at_compaction(
        self,
        strong: ModelConfig,
        cheap: ModelConfig,
        N: int,
        E: int,
        H: int,
    ) -> RoutingDecision:
        """
        At compaction the cache is already cold — compare bare turn cost only.
        History is effectively 0; we just pay for N new tokens.
        """
        stay_cost   = (N * strong.input_price_per_1m + E * strong.output_price_per_1m) / 1_000_000
        switch_cost = (N * cheap.input_price_per_1m  + E * cheap.output_price_per_1m)  / 1_000_000

        if switch_cost < stay_cost:
            reason  = "SWITCH — compaction point, cache already cold, cheap model wins on bare turn cost"
            selected = cheap.model_id
            switched = True
        else:
            reason   = "PIN — compaction point but cheap model not cheaper for this turn volume"
            selected = strong.model_id
            switched = False

        return RoutingDecision(
            selected_model=selected,
            reason=reason,
            stay_cost_usd=stay_cost,
            switch_cost_usd=switch_cost,
            history_tokens=H,
            new_tokens=N,
            estimated_output_tokens=E,
            switched=switched,
            h_over_n=0.0,   # H was reset at compaction
            threshold=0.0,
            extra_input_cost=0.0,
            output_savings=(E * (strong.output_price_per_1m - cheap.output_price_per_1m)) / 1_000_000,
        )

    # ── standalone utility ────────────────────────────────────────────────────

    @staticmethod
    def break_even_history(
        strong: ModelConfig,
        cheap: ModelConfig,
    ) -> float:
        """
        Return the H/N break-even ratio for a given model pair.

        Example:
            CostSimulator.break_even_history(opus, haiku)
            # → 8.0  (only switch if H < 8 × N)
        """
        Ps = strong.input_price_per_1m
        Pc = cheap.input_price_per_1m
        denom = Pc - 0.10 * Ps
        if denom <= 0:
            return float("inf")
        return (Ps - Pc) / denom
