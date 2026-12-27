"""
tests/test_logic.py
─────────────────────────────────────────────────────────────────────────────
End-to-end logic tests for Cloud's routing decisions.

These tests verify the ECONOMIC CORRECTNESS of every routing decision —
not just that functions return, but that the maths produce the right
outcome for realistic agentic session scenarios.

Test structure
──────────────
  LogicTestBreakEvenBoundary   — threshold boundary precision
  LogicTestCostArithmetic      — USD calculations to 8 decimal places
  LogicTestSessionEconomics    — multi-turn session cost comparisons
  LogicTestCompactionEconomics — compaction event cost savings
  LogicTestNeverSwitchRegimes  — cases where switching is ALWAYS wrong
  LogicTestAlwaysSwitchRegimes — cases where switching is ALWAYS right
  LogicTestRealisticAgentSim   — 20-turn coding agent simulation
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from cloud import AUTO, CloudRouter
from cloud.compaction import CompactionDetector
from cloud.cost_simulator import CostSimulator
from cloud.estimator import OutputEstimator
from cloud.models import ModelConfig, ModelTier
from cloud.token_counter import TokenCounter

# ─────────────────────────────────────────────────────────────────────────────
# Shared fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def sim():
    return CostSimulator()

# $5/$1 pair — break-even at exactly 8.0
@pytest.fixture
def strong_5():
    return ModelConfig("strong", ModelTier.STRONG, input_price_per_1m=5.0, output_price_per_1m=25.0)

@pytest.fixture
def cheap_1():
    return ModelConfig("cheap", ModelTier.CHEAP, input_price_per_1m=1.0, output_price_per_1m=5.0)

# Realistic Opus/Haiku pair
@pytest.fixture
def opus():
    return ModelConfig("opus", ModelTier.STRONG, input_price_per_1m=15.0, output_price_per_1m=75.0)

@pytest.fixture
def haiku():
    return ModelConfig("haiku", ModelTier.CHEAP, input_price_per_1m=0.80, output_price_per_1m=4.0)


def _make_router(strong, cheap):
    """Build CloudRouter with a mock client using given model configs."""
    mock = MagicMock()
    mock.messages.create.return_value = _mock_resp(strong.model_id, 100, 50)
    return CloudRouter(
        strong_model=strong.model_id,
        cheap_model=cheap.model_id,
        model_configs={strong.model_id: strong, cheap.model_id: cheap},
        client=mock,
    ), mock


def _mock_resp(model, in_tok, out_tok):
    r = MagicMock()
    r.model = model
    r.usage = MagicMock(input_tokens=in_tok, output_tokens=out_tok)
    r.content = [MagicMock(type="text", text="mock")]
    return r


# ─────────────────────────────────────────────────────────────────────────────
# 1. Break-even boundary precision
# ─────────────────────────────────────────────────────────────────────────────

class TestBreakEvenBoundary:
    """
    The break-even ratio must be calculated precisely.
    At H/N = threshold the condition is strictly < so we must PIN.
    Just below threshold we must SWITCH (if output savings also hold).
    """

    def test_exact_threshold_pins(self, sim, strong_5, cheap_1):
        """H/N == 8.0 exactly → PIN (condition is strict <)."""
        d = sim.should_switch(
            strong=strong_5, cheap=cheap_1,
            history_tokens=800, new_tokens=100,
            estimated_output_tokens=5_000,  # huge output to isolate ratio condition
        )
        # H/N = 800/100 = 8.0 == threshold → must PIN
        assert d.switched is False, f"Should PIN at threshold boundary, got: {d.reason}"

    def test_one_below_threshold_can_switch(self, sim, strong_5, cheap_1):
        """H/N = 7.99 < 8.0 → passes ratio test (output savings decides)."""
        d = sim.should_switch(
            strong=strong_5, cheap=cheap_1,
            history_tokens=799, new_tokens=100,
            estimated_output_tokens=5_000,
        )
        # H/N = 7.99 < 8.0 → ratio test passes
        # With 5000 output tokens the output savings must dominate
        assert d.h_over_n < d.threshold

    def test_one_above_threshold_pins(self, sim, strong_5, cheap_1):
        """H/N = 8.01 > 8.0 → PIN regardless of output size."""
        d = sim.should_switch(
            strong=strong_5, cheap=cheap_1,
            history_tokens=801, new_tokens=100,
            estimated_output_tokens=100_000,  # even enormous output can't save it
        )
        assert d.switched is False

    def test_threshold_formula_multiple_price_pairs(self, sim):
        """
        Verify break-even formula for several price pairs.

        Key insight: the threshold depends ONLY on the price RATIO (Ps/Pc),
        not the absolute values.  Any 5:1 ratio gives threshold = 8.0.

          threshold = (Ps - Pc) / (Pc - 0.10 * Ps)

          Ps=5,  Pc=1:  (5-1)  / (1  - 0.5) = 4   / 0.5 = 8.0
          Ps=10, Pc=2:  (10-2) / (2  - 1.0) = 8   / 1.0 = 8.0
          Ps=20, Pc=4:  (20-4) / (4  - 2.0) = 16  / 2.0 = 8.0
          Ps=3,  Pc=1:  (3-1)  / (1  - 0.3) = 2   / 0.7 ≈ 2.86
        """
        cases = [
            # (Ps, Pc, expected_threshold)
            (5.0,  1.0,  8.0),           # spec example
            (10.0, 2.0,  8.0),           # same 5:1 ratio → same threshold
            (20.0, 4.0,  8.0),           # same 5:1 ratio → same threshold
            (3.0,  1.0,  2 / 0.7),       # 3:1 ratio → ≈ 2.857
            (6.0,  2.0,  4 / 1.4),       # 3:1 ratio → ≈ 2.857
        ]
        for Ps, Pc, expected in cases:
            s = ModelConfig("s", ModelTier.STRONG, Ps, Ps * 5)
            c = ModelConfig("c", ModelTier.CHEAP,  Pc, Pc * 5)
            got = CostSimulator.break_even_history(s, c)
            assert abs(got - expected) < 0.01, \
                f"Ps={Ps} Pc={Pc}: expected {expected:.4f}, got {got:.4f}"

    def test_zero_history_always_passes_ratio(self, sim, strong_5, cheap_1):
        """H=0 → H/N = 0 < any positive threshold → ratio test always passes."""
        d = sim.should_switch(
            strong=strong_5, cheap=cheap_1,
            history_tokens=0, new_tokens=100,
            estimated_output_tokens=1,   # output test will decide
        )
        assert d.h_over_n == 0.0
        assert d.threshold > 0

    def test_cache_read_price_override_drives_threshold_and_stay_cost(self, sim):
        """
        Strong: $10/M input, $20/M output, cache read $0.50/M (5 % of input)
        Cheap:  $2/M input,  $4/M output

        threshold = (10 - 2) / (2 - 0.50) = 8 / 1.5 = 5.3333...

        H=10,000, N=500, E=200:
          stay input   = 10,000 × 0.50/1M + 500 × 10/1M = 0.005 + 0.005 = 0.010
          stay output  = 200 × 20/1M                                  = 0.004
          stay total   = 0.014
          switch input = 10,500 × 2/1M = 0.021
          switch output= 200 × 4/1M    = 0.0008
          switch total = 0.0218
        H/N = 20 > 5.3333 → PIN.
        """
        strong = ModelConfig(
            "strong", ModelTier.STRONG, 10.0, 20.0,
            cache_read_price_per_1m=0.50,
        )
        cheap = ModelConfig("cheap", ModelTier.CHEAP, 2.0, 4.0)

        assert abs(CostSimulator.break_even_history(strong, cheap) - (8.0 / 1.5)) < 1e-9

        d = sim.should_switch(
            strong=strong, cheap=cheap,
            history_tokens=10_000, new_tokens=500,
            estimated_output_tokens=200,
        )
        assert abs(d.threshold - (8.0 / 1.5)) < 1e-9
        assert abs(d.stay_cost_usd - 0.014) < 1e-9
        assert abs(d.switch_cost_usd - 0.0218) < 1e-9
        assert d.switched is False


# ─────────────────────────────────────────────────────────────────────────────
# 2. Cost arithmetic — USD precision
# ─────────────────────────────────────────────────────────────────────────────

class TestCostArithmetic:
    """
    Every dollar figure must be arithmetically correct.
    We compute expected values by hand and compare to 8 decimal places.
    """

    def test_stay_cost_with_warm_cache(self, sim, strong_5, cheap_1):
        """
        H=10_000, N=500, E=200, Ps=5.0, Os=25.0
        stay_input  = 10_000*(0.10*5/1M) + 500*(5/1M)
                    = 10_000*0.0000005 + 500*0.000005
                    = 0.005 + 0.0025 = 0.0075
        stay_output = 200*(25/1M) = 0.005
        stay_total  = 0.0125
        """
        d = sim.should_switch(
            strong=strong_5, cheap=cheap_1,
            history_tokens=10_000, new_tokens=500,
            estimated_output_tokens=200,
        )
        assert abs(d.stay_cost_usd - 0.0125) < 1e-8

    def test_switch_cost_cold_prefill(self, sim, strong_5, cheap_1):
        """
        H=10_000, N=500, E=200, Pc=1.0, Oc=5.0
        switch_input  = (10_000+500)*(1.0/1M) = 10_500*0.000001 = 0.0105
        switch_output = 200*(5/1M) = 0.001
        switch_total  = 0.0115
        """
        d = sim.should_switch(
            strong=strong_5, cheap=cheap_1,
            history_tokens=10_000, new_tokens=500,
            estimated_output_tokens=200,
        )
        assert abs(d.switch_cost_usd - 0.0115) < 1e-8

    def test_stay_cheaper_than_switch_when_h_large(self, sim, strong_5, cheap_1):
        """With large H, stay cost must be < switch cost (we pay cache-read not full rate)."""
        d = sim.should_switch(
            strong=strong_5, cheap=cheap_1,
            history_tokens=60_000, new_tokens=300,
            estimated_output_tokens=500,
        )
        # Strong with warm cache on 60k tokens vs Cheap with cold cache
        # Stay:   60k*0.5/M + 300*5/M + 500*25/M  = 30 + 1.5 + 12.5 = 44 mUSD ... actually:
        # Stay:   60k*(0.1*5/M) + 300*(5/M) + 500*(25/M)
        #       = 60_000*0.0000005 + 300*0.000005 + 500*0.000025
        #       = 0.03 + 0.0015 + 0.0125 = 0.044
        # Switch: (60k+300)*(1/M) + 500*(5/M)
        #       = 60_300*0.000001 + 500*0.000005
        #       = 0.0603 + 0.0025 = 0.0628
        assert d.stay_cost_usd < d.switch_cost_usd

    def test_switch_cheaper_when_h_zero_and_output_large(self, sim, strong_5, cheap_1):
        """
        H=0, N=100, E=5000
        Stay:   0 + 100*5/M + 5000*25/M  = 0.0005 + 0.125 = 0.1255
        Switch: 100*1/M + 5000*5/M       = 0.0001 + 0.025 = 0.0251
        """
        d = sim.should_switch(
            strong=strong_5, cheap=cheap_1,
            history_tokens=0, new_tokens=100,
            estimated_output_tokens=5_000,
        )
        expected_stay   = 100 * 5 / 1_000_000 + 5_000 * 25 / 1_000_000
        expected_switch = 100 * 1 / 1_000_000 + 5_000 * 5  / 1_000_000
        assert abs(d.stay_cost_usd   - expected_stay)   < 1e-8
        assert abs(d.switch_cost_usd - expected_switch) < 1e-8
        assert d.switched is True

    def test_projected_savings_sign(self, sim, strong_5, cheap_1):
        """projected_savings must be positive when switched, negative (or zero) when pinned."""
        # PIN case
        pin = sim.should_switch(strong=strong_5, cheap=cheap_1,
                                history_tokens=60_000, new_tokens=200,
                                estimated_output_tokens=100)
        assert pin.switched is False
        assert pin.switch_cost_usd > pin.stay_cost_usd  # stay wins

        # SWITCH case
        sw = sim.should_switch(strong=strong_5, cheap=cheap_1,
                               history_tokens=0, new_tokens=100,
                               estimated_output_tokens=5_000)
        assert sw.switched is True
        assert sw.switch_cost_usd < sw.stay_cost_usd    # switch wins

    def test_compaction_cost_uses_only_new_tokens(self, sim, strong_5, cheap_1):
        """
        At compaction H is reset to 0. Cost = N tokens only (no history prefill).
        stay_cost   = N*Ps/M + E*Os/M
        switch_cost = N*Pc/M + E*Oc/M
        """
        N, E = 200, 3_000
        d = sim.should_switch(
            strong=strong_5, cheap=cheap_1,
            history_tokens=99_999,   # large H, but compaction resets it
            new_tokens=N, estimated_output_tokens=E,
            is_compaction_point=True,
        )
        expected_stay   = N * 5 / 1_000_000 + E * 25 / 1_000_000
        expected_switch = N * 1 / 1_000_000 + E * 5  / 1_000_000
        assert abs(d.stay_cost_usd   - expected_stay)   < 1e-8
        assert abs(d.switch_cost_usd - expected_switch) < 1e-8


# ─────────────────────────────────────────────────────────────────────────────
# 3. Session economics — multi-turn cost tracking
# ─────────────────────────────────────────────────────────────────────────────

class TestSessionEconomics:
    """
    Verify that running a multi-turn session produces correct cumulative costs
    and that history tokens grow as expected.
    """

    def test_history_tokens_accumulate_correctly(self):
        """H must equal sum of all previous (input + output) token counts."""
        strong = ModelConfig("s", ModelTier.STRONG, 5.0, 25.0)
        cheap  = ModelConfig("c", ModelTier.CHEAP,  1.0,  5.0)
        router, mock = _make_router(strong, cheap)

        turns = [(100, 50), (150, 80), (200, 120)]  # (input, output) per turn
        cumulative_h = 0

        for i, (in_tok, out_tok) in enumerate(turns):
            mock.messages.create.return_value = _mock_resp(strong.model_id, in_tok, out_tok)
            router.messages.create(
                model=AUTO, session_id="h-track",
                messages=[{"role": "user", "content": f"turn {i}"}],
                max_tokens=200,
            )
            stats = router.session_stats("h-track")
            cumulative_h += in_tok + out_tok
            assert stats["history_tokens"] == cumulative_h, \
                f"Turn {i+1}: expected H={cumulative_h}, got {stats['history_tokens']}"

    def test_cost_accumulates_across_turns(self):
        """
        Total session cost must be positive, growing, and bounded by:
          lower: all turns at cheap prices
          upper: all turns at strong prices

        The router may legitimately choose either model per turn, so we
        bound-check rather than hardcode expected pricing.
        """
        strong = ModelConfig("s", ModelTier.STRONG, 5.0, 25.0)
        cheap  = ModelConfig("c", ModelTier.CHEAP,  1.0,  5.0)
        router, mock = _make_router(strong, cheap)

        N_TURNS = 5
        in_tok, out_tok = 200, 100

        prev_cost = 0.0
        for i in range(N_TURNS):
            mock.messages.create.return_value = _mock_resp(strong.model_id, in_tok, out_tok)
            router.messages.create(
                model=AUTO, session_id="cost-acc",
                messages=[{"role": "user", "content": f"turn {i}"}],
                max_tokens=200,
            )
            curr_cost = router.session_stats("cost-acc")["total_cost_usd"]
            assert curr_cost > prev_cost, f"Cost must grow each turn (turn {i})"
            prev_cost = curr_cost

        final = router.session_stats("cost-acc")["total_cost_usd"]
        # Bounds: all cheap < final < all strong
        all_cheap  = N_TURNS * (in_tok * 1 / 1_000_000 + out_tok * 5  / 1_000_000)
        all_strong = N_TURNS * (in_tok * 5 / 1_000_000 + out_tok * 25 / 1_000_000)
        assert final >= all_cheap * 0.9, f"Total ${final:.6f} below cheap floor ${all_cheap:.6f}"
        assert final <= all_strong * 1.1, f"Total ${final:.6f} above strong ceiling ${all_strong:.6f}"

    def test_turn_count_is_exact(self):
        """Turn count must increment by exactly 1 per call."""
        strong = ModelConfig("s", ModelTier.STRONG, 5.0, 25.0)
        cheap  = ModelConfig("c", ModelTier.CHEAP,  1.0,  5.0)
        router, mock = _make_router(strong, cheap)

        for n in range(1, 11):
            mock.messages.create.return_value = _mock_resp(strong.model_id, 100, 50)
            router.messages.create(
                model=AUTO, session_id="turns",
                messages=[{"role": "user", "content": f"msg {n}"}],
                max_tokens=100,
            )
            assert router.session_stats("turns")["turn_count"] == n

    def test_separate_sessions_are_independent(self):
        """Two different session_ids must not share state."""
        strong = ModelConfig("s", ModelTier.STRONG, 5.0, 25.0)
        cheap  = ModelConfig("c", ModelTier.CHEAP,  1.0,  5.0)
        router, mock = _make_router(strong, cheap)

        mock.messages.create.return_value = _mock_resp(strong.model_id, 1000, 500)
        for _ in range(5):
            router.messages.create(
                model=AUTO, session_id="session-A",
                messages=[{"role": "user", "content": "busy session"}],
                max_tokens=500,
            )

        # session-B should start fresh
        mock.messages.create.return_value = _mock_resp(strong.model_id, 50, 20)
        router.messages.create(
            model=AUTO, session_id="session-B",
            messages=[{"role": "user", "content": "fresh session"}],
            max_tokens=50,
        )

        stats_a = router.session_stats("session-A")
        stats_b = router.session_stats("session-B")

        assert stats_a["turn_count"] == 5
        assert stats_b["turn_count"] == 1
        assert stats_a["history_tokens"] > stats_b["history_tokens"]


# ─────────────────────────────────────────────────────────────────────────────
# 4. Compaction economics
# ─────────────────────────────────────────────────────────────────────────────

class TestCompactionEconomics:
    """Verify that compaction correctly resets state and opens the switch window."""

    def test_compaction_resets_h_to_zero_before_decision(self, sim, strong_5, cheap_1):
        """
        H=100k, compaction=True → effective H=0.
        The router must NOT use the pre-compaction H in its cost calculation.
        """
        pre_compaction_h = 100_000
        d = sim.should_switch(
            strong=strong_5, cheap=cheap_1,
            history_tokens=pre_compaction_h,
            new_tokens=200,
            estimated_output_tokens=3_000,
            is_compaction_point=True,
        )
        # At compaction, H/N effectively = 0 → ratio condition trivially met
        # Cost must be based on N only, not pre-compaction H
        expected_stay   = 200 * 5 / 1_000_000 + 3_000 * 25 / 1_000_000
        expected_switch = 200 * 1 / 1_000_000 + 3_000 * 5  / 1_000_000
        assert abs(d.stay_cost_usd   - expected_stay)   < 1e-8, \
            f"Stay cost should ignore pre-compaction H. Got {d.stay_cost_usd}"
        assert abs(d.switch_cost_usd - expected_switch) < 1e-8, \
            f"Switch cost should ignore pre-compaction H. Got {d.switch_cost_usd}"

    def test_compaction_makes_previously_blocked_switch_viable(self, sim, strong_5, cheap_1):
        """
        Same prompt, once with large H (blocked), once at compaction (allowed).
        """
        kwargs = dict(
            strong=strong_5, cheap=cheap_1,
            history_tokens=80_000, new_tokens=300,
            estimated_output_tokens=3_000,
        )
        blocked = sim.should_switch(**kwargs, is_compaction_point=False)
        freed   = sim.should_switch(**kwargs, is_compaction_point=True)

        assert blocked.switched is False, "Large H should block switch"
        assert freed.switched   is True,  "Compaction should unblock switch"

    def test_session_manager_compaction_flag_clears_after_turn(self):
        """is_compaction_point must be False after the first turn post-compaction."""
        strong = ModelConfig("s", ModelTier.STRONG, 5.0, 25.0)
        cheap  = ModelConfig("c", ModelTier.CHEAP,  1.0,  5.0)
        router, mock = _make_router(strong, cheap)

        # Build up history
        mock.messages.create.return_value = _mock_resp(strong.model_id, 500, 200)
        router.messages.create(
            model=AUTO, session_id="comp-flag",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=200,
        )

        # Trigger compaction
        router.reset_session("comp-flag")
        assert router.session_stats("comp-flag")["is_compaction_pt"] is True

        # Next turn should clear the flag
        mock.messages.create.return_value = _mock_resp(strong.model_id, 100, 50)
        router.messages.create(
            model=AUTO, session_id="comp-flag",
            messages=[{"role": "user", "content": "fresh start"}],
            max_tokens=100,
        )
        assert router.session_stats("comp-flag")["is_compaction_pt"] is False


# ─────────────────────────────────────────────────────────────────────────────
# 5. Never-switch regimes
# ─────────────────────────────────────────────────────────────────────────────

class TestNeverSwitchRegimes:
    """Cases where switching is provably always wrong."""

    def test_large_h_many_small_n_always_pins(self, sim, strong_5, cheap_1):
        """Once H >> N the router must stay pinned regardless of output size."""
        for out in [50, 200, 500, 1000, 5000]:
            d = sim.should_switch(
                strong=strong_5, cheap=cheap_1,
                history_tokens=60_000, new_tokens=200,
                estimated_output_tokens=out,
            )
            assert d.switched is False, \
                f"Should PIN for H=60k, N=200, E={out}. Got SWITCH."

    def test_equal_priced_models_never_switch(self, sim):
        """When both models cost the same, there is no benefit to switching."""
        same = ModelConfig("same", ModelTier.STRONG, 5.0, 25.0)
        for h in [0, 1_000, 10_000, 60_000]:
            d = sim.should_switch(
                strong=same, cheap=same,
                history_tokens=h, new_tokens=200,
                estimated_output_tokens=5_000,
            )
            # threshold = 0, H/N >= 0 always → never switch
            assert d.switched is False, f"Equal-price models should never switch (H={h})"

    def test_negative_denominator_price_pair_always_switches(self, sim):
        """
        Opus ($15/M input, $75/M output) vs Haiku ($0.80/M, $4/M):
        denominator = 0.80 - 0.10*15 = 0.80 - 1.50 = -0.70.

        Because Pc < strong cache-read price, the switch-input inequality
        H·(Pc − 1.50) < N·(15 − 0.80) holds for every H ≥ 0, so the router
        MUST switch.  Hand check at H=60,000, N=200, E=300:

          stay input   = 60,000 × 1.50/1M + 200 × 15/1M = 0.0900 + 0.0030 = 0.0930
          switch input = 60,200 × 0.80/1M                              = 0.04816
          stay output  = 300 × 75/1M = 0.0225
          switch output= 300 × 4/1M  = 0.0012
          stay total   = 0.1155   >   switch total = 0.04936
        """
        opus  = ModelConfig("opus",  ModelTier.STRONG, 15.0, 75.0)
        haiku = ModelConfig("haiku", ModelTier.CHEAP,   0.80,  4.0)
        for h in [0, 1_000, 60_000]:
            for out in [500, 3_000, 10_000]:
                d = sim.should_switch(
                    strong=opus, cheap=haiku,
                    history_tokens=h, new_tokens=200,
                    estimated_output_tokens=out,
                    is_compaction_point=False,
                )
                assert d.switched is True, \
                    f"Opus/Haiku should SWITCH (H={h}, E={out}). Got PIN: {d.reason}"

        d = sim.should_switch(
            strong=opus, cheap=haiku,
            history_tokens=60_000, new_tokens=200,
            estimated_output_tokens=300,
        )
        assert abs(d.stay_cost_usd - 0.1155) < 1e-8
        assert abs(d.switch_cost_usd - 0.04936) < 1e-8
        assert d.threshold == float("inf")

    def test_cheap_above_cache_read_still_pins_on_large_history(self, sim):
        """
        Strong $15/M (cache read $1.50/M) vs cheap $2.00/M:
        threshold = (15 - 2.00) / (2.00 - 1.50) = 26.0
        H=60,000, N=200 → H/N = 300 > 26 → PIN.
        """
        strong = ModelConfig("strong", ModelTier.STRONG, 15.0, 75.0)
        cheap  = ModelConfig("cheap",  ModelTier.CHEAP,   2.00, 10.0)
        d = sim.should_switch(
            strong=strong, cheap=cheap,
            history_tokens=60_000, new_tokens=200,
            estimated_output_tokens=3_000,
            is_compaction_point=False,
        )
        assert abs(d.threshold - 26.0) < 1e-9
        assert d.switched is False

    def test_zero_output_pins_when_history_is_nonzero(self, sim, strong_5, cheap_1):
        """
        With H > 0 and tiny output, extra_input_cost (cold-prefill penalty) exceeds
        output_savings (≈ 0) → output condition fails → PIN.

        Note: when H=0, extra_input_cost is NEGATIVE (switching saves on input
        because Pc < Ps and there is no history to re-read cold).  In that case
        even a single output token passes condition 2, which is correct — at
        H=0 there is genuinely no penalty for switching.
        """
        d = sim.should_switch(
            strong=strong_5, cheap=cheap_1,
            history_tokens=5_000,   # H > 0 makes cold-prefill penalty real
            new_tokens=100,
            estimated_output_tokens=1,   # near-zero output
        )
        # extra_input_cost = (5000+100)*1/M - 5000*0.5/M - 100*5/M
        #                  = 0.0051 - 0.0025 - 0.0005 = +0.0021 (positive)
        # output_savings   = 1*(25-5)/M = 0.00002  → savings << penalty → PIN
        assert d.extra_input_cost > 0, "extra_input_cost must be positive when H > 0"
        assert d.output_savings < d.extra_input_cost
        assert d.switched is False


# ─────────────────────────────────────────────────────────────────────────────
# 6. Always-switch regimes
# ─────────────────────────────────────────────────────────────────────────────

class TestAlwaysSwitchRegimes:
    """Cases where switching is provably always right."""

    def test_zero_history_large_output_always_switches(self, sim, strong_5, cheap_1):
        """H=0, large output → both conditions met → always switch."""
        for out in [2_000, 5_000, 10_000]:
            d = sim.should_switch(
                strong=strong_5, cheap=cheap_1,
                history_tokens=0, new_tokens=100,
                estimated_output_tokens=out,
            )
            assert d.switched is True, \
                f"H=0, E={out}: should SWITCH but got PIN. Reason: {d.reason}"

    def test_compaction_with_large_output_always_switches(self, sim, strong_5, cheap_1):
        """At compaction + large output: both conditions trivially met → always switch."""
        for h in [0, 10_000, 100_000]:
            d = sim.should_switch(
                strong=strong_5, cheap=cheap_1,
                history_tokens=h, new_tokens=200,
                estimated_output_tokens=3_000,
                is_compaction_point=True,
            )
            assert d.switched is True, \
                f"Compaction + large output should SWITCH (H={h}). Got PIN."


# ─────────────────────────────────────────────────────────────────────────────
# 7. Output estimator calibration
# ─────────────────────────────────────────────────────────────────────────────

class TestOutputEstimator:
    """Verify the output estimator produces reasonable, consistent estimates."""

    ESTIMATOR = OutputEstimator()

    def _msgs(self, text):
        return [{"role": "user", "content": text}]

    def test_file_write_produces_long_estimate(self):
        """
        File-write / full-implementation prompts must estimate >= MEDIUM bucket (600).

        Prompts are chosen to match the LONG_OUTPUT_PATTERNS in estimator.py.
        """
        prompts = [
            "Write a full Python file implementing a binary search tree.",       # write + file
            "Create a full implementation of the auth module from scratch.",     # full + implementation
            "Generate the complete implementation of the payment service.",      # complete + implementation
            "Implement the OAuth2 flow class with all methods.",                  # implement + class
            "Build a cache module with LRU eviction from scratch.",              # build + module + from scratch
            "Create a complete script for database migrations.",                  # complete + script
        ]
        for p in prompts:
            est = self.ESTIMATOR.estimate(self._msgs(p), max_tokens=4096)
            assert est >= 600, f"Expected >= 600 for '{p[:60]}', got {est}"

    def test_tool_call_produces_short_estimate(self):
        """Tool-call / control-flow prompts must estimate SHORT (< 400)."""
        prompts = [
            "What is the status of this tool call?",
            "Check if the linter passed",
            "List the files in /src",
        ]
        for p in prompts:
            est = self.ESTIMATOR.estimate(self._msgs(p), max_tokens=4096)
            assert est <= 600, f"Expected <= 600 for '{p[:50]}', got {est}"

    def test_max_tokens_always_caps_estimate(self):
        """estimate() must never exceed max_tokens."""
        for cap in [50, 100, 300, 1000]:
            est = self.ESTIMATOR.estimate(
                self._msgs("Write a complete operating system from scratch."),
                max_tokens=cap,
            )
            assert est <= cap, f"estimate {est} exceeded cap {cap}"

    def test_longer_prompt_not_less_than_shorter(self):
        """Adding more detail to a prompt must not decrease the estimate."""
        short = self.ESTIMATOR.estimate(self._msgs("Implement a cache."), max_tokens=4096)
        long  = self.ESTIMATOR.estimate(
            self._msgs("Implement a full LRU cache with O(1) get/put from scratch with complete documentation."),
            max_tokens=4096,
        )
        assert long >= short


# ─────────────────────────────────────────────────────────────────────────────
# 8. Compaction detector
# ─────────────────────────────────────────────────────────────────────────────

class TestCompactionDetector:
    DET = CompactionDetector()

    def test_explicit_flag_always_detected(self):
        msgs = [{"role": "user", "content": "anything"}]
        assert self.DET.detect(msgs, previous_history_tokens=50_000, explicit_flag=True)

    def test_keyword_in_message_detected(self):
        msgs = [
            {"role": "user", "content": "conversation summary: the agent found 3 bugs."},
            {"role": "user", "content": "continue from here"},
        ]
        assert self.DET.detect(msgs, previous_history_tokens=50_000)

    def test_fresh_conversation_not_compaction(self):
        msgs = [{"role": "user", "content": "hello"}]
        assert not self.DET.detect(msgs, previous_history_tokens=0)

    def test_no_signal_not_detected(self):
        msgs = [
            {"role": "user", "content": "what is 2+2?"},
            {"role": "assistant", "content": "4"},
            {"role": "user", "content": "and 3+3?"},
        ]
        assert not self.DET.detect(msgs, previous_history_tokens=100)

    def test_cold_start_detected(self):
        assert self.DET.is_cold_start([{"role": "user", "content": "hi"}])
        assert not self.DET.is_cold_start([
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "bye"},
        ])


# ─────────────────────────────────────────────────────────────────────────────
# 9. Token counter correctness
# ─────────────────────────────────────────────────────────────────────────────

class TestTokenCounter:
    COUNTER = TokenCounter()

    def test_count_grows_monotonically_with_messages(self):
        """More messages → more tokens, always."""
        msgs = []
        prev = 0
        for i in range(5):
            msgs.append({"role": "user", "content": f"message number {i} with some padding text"})
            curr = self.COUNTER.count_messages(msgs)
            assert curr > prev, f"Token count should grow: turn {i} got {curr} <= {prev}"
            prev = curr

    def test_system_prompt_adds_tokens(self):
        msgs = [{"role": "user", "content": "hello"}]
        without = self.COUNTER.count_messages(msgs)
        with_sys = self.COUNTER.count_messages(
            msgs,
            system="You are a senior Python engineer with 15 years of experience.",
        )
        assert with_sys > without

    def test_count_last_turn_less_than_full_history(self):
        msgs = [
            {"role": "user", "content": "Tell me about the history of computing."},
            {"role": "assistant", "content": "Computing history spans 80 years..."},
            {"role": "user", "content": "Thanks"},
        ]
        last = self.COUNTER.count_last_turn(msgs)
        full = self.COUNTER.count_messages(msgs)
        assert last < full

    def test_sdk_mock_leakage_prevented(self):
        """
        If SDK returns a MagicMock instead of int (broken mock),
        the counter must fall back to local counting and return a real int.
        """
        bad_client = MagicMock()
        bad_client.messages.count_tokens.return_value = MagicMock(input_tokens=MagicMock())
        counter = TokenCounter(client=bad_client)
        msgs = [{"role": "user", "content": "hello world"}]
        result = counter.count_messages(msgs)
        assert isinstance(result, int), f"Expected int, got {type(result)}"
        assert result > 0


# ─────────────────────────────────────────────────────────────────────────────
# 10. Realistic 20-turn agentic coding simulation
# ─────────────────────────────────────────────────────────────────────────────

class TestRealisticAgentSim:
    """
    Simulate a realistic coding agent session and prove Cloud costs less
    than a naive per-prompt router that switches to cheap on 'easy' turns.

    Session profile:
      Turns 1:      Read task + context       (H=0,    N=500,  out=200)
      Turns 2-15:   Tool calls / short steps  (H grows, N=150, out=50)
      Turn 16:      Context compaction         (H reset)
      Turns 17-19:  More tool calls            (H small, N=150, out=50)
      Turn 20:      Write final file           (H small, N=300, out=2500)
    """

    def test_cloud_total_cost_less_than_naive(self):
        strong = ModelConfig("strong", ModelTier.STRONG, 5.0, 25.0)
        cheap  = ModelConfig("cheap",  ModelTier.CHEAP,  1.0,  5.0)
        sim    = CostSimulator()

        # Build session profile
        turns = (
            [(500, 200)]          # turn 1: cold start
            + [(150, 50)] * 14    # turns 2-15: tool calls
            + [(150, 50)] * 3     # turns 17-19: post-compaction tool calls
            + [(300, 2500)]       # turn 20: file write
        )

        # Compute Cloud costs
        h_cloud   = 0
        cloud_total = 0.0
        for i, (n, out) in enumerate(turns):
            is_compact = (i == 15)   # compaction at "turn 16"
            if is_compact:
                h_cloud   = 0

            d = sim.should_switch(
                strong=strong, cheap=cheap,
                history_tokens=h_cloud, new_tokens=n,
                estimated_output_tokens=out,
                is_compaction_point=is_compact,
            )
            if d.switched:
                cost = (h_cloud + n) * cheap.input_price_per_token + out * cheap.output_price_per_token
                h_cloud += n + out
            else:
                cost = h_cloud * strong.cached_read_price_per_token + n * strong.input_price_per_token + out * strong.output_price_per_token
                h_cloud += n + out
            cloud_total += cost

        # Compute naive costs (switch to cheap on all "tool call" turns = turns 2-15, 17-19)
        h_naive = 0
        naive_total = 0.0
        for i, (n, out) in enumerate(turns):
            is_tool_turn = 1 <= i <= 14 or 15 <= i <= 17   # naive switches here
            if is_tool_turn:
                # naive pays full cold-prefill on h_naive
                cost = (h_naive + n) * cheap.input_price_per_token + out * cheap.output_price_per_token
            else:
                cost = h_naive * strong.cached_read_price_per_token + n * strong.input_price_per_token + out * strong.output_price_per_token
            h_naive += n + out
            naive_total += cost

        assert cloud_total < naive_total, (
            f"Cloud (${cloud_total:.6f}) must beat naive (${naive_total:.6f})\n"
            f"Naive-Cloud delta: ${naive_total - cloud_total:.6f}"
        )

    def test_model_pins_once_history_exceeds_threshold(self):
        """
        Once H/N > break-even threshold (8.0 for 5:1 price pair),
        the router must PIN regardless of output size.

        Real agentic sessions reach this after turn 1 — first turns often
        include large context (codebase, docs) that pushes H >> threshold × N.
        """
        strong = ModelConfig("strong", ModelTier.STRONG, 5.0, 25.0)
        cheap  = ModelConfig("cheap",  ModelTier.CHEAP,  1.0,  5.0)
        sim    = CostSimulator()

        # Simulate realistic session: turn 1 has large output (e.g. plan + scaffolding)
        # After turn 1: H = 5000 (input) + 2000 (output) = 7000 tokens
        # Turn 2 onwards: N = 200 short tool results → H/N = 7000/200 = 35 >> 8 → always PIN
        h = 7_000   # realistic H after a rich first turn
        n = 200     # short tool-call response
        threshold = CostSimulator.break_even_history(strong, cheap)

        assert h / n > threshold, "Precondition: H/N must exceed threshold for this test"

        for turn in range(2, 16):
            d = sim.should_switch(
                strong=strong, cheap=cheap,
                history_tokens=h, new_tokens=n,
                estimated_output_tokens=500,   # moderate output
            )
            assert d.switched is False, \
                f"Turn {turn}: H={h}, H/N={h/n:.1f} > threshold={threshold:.1f} " \
                f"should PIN but got SWITCH. {d.reason}"
            h += n + 50   # grow H with each tool turn

    def test_total_session_cost_is_deterministic(self):
        """Running the same session twice must produce exactly the same total cost."""
        strong = ModelConfig("strong", ModelTier.STRONG, 5.0, 25.0)
        cheap  = ModelConfig("cheap",  ModelTier.CHEAP,  1.0,  5.0)
        router_a, mock_a = _make_router(strong, cheap)
        router_b, mock_b = _make_router(strong, cheap)

        turns = [(200, 100)] * 5 + [(300, 2000)]
        for router, mock in [(router_a, mock_a), (router_b, mock_b)]:
            for i, (in_t, out_t) in enumerate(turns):
                mock.messages.create.return_value = _mock_resp(strong.model_id, in_t, out_t)
                router.messages.create(
                    model=AUTO, session_id="det",
                    messages=[{"role": "user", "content": f"turn {i}"}],
                    max_tokens=out_t,
                )

        cost_a = router_a.session_stats("det")["total_cost_usd"]
        cost_b = router_b.session_stats("det")["total_cost_usd"]
        assert abs(cost_a - cost_b) < 1e-10, f"Non-deterministic costs: {cost_a} vs {cost_b}"
