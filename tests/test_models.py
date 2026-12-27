"""
tests/test_models.py
Core data structures: ModelConfig pricing helpers, ModelTier, SessionState,
RoutingDecision audit dict.
"""

from __future__ import annotations

import pytest

from cloud.models import ModelConfig, ModelTier, RoutingDecision, SessionState


class TestModelConfig:
    def test_per_token_prices(self):
        cfg = ModelConfig("m", ModelTier.STRONG, 5.0, 25.0)
        assert cfg.input_price_per_token == pytest.approx(5e-6)
        assert cfg.output_price_per_token == pytest.approx(25e-6)

    def test_cached_read_price_defaults_to_ten_percent(self):
        cfg = ModelConfig("m", ModelTier.STRONG, 10.0, 20.0)
        assert cfg.cached_read_price_per_token == pytest.approx(1e-6)

    def test_cached_read_price_explicit(self):
        cfg = ModelConfig("m", ModelTier.STRONG, 10.0, 20.0, cache_read_price_per_1m=0.5)
        assert cfg.cached_read_price_per_token == pytest.approx(0.5e-6)

    def test_cost_usd_without_cache(self):
        cfg = ModelConfig("m", ModelTier.STRONG, 5.0, 25.0)
        # 1000 * 5/1M + 200 * 25/1M = 0.005 + 0.005 = 0.01
        assert cfg.cost_usd(1000, 200) == pytest.approx(0.01)

    def test_cost_usd_with_cached_input(self):
        cfg = ModelConfig("m", ModelTier.STRONG, 10.0, 20.0, cache_read_price_per_1m=1.0)
        # 600 * 10/1M + 400 * 1/1M + 100 * 20/1M = 0.006 + 0.0004 + 0.002 = 0.0084
        assert cfg.cost_usd(1000, 100, cached_input_tokens=400) == pytest.approx(0.0084)

    def test_cost_usd_clamps_cached_tokens_to_input(self):
        cfg = ModelConfig("m", ModelTier.STRONG, 10.0, 20.0, cache_read_price_per_1m=1.0)
        assert cfg.cost_usd(100, 0, cached_input_tokens=500) == pytest.approx(100 * 1e-6)

    def test_cost_usd_zero_cached(self):
        cfg = ModelConfig("m", ModelTier.STRONG, 10.0, 20.0, cache_read_price_per_1m=1.0)
        assert cfg.cost_usd(100, 0, cached_input_tokens=0) == pytest.approx(100 * 10e-6)


class TestModelTier:
    def test_tiers(self):
        assert ModelTier.STRONG.value == "strong"
        assert ModelTier.CHEAP.value == "cheap"
        assert ModelTier.GENERAL.value == "general"

    def test_discovered_configs_can_be_general(self):
        cfg = ModelConfig("vendor/model", ModelTier.GENERAL, 1.0, 2.0)
        assert cfg.tier is ModelTier.GENERAL


class TestSessionState:
    def test_defaults(self):
        s = SessionState(session_id="s", current_model_id="m")
        assert s.history_tokens == 0
        assert s.turn_count == 0
        assert s.cache_warm is False
        assert s.is_compaction_point is False

    def test_mark_compaction_resets_state(self):
        s = SessionState("s", "m", history_tokens=10_000, turn_count=4, cache_warm=True)
        s.mark_compaction()
        assert s.history_tokens == 0
        assert s.cache_warm is False
        assert s.is_compaction_point is True
        assert s.last_compaction_turn == 4

    def test_clear_compaction_flag(self):
        s = SessionState("s", "m")
        s.mark_compaction()
        s.clear_compaction_flag()
        assert s.is_compaction_point is False


class TestRoutingDecision:
    def test_to_dict_contains_legacy_keys(self):
        d = RoutingDecision(
            selected_model="cheap",
            reason="SWITCH",
            stay_cost_usd=0.01,
            switch_cost_usd=0.004,
            history_tokens=1000,
            new_tokens=100,
            estimated_output_tokens=500,
            switched=True,
            h_over_n=10.0,
            threshold=12.0,
            extra_input_cost=0.001,
            output_savings=0.002,
        )
        out = d.to_dict()
        required = {
            "selected_model", "reason", "switched",
            "stay_cost_usd", "switch_cost_usd", "projected_savings_usd",
            "history_tokens", "new_tokens", "estimated_output_tokens",
            "h_over_n", "threshold", "extra_input_cost_usd", "output_savings_usd",
        }
        assert required.issubset(out.keys())
        assert out["projected_savings_usd"] == pytest.approx(0.006)
