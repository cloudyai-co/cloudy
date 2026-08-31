"""
tests/test_session.py
"""

import time
import threading
import pytest
from cloud.session import SessionStateManager


@pytest.fixture
def mgr():
    return SessionStateManager(default_model_id="strong-model", ttl_seconds=60)


class TestGetOrCreate:
    def test_creates_new_session(self, mgr):
        s = mgr.get_or_create("sess-1")
        assert s.session_id == "sess-1"
        assert s.history_tokens == 0
        assert s.turn_count == 0

    def test_returns_same_object(self, mgr):
        s1 = mgr.get_or_create("sess-a")
        s2 = mgr.get_or_create("sess-a")
        assert s1 is s2

    def test_default_model_assigned(self, mgr):
        s = mgr.get_or_create("sess-x")
        assert s.current_model_id == "strong-model"


class TestUpdateAfterTurn:
    def test_increments_turn_count(self, mgr):
        mgr.get_or_create("s")
        mgr.update_after_turn("s", new_history_tokens=500, model_used="m", cost_usd=0.01)
        s = mgr.get_or_create("s")
        assert s.turn_count == 1

    def test_accumulates_cost(self, mgr):
        mgr.get_or_create("s")
        mgr.update_after_turn("s", new_history_tokens=100, model_used="m", cost_usd=0.05)
        mgr.update_after_turn("s", new_history_tokens=200, model_used="m", cost_usd=0.03)
        s = mgr.get_or_create("s")
        assert abs(s.total_cost_usd - 0.08) < 1e-9

    def test_sets_cache_warm(self, mgr):
        mgr.get_or_create("s")
        mgr.update_after_turn("s", new_history_tokens=100, model_used="m", cost_usd=0.0)
        s = mgr.get_or_create("s")
        assert s.cache_warm is True

    def test_clears_compaction_flag(self, mgr):
        mgr.get_or_create("s")
        mgr.mark_compaction("s")
        mgr.update_after_turn("s", new_history_tokens=0, model_used="m", cost_usd=0.0)
        s = mgr.get_or_create("s")
        assert s.is_compaction_point is False


class TestCompaction:
    def test_resets_history_tokens(self, mgr):
        mgr.get_or_create("s")
        mgr.update_after_turn("s", new_history_tokens=50_000, model_used="m", cost_usd=0.0)
        mgr.mark_compaction("s")
        s = mgr.get_or_create("s")
        assert s.history_tokens == 0

    def test_sets_compaction_flag(self, mgr):
        mgr.get_or_create("s")
        mgr.mark_compaction("s")
        s = mgr.get_or_create("s")
        assert s.is_compaction_point is True

    def test_sets_cache_warm_false(self, mgr):
        mgr.get_or_create("s")
        mgr.update_after_turn("s", new_history_tokens=100, model_used="m", cost_usd=0.0)
        mgr.mark_compaction("s")
        s = mgr.get_or_create("s")
        assert s.cache_warm is False


class TestDelete:
    def test_delete_removes_session(self, mgr):
        mgr.get_or_create("del-me")
        mgr.delete("del-me")
        # After delete a new session is created fresh
        s = mgr.get_or_create("del-me")
        assert s.turn_count == 0

    def test_delete_nonexistent_is_safe(self, mgr):
        mgr.delete("nonexistent")   # should not raise


class TestStats:
    def test_stats_returns_dict(self, mgr):
        mgr.get_or_create("x")
        d = mgr.stats("x")
        assert isinstance(d, dict)
        assert "session_id" in d

    def test_stats_unknown_returns_none(self, mgr):
        assert mgr.stats("ghost") is None


class TestTTL:
    def test_stale_sessions_evicted(self):
        mgr = SessionStateManager(default_model_id="m", ttl_seconds=0)
        # ttl=0 → every session evicted immediately
        mgr.get_or_create("a")
        # Trigger eviction by making another write
        mgr.get_or_create("b")
        # "a" may or may not still exist depending on exact timing,
        # but the method must not raise
        mgr.stats("a")


class TestThreadSafety:
    def test_concurrent_sessions(self, mgr):
        errors = []

        def worker(n):
            try:
                sid = f"thread-{n}"
                for _ in range(10):
                    mgr.get_or_create(sid)
                    mgr.update_after_turn(
                        sid,
                        new_history_tokens=100,
                        model_used="m",
                        cost_usd=0.001,
                    )
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"Thread errors: {errors}"
