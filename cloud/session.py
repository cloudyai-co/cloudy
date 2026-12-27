"""
cloud/session.py
─────────────────────────────────────────────────────────────────────────────
Thread-safe in-process session store.

One SessionState object lives per ``session_id``.  The router reads H and
cache_warm from it before each turn, then calls ``update_after_turn()``
after the API response arrives.

Lifecycle
─────────
  create  →  [turn × N]  →  delete  (or TTL expiry)
                ↑
         compaction may reset history_tokens to 0

Concurrency
───────────
All mutations go through a single RLock so the store is safe for use in
multi-threaded agent loops (e.g. parallel tool calls feeding back into one
session).

Memory management
──────────────────
Sessions that have not been touched for ``ttl_seconds`` are evicted on the
next write.  Default is 1 hour.  For persistent agents across restarts,
subclass and override ``get_or_create`` / ``update_after_turn`` to back the
store with Redis or another KV store.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional

from .models import SessionState


class SessionStateManager:
    """
    In-process, thread-safe session store.

    Parameters
    ----------
    default_model_id:
        The model to assign to brand-new sessions before the first
        routing decision has been made.
    ttl_seconds:
        Seconds of inactivity before a session is evicted from memory.
        Set to 0 to disable TTL.
    """

    def __init__(
        self,
        default_model_id: str,
        ttl_seconds: int = 3_600,
    ) -> None:
        self._default_model = default_model_id
        self._ttl = ttl_seconds

        self._sessions: Dict[str, SessionState] = {}
        self._last_access: Dict[str, float] = {}
        self._lock = threading.RLock()
        self._last_evict: float = 0.0

    # ── read / write ──────────────────────────────────────────────────────────

    def get_or_create(self, session_id: str) -> SessionState:
        """
        Return the SessionState for ``session_id``, creating it if needed.
        """
        with self._lock:
            self._evict_stale()
            if session_id not in self._sessions:
                self._sessions[session_id] = SessionState(
                    session_id=session_id,
                    current_model_id=self._default_model,
                )
            self._last_access[session_id] = time.monotonic()
            return self._sessions[session_id]

    def update_after_turn(
        self,
        session_id: str,
        *,
        new_history_tokens: int,
        model_used: str,
        cost_usd: float,
    ) -> None:
        """
        Persist the outcome of one completed turn.

        Must be called even when the API call fails so token counts stay
        consistent (pass ``cost_usd=0.0`` on error).
        """
        with self._lock:
            state = self._sessions.get(session_id)
            if state is None:
                return
            state.history_tokens    = new_history_tokens
            state.current_model_id  = model_used
            state.total_cost_usd   += cost_usd
            state.turn_count       += 1
            state.cache_warm        = True
            state.clear_compaction_flag()
            self._last_access[session_id] = time.monotonic()

    def mark_compaction(self, session_id: str) -> None:
        """Signal that this session just underwent context compaction."""
        with self._lock:
            state = self._sessions.get(session_id)
            if state:
                state.mark_compaction()

    # ── session management ────────────────────────────────────────────────────

    def delete(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
            self._last_access.pop(session_id, None)

    def all_stats(self) -> List[Dict[str, Any]]:
        """Return a snapshot of all live sessions (useful for dashboards)."""
        with self._lock:
            return [self._state_to_dict(s) for s in self._sessions.values()]

    def stats(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            s = self._sessions.get(session_id)
            return self._state_to_dict(s) if s else None

    # ── internal ─────────────────────────────────────────────────────────────

    def _evict_stale(self) -> None:
        if self._ttl <= 0:
            return
        now = time.monotonic()
        # Keep the hot path O(1): scan for expired sessions at most once per
        # min(ttl, 60s).  The previous implementation scanned every session on
        # every single turn.
        if now - self._last_evict < min(float(self._ttl), 60.0):
            return
        self._last_evict = now
        expired = [
            sid
            for sid, last in self._last_access.items()
            if now - last > self._ttl
        ]
        for sid in expired:
            self._sessions.pop(sid, None)
            self._last_access.pop(sid, None)

    @staticmethod
    def _state_to_dict(s: SessionState) -> Dict[str, Any]:
        return {
            "session_id":       s.session_id,
            "current_model":    s.current_model_id,
            "history_tokens":   s.history_tokens,
            "turn_count":       s.turn_count,
            "total_cost_usd":   round(s.total_cost_usd, 8),
            "cache_warm":       s.cache_warm,
            "is_compaction_pt": s.is_compaction_point,
        }
