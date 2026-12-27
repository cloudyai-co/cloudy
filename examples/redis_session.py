"""
examples/redis_session.py
─────────────────────────────────────────────────────────────────────────────
Persistent session backend using Redis.

By default Cloud stores session state in-process (dict + threading.RLock).
This is fine for single-process agents, but breaks when:
  • Multiple worker processes share sessions (e.g. gunicorn with 4 workers)
  • The process restarts and you want sessions to survive
  • You need distributed tracing of H / cost across microservices

This file shows how to swap in Redis with zero changes to routing logic.
The CostSimulator, TokenCounter, and all routing math stay exactly the same.

Requirements
────────────
    pip install redis

Usage
─────
    OPENROUTER_API_KEY=sk-or-... python examples/redis_session.py
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from typing import Any, Dict, Optional

import cloud
from cloud import CloudRouter
from cloud.models import SessionState
from cloud.session import SessionStateManager

# ── Redis backend ─────────────────────────────────────────────────────────────

try:
    import redis

    class RedisSessionManager(SessionStateManager):
        """
        Drop-in replacement for the default in-process SessionStateManager.

        Sessions are persisted in Redis under the key ``cloud:session:<id>``.
        TTL is set on every write so idle sessions expire automatically.

        This is safe to use across multiple processes — Redis handles
        concurrency; the local RLock in the parent class protects in-process
        races on the local dict cache.
        """

        def __init__(
            self,
            redis_url: str = "redis://localhost:6379",
            key_prefix: str = "cloud:session:",
            **kwargs: Any,
        ) -> None:
            super().__init__(**kwargs)
            self._redis = redis.from_url(redis_url, decode_responses=True)
            self._prefix = key_prefix

        # ── override read ──────────────────────────────────────────────────

        def get_or_create(self, session_id: str) -> SessionState:
            # Check Redis first (cross-process state)
            raw = self._redis.get(f"{self._prefix}{session_id}")
            if raw:
                data = json.loads(raw)
                state = SessionState(**data)
                # Warm the local cache
                with self._lock:
                    self._sessions[session_id] = state
                return state
            # Not in Redis — create fresh
            return super().get_or_create(session_id)

        # ── override write ─────────────────────────────────────────────────

        def update_after_turn(self, session_id: str, **kwargs: Any) -> None:
            super().update_after_turn(session_id, **kwargs)
            self._persist(session_id)

        def mark_compaction(self, session_id: str) -> None:
            super().mark_compaction(session_id)
            self._persist(session_id)

        def delete(self, session_id: str) -> None:
            super().delete(session_id)
            self._redis.delete(f"{self._prefix}{session_id}")

        # ── internal ───────────────────────────────────────────────────────

        def _persist(self, session_id: str) -> None:
            with self._lock:
                state = self._sessions.get(session_id)
            if state is None:
                return
            payload = json.dumps(asdict(state))
            self._redis.setex(
                name=f"{self._prefix}{session_id}",
                time=self._ttl or 3_600,
                value=payload,
            )

except ImportError:
    RedisSessionManager = None  # type: ignore[assignment,misc]


# ── Demo ──────────────────────────────────────────────────────────────────────

def main() -> None:
    if RedisSessionManager is None:
        print("Install redis-py first:  pip install redis")
        return

    # Build router with Redis backend (OpenRouter by default, or any
    # OpenAI-compatible gateway via provider= / base_url=).
    router = CloudRouter(
        provider=os.environ.get("CLOUD_PROVIDER", "openrouter"),
        api_key=os.environ.get("OPENROUTER_API_KEY"),
    )
    router._sessions = RedisSessionManager(
        redis_url=os.environ.get("REDIS_URL", "redis://localhost:6379"),
        default_model_id=router.strong_model,
        ttl_seconds=3_600,
    )

    print("CloudRouter with Redis session backend ready.")
    print(f"Break-even ratio: {router.break_even_ratio():.1f}\n")

    SESSION = "persistent-demo"
    conversation = []

    for user_text in [
        "What is the capital of France?",
        "What is the population of that city?",
    ]:
        conversation.append({"role": "user", "content": user_text})
        resp = router.messages.create(
            model=cloud.AUTO,
            session_id=SESSION,
            messages=conversation,
            max_tokens=200,
        )
        reply = resp.content[0].text
        conversation.append({"role": "assistant", "content": reply})
        d = resp._cloud

        print(f"Q: {user_text}")
        print(f"A: {reply}")
        print(f"   model={d['selected_model']} H={d['history_tokens']} N={d['new_tokens']}\n")

    stats = router.session_stats(SESSION)
    print(f"Session persisted in Redis under 'cloud:session:{SESSION}'")
    print(f"Total cost so far: ${stats['total_cost_usd']:.6f}")
    print("Restart the script — session state survives the process restart.")


if __name__ == "__main__":
    main()
