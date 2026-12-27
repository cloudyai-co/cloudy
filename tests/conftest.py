"""
tests/conftest.py
─────────────────────────────────────────────────────────────────────────────
Shared pytest fixtures available to every test file without importing.

Fixtures
────────
  strong          ModelConfig  $5/M  input, $25/M  output  (5:1 ratio pair)
  cheap           ModelConfig  $1/M  input,  $5/M  output  (5:1 ratio pair)
  opus            ModelConfig $15/M  input, $75/M  output  (real Opus pricing)
  haiku           ModelConfig $0.80/M input, $4/M  output  (real Haiku pricing)
  sim             CostSimulator instance
  session_mgr     SessionStateManager (strong model as default)
  mock_client     Pre-configured MagicMock with a messages-style ``messages.create``
  router          CloudRouter wired to mock_client with strong/cheap models
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from cloud import CloudRouter
from cloud.cost_simulator import CostSimulator
from cloud.models import ModelConfig, ModelTier
from cloud.session import SessionStateManager

# ── Model configs ─────────────────────────────────────────────────────────────

@pytest.fixture
def strong() -> ModelConfig:
    """Generic strong model — $5/$25 per 1M tokens (5:1 ratio → threshold = 8.0)."""
    return ModelConfig(
        model_id="strong",
        tier=ModelTier.STRONG,
        input_price_per_1m=5.0,
        output_price_per_1m=25.0,
    )


@pytest.fixture
def cheap() -> ModelConfig:
    """Generic cheap model — $1/$5 per 1M tokens (5:1 ratio → threshold = 8.0)."""
    return ModelConfig(
        model_id="cheap",
        tier=ModelTier.CHEAP,
        input_price_per_1m=1.0,
        output_price_per_1m=5.0,
    )


@pytest.fixture
def opus() -> ModelConfig:
    """Real Anthropic Opus pricing ($15/$75 per 1M tokens)."""
    return ModelConfig(
        model_id="claude-opus-4-6",
        tier=ModelTier.STRONG,
        input_price_per_1m=15.0,
        output_price_per_1m=75.0,
        cache_write_price_per_1m=18.75,
        cache_read_price_per_1m=1.50,
    )


@pytest.fixture
def haiku() -> ModelConfig:
    """Real Anthropic Haiku pricing ($0.80/$4 per 1M tokens)."""
    return ModelConfig(
        model_id="claude-haiku-4-5-20251001",
        tier=ModelTier.CHEAP,
        input_price_per_1m=0.80,
        output_price_per_1m=4.0,
        cache_write_price_per_1m=1.00,
        cache_read_price_per_1m=0.08,
    )


# ── Components ────────────────────────────────────────────────────────────────

@pytest.fixture
def sim() -> CostSimulator:
    return CostSimulator()


@pytest.fixture
def session_mgr(strong: ModelConfig) -> SessionStateManager:
    return SessionStateManager(default_model_id=strong.model_id, ttl_seconds=60)


@pytest.fixture
def gateway():
    """Local OpenAI-compatible HTTP gateway (no external network)."""
    from tests.fake_gateway import FakeGateway

    gw = FakeGateway()
    try:
        yield gw
    finally:
        gw.close()


# ── Router + mock client ──────────────────────────────────────────────────────

def _make_mock_response(model_id: str, input_tokens: int = 100, output_tokens: int = 50):
    """Return a MagicMock shaped like a messages-style (Claude-like) response."""
    resp = MagicMock()
    resp.model = model_id
    resp.usage = MagicMock(input_tokens=input_tokens, output_tokens=output_tokens)
    resp.content = [MagicMock(type="text", text="mock response")]
    return resp


@pytest.fixture
def mock_client(strong: ModelConfig) -> MagicMock:
    """
    A MagicMock with a messages-style ``messages.create`` method.

    ``mock_client.messages.create`` returns a valid mock response for the
    strong model.  Override ``return_value`` or ``side_effect`` in individual
    tests as needed.
    """
    client = MagicMock()
    client.messages.create.return_value = _make_mock_response(
        strong.model_id, input_tokens=100, output_tokens=50
    )
    return client


@pytest.fixture
def router(strong: ModelConfig, cheap: ModelConfig, mock_client: MagicMock) -> CloudRouter:
    """
    CloudRouter pre-wired with the generic strong/cheap models and a mock client.

    The underlying client is replaced with ``mock_client`` so no real API
    calls are made.  Swap ``mock_client.messages.create.return_value`` in your
    test to control what response is returned.
    """
    return CloudRouter(
        strong_model=strong.model_id,
        cheap_model=cheap.model_id,
        model_configs={strong.model_id: strong, cheap.model_id: cheap},
        client=mock_client,
        log_decisions=False,
    )


# ── Helpers (importable from conftest) ───────────────────────────────────────

def make_response(model_id: str, input_tokens: int, output_tokens: int):
    """Standalone helper for tests that don't use the ``mock_client`` fixture."""
    return _make_mock_response(model_id, input_tokens, output_tokens)
