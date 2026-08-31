"""
cloud — efficient LLM router for agentic sessions
──────────────────────────────────────────────────
A product of cloudyai.

Usage
─────
    import cloud
    from cloud import CloudRouter

    router = CloudRouter(api_key="sk-ant-...")

    response = router.messages.create(
        model=cloud.AUTO,
        session_id="my-agent",
        messages=[{"role": "user", "content": "..."}],
        max_tokens=1024,
    )
"""

from .router import AUTO, BUILTIN_MODELS, CloudRouter
from .models import ModelConfig, ModelTier, RoutingDecision, SessionState
from .cost_simulator import CostSimulator
from .session import SessionStateManager
from .token_counter import TokenCounter
from .estimator import OutputEstimator
from .compaction import CompactionDetector
from .exceptions import (
    CloudError,
    ModelNotFoundError,
    SessionError,
    RoutingError,
    ConfigurationError,
)

__version__ = "0.1.0"
__author__  = "cloudyai"

__all__ = [
    # Core
    "CloudRouter",
    "AUTO",
    # Models / types
    "ModelConfig",
    "ModelTier",
    "RoutingDecision",
    "SessionState",
    # Sub-components (for testing / extension)
    "CostSimulator",
    "SessionStateManager",
    "TokenCounter",
    "OutputEstimator",
    "CompactionDetector",
    # Exceptions
    "CloudError",
    "ModelNotFoundError",
    "SessionError",
    "RoutingError",
    "ConfigurationError",
    # Catalogue
    "BUILTIN_MODELS",
]
