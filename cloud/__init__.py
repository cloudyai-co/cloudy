"""
cloud — efficient LLM router for agentic sessions
──────────────────────────────────────────────────
A product of cloudyai.

Works with OpenRouter and any OpenAI-compatible LLM gateway.

Usage
─────
    import cloud
    from cloud import CloudRouter

    router = CloudRouter(
        provider="openrouter",
        api_key="sk-or-...",              # or OPENROUTER_API_KEY
        strong_model="openai/gpt-6.3-astra",
        cheap_model="google/gemini-3.8-flash",
    )

    response = router.messages.create(
        model=cloud.AUTO,
        session_id="my-agent",
        messages=[{"role": "user", "content": "..."}],
        max_tokens=1024,
    )
    print(response.content[0].text)
"""

from .catalog import ModelCatalog, parse_gateway_models
from .compaction import CompactionDetector
from .cost_simulator import CostSimulator
from .estimator import OutputEstimator
from .exceptions import (
    CloudError,
    ConfigurationError,
    ModelNotFoundError,
    ProviderError,
    RoutingError,
    SessionError,
)
from .models import ModelConfig, ModelTier, RoutingDecision, SessionState
from .providers import (
    DEFAULT_PROVIDER,
    PROVIDERS,
    ProviderConfig,
    get_provider,
    list_providers,
)
from .responses import (
    CloudResponse,
    CloudStream,
    TextBlock,
    TokenCount,
    ToolUseBlock,
    Usage,
)
from .router import (
    AUTO,
    BUILTIN_MODELS,
    DEFAULT_CHEAP_MODEL,
    DEFAULT_STRONG_MODEL,
    CloudRouter,
)
from .session import SessionStateManager
from .token_counter import TokenCounter
from .transport import (
    MESSAGES_CLIENT_STYLE,
    OPENAI_CLIENT_STYLE,
    HttpChatClient,
)

__version__ = "0.2.0"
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
    "ModelCatalog",
    "ProviderConfig",
    "CloudResponse",
    "CloudStream",
    "Usage",
    "TextBlock",
    "ToolUseBlock",
    "TokenCount",
    # Sub-components (for testing / extension)
    "CostSimulator",
    "SessionStateManager",
    "TokenCounter",
    "OutputEstimator",
    "CompactionDetector",
    "HttpChatClient",
    # Providers
    "PROVIDERS",
    "DEFAULT_PROVIDER",
    "DEFAULT_STRONG_MODEL",
    "DEFAULT_CHEAP_MODEL",
    "OPENAI_CLIENT_STYLE",
    "MESSAGES_CLIENT_STYLE",
    "get_provider",
    "list_providers",
    # Exceptions
    "CloudError",
    "ModelNotFoundError",
    "SessionError",
    "RoutingError",
    "ConfigurationError",
    "ProviderError",
    # Catalogue
    "BUILTIN_MODELS",
    "parse_gateway_models",
]
