"""
cloud/providers.py
─────────────────────────────────────────────────────────────────────────────
Provider presets and resolution for OpenAI-compatible LLM gateways.

Cloud talks to every provider through one universal interface: the
OpenAI-compatible Chat Completions API (``POST {base_url}/chat/completions``).
A provider is therefore just a base URL, a convention for where its API key
lives, and a couple of small quirks (header names, the parameter used to cap
output tokens).

OpenRouter is the default provider: one key unlocks hundreds of models from
every vendor, and its public ``/models`` endpoint also exposes live pricing
(used by :mod:`cloud.catalog` for zero-configuration routing).

Adding a gateway
──────────────────
  1. Use ``provider="<name>"`` for one of the presets in ``PROVIDERS``.
  2. Pass ``base_url="https://your-gateway/v1"`` for any custom endpoint.
  3. Or register your own :class:`ProviderConfig` in ``PROVIDERS``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from typing import Dict, List, Mapping, Optional
from urllib.parse import urlparse

from .exceptions import ConfigurationError

#: Provider used when neither ``provider`` nor ``base_url`` is given and no
#: environment hint selects another one.
DEFAULT_PROVIDER = "openrouter"


@dataclass(frozen=True)
class ProviderConfig:
    """
    Description of one OpenAI-compatible gateway.

    Attributes
    ----------
    name:
        Short lower-case identifier (``"openrouter"``, ``"openai"``, ...).
    base_url:
        Root of the OpenAI-compatible API, including any ``/v1`` prefix.
    api_key_env:
        Environment variable consulted when ``api_key`` is not passed.
    default_headers:
        Extra HTTP headers sent with every request (e.g. OpenRouter's
        attribution headers).
    models_path:
        Path (relative to ``base_url``) of the model catalogue endpoint.
    max_tokens_param:
        Request field used to cap output tokens.  ``"max_tokens"`` for
        OpenRouter and most gateways, ``"max_completion_tokens"`` for OpenAI.
    requires_api_key:
        ``False`` for local servers (Ollama, LM Studio, vLLM, ...).
    """

    name: str
    base_url: str
    api_key_env: str = ""
    default_headers: Dict[str, str] = field(default_factory=dict)
    models_path: str = "/models"
    max_tokens_param: str = "max_tokens"
    requires_api_key: bool = True

    # ── helpers ───────────────────────────────────────────────────────────
    def api_key_from_env(self, env: Optional[Mapping[str, str]] = None) -> str:
        """Return the API key from the environment, or ``""``."""
        source = os.environ if env is None else env
        if not self.api_key_env:
            return ""
        return source.get(self.api_key_env, "")

    def models_url(self) -> str:
        """Full URL of this provider's model catalogue endpoint."""
        return self.base_url.rstrip("/") + "/" + self.models_path.lstrip("/")


# ─────────────────────────────────────────────────────────────────────────────
# Presets
# ─────────────────────────────────────────────────────────────────────────────
# Every preset speaks OpenAI Chat Completions.  ``max_tokens_param`` is
# ``"max_completion_tokens"`` only where the vendor deprecated ``max_tokens``.

PROVIDERS: Dict[str, ProviderConfig] = {
    # ── Aggregators / multi-model gateways ─────────────────────────────────
    "openrouter": ProviderConfig(
        name="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
        default_headers={
            "HTTP-Referer": "https://cloudyai.com",
            "X-Title": "Cloud Router",
        },
    ),
    "litellm": ProviderConfig(
        name="litellm",
        base_url="http://localhost:4000/v1",
        api_key_env="LITELLM_API_KEY",
        requires_api_key=False,
    ),
    "together": ProviderConfig(
        name="together",
        base_url="https://api.together.xyz/v1",
        api_key_env="TOGETHER_API_KEY",
    ),
    "fireworks": ProviderConfig(
        name="fireworks",
        base_url="https://api.fireworks.ai/inference/v1",
        api_key_env="FIREWORKS_API_KEY",
    ),
    "nebius": ProviderConfig(
        name="nebius",
        base_url="https://api.studio.nebius.ai/v1",
        api_key_env="NEBIUS_API_KEY",
    ),
    "sambanova": ProviderConfig(
        name="sambanova",
        base_url="https://api.sambanova.ai/v1",
        api_key_env="SAMBANOVA_API_KEY",
    ),
    "perplexity": ProviderConfig(
        name="perplexity",
        base_url="https://api.perplexity.ai",
        api_key_env="PERPLEXITY_API_KEY",
    ),
    # ── First-party APIs ───────────────────────────────────────────────────
    "openai": ProviderConfig(
        name="openai",
        base_url="https://api.openai.com/v1",
        api_key_env="OPENAI_API_KEY",
        max_tokens_param="max_completion_tokens",
    ),
    "gemini": ProviderConfig(
        name="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key_env="GEMINI_API_KEY",
    ),
    "groq": ProviderConfig(
        name="groq",
        base_url="https://api.groq.com/openai/v1",
        api_key_env="GROQ_API_KEY",
    ),
    "deepseek": ProviderConfig(
        name="deepseek",
        base_url="https://api.deepseek.com/v1",
        api_key_env="DEEPSEEK_API_KEY",
    ),
    "mistral": ProviderConfig(
        name="mistral",
        base_url="https://api.mistral.ai/v1",
        api_key_env="MISTRAL_API_KEY",
    ),
    "xai": ProviderConfig(
        name="xai",
        base_url="https://api.x.ai/v1",
        api_key_env="XAI_API_KEY",
    ),
    "cerebras": ProviderConfig(
        name="cerebras",
        base_url="https://api.cerebras.ai/v1",
        api_key_env="CEREBRAS_API_KEY",
    ),
    # ── Local / self-hosted servers ───────────────────────────────────────
    "ollama": ProviderConfig(
        name="ollama",
        base_url="http://localhost:11434/v1",
        api_key_env="OLLAMA_API_KEY",
        requires_api_key=False,
    ),
    "lmstudio": ProviderConfig(
        name="lmstudio",
        base_url="http://localhost:1234/v1",
        api_key_env="LMSTUDIO_API_KEY",
        requires_api_key=False,
    ),
    "vllm": ProviderConfig(
        name="vllm",
        base_url="http://localhost:8000/v1",
        api_key_env="VLLM_API_KEY",
        requires_api_key=False,
    ),
}

#: Hostname → provider preset, used when only ``base_url`` is supplied.
_HOST_TO_PROVIDER: Dict[str, str] = {
    "openrouter.ai": "openrouter",
    "api.openai.com": "openai",
    "generativelanguage.googleapis.com": "gemini",
    "api.groq.com": "groq",
    "api.together.xyz": "together",
    "api.fireworks.ai": "fireworks",
    "api.deepseek.com": "deepseek",
    "api.mistral.ai": "mistral",
    "api.x.ai": "xai",
    "api.perplexity.ai": "perplexity",
    "api.cerebras.ai": "cerebras",
    "api.sambanova.ai": "sambanova",
    "api.studio.nebius.ai": "nebius",
}

#: Localhost port → provider preset.
_LOCALHOST_PORTS: Dict[int, str] = {
    11434: "ollama",
    1234: "lmstudio",
    8000: "vllm",
    4000: "litellm",
}


# ─────────────────────────────────────────────────────────────────────────────
# Resolution helpers
# ─────────────────────────────────────────────────────────────────────────────

def list_providers() -> List[str]:
    """Return the sorted names of all built-in provider presets."""
    return sorted(PROVIDERS)


def get_provider(name: str) -> ProviderConfig:
    """
    Look up a provider preset by name (case-insensitive).

    Raises :class:`ConfigurationError` for unknown names.
    """
    key = (name or "").strip().lower()
    cfg = PROVIDERS.get(key)
    if cfg is None:
        raise ConfigurationError(
            f"Unknown provider '{name}'. Known providers: {', '.join(list_providers())}. "
            f"You can also pass base_url=... for any OpenAI-compatible gateway."
        )
    return cfg


def infer_provider_from_url(base_url: str) -> Optional[str]:
    """
    Return the preset name matching *base_url*, or ``None`` for custom URLs.
    """
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").lower()
    if host in _HOST_TO_PROVIDER:
        return _HOST_TO_PROVIDER[host]
    if host in ("localhost", "127.0.0.1", "::1"):
        try:
            port = parsed.port
        except ValueError:
            port = None
        if port in _LOCALHOST_PORTS:
            return _LOCALHOST_PORTS[port]
    return None


def resolve_provider(
    provider: Optional[str] = None,
    base_url: Optional[str] = None,
) -> ProviderConfig:
    """
    Determine which provider configuration to use.

    Priority
    ────────
    1. Explicit ``provider=`` (with optional ``base_url=`` override)
    2. Explicit ``base_url=`` (matched against known hosts, else ``custom``)
    3. ``CLOUD_PROVIDER`` environment variable
    4. ``OPENROUTER_API_KEY`` / ``OPENAI_API_KEY`` present in the environment
    5. :data:`DEFAULT_PROVIDER` (``"openrouter"``)
    """
    if provider:
        cfg = get_provider(provider)
        if base_url:
            cfg = replace(cfg, base_url=base_url.rstrip("/"))
        return cfg

    if base_url:
        url = base_url.rstrip("/")
        inferred = infer_provider_from_url(url)
        if inferred:
            return replace(PROVIDERS[inferred], base_url=url)
        return ProviderConfig(
            name="custom",
            base_url=url,
            api_key_env="CLOUD_API_KEY",
            requires_api_key=False,
        )

    env_provider = os.environ.get("CLOUD_PROVIDER", "").strip()
    if env_provider:
        return get_provider(env_provider)

    if os.environ.get("OPENROUTER_API_KEY"):
        return PROVIDERS["openrouter"]
    if os.environ.get("OPENAI_API_KEY"):
        return PROVIDERS["openai"]

    return PROVIDERS[DEFAULT_PROVIDER]


def resolve_api_key(
    provider: ProviderConfig,
    api_key: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
) -> str:
    """
    Resolve the API key: explicit argument → provider env var → ``CLOUD_API_KEY``.
    """
    if api_key:
        return api_key
    source = os.environ if env is None else env
    key = provider.api_key_from_env(source)
    if key:
        return key
    return source.get("CLOUD_API_KEY", "")
