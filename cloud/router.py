"""
cloud/router.py
─────────────────────────────────────────────────────────────────────────────
CloudRouter — the main entry point.

Provider-agnostic: works with OpenRouter and with any OpenAI-compatible LLM
gateway (OpenAI, Groq, Together, Fireworks, DeepSeek, Mistral, xAI, Ollama,
vLLM, LiteLLM, LM Studio, ...).  There is no dependency on the Anthropic SDK
or the Anthropic API.

Two equivalent calling surfaces::

    router.messages.create(...)          # Cloud's original drop-in surface
    router.chat.completions.create(...)  # OpenAI-native surface

Both accept ``model=cloud.AUTO`` to let Cloud pick the cost-optimal model for
the turn, or an explicit model ID to bypass routing.

Quick start
─────────────
    import cloud
    from cloud import CloudRouter

    router = CloudRouter(
        api_key="sk-or-...",                      # or OPENROUTER_API_KEY
        strong_model="openai/gpt-6.3-astra",      # any model on any gateway
        cheap_model="google/gemini-3.8-flash",
    )

    response = router.messages.create(
        model=cloud.AUTO,           # let Cloud decide
        session_id="agent-42",      # tracks H across turns
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=1024,
    )
    print(response.content[0].text)     # messages-style access
    print(response.choices[0].message.content)   # OpenAI-style access
    print(response._cloud)              # routing decision audit trail

Design goals
──────────────
• Zero added latency — all decisions are pure Python with no extra I/O;
  token counting is local (no ``count_tokens`` round-trip) and live model
  discovery only happens when explicitly requested.
• Provider-agnostic — any model ID, any OpenAI-compatible gateway.
• Thread-safe — safe for concurrent agent sessions in the same process.
• Transparent — every routed response carries a ``_cloud`` dict.
• Composable — inject any pre-built client via ``client=`` to share
  connection pools, retry settings, etc.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .catalog import BUILTIN_MODELS, ModelCatalog
from .compaction import CompactionDetector
from .cost_simulator import CostSimulator
from .estimator import OutputEstimator
from .exceptions import CloudError, ConfigurationError, ModelNotFoundError
from .messages import extract_system_text
from .models import ModelConfig, ModelTier, RoutingDecision
from .providers import (
    ProviderConfig,
    resolve_api_key,
    resolve_provider,
)
from .responses import (
    CloudStream,
    TokenCount,
    Usage,
    extract_usage,
    wrap_response,
)
from .session import SessionStateManager
from .token_counter import TokenCounter
from .transport import (
    MESSAGES_CLIENT_STYLE,
    OPENAI_CLIENT_STYLE,
    build_openai_request,
    build_stream_request,
    create_client,
    detect_client_style,
)

logger = logging.getLogger("cloud")

#: Sentinel value — tells the router to pick the model automatically
AUTO = "auto"

#: Default model pair (OpenRouter slugs, snapshot 2026-12).  Override with
#: ``strong_model=`` / ``cheap_model=`` or the ``CLOUD_STRONG_MODEL`` /
#: ``CLOUD_CHEAP_MODEL`` environment variables.
DEFAULT_STRONG_MODEL = "openai/gpt-6.3-astra"
DEFAULT_CHEAP_MODEL = "google/gemini-3.8-flash"


def _client_base_url(client: Any) -> Optional[str]:
    """Best-effort extraction of an injected client's base URL."""
    raw = getattr(client, "base_url", None)
    if raw is None:
        return None
    if isinstance(raw, bytes):
        text = raw.decode("utf-8", errors="ignore")
    elif isinstance(raw, str):
        text = raw
    elif type(raw).__module__.split(".")[0] in ("httpx", "yarl"):
        # openai.OpenAI exposes an httpx.URL instance
        text = str(raw)
    else:
        return None
    text = text.strip()
    if text.startswith(("http://", "https://")):
        return text
    return None


# ─────────────────────────────────────────────────────────────────────────────
# API surface proxies
# ─────────────────────────────────────────────────────────────────────────────

class _MessagesProxy:
    """
    Mirrors the ``client.messages`` interface so callers can use
    ``router.messages.create(...)`` / ``router.messages.stream(...)``.
    """

    def __init__(self, router: "CloudRouter") -> None:
        self._r = router

    def create(self, **kwargs: Any) -> Any:
        """Routed equivalent of ``messages.create`` (OpenAI or messages style)."""
        return self._r._route(**kwargs)

    def stream(self, **kwargs: Any) -> Any:
        """Routed streaming call (always streams, even without ``stream=True``)."""
        return self._r._route_stream(**kwargs)

    def count_tokens(self, **kwargs: Any) -> TokenCount:
        """Local, zero-latency token count (never calls the network)."""
        return self._r.count_tokens(**kwargs)


class _ChatCompletionsProxy:
    """Mirrors the OpenAI SDK's ``client.chat.completions`` resource."""

    def __init__(self, router: "CloudRouter") -> None:
        self._r = router

    def create(self, **kwargs: Any) -> Any:
        """Routed equivalent of ``client.chat.completions.create``."""
        return self._r._route(**kwargs)


class _ChatProxy:
    """Mirrors the OpenAI SDK's ``client.chat`` resource."""

    def __init__(self, router: "CloudRouter") -> None:
        self.completions = _ChatCompletionsProxy(router)


# ─────────────────────────────────────────────────────────────────────────────
# Main router
# ─────────────────────────────────────────────────────────────────────────────

class CloudRouter:
    """
    Efficient, provider-agnostic LLM router for long agentic sessions.

    Parameters
    ----------
    api_key:
        API key for the selected provider.  Falls back to the provider's
        environment variable (``OPENROUTER_API_KEY`` for OpenRouter,
        ``OPENAI_API_KEY`` for OpenAI, ...) and then ``CLOUD_API_KEY``.
        Not required for local providers (Ollama, LM Studio, vLLM, LiteLLM)
        or when a ``client`` is injected.
    strong_model:
        Model ID the session is pinned to by default.  Defaults to
        ``CLOUD_STRONG_MODEL`` env var or :data:`DEFAULT_STRONG_MODEL`.
        Any model ID accepted by the gateway works.
    cheap_model:
        Model ID used for bulk-output turns when the break-even math says
        switching is cheaper.  Defaults to ``CLOUD_CHEAP_MODEL`` env var or
        :data:`DEFAULT_CHEAP_MODEL`.
    model_configs:
        Extra or overriding ``ModelConfig`` objects.  Merged over
        ``BUILTIN_MODELS`` (custom entries take precedence).  Use this to
        register any model the catalogue does not know about.
    session_ttl_seconds:
        Seconds before an idle session is evicted from memory.
    log_decisions:
        If ``True`` every routing decision is emitted at ``INFO`` level.
    anthropic_client:
        Deprecated alias for ``client``.  No Anthropic SDK is imported or
        required; a messages-style client (``client.messages.create``) is
        supported for backwards compatibility.
    base_url:
        Override the provider's base URL (any OpenAI-compatible gateway).
    provider:
        Provider preset name: one of :func:`cloud.providers.list_providers`
        (``"openrouter"``, ``"openai"``, ``"gemini"``, ``"groq"``,
        ``"together"``, ``"fireworks"``, ``"deepseek"``, ``"mistral"``,
        ``"xai"``, ``"perplexity"``, ``"cerebras"``, ``"sambanova"``,
        ``"nebius"``, ``"ollama"``, ``"lmstudio"``, ``"vllm"``,
        ``"litellm"``).  Defaults to ``CLOUD_PROVIDER``, then OpenRouter.
    client:
        Pre-built transport client.  Either an OpenAI-compatible client
        (exposing ``chat.completions.create``, e.g. ``openai.OpenAI`` or
        :class:`cloud.transport.HttpChatClient`) or a messages-style client
        (exposing ``messages.create``).  When provided, no client is
        constructed and no API key is required.
    discover_models:
        When ``True``, fetch live pricing from the gateway's ``/models``
        endpoint at construction time if a configured model is not in the
        local catalogue.  Never called on the per-call routing path.
    timeout:
        Per-request timeout in seconds for the default transport.
    max_retries:
        Transient-error retries for the default transport.
    default_headers:
        Extra HTTP headers merged over the provider's defaults.
    client_style:
        Force ``"openai"`` or ``"messages"`` when auto-detection is not
        desired (mainly for tests / custom clients).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        strong_model: Optional[str] = None,
        cheap_model: Optional[str] = None,
        model_configs: Optional[Dict[str, ModelConfig]] = None,
        session_ttl_seconds: int = 3_600,
        log_decisions: bool = False,
        anthropic_client: Optional[Any] = None,
        base_url: Optional[str] = None,
        provider: Optional[str] = None,
        client: Optional[Any] = None,
        discover_models: bool = False,
        timeout: float = 600.0,
        max_retries: int = 2,
        default_headers: Optional[Dict[str, str]] = None,
        client_style: Optional[str] = None,
    ) -> None:
        strong_model = strong_model or os.environ.get("CLOUD_STRONG_MODEL") or DEFAULT_STRONG_MODEL
        cheap_model = cheap_model or os.environ.get("CLOUD_CHEAP_MODEL") or DEFAULT_CHEAP_MODEL

        # ── Provider & credentials ────────────────────────────────────────
        injected = client if client is not None else anthropic_client

        # If an injected transport carries its own base URL, use it to pick a
        # provider preset (so e.g. a local/private gateway still gets the
        # right /models endpoint and max_tokens parameter).
        effective_base_url = base_url
        if provider is None and effective_base_url is None and injected is not None:
            effective_base_url = _client_base_url(injected)

        self._provider: ProviderConfig = resolve_provider(
            provider=provider, base_url=effective_base_url
        )
        self._api_key: str = resolve_api_key(self._provider, api_key)

        # ── Model catalogue ──────────────────────────────────────────────
        # Precedence: built-in snapshot < live discovery < explicit model_configs
        self._custom_configs: Dict[str, ModelConfig] = dict(model_configs or {})
        catalog = ModelCatalog({**BUILTIN_MODELS, **self._custom_configs})
        self._catalog = catalog
        self._resolved: Dict[str, ModelConfig] = {}

        if discover_models and (
            catalog.resolve(strong_model) is None or catalog.resolve(cheap_model) is None
        ):
            try:
                catalog.refresh_from_gateway(
                    self._provider,
                    api_key=self._api_key,
                    timeout=min(float(timeout), 30.0),
                )
            except CloudError as exc:
                logger.warning("cloud: model discovery failed: %s", exc)
            catalog.update(self._custom_configs)

        for mid in (strong_model, cheap_model):
            if catalog.resolve(mid) is None:
                raise ModelNotFoundError(
                    f"Model '{mid}' not found in model catalogue. "
                    f"Add it via the `model_configs` parameter, or construct with "
                    f"discover_models=True / call router.refresh_models() to pull "
                    f"live pricing from the gateway."
                )

        # Atomic pair swap: ``set_models`` replaces the tuple so concurrent
        # routing decisions always see a consistent (strong, cheap) pair.
        self._pair: Tuple[str, str] = (strong_model, cheap_model)
        self._resolved[strong_model] = catalog.resolve(strong_model)
        self._resolved[cheap_model] = catalog.resolve(cheap_model)

        # ── Transport ─────────────────────────────────────────────────────
        if injected is not None:
            self._client = injected
            self._client_style = detect_client_style(injected, hint=client_style)
        else:
            if self._provider.requires_api_key and not self._api_key:
                raise ConfigurationError(
                    f"No API key for provider '{self._provider.name}'. "
                    f"Pass api_key=... or set {self._provider.api_key_env or 'CLOUD_API_KEY'}."
                )
            self._client = create_client(
                self._provider,
                api_key=self._api_key,
                timeout=timeout,
                max_retries=max_retries,
                default_headers=default_headers,
            )
            self._client_style = OPENAI_CLIENT_STYLE

        # ── Sub-components ────────────────────────────────────────────────
        self._sessions    = SessionStateManager(
            default_model_id=strong_model,
            ttl_seconds=session_ttl_seconds,
        )
        self._counter     = TokenCounter()   # local-only: zero network I/O
        self._simulator   = CostSimulator()
        self._compaction  = CompactionDetector()
        self._estimator   = OutputEstimator()
        self._log         = log_decisions

        # ── Public surface ────────────────────────────────────────────────
        self.messages = _MessagesProxy(self)
        self.chat = _ChatProxy(self)

    # ── Public helpers ────────────────────────────────────────────────────────

    @property
    def strong_model(self) -> str:
        return self._pair[0]

    @property
    def cheap_model(self) -> str:
        return self._pair[1]

    @property
    def provider(self) -> str:
        """Name of the active provider preset (``"openrouter"``, ``"openai"`` …)."""
        return self._provider.name

    @property
    def base_url(self) -> str:
        """Base URL of the active gateway."""
        return self._provider.base_url

    @property
    def client(self) -> Any:
        """The underlying transport client (SDK client, HTTP client or injected object)."""
        return self._client

    @property
    def catalog(self) -> ModelCatalog:
        """The live :class:`cloud.catalog.ModelCatalog` used by this router."""
        return self._catalog

    def available_models(
        self,
        tier: Optional[ModelTier] = None,
        search: Optional[str] = None,
    ) -> List[ModelConfig]:
        """
        List catalogue models (cheapest input price first).

        Filter by ``tier`` (e.g. ``ModelTier.CHEAP``) and/or a
        case-insensitive substring in ``search``.
        """
        return self._catalog.list(tier=tier, search=search)

    def get_model(self, model_id: str) -> Optional[ModelConfig]:
        """Return the resolved :class:`ModelConfig` for *model_id*, or ``None``."""
        return self._model_config(model_id)

    def refresh_models(self, timeout: float = 10.0) -> int:
        """
        Fetch live model pricing from the gateway's ``/models`` endpoint and
        merge it into the catalogue.  Returns the number of models parsed.

        Explicit I/O operation: it is never called automatically on the
        routing path, so it cannot add latency to inference.  After a refresh,
        newly discovered models can be selected with :meth:`set_models`.
        """
        count = self._catalog.refresh_from_gateway(
            self._provider,
            api_key=self._api_key,
            timeout=timeout,
        )
        # Explicit model_configs always win over discovered prices.
        if self._custom_configs:
            self._catalog.update(self._custom_configs)
        self._resolved.clear()
        return count

    def set_models(
        self,
        strong_model: Optional[str] = None,
        cheap_model: Optional[str] = None,
    ) -> None:
        """
        Change the model pair used for subsequent ``model=AUTO`` calls.

        Raises :class:`ModelNotFoundError` if a model is not in the
        catalogue.  Existing sessions keep their history; the new pair is
        used from the next decision onwards.
        """
        current_strong, current_cheap = self._pair
        new_strong = strong_model if strong_model is not None else current_strong
        new_cheap = cheap_model if cheap_model is not None else current_cheap
        resolved = []
        for mid in (new_strong, new_cheap):
            cfg = self._catalog.resolve(mid)
            if cfg is None:
                raise ModelNotFoundError(
                    f"Model '{mid}' not found in model catalogue. "
                    f"Add it via the `model_configs` parameter or call router.refresh_models()."
                )
            resolved.append(cfg)
        self._resolved[new_strong] = resolved[0]
        self._resolved[new_cheap] = resolved[1]
        self._pair = (new_strong, new_cheap)

    def count_tokens(
        self,
        messages: Optional[Sequence[Any]] = None,
        system: Any = None,
        model: Optional[str] = None,
        **kwargs: Any,
    ) -> TokenCount:
        """
        Count tokens locally (tiktoken → regex fallback).  Never touches the
        network, so it is safe to call on every turn.
        """
        del kwargs
        msgs = list(messages or [])
        system_text = extract_system_text(system) if system is not None else None
        return TokenCount(input_tokens=self._counter.count_messages(msgs, system=system_text, model=model))

    def session_stats(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Return current stats for *session_id*, or ``None`` if unknown."""
        return self._sessions.stats(session_id)

    def all_session_stats(self) -> List[Dict[str, Any]]:
        """Snapshot stats for every live session."""
        return self._sessions.all_stats()

    def reset_session(self, session_id: str) -> None:
        """
        Manually signal a context compaction for *session_id*.

        Use this when your framework handles compaction itself and you
        want to give the router the "free switch" window.
        """
        self._sessions.mark_compaction(session_id)

    def delete_session(self, session_id: str) -> None:
        """Remove *session_id* from the in-process store."""
        self._sessions.delete(session_id)

    def break_even_ratio(self) -> float:
        """H/N ratio above which switching is no longer beneficial."""
        strong_id, cheap_id = self._pair
        return CostSimulator.break_even_history(
            self._model_config(strong_id),
            self._model_config(cheap_id),
        )

    def close(self) -> None:
        """Close the underlying transport client if it supports ``close()``."""
        closer = getattr(self._client, "close", None)
        if callable(closer):
            closer()

    def __enter__(self) -> "CloudRouter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.close()
        return False

    # ── Core routing ──────────────────────────────────────────────────────────

    def _route(self, **kwargs: Any) -> Any:
        """
        Main routing path for ``messages.create`` and
        ``chat.completions.create``.

        If ``model`` is not ``AUTO`` the call is forwarded verbatim with that
        model ID — the router stays out of the way.
        """
        session_id, model_hint, explicit_compaction, clean_kw = self._peel_cloud_params(kwargs)

        if model_hint != AUTO:
            return self._call_model(model_hint, clean_kw, stream=bool(clean_kw.get("stream")))

        if clean_kw.get("stream"):
            return self._route_stream_impl(session_id, clean_kw, explicit_compaction)

        decision, session = self._decide(session_id, clean_kw, explicit_compaction)
        self._maybe_log(decision)

        t0 = time.monotonic()
        response = self._call_model(decision.selected_model, clean_kw, stream=False)
        latency_ms = (time.monotonic() - t0) * 1_000

        # ── account for actual usage ──────────────────────────────────────
        in_tok, out_tok, cached_tok = extract_usage(response)
        if in_tok is None:
            in_tok = decision.new_tokens
        if out_tok is None:
            out_tok = decision.estimated_output_tokens

        cost = self._compute_cost(decision.selected_model, in_tok, out_tok, cached_tok)

        self._sessions.update_after_turn(
            session_id=session_id,
            new_history_tokens=session.history_tokens + in_tok + out_tok,
            model_used=decision.selected_model,
            cost_usd=cost,
        )

        cloud = self._audit_dict(
            decision,
            latency_ms=latency_ms,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cost=cost,
        )
        return wrap_response(response, cloud)

    def _route_stream(self, **kwargs: Any) -> Any:
        """Routing path for ``messages.stream`` (always streams)."""
        session_id, model_hint, explicit_compaction, clean_kw = self._peel_cloud_params(kwargs)

        if model_hint != AUTO:
            return self._call_model(model_hint, clean_kw, stream=True)

        return self._route_stream_impl(session_id, clean_kw, explicit_compaction)

    def _route_stream_impl(
        self,
        session_id: str,
        clean_kw: Dict[str, Any],
        explicit_compaction: bool,
    ) -> Any:
        request_kw = dict(clean_kw)
        request_kw.pop("stream", None)

        decision, session = self._decide(session_id, request_kw, explicit_compaction)
        self._maybe_log(decision)
        cloud = self._audit_dict(decision)

        # ── messages-style client: legacy stream semantics ────────────────
        if self._client_style == MESSAGES_CLIENT_STYLE:
            # Update with estimates immediately; the underlying stream object
            # is returned untouched for backwards compatibility.
            est_cost = self._compute_cost(
                decision.selected_model,
                decision.new_tokens,
                decision.estimated_output_tokens,
            )
            self._sessions.update_after_turn(
                session_id=session_id,
                new_history_tokens=(
                    session.history_tokens
                    + decision.new_tokens
                    + decision.estimated_output_tokens
                ),
                model_used=decision.selected_model,
                cost_usd=est_cost,
            )
            return self._client.messages.stream(model=decision.selected_model, **request_kw)

        # ── OpenAI-compatible stream: account with actual usage on completion ──
        request = build_openai_request(
            model=decision.selected_model, kwargs=request_kw, provider=self._provider
        )
        request = build_stream_request(request)
        t0 = time.monotonic()
        raw_stream = self._client.chat.completions.create(**request)

        def finalize(usage: Optional[Usage]) -> None:
            in_tok = usage.input_tokens if usage is not None and usage.input_tokens else decision.new_tokens
            out_tok = usage.output_tokens if usage is not None and usage.output_tokens else decision.estimated_output_tokens
            cached = usage.cached_input_tokens if usage is not None else None
            cost = self._compute_cost(decision.selected_model, in_tok, out_tok, cached)
            self._sessions.update_after_turn(
                session_id=session_id,
                new_history_tokens=session.history_tokens + in_tok + out_tok,
                model_used=decision.selected_model,
                cost_usd=cost,
            )
            cloud["latency_ms"] = round((time.monotonic() - t0) * 1_000, 1)
            cloud["actual_input_tokens"] = in_tok
            cloud["actual_output_tokens"] = out_tok
            cloud["actual_cost_usd"] = round(cost, 8)

        return CloudStream(
            raw_stream,
            finalize=finalize,
            cloud=cloud,
            model=decision.selected_model,
        )

    # ── Decision pipeline ─────────────────────────────────────────────────────

    def _decide(
        self,
        session_id: str,
        kwargs: Dict[str, Any],
        explicit_compaction: Optional[bool] = None,
    ) -> Tuple[RoutingDecision, Any]:
        """
        Run the full routing decision pipeline and return
        ``(RoutingDecision, SessionState)``.

        Pure Python, no I/O: session lookup, local token counting,
        compaction heuristic, output estimation and cost simulation.
        """
        kw = dict(kwargs)
        if explicit_compaction is None:
            explicit_compaction = bool(kw.pop("compaction", False))
        else:
            kw.pop("compaction", None)

        messages   = kw.get("messages", [])
        system     = kw.get("system")
        max_tokens = kw.get("max_tokens") or kw.get("max_completion_tokens") or 1_024

        session = self._sessions.get_or_create(session_id)

        # ── Token counting (local only) ──────────────────────────────────
        if session.turn_count == 0:
            # First turn: everything is "new", no cached history
            new_tokens = self._counter.count_messages(messages, system)
            history_tokens = 0
        else:
            new_tokens = self._counter.count_last_turn(messages)
            history_tokens = session.history_tokens

        # ── Compaction detection ──────────────────────────────────────────
        is_compaction = self._compaction.detect(
            messages,
            history_tokens,
            explicit_flag=explicit_compaction,
        )
        if is_compaction:
            self._sessions.mark_compaction(session_id)
            session = self._sessions.get_or_create(session_id)
            history_tokens = 0

        # ── Output estimation ─────────────────────────────────────────────
        est_output = self._estimator.estimate(
            messages=messages,
            max_tokens=max_tokens,
            system=system,
        )

        # ── Cost simulation ───────────────────────────────────────────────
        strong_id, cheap_id = self._pair
        decision = self._simulator.should_switch(
            strong=self._model_config(strong_id),
            cheap=self._model_config(cheap_id),
            history_tokens=history_tokens,
            new_tokens=new_tokens,
            estimated_output_tokens=est_output,
            is_compaction_point=session.is_compaction_point,
        )

        return decision, session

    # ── Utilities ─────────────────────────────────────────────────────────────

    @staticmethod
    def _peel_cloud_params(
        kwargs: Dict[str, Any],
    ) -> Tuple[str, str, bool, Dict[str, Any]]:
        """
        Extract Cloud-specific kwargs that must not be forwarded to the API.

        Returns ``(session_id, model_hint, compaction, clean_kwargs)``.
        """
        kw = dict(kwargs)
        session_id  = kw.pop("session_id", "default")
        model_hint  = kw.pop("model", AUTO)
        if model_hint is None:
            model_hint = AUTO
        compaction = bool(kw.pop("compaction", False))
        return session_id, model_hint, compaction, kw

    def _call_model(self, model: str, kwargs: Dict[str, Any], *, stream: bool) -> Any:
        """Perform the actual model call through the configured transport."""
        if self._client_style == MESSAGES_CLIENT_STYLE:
            call_kw = dict(kwargs)
            if stream:
                call_kw.pop("stream", None)
                return self._client.messages.stream(model=model, **call_kw)
            return self._client.messages.create(model=model, **call_kw)

        request = build_openai_request(model=model, kwargs=kwargs, provider=self._provider)
        if stream:
            request = build_stream_request(request)
        return self._client.chat.completions.create(**request)

    def _model_config(self, model_id: str) -> Optional[ModelConfig]:
        cfg = self._resolved.get(model_id)
        if cfg is None:
            cfg = self._catalog.resolve(model_id)
            if cfg is not None:
                self._resolved[model_id] = cfg
        return cfg

    def _compute_cost(
        self,
        model_id: str,
        input_tokens: int,
        output_tokens: int,
        cached_input_tokens: Optional[int] = None,
    ) -> float:
        cfg = self._model_config(model_id)
        if cfg is None:
            return 0.0
        return cfg.cost_usd(input_tokens, output_tokens, cached_input_tokens or 0)

    def _audit_dict(
        self,
        decision: RoutingDecision,
        *,
        latency_ms: Optional[float] = None,
        input_tokens: Optional[int] = None,
        output_tokens: Optional[int] = None,
        cost: Optional[float] = None,
    ) -> Dict[str, Any]:
        audit = decision.to_dict()
        audit["provider"] = self._provider.name
        if latency_ms is not None:
            audit["latency_ms"] = round(latency_ms, 1)
        if input_tokens is not None:
            audit["actual_input_tokens"] = input_tokens
        if output_tokens is not None:
            audit["actual_output_tokens"] = output_tokens
        if cost is not None:
            audit["actual_cost_usd"] = round(cost, 8)
        return audit

    def _maybe_log(self, decision: RoutingDecision) -> None:
        if self._log:
            logger.info("cloud: %s", decision.to_dict())
