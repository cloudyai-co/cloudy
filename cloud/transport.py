"""
cloud/transport.py
─────────────────────────────────────────────────────────────────────────────
Transport layer: turns Cloud requests into OpenAI-compatible Chat
Completions calls, over whichever client is available.

Two client styles are supported:

  • ``"openai"``   — anything exposing ``client.chat.completions.create(...)``:
    the official ``openai`` SDK, :class:`HttpChatClient` (standard-library
    fallback), or your own test double.
  • ``"messages"`` — anything exposing ``client.messages.create(...)`` /
    ``client.messages.stream(...)`` (legacy / custom clients).

When no client is injected, :func:`create_client` builds an ``openai.OpenAI``
client if the ``openai`` package is installed and otherwise falls back to
:class:`HttpChatClient` so the router still works with zero dependencies.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import unittest.mock
from collections.abc import Mapping
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from typing import Any, Dict, Iterator, Optional, Tuple
from urllib.parse import urlparse

from .exceptions import ConfigurationError, ProviderError
from .messages import normalize_messages
from .providers import ProviderConfig

logger = logging.getLogger("cloud")

OPENAI_CLIENT_STYLE = "openai"
MESSAGES_CLIENT_STYLE = "messages"
CLIENT_STYLES = (OPENAI_CLIENT_STYLE, MESSAGES_CLIENT_STYLE)

#: Parameters accepted by OpenAI-compatible ``chat.completions.create``.
#: Anything else in the caller's kwargs is forwarded through ``extra_body``
#: (gateway-specific options such as OpenRouter's ``provider``, ``models``,
#: ``transforms`` or ``reasoning``).
OPENAI_REQUEST_PARAMS = frozenset({
    "audio",
    "frequency_penalty",
    "function_call",
    "functions",
    "logit_bias",
    "logprobs",
    "max_completion_tokens",
    "max_tokens",
    "metadata",
    "modalities",
    "moderation",
    "n",
    "parallel_tool_calls",
    "prediction",
    "presence_penalty",
    "prompt_cache_key",
    "prompt_cache_options",
    "prompt_cache_retention",
    "reasoning_effort",
    "response_format",
    "safety_identifier",
    "seed",
    "service_tier",
    "stop",
    "store",
    "stream",
    "stream_options",
    "temperature",
    "tool_choice",
    "tools",
    "top_logprobs",
    "top_p",
    "user",
    "verbosity",
    "web_search_options",
    # SDK request options
    "extra_headers",
    "extra_query",
    "extra_body",
    "timeout",
})


# ─────────────────────────────────────────────────────────────────────────────
# Request building
# ─────────────────────────────────────────────────────────────────────────────

def build_openai_request(
    model: str,
    kwargs: Dict[str, Any],
    provider: Optional[ProviderConfig] = None,
) -> Dict[str, Any]:
    """
    Convert Cloud / messages-style keyword arguments into an OpenAI-compatible
    ``chat.completions.create`` request body.

    * ``system`` is prepended as a system message.
    * ``messages`` are normalized with :func:`cloud.messages.normalize_messages`.
    * ``max_tokens`` is mapped to the provider's preferred parameter
      (``max_tokens`` on OpenRouter & most gateways, ``max_completion_tokens``
      on OpenAI).
    * ``stop_sequences`` is mapped to ``stop``.
    * Unknown top-level kwargs are forwarded via ``extra_body`` so
      gateway-specific options (OpenRouter ``provider``, ``transforms``,
      ``reasoning``, ``usage``, ...) still work.
    """
    kw = dict(kwargs)
    kw.pop("compaction", None)

    system = kw.pop("system", None)
    messages = kw.pop("messages", None)
    body: Dict[str, Any] = {
        "model": model,
        "messages": normalize_messages(messages, system),
    }

    max_tokens = kw.pop("max_tokens", None)
    max_completion = kw.pop("max_completion_tokens", None)
    if max_completion is not None:
        body["max_completion_tokens"] = max_completion
    elif max_tokens is not None:
        param = provider.max_tokens_param if provider is not None else "max_tokens"
        body[param] = max_tokens

    if "stop_sequences" in kw and "stop" not in kw:
        kw["stop"] = kw.pop("stop_sequences")

    extra_body: Dict[str, Any] = {}
    explicit_extra = kw.pop("extra_body", None)
    for key, value in kw.items():
        if value is None:
            continue
        if key in OPENAI_REQUEST_PARAMS:
            body[key] = value
        else:
            extra_body[key] = value
    if isinstance(explicit_extra, Mapping):
        extra_body.update(explicit_extra)
    if extra_body:
        body["extra_body"] = extra_body

    return body


def build_stream_request(body: Dict[str, Any]) -> Dict[str, Any]:
    """Return a copy of *body* with streaming enabled and usage requested."""
    out = dict(body)
    out["stream"] = True
    if "stream_options" not in out:
        out["stream_options"] = {"include_usage": True}
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Client detection
# ─────────────────────────────────────────────────────────────────────────────

def _detect_mock_style(mock: Any) -> str:
    """Best-effort style detection for ``unittest.mock`` test doubles."""
    children = getattr(mock, "_mock_children", {}) or {}

    def _is_configured(create: Any) -> bool:
        if create is None:
            return False
        return_value = getattr(create, "_mock_return_value", unittest.mock.DEFAULT)
        side_effect = getattr(create, "side_effect", None)
        return return_value is not unittest.mock.DEFAULT or side_effect is not None

    chat = children.get("chat")
    if chat is not None:
        completions = (getattr(chat, "_mock_children", {}) or {}).get("completions")
        if completions is not None:
            create = (getattr(completions, "_mock_children", {}) or {}).get("create")
            if _is_configured(create):
                return OPENAI_CLIENT_STYLE

    messages = children.get("messages")
    if messages is not None:
        create = (getattr(messages, "_mock_children", {}) or {}).get("create")
        if _is_configured(create):
            return MESSAGES_CLIENT_STYLE
        stream = (getattr(messages, "_mock_children", {}) or {}).get("stream")
        if _is_configured(stream):
            return MESSAGES_CLIENT_STYLE

    spec = getattr(mock, "_spec_class", None)
    if spec is not None:
        module = getattr(spec, "__module__", "")
        if module.split(".")[0] == "openai":
            return OPENAI_CLIENT_STYLE

    # Default for bare / legacy mocks: treat as messages-style so the
    # historical ``client.messages.create`` test doubles keep working.
    return MESSAGES_CLIENT_STYLE


def detect_client_style(client: Any, hint: Optional[str] = None) -> str:
    """
    Return ``"openai"`` or ``"messages"`` describing how to call *client*.

    ``hint`` (the ``client_style=`` argument of ``CloudRouter``) overrides
    detection.  ``unittest.mock`` objects are inspected non-intrusively so
    existing MagicMock-based test suites keep working.
    """
    if hint:
        if hint not in CLIENT_STYLES:
            raise ConfigurationError(
                f"Unknown client_style '{hint}'. Expected one of: {', '.join(CLIENT_STYLES)}."
            )
        return hint

    if isinstance(client, unittest.mock.NonCallableMock):
        return _detect_mock_style(client)

    chat = getattr(client, "chat", None)
    completions = getattr(chat, "completions", None) if chat is not None else None
    if completions is not None and callable(getattr(completions, "create", None)):
        return OPENAI_CLIENT_STYLE

    messages = getattr(client, "messages", None)
    if messages is not None and callable(getattr(messages, "create", None)):
        return MESSAGES_CLIENT_STYLE

    raise ConfigurationError(
        "client must expose either 'chat.completions.create' (OpenAI-compatible) "
        "or 'messages.create'. Pass an openai.OpenAI-compatible client, or omit "
        "client= and let CloudRouter build one from the provider settings."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Standard-library OpenAI-compatible HTTP client
# ─────────────────────────────────────────────────────────────────────────────

class _HttpCompletions:
    def __init__(self, client: "HttpChatClient") -> None:
        self._client = client

    def create(self, **kwargs: Any) -> Any:
        return self._client._chat_completions(kwargs)


class _HttpChat:
    def __init__(self, client: "HttpChatClient") -> None:
        self.completions = _HttpCompletions(client)


class HttpChatClient:
    """
    Minimal OpenAI-compatible Chat Completions client using only the Python
    standard library.

    Used automatically when the ``openai`` package is not installed, or
    explicitly whenever you want a dependency-free transport.  Supports
    non-streaming calls, Server-Sent-Events streaming, per-thread keep-alive
    connections and retries on transient errors.

    Usage::

        client = HttpChatClient(
            base_url="https://openrouter.ai/api/v1",
            api_key="sk-or-...",
        )
        router = CloudRouter(
            strong_model="openai/gpt-6.3-astra",
            cheap_model="google/gemini-3.8-flash",
            client=client,
        )
    """

    RETRY_STATUSES = frozenset({408, 409, 425, 429, 500, 502, 503, 504})

    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        default_headers: Optional[Dict[str, str]] = None,
        timeout: float = 600.0,
        max_retries: int = 2,
    ) -> None:
        if not base_url:
            raise ConfigurationError("HttpChatClient requires a base_url.")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or ""
        self.default_headers = dict(default_headers or {})
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self.chat = _HttpChat(self)
        self._local = threading.local()

    # ── public surface ────────────────────────────────────────────────────
    def close(self) -> None:
        """Close the calling thread's keep-alive connection."""
        self._drop_connection()

    # ── internals ──────────────────────────────────────────────────────────
    def _headers(self, extra: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
        headers: Dict[str, str] = {
            "Accept": "application/json",
            "User-Agent": "cloud-router",
        }
        headers.update(self.default_headers)
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            headers.update({str(k): str(v) for k, v in extra.items()})
        return headers

    def _connection(self) -> Tuple[Any, str]:
        parsed = urlparse(self.base_url)
        origin = (parsed.scheme, parsed.hostname, parsed.port)
        conn = getattr(self._local, "conn", None)
        if conn is not None and getattr(self._local, "origin", None) != origin:
            self._drop_connection()
            conn = None
        if conn is None:
            if parsed.scheme == "https":
                conn = HTTPSConnection(parsed.hostname, parsed.port or 443, timeout=self.timeout)
            else:
                conn = HTTPConnection(parsed.hostname, parsed.port or 80, timeout=self.timeout)
            self._local.conn = conn
            self._local.origin = origin
        return conn, parsed.path.rstrip("/")

    def _drop_connection(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:   # pragma: no cover - best effort
                pass
        self._local.conn = None
        self._local.origin = None

    @staticmethod
    def _sleep(attempt: int) -> None:   # pragma: no cover - timing only
        time.sleep(min(0.25 * (2 ** attempt), 2.0))

    @staticmethod
    def _build_error(status: int, data: bytes) -> ProviderError:
        body = data.decode("utf-8", errors="replace") if isinstance(data, (bytes, bytearray)) else str(data)
        message = body[:500]
        try:
            parsed = json.loads(body)
        except (TypeError, ValueError):
            parsed = None
        if isinstance(parsed, Mapping):
            err = parsed.get("error")
            if isinstance(err, Mapping) and err.get("message"):
                message = str(err["message"])
            elif isinstance(err, str):
                message = err
            elif parsed.get("message"):
                message = str(parsed["message"])
        return ProviderError(
            f"Gateway returned HTTP {status}: {message}",
            status_code=status,
            body=body,
        )

    def _send(
        self,
        path: str,
        body: bytes,
        extra_headers: Optional[Mapping[str, str]],
        timeout: float,
        accept: str = "application/json",
    ) -> Any:
        conn, prefix = self._connection()
        conn.timeout = timeout
        headers = self._headers(extra_headers)
        headers["Content-Type"] = "application/json"
        headers["Accept"] = accept
        conn.request("POST", prefix + path, body=body, headers=headers)
        response = conn.getresponse()
        return response

    def _chat_completions(self, kwargs: Dict[str, Any]) -> Any:
        payload = dict(kwargs)
        extra_body = payload.pop("extra_body", None)
        if isinstance(extra_body, Mapping):
            payload.update(extra_body)
        extra_headers = payload.pop("extra_headers", None) or {}
        timeout = float(payload.pop("timeout", None) or self.timeout)
        payload.pop("extra_query", None)
        if payload.get("stream"):
            return self._stream_request(payload, extra_headers, timeout)
        return self._json_request(payload, extra_headers, timeout)

    def _json_request(
        self,
        payload: Dict[str, Any],
        extra_headers: Optional[Mapping[str, str]],
        timeout: float,
    ) -> Any:
        body = json.dumps(payload, default=str).encode("utf-8")
        attempt = 0
        while True:
            try:
                response = self._send("/chat/completions", body, extra_headers, timeout)
                data = response.read()
                if response.will_close:
                    self._drop_connection()
                if 200 <= response.status < 300:
                    if not data:
                        return {}
                    try:
                        return json.loads(data.decode("utf-8"))
                    except ValueError as exc:
                        raise ProviderError(
                            f"Gateway returned invalid JSON: {data[:200]!r}",
                            status_code=response.status,
                        ) from exc
                if response.status in self.RETRY_STATUSES and attempt < self.max_retries:
                    self._sleep(attempt)
                    attempt += 1
                    continue
                raise self._build_error(response.status, data)
            except ProviderError:
                raise
            except (HTTPException, OSError) as exc:
                self._drop_connection()
                if attempt >= self.max_retries:
                    raise ProviderError(
                        f"Request to {self.base_url} failed: {exc}"
                    ) from exc
                self._sleep(attempt)
                attempt += 1

    def _stream_request(
        self,
        payload: Dict[str, Any],
        extra_headers: Optional[Mapping[str, str]],
        timeout: float,
    ) -> Iterator[Dict[str, Any]]:
        body = json.dumps(payload, default=str).encode("utf-8")
        try:
            response = self._send(
                "/chat/completions",
                body,
                extra_headers,
                timeout,
                accept="text/event-stream",
            )
        except (HTTPException, OSError) as exc:
            self._drop_connection()
            raise ProviderError(f"Request to {self.base_url} failed: {exc}") from exc

        if not (200 <= response.status < 300):
            data = response.read()
            self._drop_connection()
            raise self._build_error(response.status, data)

        return self._iter_sse(response)

    def _iter_sse(self, response: Any) -> Iterator[Dict[str, Any]]:
        try:
            while True:
                raw_line = response.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data:
                    continue
                if data == "[DONE]":
                    break
                try:
                    yield json.loads(data)
                except ValueError:
                    continue
        finally:
            try:
                response.close()
            except Exception:   # pragma: no cover - best effort
                pass
            # A stream can leave unread bytes on the socket; do not reuse it.
            self._drop_connection()


# ─────────────────────────────────────────────────────────────────────────────
# Client factory
# ─────────────────────────────────────────────────────────────────────────────

def create_client(
    provider: ProviderConfig,
    api_key: str = "",
    timeout: float = 600.0,
    max_retries: int = 2,
    default_headers: Optional[Dict[str, str]] = None,
) -> Any:
    """
    Build the default transport for *provider*.

    Uses ``openai.OpenAI`` when the ``openai`` package is installed (robust
    HTTP pooling, retries and streaming) and falls back to
    :class:`HttpChatClient` otherwise.
    """
    headers = dict(provider.default_headers)
    if default_headers:
        headers.update(default_headers)

    try:
        import openai  # type: ignore[import-not-found]
    except ImportError:
        openai = None   # type: ignore[assignment]

    if openai is not None:
        try:
            return openai.OpenAI(
                api_key=api_key or "not-needed",
                base_url=provider.base_url,
                default_headers=headers or None,
                timeout=timeout,
                max_retries=max_retries,
            )
        except TypeError:   # pragma: no cover - very old openai versions
            return openai.OpenAI(
                api_key=api_key or "not-needed",
                base_url=provider.base_url,
            )

    return HttpChatClient(
        base_url=provider.base_url,
        api_key=api_key,
        default_headers=headers,
        timeout=timeout,
        max_retries=max_retries,
    )
