"""
cloud/responses.py
─────────────────────────────────────────────────────────────────────────────
Provider-neutral response objects.

Gateways speak different response shapes:
  • OpenAI-compatible: ``response.choices[0].message.content`` and
    ``response.usage.prompt_tokens / completion_tokens``
  • Messages-style clients: ``response.content[0].text`` and
    ``response.usage.input_tokens / output_tokens``

:class:`CloudResponse` exposes **both** interfaces over whichever raw response
was returned, so existing ``response.content[0].text`` code keeps working while
OpenAI-native code can use ``response.choices[0].message.content``.  The raw
object always remains available as ``response.raw`` and unknown attributes are
forwarded to it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple

from .messages import extract_text

# ─────────────────────────────────────────────────────────────────────────────
# Attribute access helpers (work with both pydantic objects and plain dicts)
# ─────────────────────────────────────────────────────────────────────────────

def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    try:
        return getattr(obj, key)
    except AttributeError:
        return default


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


class _AttrDict(dict):
    """``dict`` with attribute access so dict-transport responses support
    ``response.choices[0].message.content`` as well as ``[...]`` lookups."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


def _attrify(value: Any) -> Any:
    if isinstance(value, Mapping) and not isinstance(value, _AttrDict):
        return _AttrDict({k: _attrify(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_attrify(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_attrify(v) for v in value)
    return value


# ─────────────────────────────────────────────────────────────────────────────
# Normalized building blocks
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Usage:
    """Token usage in both naming conventions."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cached_input_tokens: Optional[int] = None

    @property
    def prompt_tokens(self) -> int:
        return self.input_tokens

    @property
    def completion_tokens(self) -> int:
        return self.output_tokens

    @property
    def cache_read_input_tokens(self) -> int:
        return self.cached_input_tokens or 0


@dataclass
class TextBlock:
    """Minimal stand-in for a messages-style text content block."""

    type: str = "text"
    text: str = ""


@dataclass
class ToolUseBlock:
    """Minimal stand-in for a messages-style tool-use content block."""

    type: str = "tool_use"
    id: str = ""
    name: str = ""
    input: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TokenCount:
    """Result of ``router.count_tokens()`` / ``router.messages.count_tokens()``."""

    input_tokens: int = 0


# ─────────────────────────────────────────────────────────────────────────────
# Extraction helpers
# ─────────────────────────────────────────────────────────────────────────────

def extract_usage(
    raw: Any,
) -> Tuple[Optional[int], Optional[int], Optional[int]]:
    """
    Return ``(input_tokens, output_tokens, cached_input_tokens)`` from *raw*.

    Accepts OpenAI-style (``prompt_tokens`` / ``completion_tokens`` /
    ``prompt_tokens_details.cached_tokens``) and messages-style
    (``input_tokens`` / ``output_tokens``) usage objects.  Missing values are
    returned as ``None`` so callers can fall back to estimates.
    """
    usage = _get(raw, "usage")
    if usage is None:
        return None, None, None

    raw_in = _get(usage, "input_tokens")
    raw_out = _get(usage, "output_tokens")
    prompt = _get(usage, "prompt_tokens")
    completion = _get(usage, "completion_tokens")

    input_tokens = raw_in if _is_int(raw_in) else (prompt if _is_int(prompt) else None)
    output_tokens = raw_out if _is_int(raw_out) else (completion if _is_int(completion) else None)

    cached: Optional[int] = None
    details = _get(usage, "prompt_tokens_details")
    if details is not None:
        c = _get(details, "cached_tokens")
        if _is_int(c):
            cached = c
    if cached is None:
        c = _get(usage, "cached_tokens")
        if _is_int(c):
            cached = c

    return input_tokens, output_tokens, cached


def build_usage(raw: Any) -> Usage:
    """Build a :class:`Usage` from a raw response (or chunk)."""
    input_tokens, output_tokens, cached = extract_usage(raw)
    if input_tokens is None and output_tokens is None and cached is None:
        return Usage()
    inp = input_tokens or 0
    out = output_tokens or 0
    total = _get(_get(raw, "usage"), "total_tokens")
    if not _is_int(total) or total <= 0:
        total = inp + out
    return Usage(
        input_tokens=inp,
        output_tokens=out,
        total_tokens=total,
        cached_input_tokens=cached,
    )


def extract_text_from_response(raw: Any) -> str:
    """Extract the assistant text from an OpenAI-style or messages-style response."""
    choices = _get(raw, "choices")
    if isinstance(choices, (list, tuple)) and choices:
        first = choices[0]
        message = _get(first, "message")
        content = _get(message, "content") if message is not None else None
        if content is None:
            content = _get(first, "text")
        return extract_text(content)
    return extract_text(_get(raw, "content"))


def extract_tool_calls(raw: Any) -> List[Dict[str, Any]]:
    """Extract OpenAI-style tool calls from a response as plain dicts."""
    choices = _get(raw, "choices")
    if not isinstance(choices, (list, tuple)) or not choices:
        return []
    message = _get(choices[0], "message")
    calls = _get(message, "tool_calls")
    if not isinstance(calls, (list, tuple)):
        return []
    out: List[Dict[str, Any]] = []
    for call in calls:
        function = _get(call, "function")
        name = _get(function, "name")
        if not isinstance(name, str):
            continue
        arguments = _get(function, "arguments")
        parsed: Dict[str, Any] = {}
        if isinstance(arguments, str) and arguments:
            try:
                loaded = json.loads(arguments)
                parsed = loaded if isinstance(loaded, dict) else {"value": loaded}
            except (TypeError, ValueError):
                parsed = {"_raw": arguments}
        elif isinstance(arguments, Mapping):
            parsed = dict(arguments)
        call_id = _get(call, "id")
        out.append({
            "id": call_id if isinstance(call_id, str) else f"call_{len(out)}",
            "name": name,
            "input": parsed,
        })
    return out


def extract_delta_text(chunk: Any) -> str:
    """Extract the text increment from one streaming chunk."""
    choices = _get(chunk, "choices")
    if isinstance(choices, (list, tuple)) and choices:
        first = choices[0]
        delta = _get(first, "delta")
        content = _get(delta, "content") if delta is not None else None
        if isinstance(content, str):
            return content
        text = _get(first, "text")
        if isinstance(text, str):
            return text
    delta = _get(chunk, "delta")
    text = _get(delta, "text") if delta is not None else None
    if isinstance(text, str):
        return text
    return ""


# ─────────────────────────────────────────────────────────────────────────────
# CloudResponse
# ─────────────────────────────────────────────────────────────────────────────

class CloudResponse:
    """
    Unified view over any provider response.

    Exposes the messages-style API (``.content[0].text``,
    ``.usage.input_tokens``, ``.stop_reason``) and the OpenAI-compatible API
    (``.choices[0].message.content``, ``.usage.prompt_tokens``,
    ``.finish_reason``), plus the routing audit dict as ``._cloud``.
    """

    def __init__(self, raw: Any, cloud: Optional[Dict[str, Any]] = None) -> None:
        self._raw = raw
        self._cloud: Dict[str, Any] = cloud if cloud is not None else {}

    @property
    def raw(self) -> Any:
        """The untouched response object returned by the gateway / client."""
        return self._raw

    @property
    def content(self) -> List[Any]:
        """Content blocks (messages-style access)."""
        raw = self._raw
        choices = _get(raw, "choices")
        if isinstance(choices, (list, tuple)) and choices:
            blocks: List[Any] = []
            text = extract_text_from_response(raw)
            if text:
                blocks.append(TextBlock(text=text))
            for call in extract_tool_calls(raw):
                blocks.append(ToolUseBlock(
                    id=call["id"], name=call["name"], input=call["input"],
                ))
            return blocks

        raw_content = _get(raw, "content")
        if isinstance(raw_content, list):
            return raw_content
        if raw_content is None:
            return []
        text = extract_text(raw_content)
        return [TextBlock(text=text)] if text else []

    @property
    def usage(self) -> Usage:
        return build_usage(self._raw)

    @property
    def choices(self) -> List[Any]:
        """OpenAI-native choices (synthesized for messages-style responses)."""
        choices = _get(self._raw, "choices")
        if isinstance(choices, (list, tuple)) and choices:
            return _attrify(list(choices))
        return [SimpleNamespace(
            index=0,
            message=SimpleNamespace(role="assistant", content=self.text),
            finish_reason=self.finish_reason,
        )]

    @property
    def text(self) -> str:
        return extract_text_from_response(self._raw)

    @property
    def role(self) -> str:
        return "assistant"

    @property
    def finish_reason(self) -> Optional[str]:
        choices = _get(self._raw, "choices")
        if isinstance(choices, (list, tuple)) and choices:
            reason = _get(choices[0], "finish_reason")
            if isinstance(reason, str):
                return reason
        return None

    @property
    def stop_reason(self) -> Optional[str]:
        reason = _get(self._raw, "stop_reason")
        if isinstance(reason, str):
            return reason
        return self.finish_reason

    @property
    def model(self) -> Optional[str]:
        model = _get(self._raw, "model")
        return model if isinstance(model, str) else None

    @property
    def id(self) -> Optional[str]:
        rid = _get(self._raw, "id")
        return rid if isinstance(rid, str) else None

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._raw, name)

    def __repr__(self) -> str:
        return f"CloudResponse(model={self.model!r}, text={self.text[:40]!r})"


# ─────────────────────────────────────────────────────────────────────────────
# CloudStream
# ─────────────────────────────────────────────────────────────────────────────

class CloudStream:
    """
    Wrapper around an OpenAI-compatible streaming response.

    Iterating yields the raw chunks (OpenAI ``ChatCompletionChunk`` objects or
    dicts).  ``text_stream`` yields only text deltas.  ``get_final_message()``
    consumes the stream and returns an assembled :class:`CloudResponse`.

    When the stream finishes (exhausted, closed or a context manager exits)
    the router's finalize callback updates session state and the audit dict
    with the actual usage reported by the gateway (or estimates if absent).
    """

    def __init__(
        self,
        raw_stream: Any,
        *,
        finalize: Any = None,
        cloud: Optional[Dict[str, Any]] = None,
        model: str = "",
    ) -> None:
        self._raw = raw_stream
        self._finalize_cb = finalize
        self._cloud: Dict[str, Any] = cloud if cloud is not None else {}
        self._model = model
        self._finished = False
        self._closed = False
        self._text_parts: List[str] = []
        self._usage: Optional[Usage] = None

    @property
    def raw(self) -> Any:
        return self._raw

    # ── iteration ──────────────────────────────────────────────────────────
    def __iter__(self) -> Iterator[Any]:
        try:
            for chunk in self._raw:
                self._observe(chunk)
                yield chunk
        finally:
            self._finish()

    def _observe(self, chunk: Any) -> None:
        text = extract_delta_text(chunk)
        if text:
            self._text_parts.append(text)
        input_tokens, output_tokens, cached = extract_usage(chunk)
        if input_tokens is not None or output_tokens is not None:
            inp = input_tokens or 0
            out = output_tokens or 0
            self._usage = Usage(
                input_tokens=inp,
                output_tokens=out,
                total_tokens=inp + out,
                cached_input_tokens=cached,
            )

    def _finish(self) -> None:
        if self._finished:
            return
        self._finished = True
        if self._finalize_cb is not None:
            self._finalize_cb(self._usage)

    @property
    def text_stream(self) -> Iterator[str]:
        """Yield only the text deltas from the stream."""
        for chunk in self:
            text = extract_delta_text(chunk)
            if text:
                yield text

    def get_final_message(self) -> CloudResponse:
        """Consume the stream and return the assembled response."""
        for _ in self:
            pass
        self._finish()
        raw: Dict[str, Any] = {
            "id": f"cloud-stream-{id(self):x}",
            "object": "chat.completion",
            "model": self._model,
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "".join(self._text_parts),
                },
                "finish_reason": "stop",
            }],
        }
        if self._usage is not None:
            raw["usage"] = {
                "prompt_tokens": self._usage.input_tokens,
                "completion_tokens": self._usage.output_tokens,
                "total_tokens": self._usage.total_tokens,
            }
        return CloudResponse(raw, self._cloud)

    # ── lifecycle ──────────────────────────────────────────────────────────
    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            closer = getattr(self._raw, "close", None)
            if callable(closer):
                closer()
        except Exception:   # pragma: no cover - best effort cleanup
            pass
        self._finish()

    def __enter__(self) -> "CloudStream":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self.close()
        return False


def wrap_response(raw: Any, cloud: Optional[Dict[str, Any]] = None) -> CloudResponse:
    """Wrap *raw* in a :class:`CloudResponse` (idempotent)."""
    if isinstance(raw, CloudResponse):
        if cloud is not None:
            raw._cloud = cloud
        return raw
    return CloudResponse(raw, cloud)
