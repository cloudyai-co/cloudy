"""
cloud/messages.py
─────────────────────────────────────────────────────────────────────────────
Message normalization for OpenAI-compatible Chat Completions APIs.

Cloud accepts both message dialects so existing agent code keeps working
while new code can use the OpenAI-native format:

  • OpenAI style
      {"role": "user", "content": "..."}
      {"role": "user", "content": [{"type": "text", ...}, {"type": "image_url", ...}]}
      {"role": "assistant", "content": "...", "tool_calls": [...]}
      {"role": "tool", "tool_call_id": "...", "content": "..."}

  • Messages style (Claude-style content blocks)
      {"role": "user", "content": [{"type": "text", "text": "..."}]}
      {"role": "assistant", "content": [{"type": "tool_use", "id": "...", "name": "...", "input": {...}}]}
      {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "...", "content": "..."}]}
      {"role": "user", "content": [{"type": "image", "source": {"type": "base64", ...}}]}

Everything is pure Python and allocation-light: normalization runs before each
call and does no I/O.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, Dict, List, Optional, Sequence

# ─────────────────────────────────────────────────────────────────────────────
# Text extraction
# ─────────────────────────────────────────────────────────────────────────────

def extract_text(content: Any) -> str:
    """
    Flatten message content of any supported shape to plain text.

    Handles strings, lists of text / tool_use / tool_result / image blocks
    (as dicts or SDK objects), and ``None``.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Mapping):
        return extract_text([content])
    if isinstance(content, (list, tuple)):
        parts: List[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
                continue
            if isinstance(block, Mapping):
                btype = block.get("type")
                if btype in (None, "text", "input_text", "output_text"):
                    parts.append(str(block.get("text", "")))
                elif btype == "tool_use":
                    args = json.dumps(block.get("input", {}), default=str, sort_keys=True)
                    parts.append(f"{block.get('name', '')} {args}".strip())
                elif btype == "tool_result":
                    parts.append(extract_text(block.get("content", "")))
                elif btype in ("image", "image_url"):
                    parts.append("[image]")
                elif "text" in block:
                    parts.append(str(block.get("text", "")))
            else:
                text = getattr(block, "text", None)
                parts.append(text if isinstance(text, str) else str(block))
        return " ".join(p for p in parts if p)
    return str(content)


def extract_system_text(system: Any) -> str:
    """Flatten a ``system`` argument (string or list of text blocks) to text."""
    if system is None:
        return ""
    if isinstance(system, str):
        return system
    return extract_text(system)


# ─────────────────────────────────────────────────────────────────────────────
# Block conversion
# ─────────────────────────────────────────────────────────────────────────────

def _image_block_to_openai_part(block: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """Convert a messages-style image block (or OpenAI part) to an OpenAI part."""
    if block.get("type") == "image_url":
        image_url = block.get("image_url")
        if isinstance(image_url, Mapping):
            return {"type": "image_url", "image_url": dict(image_url)}
        if isinstance(image_url, str):
            return {"type": "image_url", "image_url": {"url": image_url}}
        return None

    source = block.get("source")
    if isinstance(source, Mapping):
        stype = source.get("type")
        if stype == "base64":
            media_type = source.get("media_type", "image/png")
            data = source.get("data", "")
            return {
                "type": "image_url",
                "image_url": {"url": f"data:{media_type};base64,{data}"},
            }
        if stype == "url" and source.get("url"):
            return {"type": "image_url", "image_url": {"url": source["url"]}}
    url = block.get("url")
    if isinstance(url, str):
        return {"type": "image_url", "image_url": {"url": url}}
    return None


def _to_openai_tool_call(block: Mapping[str, Any], index: int) -> Dict[str, Any]:
    arguments = block.get("input", {})
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments, default=str)
    return {
        "id": str(block.get("id") or f"call_{index}"),
        "type": "function",
        "function": {
            "name": str(block.get("name", "")),
            "arguments": arguments,
        },
    }


def _as_mapping(message: Any) -> Mapping[str, Any]:
    if isinstance(message, Mapping):
        return message
    if hasattr(message, "model_dump"):
        dumped = message.model_dump()
        if isinstance(dumped, Mapping):
            return dumped
    raise TypeError(
        f"messages must contain dict-like items, got {type(message).__name__}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def normalize_messages(
    messages: Optional[Sequence[Any]],
    system: Any = None,
) -> List[Dict[str, Any]]:
    """
    Return a list of OpenAI Chat Completions messages.

    * ``system`` (string or list of text blocks) is prepended as a
      ``{"role": "system"}`` message unless it is empty.
    * Messages-style content blocks are converted to text / image parts,
      ``tool_calls`` and ``role: "tool"`` messages.
    * The input is never mutated.
    """
    out: List[Dict[str, Any]] = []

    system_text = extract_system_text(system)
    if system_text:
        out.append({"role": "system", "content": system_text})

    for raw_msg in messages or []:
        msg = _as_mapping(raw_msg)
        role = msg.get("role", "user")
        content = msg.get("content", "")
        tool_calls: List[Dict[str, Any]] = [dict(tc) for tc in (msg.get("tool_calls") or [])]

        # ── plain string (or missing) content → pass through ───────────────
        if content is None or isinstance(content, str):
            entry = dict(msg)
            if tool_calls:
                entry["tool_calls"] = tool_calls
            out.append(entry)
            continue

        if not isinstance(content, (list, tuple)):
            entry = dict(msg)
            entry["content"] = content
            out.append(entry)
            continue

        # ── block list → normalize ─────────────────────────────────────────
        text_parts: List[str] = []
        media_parts: List[Dict[str, Any]] = []
        tool_messages: List[Dict[str, Any]] = []

        for block in content:
            if isinstance(block, str):
                text_parts.append(block)
                continue
            if not isinstance(block, Mapping):
                text = getattr(block, "text", None)
                if isinstance(text, str):
                    text_parts.append(text)
                continue

            btype = block.get("type")
            if btype in (None, "text", "input_text", "output_text"):
                text_parts.append(str(block.get("text", "")))
            elif btype in ("image", "image_url"):
                part = _image_block_to_openai_part(block)
                if part is not None:
                    media_parts.append(part)
            elif btype == "tool_use":
                tool_calls.append(_to_openai_tool_call(block, len(tool_calls)))
            elif btype == "tool_result":
                tool_messages.append({
                    "role": "tool",
                    "tool_call_id": str(
                        block.get("tool_use_id", block.get("tool_call_id", ""))
                    ),
                    "content": extract_text(block.get("content", "")),
                })
            elif "text" in block:
                text_parts.append(str(block.get("text", "")))

        # Tool results answer the previous assistant turn → emit them first.
        out.extend(tool_messages)

        text = "".join(text_parts)
        base = {k: v for k, v in msg.items() if k != "content"}

        if media_parts:
            parts: List[Dict[str, Any]] = []
            if text:
                parts.append({"type": "text", "text": text})
            parts.extend(media_parts)
            entry = dict(base)
            entry["role"] = role
            entry["content"] = parts
            if tool_calls:
                entry["tool_calls"] = tool_calls
            out.append(entry)
        elif role == "assistant" and tool_calls:
            entry = dict(base)
            entry["role"] = role
            entry["content"] = text or None
            entry["tool_calls"] = tool_calls
            out.append(entry)
        elif text:
            entry = dict(base)
            entry["role"] = role
            entry["content"] = text
            if tool_calls:
                entry["tool_calls"] = tool_calls
            out.append(entry)
        elif tool_calls:
            entry = dict(base)
            entry["role"] = role
            entry["content"] = ""
            entry["tool_calls"] = tool_calls
            out.append(entry)
        # else: the message only carried tool_results, already emitted above

    return out
