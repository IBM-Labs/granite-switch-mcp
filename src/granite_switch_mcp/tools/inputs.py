# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Input coercion shared by the tools: conversation turns and documents."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any


class InputError(ValueError):
    """The tool input is invalid. The message names fields and IDs, never content."""


def coerce_conversation_context(raw: Any) -> list[dict[str, str]]:
    """Coerce a conversation argument into a list of ``{role, content}`` dicts.

    A JSON string is parsed first (models sometimes stringify arrays). Items
    without a role or content are dropped; anything else gives an empty list.
    """
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return []
    if not isinstance(raw, list):
        return []
    result: list[dict[str, str]] = []
    for msg in raw:
        if isinstance(msg, dict) and msg.get("role") and msg.get("content") is not None:
            result.append({"role": msg["role"], "content": msg["content"]})
    return result


def coerce_conversation(raw: Any) -> Any:
    """Normalize the ``conversation`` argument before validation.

    A string that holds a JSON list is parsed as a turn list; any other
    string is one user turn. A list goes through
    ``coerce_conversation_context``. Other values are returned unchanged
    for the model validation to reject.
    """
    if isinstance(raw, str):
        stripped = raw.strip()
        if stripped.startswith("["):
            return coerce_conversation_context(stripped)
        return [{"role": "user", "content": raw}]
    if isinstance(raw, list):
        return coerce_conversation_context(raw)
    return raw


def coerce_documents(raw: Any) -> Any:
    """Parse a ``documents`` argument given as a JSON string; other values pass through."""
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            raise InputError("documents must be a list (a JSON string that is not valid JSON was given)") from None
    return raw


def resolve_documents(items: Sequence[Any] | None) -> list[dict[str, str]] | None:
    """Turn validated document inputs into ``{doc_id, text}`` dicts, in input order.

    Each item is a ``DocumentRef`` (or dict) with text, kept as is and given
    the ID of its position when it has no doc_id, or a string, taken as
    document text with the ID of its position.

    Raises:
        InputError: An item has no text.
    """
    if items is None:
        return None
    out: list[dict[str, str]] = []
    for i, item in enumerate(items):
        if isinstance(item, str):
            out.append({"doc_id": str(i), "text": item})
            continue
        data = item.model_dump() if hasattr(item, "model_dump") else dict(item)
        doc_id, text = data.get("doc_id"), data.get("text")
        if text is None:
            raise InputError(f"documents[{i}] has no text; pass {{doc_id, text}} items or text strings")
        out.append({"doc_id": str(doc_id) if doc_id is not None else str(i), "text": text})
    return out
