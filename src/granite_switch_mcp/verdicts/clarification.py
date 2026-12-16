# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Query clarification verdict: normalization and summary."""

from __future__ import annotations

from typing import Any

from .display import DisplayTag, Summary

CLEAR_SENTINEL = "CLEAR"


def normalize_clarification_output(payload: Any) -> dict[str, Any]:
    """Extract the ambiguity signal from a processed adapter output.

    The processed output is a dict with one key, ``clarification``: the
    string "CLEAR" when the query is not ambiguous, otherwise a clarifying
    question to ask the user. Any other shape gives ``is_ambiguous`` None,
    and the payload is kept in ``raw_response``.
    """
    if isinstance(payload, dict):
        clarification = payload.get("clarification")
        if isinstance(clarification, str):
            is_ambiguous = clarification.strip().upper() != CLEAR_SENTINEL
            return {
                "is_ambiguous": is_ambiguous,
                "clarifying_question": clarification if is_ambiguous else None,
                "raw_response": payload,
            }
    return {"is_ambiguous": None, "clarifying_question": None, "raw_response": payload}


def clarification_verdict(query: str, num_documents: int | None, payload: Any) -> dict[str, Any]:
    """Build the clarification verdict dict.

    ``num_documents`` is None for the check without documents, in which case
    the key is omitted.
    """
    verdict: dict[str, Any] = {"query": query}
    if num_documents is not None:
        verdict["num_documents"] = num_documents
    verdict.update(normalize_clarification_output(payload))
    return verdict


def describe_clarification(verdict: dict[str, Any]) -> Summary:
    """Return a "clear" tag, or an "AMBIGUOUS" tag and the clarifying question."""
    is_ambiguous = verdict.get("is_ambiguous")
    if is_ambiguous is None:
        return None
    if not is_ambiguous:
        return [DisplayTag(text="clear", tone="positive")]
    question = verdict.get("clarifying_question", "")
    return [DisplayTag(text="AMBIGUOUS", tone="warning"), str(question)]
