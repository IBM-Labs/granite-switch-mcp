# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Answerability verdict: normalization and summary."""

from __future__ import annotations

from typing import Any

from .display import DisplayTag, Summary

# The adapter returns {"answerability": "answerable"} when the query is
# answerable from the documents. The comparison ignores case and surrounding
# whitespace.
ANSWERABLE_SENTINEL = "answerable"


def normalize_answerability_output(payload: Any) -> dict[str, Any]:
    """Extract the answerability signal from a processed adapter output.

    The processed output is a dict with one key, ``answerability``, whose
    value is "answerable" or "unanswerable". Any other shape gives
    ``is_answerable`` None, and the payload is kept in ``raw_response``.
    """
    is_answerable: bool | None = None
    if isinstance(payload, dict):
        raw_flag = payload.get("answerability")
        if isinstance(raw_flag, str):
            is_answerable = raw_flag.strip().lower() == ANSWERABLE_SENTINEL
    return {"is_answerable": is_answerable, "raw_response": payload}


def answerability_verdict(query: str, num_documents: int, payload: Any) -> dict[str, Any]:
    """Build the answerability verdict dict."""
    return {"query": query, "num_documents": num_documents, **normalize_answerability_output(payload)}


def describe_answerability(verdict: dict[str, Any]) -> Summary:
    """Return an "answerable" or "UNANSWERABLE" tag, or None when unknown."""
    is_answerable = verdict.get("is_answerable")
    if is_answerable is None:
        return None
    if is_answerable:
        return [DisplayTag(text="answerable", tone="positive")]
    return [DisplayTag(text="UNANSWERABLE", tone="negative")]
