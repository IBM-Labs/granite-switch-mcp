# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Query rewrite verdict: normalization and summary.

The shape follows the other verdicts: the processed output is a dict with one key,
``rewritten_question`` (what Mellea's ``rag.rewrite_question`` returns,
wrapped by ``from_mellea_output``).
"""

from __future__ import annotations

from typing import Any

from .display import DisplayTag, Summary


def _same(a: str, b: str) -> bool:
    return " ".join(a.split()).casefold() == " ".join(b.split()).casefold()


def rewrite_verdict(query: str, payload: Any) -> dict[str, Any]:
    """Build the verdict: the original query, the rewritten one and whether it changed.

    ``changed`` ignores differences of case and white space only. Any
    payload shape other than ``{"rewritten_question": str}`` gives
    ``rewritten_query`` and ``changed`` None, with the payload kept in
    ``raw_response``.
    """
    rewritten = payload.get("rewritten_question") if isinstance(payload, dict) else None
    if not isinstance(rewritten, str) or not rewritten.strip():
        return {"query": query, "rewritten_query": None, "changed": None, "raw_response": payload}
    rewritten = rewritten.strip()
    return {"query": query, "rewritten_query": rewritten, "changed": not _same(query, rewritten), "raw_response": payload}


def describe_rewrite(verdict: dict[str, Any]) -> Summary:
    """Return "REWRITTEN" and the rewritten query, or "UNCHANGED"."""
    changed = verdict.get("changed")
    if changed is None:
        return None
    if not changed:
        return [DisplayTag(text="UNCHANGED", tone="neutral")]
    return [DisplayTag(text="REWRITTEN", tone="positive"), str(verdict.get("rewritten_query", ""))]
