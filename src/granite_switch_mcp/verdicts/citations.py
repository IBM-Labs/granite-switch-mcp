# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Citation generation verdict: normalization and summary."""

from __future__ import annotations

from typing import Any

from .display import Summary
from .errors import VerdictFormatError


def citations_verdict(response_cited: str, payload: Any) -> dict[str, Any]:
    """Build the citations verdict dict.

    ``payload`` is the processed adapter output: a list of records with
    ``response_begin``, ``response_end``, ``response_text``,
    ``citation_doc_id``, ``citation_begin``, ``citation_end`` and
    ``citation_text``.

    Raises:
        VerdictFormatError: When the payload is not a list of dicts.
    """
    if not isinstance(payload, list):
        raise VerdictFormatError(
            f"Unexpected citations format: expected list, got {type(payload).__name__}."
        )
    citations = []
    for i, item in enumerate(payload):
        if not isinstance(item, dict):
            raise VerdictFormatError(
                f"Unexpected item format at index {i}: expected dict, got {type(item).__name__}."
            )
        citations.append({
            "response_text": item.get("response_text", ""),
            "response_begin": item.get("response_begin"),
            "response_end": item.get("response_end"),
            "citation_doc_id": item.get("citation_doc_id", ""),
            "citation_text": item.get("citation_text", ""),
            "citation_begin": item.get("citation_begin"),
            "citation_end": item.get("citation_end"),
        })

    sentences_with_citations = {c["response_text"] for c in citations}
    cited_doc_ids = list(dict.fromkeys(c["citation_doc_id"] for c in citations if c["citation_doc_id"]))
    return {
        "response_cited": response_cited,
        "num_citations": len(citations),
        "num_sentences_with_citations": len(sentences_with_citations),
        "num_documents_cited": len(cited_doc_ids),
        "cited_document_ids": cited_doc_ids,
        "citations": citations,
    }


def describe_citations(verdict: dict[str, Any]) -> Summary:
    """Return "N citations across M sentences"."""
    num_citations = verdict.get("num_citations")
    num_sentences = verdict.get("num_sentences_with_citations")
    if num_citations is None or num_sentences is None:
        return None
    return [f"{num_citations} citations across {num_sentences} sentences"]
