# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Hallucination detection verdict: normalization and summary."""

from __future__ import annotations

from typing import Any

from .display import DisplayTag, Summary, Tone
from .errors import VerdictFormatError

_VERDICT_TONES: dict[str, Tone] = {
    "faithful": "positive",
    "partial": "warning",
    "unfaithful": "negative",
}


def hallucination_verdict(response_checked: str, payload: Any) -> dict[str, Any]:
    """Build the hallucination verdict dict.

    ``payload`` is the processed adapter output: a list of records with
    ``response_begin``, ``response_end``, ``response_text``, ``faithfulness``
    and ``explanation``.

    Raises:
        VerdictFormatError: When the payload is not a list of dicts.
    """
    if not isinstance(payload, list):
        raise VerdictFormatError(
            f"Unexpected assessments format: expected list, got {type(payload).__name__}."
        )
    assessments = []
    for i, item in enumerate(payload):
        if not isinstance(item, dict):
            raise VerdictFormatError(
                f"Unexpected item format at index {i}: expected dict, got {type(item).__name__}."
            )
        assessments.append({
            "response_text": item.get("response_text", ""),
            "faithfulness": item.get("faithfulness"),
            "explanation": item.get("explanation", ""),
            "begin": item.get("response_begin"),
            "end": item.get("response_end"),
        })

    faithfulness_counts = {
        "faithful": sum(1 for a in assessments if a["faithfulness"] == "faithful"),
        "partial": sum(1 for a in assessments if a["faithfulness"] == "partial"),
        "unfaithful": sum(1 for a in assessments if a["faithfulness"] == "unfaithful"),
        "NA": sum(1 for a in assessments if a["faithfulness"] == "NA"),
    }
    unfaithful_sentences = [a for a in assessments if a["faithfulness"] in ("unfaithful", "partial")]
    return {
        "response_checked": response_checked,
        "num_sentences": len(assessments),
        "faithfulness_counts": faithfulness_counts,
        "num_unfaithful": len(unfaithful_sentences),
        "assessments": assessments,
        "unfaithful_sentences": unfaithful_sentences,
    }


def describe_hallucination(verdict: dict[str, Any]) -> Summary:
    """Return one tag per label ("1/5 unfaithful", "4/5 faithful"), worst first."""
    counts = verdict.get("faithfulness_counts")
    num_sentences = verdict.get("num_sentences")
    if not isinstance(counts, dict) or num_sentences is None:
        return None
    unfaithful = counts.get("unfaithful", 0)
    partial = counts.get("partial", 0)
    faithful = counts.get("faithful", 0)
    if unfaithful == 0 and partial == 0:
        return [DisplayTag(text=f"{faithful}/{num_sentences} faithful", tone="positive")]
    return [
        DisplayTag(text=f"{count}/{num_sentences} {label}", tone=_VERDICT_TONES[label])
        for label, count in (("unfaithful", unfaithful), ("partial", partial), ("faithful", faithful))
        if count > 0
    ]
