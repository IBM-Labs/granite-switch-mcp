# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Verdict normalizers and summaries.

Each normalizer takes the processed adapter output (the shape that Mellea's
adapter functions produce) and returns the tool's verdict dict.
"""

from .answerability import answerability_verdict, describe_answerability, normalize_answerability_output
from .citations import citations_verdict, describe_citations
from .clarification import clarification_verdict, describe_clarification, normalize_clarification_output
from .display import DisplayTag, summary_text
from .errors import VerdictFormatError
from .hallucination import describe_hallucination, hallucination_verdict
from .rewrite import describe_rewrite, rewrite_verdict

__all__ = [
    "DisplayTag",
    "VerdictFormatError",
    "answerability_verdict",
    "citations_verdict",
    "clarification_verdict",
    "describe_answerability",
    "describe_citations",
    "describe_clarification",
    "describe_hallucination",
    "describe_rewrite",
    "hallucination_verdict",
    "normalize_answerability_output",
    "normalize_clarification_output",
    "rewrite_verdict",
    "summary_text",
]
