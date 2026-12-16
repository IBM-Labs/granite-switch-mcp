# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""clarify_query: query clarification, before retrieval or with the retrieved documents.

One tool covers two uses: without ``documents`` it checks the query alone
(pre retrieval); with ``documents`` it checks the query against the
retrieved documents (pre generation). Both call the
``query_clarification`` adapter.
"""

from __future__ import annotations

from typing import Any

from ..backends.base import AdapterCall
from ..models import ClarificationResult, ClarifyQueryRequest
from ..verdicts.clarification import clarification_verdict, describe_clarification
from .specs import (
    UNKNOWN_SHAPE_NEXT_STEP,
    GuidanceEntry,
    Prepared,
    ToolPromptSpec,
    ToolSpec,
    adapt_spec,
    interpretation_segment,
    last_user_turn,
)

BASE_SPEC = ToolPromptSpec(
    summary="Checks if the user's query is ambiguous before retrieval, based on the query alone.",
    when_to_use=[
        "Before retrieval, when the query is short, vague, or has multiple plausible interpretations",
        "The query contains ambiguous references (pronouns, 'that XXX', 'this XXX') that need context to resolve",
        "You want to catch ambiguity early before spending resources on retrieval",
    ],
    when_not_to_use=[
        "The query is clearly specific and self-contained",
        "The query is purely conversational (greetings, thanks, small talk)",
        "You've already retrieved documents and want to check ambiguity given those documents (use clarify_query_with_documents instead)",
    ],
    output_interpretation=(
        "Returns 'is_ambiguous' (bool) and 'clarifying_question' (string or null). "
        "When is_ambiguous is True, STOP calling other tools and respond directly "
        "to the user with the clarifying question. Do not proceed to retrieval. "
        "When is_ambiguous is False, the query is clear enough for retrieval — "
        "proceed to call retrieve_documents with the original query, and then "
        "ALWAYS call clarify_query_with_documents on the retrieved documents "
        "before drafting an answer. Pre-retrieval clearance does NOT imply "
        "post-retrieval clearance; the retrieved documents can still reveal "
        "ambiguity (e.g., they may cover multiple entities matching the query). "
        "Do not ask the user for clarification at this stage."
    ),
    category="pre_retrieval",
    examples=[
        "query='what about tomorrow?' with no prior context → likely ambiguous",
        "query='python' → ambiguous: programming language vs snake vs Monty Python",
        "query='What is the capital of France?' → not ambiguous",
    ],
    accuracy_note="Signals ambiguity; use judgment alongside conversation context.",
)

BASE_WITH_DOCUMENTS_SPEC = ToolPromptSpec(
    summary="Checks if the user's query is ambiguous given the retrieved documents. Mandatory post-retrieval step before generating any answer.",
    when_to_use=[
        "IMMEDIATELY after every retrieve_documents call, before drafting any answer. This is a mandatory post-retrieval step regardless of whether the query looked clear in pre-retrieval clarification.",
        "Especially when the retrieved documents cover different entities, topics, states, jurisdictions, or time periods that could match the query.",
        "When multiple retrieved documents are individually relevant but don't converge on one answer.",
    ],
    when_not_to_use=[
        "Before retrieval has happened (use clarify_query instead).",
        "The retrieval returned no documents at all.",
    ],
    output_interpretation=(
        "Returns 'is_ambiguous' (bool) and 'clarifying_question' (string or null), "
        "assessed with the retrieved documents in view. When is_ambiguous is True, "
        "STOP and respond directly to the user with the clarifying question. Do not "
        "proceed to generate an answer from the retrieved documents. "
        "When is_ambiguous is False, the query is unambiguous given the retrieved "
        "context — proceed to generate the answer using those documents. Do not ask "
        "the user for clarification."
    ),
    category="pre_generation",
    examples=[
        "query='Tell me about Java' with docs about both the island and the programming language → ambiguous",
        "query='What are the operating hours?' with docs about multiple facilities → likely ambiguous",
        "query='What did the CEO say?' with docs about one specific speech → not ambiguous",
    ],
    accuracy_note="Signals ambiguity revealed by retrieval; use alongside your own assessment of the documents.",
)

BASE_NAME = "clarify_query"
BASE_WITH_DOCUMENTS_NAME = "clarify_query_with_documents"

SERVED_SPEC = adapt_spec(BASE_SPEC)
SERVED_WITH_DOCUMENTS_SPEC = adapt_spec(BASE_WITH_DOCUMENTS_SPEC)

GUIDANCE = (
    GuidanceEntry("clarify_query", SERVED_SPEC),
    GuidanceEntry("clarify_query (with documents)", SERVED_WITH_DOCUMENTS_SPEC),
)


def build_call(p: Prepared) -> AdapterCall:
    """The conversation as given (it ends with the query), and the documents if any."""
    return AdapterCall(adapter="query_clarification", messages=p.conversation, documents=p.documents)


def normalize(p: Prepared, payload: Any) -> dict[str, Any]:
    """Build the clarification verdict."""
    num_documents = len(p.documents) if p.documents is not None else None
    return clarification_verdict(last_user_turn(p.conversation), num_documents, payload)


def next_step(p: Prepared, verdict: dict[str, Any]) -> str:
    """Pick the output_interpretation sentences for this verdict and mode."""
    spec = SERVED_WITH_DOCUMENTS_SPEC if p.documents is not None else SERVED_SPEC
    is_ambiguous = verdict.get("is_ambiguous")
    if is_ambiguous is None:
        return UNKNOWN_SHAPE_NEXT_STEP
    if is_ambiguous:
        return interpretation_segment(
            spec.output_interpretation, "When is_ambiguous is True", ["When is_ambiguous is False"]
        )
    return interpretation_segment(spec.output_interpretation, "When is_ambiguous is False")


SPEC = ToolSpec(
    name="clarify_query",
    title="Query clarification",
    adapter="query_clarification",
    mellea_function="rag.clarify_query",
    guidance=GUIDANCE,
    request_model=ClarifyQueryRequest,
    result_model=ClarificationResult,
    requires_documents=False,
    requires_response=False,
    build_call=build_call,
    normalize=normalize,
    describe=describe_clarification,
    next_step=next_step,
)
