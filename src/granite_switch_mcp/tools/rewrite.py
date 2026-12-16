# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""rewrite_query: rewrite a follow up question into a self contained query for retrieval.

The prompt spec below follows the style of the other tool specs (category
``pre_retrieval``). It calls the ``query_rewrite`` adapter through Mellea's
``rag.rewrite_question``, which takes the conversation only (no documents).
"""

from __future__ import annotations

from typing import Any

from ..backends.base import AdapterCall
from ..models import RewriteQueryRequest, RewriteResult
from ..verdicts.rewrite import describe_rewrite, rewrite_verdict
from .specs import (
    UNKNOWN_SHAPE_NEXT_STEP,
    GuidanceEntry,
    Prepared,
    ToolPromptSpec,
    ToolSpec,
    interpretation_segment,
    last_user_turn,
)

SERVED_SPEC = ToolPromptSpec(
    summary=(
        "Rewrites the user's latest question into a self contained query for retrieval, "
        "resolving references to earlier turns of the conversation."
    ),
    when_to_use=[
        "Before retrieval, when the latest question depends on earlier turns: pronouns ('it', 'they', 'that one'), "
        "ellipsis ('and for students?', 'what about in winter?') or an implied subject",
        "In a multi turn conversation, before every retrieval whose query would otherwise lose the context of earlier turns",
    ],
    when_not_to_use=[
        "The first question of a conversation, or any question that is already self contained",
        "The query is ambiguous (call clarify_query first, and ask the user if it is)",
        "The message is purely conversational (greetings, thanks, small talk)",
    ],
    output_interpretation=(
        "Returns 'query' (the original question), 'rewritten_query' (string) and 'changed' (bool). "
        "When changed is True, retrieve with rewritten_query in place of the user's wording; "
        "answer the user's original question, not the rewritten one. "
        "When changed is False, the question is already self contained: retrieve with the original query."
    ),
    category="pre_retrieval",
    examples=[
        "turns about the Vellmere Lake Observatory, then 'How much does it cost for students?' "
        "becomes 'How much does admission to the Vellmere Lake Observatory cost for students?'",
        "'What is the capital of France?' as the first question stays unchanged",
    ],
    accuracy_note="The rewrite is a retrieval query; check that it keeps the user's intent.",
)

GUIDANCE = (GuidanceEntry("rewrite_query", SERVED_SPEC),)


def build_call(p: Prepared) -> AdapterCall:
    """The conversation as given (it ends with the question to rewrite); no documents."""
    return AdapterCall(adapter="query_rewrite", messages=p.conversation, documents=None)


def normalize(p: Prepared, payload: Any) -> dict[str, Any]:
    return rewrite_verdict(last_user_turn(p.conversation), payload)


def next_step(p: Prepared, verdict: dict[str, Any]) -> str:
    """Pick the output_interpretation sentences for this verdict."""
    changed = verdict.get("changed")
    text = SERVED_SPEC.output_interpretation
    if changed is None:
        return UNKNOWN_SHAPE_NEXT_STEP
    if changed:
        return interpretation_segment(text, "When changed is True", ["When changed is False"])
    return interpretation_segment(text, "When changed is False")


SPEC = ToolSpec(
    name="rewrite_query",
    title="Query rewrite",
    adapter="query_rewrite",
    mellea_function="rag.rewrite_question",
    guidance=GUIDANCE,
    request_model=RewriteQueryRequest,
    result_model=RewriteResult,
    requires_documents=False,
    requires_response=False,
    build_call=build_call,
    normalize=normalize,
    describe=describe_rewrite,
    next_step=next_step,
)
