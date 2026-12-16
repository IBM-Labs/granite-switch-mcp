# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""check_answerability: can the query be answered from the retrieved documents."""

from __future__ import annotations

from typing import Any

from ..backends.base import AdapterCall
from ..models import AnswerabilityResult, CheckAnswerabilityRequest
from ..verdicts.answerability import answerability_verdict, describe_answerability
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
    summary=(
        "Checks whether the user's query can be answered from the "
        "retrieved documents. Mandatory pre-generation step to avoid "
        "fabricating information not grounded in the corpus."
    ),
    when_to_use=[
        "IMMEDIATELY after retrieval succeeds and before drafting any answer.",
        "Especially when the retrieved documents look topically related but you're unsure they contain the specific fact the user asked for.",
        "When you want a signal before committing to a grounded answer that might not be supported.",
    ],
    when_not_to_use=[
        "Before retrieval has happened.",
        "When retrieval returned no documents at all.",
    ],
    output_interpretation=(
        "Returns 'is_answerable' (bool). "
        "When is_answerable is True, the retrieved documents contain enough "
        "information to answer the query — proceed to generate the answer, "
        "grounding it in the docs. "
        "When is_answerable is False, the documents do NOT contain the "
        "information needed — STOP and honestly tell the user you couldn't "
        "find that information in the corpus. Do NOT fabricate an answer "
        "from general knowledge or partial matches."
    ),
    category="pre_generation",
    examples=[
        "query='What year did she go to space?' with docs mentioning her 1993 mission → answerable",
        "query='What was her salary?' with docs about her career (no salary data) → unanswerable",
        "query='What is the weather?' with docs about NASA → unanswerable (off-topic)",
    ],
    accuracy_note=(
        "Signal is a hint from a small model — trust it, but also apply "
        "your own reading of the documents when the signal seems off."
    ),
)

BASE_NAME = "check_answerability"
SERVED_SPEC = adapt_spec(BASE_SPEC)
GUIDANCE = (GuidanceEntry("check_answerability", SERVED_SPEC),)


def build_call(p: Prepared) -> AdapterCall:
    """The conversation as given (it ends with the query) and the documents."""
    return AdapterCall(adapter="answerability", messages=p.conversation, documents=p.documents)


def normalize(p: Prepared, payload: Any) -> dict[str, Any]:
    """Build the answerability verdict."""
    return answerability_verdict(last_user_turn(p.conversation), len(p.documents or []), payload)


def next_step(p: Prepared, verdict: dict[str, Any]) -> str:
    """Pick the output_interpretation sentences for this verdict."""
    is_answerable = verdict.get("is_answerable")
    text = SERVED_SPEC.output_interpretation
    if is_answerable is None:
        return UNKNOWN_SHAPE_NEXT_STEP
    if is_answerable:
        return interpretation_segment(text, "When is_answerable is True", ["When is_answerable is False"])
    return interpretation_segment(text, "When is_answerable is False")


SPEC = ToolSpec(
    name="check_answerability",
    title="Answerability check",
    adapter="answerability",
    mellea_function="rag.check_answerability",
    guidance=GUIDANCE,
    request_model=CheckAnswerabilityRequest,
    result_model=AnswerabilityResult,
    requires_documents=True,
    requires_response=False,
    build_call=build_call,
    normalize=normalize,
    describe=describe_answerability,
    next_step=next_step,
)
