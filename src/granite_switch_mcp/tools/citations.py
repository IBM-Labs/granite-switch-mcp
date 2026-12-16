# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""generate_citations: link the sentences of a draft response to supporting passages."""

from __future__ import annotations

from typing import Any

from ..backends.base import AdapterCall
from ..models import CitationsResult, GenerateCitationsRequest
from ..verdicts.citations import citations_verdict, describe_citations
from .specs import GuidanceEntry, Prepared, ToolPromptSpec, ToolSpec, adapt_spec, interpretation_segment

BASE_SPEC = ToolPromptSpec(
    summary=(
        "Extracts citations linking response sentences to specific passages in source documents. "
        "Mandatory step before returning any document-based answer to the user."
    ),
    when_to_use=[
        "IMMEDIATELY after you have mentally composed a response based on retrieved documents. IMPORTANT: Do NOT output your response as text — instead, pass it to this tool's 'response_to_cite' parameter for verification first.",
        "The workflow is: (1) mentally draft your response, (2) call this tool with that draft, (3) review the citations returned, (4) revise any sentences that are not fully grounded, (5) only return the response to the user AFTER verification.",
        "Pass the retrieved documents along with your draft response and the conversation context.",
    ],
    when_not_to_use=[
        "For purely conversational responses (greetings, clarifying questions) that make no factual claims.",
        "When no documents have been retrieved yet.",
        "For 'I don't know' responses that explicitly state you cannot find the information.",
    ],
    output_interpretation=(
        "Returns citation objects linking response sentences to passages in the source documents. "
        "Each citation includes the response text, source doc_id, and the exact passage text. "
        "For sentences WITH citations: examine the cited passages and verify that ALL claims in "
        "your response sentence are supported by those citations. If any claim is not supported, "
        "revise the sentence to remove unsupported claims. "
        "For sentences WITHOUT citations: determine if the sentence makes factual claims. "
        "If it has no factual claims (conversational phrases, transitions, summaries), it is fine. "
        "If it DOES make factual claims but has no citations, the claims are ungrounded — revise "
        "or remove the sentence. "
        "After reviewing and revising as needed, you may return the response to the user."
    ),
    category="draft_verification",
    examples=[
        "response='The park opens at 9am' with docs → returns citation to passage mentioning 9am",
        "response='Thank you for asking' → no citation returned (no factual claim, OK)",
        "response='The park is very popular' with no citation → ungrounded factual claim, revise or remove",
    ],
    accuracy_note="When a sentence has no citations, verify whether it contains factual claims before deciding if revision is needed.",
)

BASE_NAME = "generate_citations"
SERVED_SPEC = adapt_spec(BASE_SPEC)
GUIDANCE = (GuidanceEntry("generate_citations", SERVED_SPEC),)


def build_call(p: Prepared) -> AdapterCall:
    """The conversation, then the response to cite as the final assistant turn."""
    messages = [*p.conversation, {"role": "assistant", "content": p.response or ""}]
    return AdapterCall(adapter="citations", messages=messages, documents=p.documents)


def normalize(p: Prepared, payload: Any) -> dict[str, Any]:
    """Build the citations verdict."""
    return citations_verdict(p.response or "", payload)


def next_step(p: Prepared, verdict: dict[str, Any]) -> str:
    """The review steps for cited and uncited sentences apply to every result."""
    return interpretation_segment(SERVED_SPEC.output_interpretation, "For sentences WITH citations")


SPEC = ToolSpec(
    name="generate_citations",
    title="Citation generation",
    adapter="citations",
    mellea_function="rag.find_citations",
    guidance=GUIDANCE,
    request_model=GenerateCitationsRequest,
    result_model=CitationsResult,
    requires_documents=True,
    requires_response=True,
    build_call=build_call,
    normalize=normalize,
    describe=describe_citations,
    next_step=next_step,
)
