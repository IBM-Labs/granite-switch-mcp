# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""detect_hallucination: is each sentence of a draft response grounded in the documents."""

from __future__ import annotations

from typing import Any

from ..backends.base import AdapterCall
from ..models import DetectHallucinationRequest, HallucinationResult
from ..verdicts.hallucination import describe_hallucination, hallucination_verdict
from .specs import GuidanceEntry, Prepared, ToolPromptSpec, ToolSpec, adapt_spec, interpretation_segment

BASE_SPEC = ToolPromptSpec(
    summary=(
        "Verifies that a draft response is faithfully grounded in the retrieved documents. "
        "Mandatory step before returning any document-based answer to the user."
    ),
    when_to_use=[
        "IMMEDIATELY after you have mentally composed a response based on retrieved documents. IMPORTANT: Do NOT output your response as text — instead, pass it to this tool's 'response_to_check' parameter for verification first.",
        "The workflow is: (1) mentally draft your response, (2) call this tool with that draft, (3) only return the response to the user AFTER this tool confirms it is grounded.",
        "Pass the retrieved documents along with your draft response and the conversation context.",
    ],
    when_not_to_use=[
        "For purely conversational responses (greetings, clarifying questions) that make no factual claims.",
        "When no documents have been retrieved yet.",
        "For 'I don't know' responses that explicitly state you cannot find the information.",
    ],
    output_interpretation=(
        "Returns sentence-by-sentence analysis with faithfulness (categorical: 'faithful', "
        "'unfaithful', 'partial', 'NA') and explanation. Labels: 'faithful' means fully "
        "supported by documents; 'unfaithful' means contradicted by or not found in documents; "
        "'partial' means only some claims in the sentence are grounded; 'NA' means no factual "
        "claims to verify. "
        "When ALL sentences are 'faithful' or 'NA', the response is grounded — you may now "
        "return it to the user as your final response. "
        "When ANY sentence is 'unfaithful' or 'partial', do NOT return that response to the user. "
        "Instead, revise your draft to remove or correct the ungrounded claims, then call "
        "this tool again on the revised draft. Repeat until all sentences pass verification."
    ),
    category="draft_verification",
    examples=[
        "response='The park opens at 9am' with docs mentioning 9am → returns 'faithful'",
        "response='The park opens at 9am' with docs mentioning 8am → returns 'unfaithful'",
        "response='Based on the documents, it seems to open early' with docs mentioning 9am → returns 'partial'",
        "response='Thank you for your question' → returns 'NA' (no factual claim)",
    ],
    accuracy_note="When in doubt, err on the side of removing ungrounded claims.",
)

BASE_NAME = "detect_hallucination"
SERVED_SPEC = adapt_spec(BASE_SPEC)
GUIDANCE = (GuidanceEntry("detect_hallucination", SERVED_SPEC),)


def build_call(p: Prepared) -> AdapterCall:
    """The conversation, then the response under test as the final assistant turn."""
    messages = [*p.conversation, {"role": "assistant", "content": p.response or ""}]
    return AdapterCall(adapter="hallucination_detection", messages=messages, documents=p.documents)


def normalize(p: Prepared, payload: Any) -> dict[str, Any]:
    """Build the hallucination verdict."""
    return hallucination_verdict(p.response or "", payload)


def next_step(p: Prepared, verdict: dict[str, Any]) -> str:
    """Pick the output_interpretation sentences for this verdict."""
    text = SERVED_SPEC.output_interpretation
    if verdict.get("num_unfaithful", 0) == 0:
        return interpretation_segment(text, "When ALL sentences", ["When ANY sentence"])
    return interpretation_segment(text, "When ANY sentence")


SPEC = ToolSpec(
    name="detect_hallucination",
    title="Hallucination detection",
    adapter="hallucination_detection",
    mellea_function="rag.flag_hallucinated_content",
    guidance=GUIDANCE,
    request_model=DetectHallucinationRequest,
    result_model=HallucinationResult,
    requires_documents=True,
    requires_response=True,
    build_call=build_call,
    normalize=normalize,
    describe=describe_hallucination,
    next_step=next_step,
)
