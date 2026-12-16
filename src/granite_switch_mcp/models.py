# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Pydantic models for tool inputs and verdicts; they become the MCP schemas.

Inputs: one ``conversation`` that ends with the query, the ``documents``
and, for the draft checks, the ``response``.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Turn(BaseModel):
    """One conversation turn."""

    model_config = ConfigDict(extra="ignore")

    role: Literal["user", "assistant"]
    content: str


class DocumentRef(BaseModel):
    """A document: its text and an optional identifier."""

    model_config = ConfigDict(extra="ignore")

    doc_id: str | None = Field(default=None, description="Document identifier")
    text: str | None = Field(
        default=None,
        description="Document text content.",
    )


ConversationInput = list[Turn] | str
DocumentInput = DocumentRef | str

DOCUMENTS_DESCRIPTION = (
    "The retrieved documents. Each item is {doc_id, text}, or a text string, which gets "
    "the ID of its position in the list."
)
INCLUDE_REQUEST_DESCRIPTION = (
    "Also return the request sent to Switch (messages, adapter selector, generation "
    "parameters; document text truncated), for debugging. Off by default."
)
MODEL_DESCRIPTION = (
    "Optional. The Granite Switch model to run this check on, by short name or full model ID. "
    "Omit it to use the model named by the X-Switch-Model request header, else the server default."
)
_ROLES = "A list of {role, content} turns (role 'user' or 'assistant'), or a string taken as one user turn."


class _RequestBase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    include_request: Annotated[bool, Field(description=INCLUDE_REQUEST_DESCRIPTION)] = False
    model: Annotated[str | None, Field(description=MODEL_DESCRIPTION)] = None


class ClarifyQueryRequest(_RequestBase):
    conversation: Annotated[ConversationInput, Field(description=(
        "The conversation so far, ending with the user query to check for ambiguity. "
        "Include prior user and assistant turns so the adapter can resolve pronouns and "
        "follow ups. " + _ROLES
    ))]
    documents: Annotated[list[DocumentInput] | None, Field(description=(
        "Optional. Omit before retrieval to judge the query alone; after retrieval, pass "
        "the retrieved documents to judge the query given them. " + DOCUMENTS_DESCRIPTION
    ))] = None


class RewriteQueryRequest(_RequestBase):
    conversation: Annotated[ConversationInput, Field(description=(
        "The conversation so far, ending with the user question to rewrite into a self contained "
        "query for retrieval. Include the prior user and assistant turns the question refers to. " + _ROLES
    ))]


class CheckAnswerabilityRequest(_RequestBase):
    conversation: Annotated[ConversationInput, Field(description=(
        "The conversation so far, ending with the user's final query to check for "
        "answerability against the retrieved documents. Include prior turns for multi "
        "turn queries so the adapter can resolve pronouns and follow up references. " + _ROLES
    ))]
    documents: Annotated[list[DocumentInput], Field(min_length=1, description=DOCUMENTS_DESCRIPTION)]


_DRAFT_CONVERSATION = (
    "Conversation history leading up to the response being {verb} (REQUIRED). Must "
    "include at minimum the user's question that prompted the response. Do NOT include "
    "the response being {verb} here; that goes in 'response'. "
)


class DetectHallucinationRequest(_RequestBase):
    conversation: Annotated[ConversationInput, Field(description=_DRAFT_CONVERSATION.format(verb="checked") + _ROLES)]
    documents: Annotated[list[DocumentInput], Field(min_length=1, description=DOCUMENTS_DESCRIPTION)]
    response: Annotated[str, Field(min_length=1, description="The assistant response text to check for hallucinations")]


class GenerateCitationsRequest(_RequestBase):
    conversation: Annotated[ConversationInput, Field(description=_DRAFT_CONVERSATION.format(verb="cited") + _ROLES)]
    documents: Annotated[list[DocumentInput], Field(min_length=1, description=DOCUMENTS_DESCRIPTION)]
    response: Annotated[str, Field(min_length=1, description="The assistant response text to generate citations for")]


# Verdicts. Each result model is the tool's verdict plus three fields:
# ``summary`` (the describe_result text), ``model`` (the Switch model that
# ran) and ``request`` (set only when include_request is true).


class _ResultBase(BaseModel):
    summary: str | None = Field(
        default=None,
        description="One line verdict summary.",
    )
    model: str | None = Field(
        default=None,
        description="The ID of the Granite Switch model that ran the check.",
    )
    request: dict[str, Any] | None = Field(
        default=None,
        description="The request sent to Switch, when include_request was true.",
    )


class ClarificationResult(_ResultBase):
    query: str
    num_documents: int | None = Field(default=None, description="Set when documents were given.")
    is_ambiguous: bool | None
    clarifying_question: str | None
    raw_response: Any = None


class RewriteResult(_ResultBase):
    query: str = Field(description="The user's question as given.")
    rewritten_query: str | None = Field(description="The self contained query for retrieval; null when the output had no rewrite.")
    changed: bool | None = Field(description="Whether the rewrite differs from the question (ignoring case and spacing).")
    raw_response: Any = None


class AnswerabilityResult(_ResultBase):
    query: str
    num_documents: int
    is_answerable: bool | None
    raw_response: Any = None


class SentenceAssessment(BaseModel):
    response_text: str
    faithfulness: str | None
    explanation: str
    begin: int | None
    end: int | None


class FaithfulnessCounts(BaseModel):
    faithful: int
    partial: int
    unfaithful: int
    NA: int


class HallucinationResult(_ResultBase):
    response_checked: str
    num_sentences: int
    faithfulness_counts: FaithfulnessCounts
    num_unfaithful: int
    assessments: list[SentenceAssessment]
    unfaithful_sentences: list[SentenceAssessment]


class Citation(BaseModel):
    response_text: str
    response_begin: int | None
    response_end: int | None
    citation_doc_id: str
    citation_text: str
    citation_begin: int | None
    citation_end: int | None


class CitationsResult(_ResultBase):
    response_cited: str
    num_citations: int
    num_sentences_with_citations: int
    num_documents_cited: int
    cited_document_ids: list[str]
    citations: list[Citation]
