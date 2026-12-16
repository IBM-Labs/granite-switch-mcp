# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Tool specifications: the adapter, inputs, prompt guidance and normalizer of each tool.

Each tool module keeps a base prompt spec (``BASE_SPEC``) and serves an
adapted copy, produced by ``adapt_spec``, in which tool and parameter names
are replaced by their counterparts on this server, by the substitutions in
``ADAPTATIONS``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel

from ..backends.base import AdapterCall
from ..verdicts.display import Summary

Category = Literal["pre_retrieval", "pre_generation", "draft_verification"]


class ToolPromptSpec(BaseModel):
    """Structured description of a tool for system prompt generation (vendored)."""

    summary: str
    """Brief description of what the tool does (one or two sentences)."""

    when_to_use: list[str]
    """Bullet points describing when to use this tool."""

    when_not_to_use: list[str] | None = None
    """Optional: cases where this tool should be skipped."""

    output_interpretation: str
    """How to interpret the tool's output."""

    category: Category
    """Pipeline stage this tool belongs to."""

    examples: list[str] | None = None
    """Optional usage examples."""

    accuracy_note: str | None = None
    """Optional note about tool reliability."""


# Substitutions applied to the base spec text, in order. The base specs name
# a separate clarify_query_with_documents tool and a retrieve_documents
# retrieval tool, and the draft parameters response_to_check and
# response_to_cite. Here clarify_query takes optional documents, retrieval is
# whatever retrieval tool the agent has, and both draft verification tools
# take "response".
ADAPTATIONS: tuple[tuple[str, str], ...] = (
    ("clarify_query_with_documents", "clarify_query (with documents)"),
    ("retrieve_documents", "your retrieval tool"),
    ("'response_to_check' parameter", "'response' parameter"),
    ("'response_to_cite' parameter", "'response' parameter"),
)


def adapt_text(text: str) -> str:
    """Apply ``ADAPTATIONS`` to one string."""
    for old, new in ADAPTATIONS:
        text = text.replace(old, new)
    return text


def adapt_spec(spec: ToolPromptSpec) -> ToolPromptSpec:
    """Return a copy of ``spec`` with ``ADAPTATIONS`` applied to every text field."""
    data = spec.model_dump()
    for key, value in data.items():
        if isinstance(value, str) and key != "category":
            data[key] = adapt_text(value)
        elif isinstance(value, list):
            data[key] = [adapt_text(v) for v in value]
    return ToolPromptSpec(**data)


@dataclass(frozen=True)
class GuidanceEntry:
    """One tool block in the system prompt: a name and its prompt spec."""

    name: str
    spec: ToolPromptSpec


def interpretation_segment(text: str, start: str, stops: Sequence[str] = ()) -> str:
    """Return the part of ``text`` from ``start`` up to the first of ``stops`` after it.

    Used to pick the sentences of an ``output_interpretation`` that match one
    verdict (for example from "When is_answerable is False" to the end).

    Raises:
        ValueError: When ``start`` does not occur in ``text``.
    """
    begin = text.index(start)
    end = len(text)
    for stop in stops:
        pos = text.find(stop, begin + len(start))
        if pos != -1:
            end = min(end, pos)
    return text[begin:end].strip()


@dataclass(frozen=True)
class Prepared:
    """Inputs of one tool call after coercion, shared by the build and finish steps."""

    conversation: list[dict[str, str]]
    documents: list[dict[str, str]] | None
    response: str | None


@dataclass(frozen=True)
class ToolSpec:
    """Everything this server knows about one tool.

    Attributes:
        name: MCP tool name.
        title: Human readable title for the tool annotations.
        adapter: Switch adapter name (the ``adapter_name`` selector value).
        mellea_function: Mellea adapter function the Switch backend calls.
        guidance: Prompt spec blocks for this tool, as served (adapted).
        request_model: Pydantic model of the tool input.
        result_model: Pydantic model of the structured result.
        requires_documents: Whether ``documents`` is mandatory.
        requires_response: Whether ``response`` is mandatory.
        build_call: Builds the backend call from the prepared inputs.
        normalize: Builds the verdict dict from the processed output.
        describe: Returns the describe_result summary of a verdict.
        next_step: Returns the output_interpretation text matching a verdict.
    """

    name: str
    title: str
    adapter: str
    mellea_function: str
    guidance: tuple[GuidanceEntry, ...]
    request_model: type[BaseModel]
    result_model: type[BaseModel]
    requires_documents: bool
    requires_response: bool
    build_call: Callable[[Prepared], AdapterCall]
    normalize: Callable[[Prepared, Any], dict[str, Any]]
    describe: Callable[[dict[str, Any]], Summary]
    next_step: Callable[[Prepared, dict[str, Any]], str]

    @property
    def description(self) -> str:
        """The MCP tool description: each guidance block in the system prompt layout."""
        from ..guidance.render import format_tool

        return "\n".join(format_tool(entry.name, entry.spec) for entry in self.guidance).strip()


UNKNOWN_SHAPE_NEXT_STEP = (
    "The adapter output did not have the expected shape, so there is no verdict. "
    "Inspect raw_response and rely on your own reading of the documents."
)


def last_user_turn(conversation: list[dict[str, str]]) -> str:
    """Return the content of the last user turn (the query under test)."""
    for turn in reversed(conversation):
        if turn["role"] == "user":
            return turn["content"]
    raise ValueError("conversation has no user turn")
