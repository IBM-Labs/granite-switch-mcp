# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""System prompt and server instructions, rendered from the tool prompt specs."""

from __future__ import annotations

import re
from collections.abc import Sequence
from functools import cache
from importlib.resources import files
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..tools.specs import GuidanceEntry, ToolPromptSpec

CATEGORY_HEADERS = {
    "pre_retrieval": "Pre-Retrieval Tools",
    "pre_generation": "Pre-Generation Tools (after retrieval)",
    "draft_verification": "Draft Verification (verify your draft before returning to user)",
}

CATEGORY_ORDER = ["pre_retrieval", "pre_generation", "draft_verification"]

_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


@cache
def base_prompt() -> str:
    """Return the base prompt from ``base_prompt.md``, stripped."""
    text = files(__package__).joinpath("base_prompt.md").read_text(encoding="utf-8")
    return _COMMENT_RE.sub("", text).strip()


def format_tool(name: str, spec: ToolPromptSpec) -> str:
    """Format one tool block: its name, summary, notes and usage guidance."""
    lines = [f"**{name}**", spec.summary]
    if spec.accuracy_note:
        lines.append(f"*Note: {spec.accuracy_note}*")
    lines.append("\nUse when:")
    for item in spec.when_to_use:
        lines.append(f"- {item}")
    if spec.when_not_to_use:
        lines.append("\nSkip when:")
        for item in spec.when_not_to_use:
            lines.append(f"- {item}")
    lines.append(f"\n**Output**: {spec.output_interpretation}")
    if spec.examples:
        lines.append("\nExamples:")
        for ex in spec.examples:
            lines.append(f"- {ex}")
    return "\n".join(lines) + "\n"


def build_system_prompt(entries: Sequence[GuidanceEntry]) -> str:
    """Build the system prompt from the base prompt and the tool blocks.

    The base prompt comes first, then the tool blocks grouped by pipeline
    stage in ``CATEGORY_ORDER``, keeping the given order within a stage.
    """
    sections = [base_prompt()]
    if not entries:
        return "\n".join(sections)
    grouped: dict[str, list[GuidanceEntry]] = {}
    for entry in entries:
        grouped.setdefault(entry.spec.category, []).append(entry)
    sections.append("\n## Available Tools\n")
    for category in CATEGORY_ORDER:
        if category in grouped:
            sections.append(f"\n### {CATEGORY_HEADERS[category]}\n")
            for entry in grouped[category]:
                sections.append(format_tool(entry.name, entry.spec))
    return "\n".join(sections)


PIPELINE_ORDER = """\
## Pipeline order
1. Before retrieval: call clarify_query on the conversation alone. If the query is ambiguous, ask the user the clarifying question and stop.
2. If the question depends on earlier turns (pronouns, ellipsis, an implied subject), call rewrite_query and retrieve with its rewritten_query; skip it for a self contained question.
3. Retrieve documents with your own retrieval tool; this server has no document store. Pass them to the check tools as {doc_id, text} items.
4. After retrieval and before drafting: call clarify_query again with the documents, then check_answerability. If the query is ambiguous, ask the clarifying question; if it is unanswerable, tell the user the documents do not contain the answer.
5. Draft the answer without showing it, then call detect_hallucination and generate_citations on the draft. Revise any sentence that is not grounded and check again before answering."""

ADVISORY_NOTE = """\
This order is advisory. The server cannot enforce it; each tool runs whenever it is called. \
Each tool result states its verdict and the next step. \
The full guidance, with every tool's usage notes, is the grounded_answer prompt \
(also the switch://system-prompt resource)."""


def build_instructions() -> str:
    """Return the MCP server instructions: the base prompt, the pipeline order and a note that the order is advisory."""
    return "\n\n".join([base_prompt(), PIPELINE_ORDER, ADVISORY_NOTE])
