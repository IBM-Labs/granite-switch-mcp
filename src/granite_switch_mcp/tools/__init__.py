# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""The check tools: one module per Granite Switch RAG adapter."""

from __future__ import annotations

from . import answerability, citations, clarification, hallucination, rewrite
from .specs import GuidanceEntry, ToolSpec

TOOL_SPECS: dict[str, ToolSpec] = {
    spec.name: spec
    for spec in (clarification.SPEC, rewrite.SPEC, answerability.SPEC, hallucination.SPEC, citations.SPEC)
}
"""Tools by name, in pipeline order."""

SERVED_GUIDANCE: tuple[GuidanceEntry, ...] = tuple(e for spec in TOOL_SPECS.values() for e in spec.guidance)
"""Every guidance block this server serves, adapted, in pipeline order."""

__all__ = ["SERVED_GUIDANCE", "TOOL_SPECS", "GuidanceEntry", "ToolSpec"]
