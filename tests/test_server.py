# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""The MCP surface in process, on the fake backend."""

from __future__ import annotations

from conftest import CONVERSATION, DOCS
from mcp import Client

from granite_switch_mcp.backends.fake import FakeBackend
from granite_switch_mcp.core import Deps
from granite_switch_mcp.server import build_server
from granite_switch_mcp.tools import TOOL_SPECS


def connect() -> Client:
    return Client(build_server(Deps(backend=FakeBackend())))


async def test_tools_prompt_and_resources():
    async with connect() as client:
        assert client.instructions
        tools = {t.name: t for t in (await client.list_tools()).tools}
        assert list(tools) == list(TOOL_SPECS)
        for tool in tools.values():
            assert tool.output_schema and tool.description
        prompts = [p.name for p in (await client.list_prompts()).prompts]
        assert "grounded_answer" in prompts
        uris = {str(r.uri) for r in (await client.list_resources()).resources}
        assert {"switch://adapters", "switch://system-prompt"} <= uris


async def test_hallucination_call():
    async with connect() as client:
        result = await client.call_tool("detect_hallucination", {
            "conversation": CONVERSATION, "documents": DOCS,
            "response": "Admission costs 12 euros for adults. The observatory has a gift shop on the moon."})
        assert not result.is_error
        assert result.structured_content["num_sentences"] == 2


async def test_bad_input_is_a_tool_error():
    async with connect() as client:
        result = await client.call_tool("generate_citations", {"conversation": CONVERSATION, "documents": DOCS})
        assert result.is_error
