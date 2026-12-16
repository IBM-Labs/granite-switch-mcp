# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""A minimal RAG agent: any OpenAI compatible chat model, a toy retrieval tool and the Granite Switch checks over MCP.

The agent gets the server's instructions as its system prompt, so it follows
the check pipeline the server describes: rewrite the query, retrieve, check
answerability, draft an answer, then check it for hallucinations and add
citations.

    LLM_BASE_URL=https://api.example.com/v1 LLM_API_KEY=... LLM_MODEL=my-model \\
        uv run python examples/agent_loop.py "What telescope did the Vellmere Lake Observatory open with?"

The chat model must support tool calling. MCP_URL and MCP_AUTH_TOKEN select
the MCP server, as in ``mcp_client.py``.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys

import httpx
import httpx2  # the HTTP client the MCP SDK uses; installed with mcp
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

MCP_URL = os.environ.get("MCP_URL", "http://localhost:7860/mcp")
MCP_TOKEN = os.environ.get("MCP_AUTH_TOKEN", "")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "").rstrip("/")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_MODEL = os.environ.get("LLM_MODEL", "")
MAX_STEPS = 12

# Stand in for your own retrieval: a search engine, a vector store, a database.
CORPUS = [
    {"doc_id": "history", "text": "The Vellmere Lake Observatory opened to the public in 1931. Its first "
     "instrument was a 24 inch refracting telescope, which remained in service until 1978."},
    {"doc_id": "today", "text": "Since 1979 the observatory has used a 1.2 metre reflecting telescope."},
    {"doc_id": "visiting", "text": "Public viewing nights are held every Friday from April to October. "
     "Admission is 8 euros for adults and 5 euros for students."},
]
RETRIEVE_TOOL = {"type": "function", "function": {
    "name": "retrieve_documents",
    "description": "Search the document collection. Returns up to 3 documents as {doc_id, text}.",
    "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
}}


def retrieve(query: str) -> list[dict[str, str]]:
    words = set(re.findall(r"[a-z0-9]+", query.lower()))
    scored = sorted(CORPUS, key=lambda d: -len(words & set(re.findall(r"[a-z0-9]+", d["text"].lower()))))
    return scored[:3]


async def main(question: str) -> None:
    if not (LLM_BASE_URL and LLM_MODEL):
        sys.exit("set LLM_BASE_URL and LLM_MODEL (and LLM_API_KEY if the endpoint needs one)")
    headers = {"Authorization": f"Bearer {MCP_TOKEN}"} if MCP_TOKEN else {}
    async with httpx2.AsyncClient(headers=headers, timeout=300) as mcp_http, httpx.AsyncClient(timeout=300) as llm:
        async with Client(streamable_http_client(MCP_URL, http_client=mcp_http)) as mcp:
            tools = [RETRIEVE_TOOL] + [
                {"type": "function", "function": {"name": t.name, "description": t.description or "",
                                                  "parameters": t.input_schema}}
                for t in (await mcp.list_tools()).tools
            ]
            messages = [{"role": "system", "content": mcp.instructions or ""}, {"role": "user", "content": question}]
            for _ in range(MAX_STEPS):
                r = await llm.post(f"{LLM_BASE_URL}/chat/completions",
                                   headers={"Authorization": f"Bearer {LLM_API_KEY}"} if LLM_API_KEY else {},
                                   json={"model": LLM_MODEL, "messages": messages, "tools": tools})
                r.raise_for_status()
                message = r.json()["choices"][0]["message"]
                messages.append(message)
                calls = message.get("tool_calls") or []
                if not calls:
                    print("\nAnswer:\n" + (message.get("content") or ""))
                    return
                for call in calls:
                    name = call["function"]["name"]
                    args = json.loads(call["function"].get("arguments") or "{}")
                    if name == "retrieve_documents":
                        output = json.dumps(retrieve(args.get("query", "")))
                    else:
                        result = await mcp.call_tool(name, args)
                        output = "\n".join(c.text for c in result.content if getattr(c, "text", None))
                    print(f"[{name}] {output.splitlines()[0][:160] if output else ''}")
                    messages.append({"role": "tool", "tool_call_id": call["id"], "content": output})
            print("\nStopped after", MAX_STEPS, "steps without a final answer.")


if __name__ == "__main__":
    asyncio.run(main(" ".join(sys.argv[1:]) or "What telescope did the Vellmere Lake Observatory open with?"))
