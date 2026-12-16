# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Call every Granite Switch check through the MCP Python SDK. No language model needed.

    uv run python examples/mcp_client.py                      # http://localhost:7860/mcp
    MCP_URL=https://my-server/mcp MCP_AUTH_TOKEN=... uv run python examples/mcp_client.py
"""

from __future__ import annotations

import asyncio
import json
import os

import httpx2  # the HTTP client the MCP SDK uses; installed with mcp
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

URL = os.environ.get("MCP_URL", "http://localhost:7860/mcp")
TOKEN = os.environ.get("MCP_AUTH_TOKEN", "")

CONVERSATION = [
    {"role": "user", "content": "When did the Vellmere Lake Observatory open?"},
    {"role": "assistant", "content": "It opened to the public in 1931."},
    {"role": "user", "content": "What telescope did it have then?"},
]
DOCUMENTS = [
    {"doc_id": "history", "text": "The Vellmere Lake Observatory opened to the public in 1931. Its first "
     "instrument was a 24 inch refracting telescope, which remained in service until 1978."},
    {"doc_id": "today", "text": "Since 1979 the observatory has used a 1.2 metre reflecting telescope."},
]
RESPONSE = "In 1931 it had a 24 inch refracting telescope. It was replaced in 1979 by a 2 metre reflector."

CALLS = [
    ("clarify_query", {"conversation": CONVERSATION}),
    ("rewrite_query", {"conversation": CONVERSATION}),
    ("check_answerability", {"conversation": CONVERSATION, "documents": DOCUMENTS}),
    ("detect_hallucination", {"conversation": CONVERSATION, "documents": DOCUMENTS, "response": RESPONSE}),
    ("generate_citations", {"conversation": CONVERSATION, "documents": DOCUMENTS, "response": RESPONSE}),
]


async def main() -> None:
    headers = {"Authorization": f"Bearer {TOKEN}"} if TOKEN else {}
    async with httpx2.AsyncClient(headers=headers, timeout=300) as http:
        async with Client(streamable_http_client(URL, http_client=http)) as client:
            tools = [t.name for t in (await client.list_tools()).tools]
            print("tools:", ", ".join(tools))
            for name, arguments in CALLS:
                if name not in tools:
                    print(f"\n{name}: not offered by this server's model")
                    continue
                result = await client.call_tool(name, arguments)
                print(f"\n== {name}")
                if result.is_error:
                    print("error:", result.content[0].text)
                    continue
                data = result.structured_content
                print("summary:", data.get("summary"))
                verdict = {k: v for k, v in data.items() if k not in {"summary", "model", "request", "raw_response"}}
                print(json.dumps(verdict, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
