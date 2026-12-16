# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""The HTTP app on the fake backend: open routes, the page, REST tools, the token, allowed hosts and MCP over HTTP."""

from __future__ import annotations

import logging

import httpx2
from conftest import ADAPTERS, CONVERSATION, DOCS, make_settings
from fastapi.testclient import TestClient
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

from granite_switch_mcp.api import build_app
from granite_switch_mcp.backends.fake import FakeBackend
from granite_switch_mcp.logging_setup import configure_logging
from granite_switch_mcp.tools import TOOL_SPECS

TOKEN = "test-token-4471"
RESPONSE = "Admission costs 12 euros for adults."
BODIES = {
    "clarify_query": {"conversation": CONVERSATION},
    "rewrite_query": {"conversation": CONVERSATION},
    "check_answerability": {"conversation": CONVERSATION, "documents": DOCS},
    "detect_hallucination": {"conversation": CONVERSATION, "documents": DOCS, "response": RESPONSE},
    "generate_citations": {"conversation": CONVERSATION, "documents": DOCS, "response": RESPONSE},
}


def client(token: str = "", host: str = "localhost:7860") -> TestClient:
    app = build_app(make_settings(backend="fake", mcp_auth_token=token), backend=FakeBackend())
    return TestClient(app, base_url=f"http://{host}")


def test_open_routes_and_page():
    with client(TOKEN) as c:
        for path in ("/", "/version", "/health", "/livez", "/adapters", "/auth"):
            assert c.get(path).status_code == 200, path
        assert c.get("/auth").json() == {"server_token": True, "header": "X-MCP-Token"}
        assert [t["tool"] for t in c.get("/adapters").json()["tools"]] == list(TOOL_SPECS)
        for path in ("/auth", "/adapters", "/health"):
            assert TOKEN not in c.get(path).text and str(ADAPTERS.parent) not in c.get(path).text
        html = c.get("/").text
    assert "<title>Granite Switch MCP</title>" in html and all(tool in html for tool in TOOL_SPECS)
    assert "<script src=" not in html and '<link rel="stylesheet"' not in html
    # The page runs each check as an MCP tool call, not through the REST mirror.
    assert '"tools/call"' in html and 'fetch("/mcp"' in html and "/v1/tools/" not in html


def test_rest_tools_and_input_errors():
    with client() as c:
        for tool, body in BODIES.items():
            r = c.post(f"/v1/tools/{tool}", json=body)
            assert r.status_code == 200, (tool, r.text)
            assert r.json()["summary"] and r.json()["next_step"] and r.json()["model"]
        assert c.post("/v1/tools/nope", json={}).status_code == 404
        assert c.post("/v1/tools/check_answerability", json={"conversation": CONVERSATION}).status_code == 400
        r = c.post("/v1/tools/check_answerability", json={"conversation": CONVERSATION, "documents": "not json"})
        assert r.status_code == 400 and "documents" in r.json()["detail"]


def test_token_and_allowed_hosts():
    body = BODIES["clarify_query"]
    with client(TOKEN, host="my-space.hf.space") as c:  # with a token, any host
        for headers, status in [({}, 401), ({"Authorization": "Bearer wrong"}, 401),
                                ({"Authorization": f"Bearer {TOKEN}"}, 200), ({"X-MCP-Token": TOKEN}, 200),
                                ({"X-MCP-Token": "", "Authorization": f"Bearer {TOKEN}"}, 200)]:
            assert c.post("/v1/tools/clarify_query", json=body, headers=headers).status_code == status, headers
    with client(host="evil.example") as c:  # without one, localhost only (DNS rebinding)
        assert c.post("/v1/tools/clarify_query", json=body).status_code == 421
        assert c.get("/").status_code == 200
    with client(host="127.0.0.1:7860") as c:
        assert c.post("/v1/tools/clarify_query", json=body).status_code == 200


async def test_mcp_over_http():
    app = client(TOKEN).app
    async with app.router.lifespan_context(app):
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://test") as http:
            r = await http.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
            assert r.status_code == 401
        async with httpx2.AsyncClient(transport=transport, base_url="http://test",
                                      headers={"Authorization": f"Bearer {TOKEN}"}) as http:
            async with Client(streamable_http_client("http://test/mcp", http_client=http)) as mcp:
                assert [t.name for t in (await mcp.list_tools()).tools] == list(TOOL_SPECS)
                result = await mcp.call_tool("check_answerability", BODIES["check_answerability"])
                assert not result.is_error and result.structured_content["is_answerable"] is not None


def test_http_client_loggers_are_quiet():
    """Endpoint URLs stay out of the logs: the HTTP client libraries log every request URL at INFO."""
    configure_logging()
    for name in ("httpx", "httpx2", "httpcore"):
        assert not logging.getLogger(name).isEnabledFor(logging.INFO), name
