# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""A local OpenAI compatible stand in for a Granite Switch endpoint, for tests and offline demos.

It answers like vLLM serving Granite Switch closely enough for Mellea and
this server, on a few synthetic examples about a fictional observatory, and
can be told to misbehave the way a hosted endpoint or proxy might:

- ``--auth bearer`` (default): requires ``Authorization: Bearer <token>``;
  ``--auth none`` accepts anything. A missing or wrong credential gets
  ``--unauth-status`` (401 by default; some hosts answer 404).
- ``--no-version``, ``--no-tokenize``, ``--no-models``: the route answers 404.
- ``--drop-chat-template-kwargs``, ``--drop-documents``: the field is
  removed before the "model" sees the request, as a proxy might.
- ``--sleeping N``: the first N requests (any route) answer 503 with an
  HTML "waking up" page, as a scaled to zero host does.
- ``--cold-start S``: the first request served after that waits S seconds
  (``--cold-start-path`` limits it to one route).

The "model" is a set of rules, not a language model: an active adapter
gives the answer the real adapter gives on these examples; with structured outputs but
no active adapter it returns the first value the schema allows (as vLLM
does when the shape is constrained but the adapter is not active), and with
neither it returns generic prose. ``/tokenize`` renders the adapter's
control token only when the selector reaches the template.

Usage::

    uv run python scripts/mock_switch_endpoint.py --port 8199 --auth none

Tests start it in a thread with ``serve_in_thread(MockConfig(...))``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import socket
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, Response
from starlette.routing import Route

DEFAULT_MODEL = "ibm-granite/granite-switch-4.1-8b-preview"
SLEEPING_PAGE = (
    "<!DOCTYPE html><html><head><title>Waking up</title></head><body>"
    "<h1>The endpoint is waking up</h1><p>Retry in a moment.</p>"
    "</body></html>"
)
GENERIC_PROSE = "Public viewing nights at the Vellmere Lake Observatory are a popular attraction for visitors."


@dataclass
class MockConfig:
    """How the mock behaves. See the module docstring."""

    model_id: str = DEFAULT_MODEL
    auth: str = "bearer"
    token: str = "mock-token"
    unauth_status: int = 401
    version: bool = True
    tokenize: bool = True
    models: bool = True
    drop_chat_template_kwargs: bool = False
    drop_documents: bool = False
    sleeping: int = 0
    cold_start: float = 0.0
    cold_start_path: str | None = None
    version_string: str = "0.19.1"


@dataclass
class MockState:
    """Counters the tests read."""

    requests: int = 0
    served: int = 0
    by_path: dict[str, int] = field(default_factory=dict)
    cold_done: bool = False
    statuses: list[tuple[str, int]] = field(default_factory=list)
    chat_header_names: list[list[str]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)


def _authorized(config: MockConfig, request: Request) -> bool:
    if config.auth == "none":
        return True
    return request.headers.get("authorization") == f"Bearer {config.token}"


def _text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""


def _schema(body: dict[str, Any]) -> Any:
    raw = (body.get("structured_outputs") or {}).get("json") or body.get("guided_json")
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except ValueError:
            return None
    return raw


def _instance(schema: dict[str, Any], defs: dict[str, Any] | None = None) -> Any:
    """The first value ``schema`` allows: what constrained decoding forces when the adapter is not active."""
    defs = defs if defs is not None else schema.get("$defs", {})
    if "$ref" in schema:
        return _instance(defs.get(schema["$ref"].rsplit("/", 1)[-1], {}), defs)
    if "enum" in schema:
        return schema["enum"][0]
    kind = schema.get("type")
    if kind == "object":
        props = schema.get("properties", {})
        return {k: _instance(props.get(k, {}), defs) for k in schema.get("required", list(props))}
    if kind == "array":
        return []
    if kind == "integer":
        return schema.get("minimum", 0)
    if kind == "boolean":
        return False
    return GENERIC_PROSE


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 3}


def _tagged(text: str, letter: str) -> list[tuple[int, str]]:
    return [(int(n), s.strip()) for n, s in re.findall(rf"<{letter}(\d+)>\s*(.*?)(?=<{letter}\d+>|$)", text, re.S)]


def _adapter_output(adapter: str, messages: list[dict[str, Any]], documents: list[dict[str, Any]] | None) -> Any:
    """What the real adapter answers on the synthetic examples."""
    users = [_text(m) for m in messages if m.get("role") == "user"]
    everything = " ".join(_text(m) for m in messages)
    last_user = users[-1] if users else ""
    if adapter == "answerability":
        if not documents:
            return "unanswerable"
        return "unanswerable" if "parking" in everything.lower() else "answerable"
    if adapter == "query_clarification":
        if len(users) == 1 and last_user.strip().lower() == "tell me about it.":
            return {"clarification": "Which place are you referring to, for example the Vellmere Lake Observatory?"}
        return {"clarification": "CLEAR"}
    if adapter == "query_rewrite":
        if "students" in last_user.lower():
            return {"rewritten_question": "How much does admission cost for students at the Vellmere Lake Observatory?"}
        return {"rewritten_question": last_user}
    if adapter == "hallucination_detection":
        out = []
        for n, sentence in _tagged(everything, "i"):
            invented = "donated" in sentence.lower() or not documents
            out.append({"r": n, "f": "unfaithful" if invented else "faithful",
                        "e": "Compared with the documents."})
        return out
    if adapter == "citations":
        doc_sentences = []
        for doc in documents or []:
            doc_sentences += _tagged(doc.get("text", ""), "c")
        out = []
        for n, sentence in _tagged(everything, "r"):
            best = max(doc_sentences, key=lambda c: len(_words(c[1]) & _words(sentence)), default=None)
            out.append({"r": n, "c": [best[0]] if best and _words(best[1]) & _words(sentence) else []})
        return out
    return None


def _prose(messages: list[dict[str, Any]], documents: list[dict[str, Any]] | None) -> str:
    question = _text(messages[-1]).lower() if messages else ""
    if "telescope" in question:
        if documents and any("Kestrel" in d.get("text", "") for d in documents):
            return "The main telescope at the Vellmere Lake Observatory is named Kestrel."
        return "The main telescope is the Vellmere Telescope."
    if "ok" in question:
        return "OK"
    return GENERIC_PROSE


def complete(config: MockConfig, body: dict[str, Any]) -> str:
    """The assistant content for one chat completion request."""
    kwargs = {} if config.drop_chat_template_kwargs else (body.get("chat_template_kwargs") or {})
    documents = None if config.drop_documents else body.get("documents")
    messages = body.get("messages") or []
    adapter = kwargs.get("adapter_name")
    schema = _schema(body)
    if adapter:
        value = _adapter_output(adapter, messages, documents)
        if value is not None:
            return json.dumps(value) if schema is not None or not isinstance(value, str) else value
    if schema is not None:
        return json.dumps(_instance(schema))
    return _prose(messages, documents)


def create_app(config: MockConfig, state: MockState | None = None) -> Starlette:
    """The mock as an ASGI app; ``state`` collects counters."""
    state = state or MockState()

    async def gate(request: Request) -> Response | None:
        with state.lock:
            state.requests += 1
            n = state.requests
            state.by_path[request.url.path] = state.by_path.get(request.url.path, 0) + 1
        if n <= config.sleeping:
            return HTMLResponse(SLEEPING_PAGE, status_code=503)
        with state.lock:
            cold = config.cold_start and not state.cold_done and (
                config.cold_start_path is None or request.url.path == config.cold_start_path)
            if cold:
                state.cold_done = True
            state.served += 1
        if cold:
            await asyncio.sleep(config.cold_start)
        if not _authorized(config, request):
            if config.unauth_status == 404:
                return HTMLResponse("<h1>404</h1><p>Sorry, we can't find the page you are looking for.</p>",
                                    status_code=404)
            return JSONResponse({"error": "Invalid credentials in Authorization header"},
                                status_code=config.unauth_status)
        return None

    def record(request: Request, response: Response) -> Response:
        with state.lock:
            state.statuses.append((request.url.path, response.status_code))
        return response

    async def chat(request: Request) -> Response:
        with state.lock:
            state.chat_header_names.append(sorted(request.headers.keys()))
        early = await gate(request)
        if early is not None:
            return record(request, early)
        body = await request.json()
        if body.get("model") != config.model_id:
            return record(request, JSONResponse(
                {"error": {"message": f"The model `{body.get('model')}` does not exist.", "code": 404}},
                status_code=404))
        if body.get("stream"):
            return record(request, JSONResponse({"error": "streaming not supported by the mock"}, status_code=400))
        content = complete(config, body)
        return record(request, JSONResponse({
            "id": f"chatcmpl-mock-{state.requests}", "object": "chat.completion", "created": int(time.time()),
            "model": config.model_id,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": content, "tool_calls": []}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105},
        }))

    async def models(request: Request) -> Response:
        early = await gate(request)
        if early is not None:
            return record(request, early)
        if not config.models:
            return record(request, JSONResponse({"detail": "Not Found"}, status_code=404))
        return record(request, JSONResponse({"object": "list", "data": [
            {"id": config.model_id, "object": "model", "owned_by": "vllm"}]}))

    async def version(request: Request) -> Response:
        early = await gate(request)
        if early is not None:
            return record(request, early)
        if not config.version or request.url.path.startswith("/v1"):
            return record(request, JSONResponse({"detail": "Not Found"}, status_code=404))
        return record(request, JSONResponse({"version": config.version_string}))

    async def tokenize(request: Request) -> Response:
        early = await gate(request)
        if early is not None:
            return record(request, early)
        if not config.tokenize or request.url.path.startswith("/v1"):
            return record(request, JSONResponse({"detail": "Not Found"}, status_code=404))
        body = await request.json()
        kwargs = {} if config.drop_chat_template_kwargs else (body.get("chat_template_kwargs") or {})
        strs = ["<|start_of_role|>", "user", "<|end_of_role|>"]
        for m in body.get("messages") or []:
            strs += _text(m).split()
        if kwargs.get("adapter_name"):
            strs.append(f"<|{kwargs['adapter_name']}|>")
        return record(request, JSONResponse({"count": len(strs), "max_model_len": 131072,
                                             "tokens": list(range(len(strs))), "token_strs": strs}))

    routes = [
        Route("/v1/chat/completions", chat, methods=["POST"]),
        Route("/v1/models", models, methods=["GET"]),
        Route("/version", version, methods=["GET"]),
        Route("/v1/version", version, methods=["GET"]),
        Route("/tokenize", tokenize, methods=["POST"]),
        Route("/v1/tokenize", tokenize, methods=["POST"]),
    ]
    app = Starlette(routes=routes)
    app.state.mock = state
    return app


class ThreadedMock:
    """The mock served by uvicorn in a background thread, on a free local port."""

    def __init__(self, config: MockConfig) -> None:
        import uvicorn

        self.config = config
        self.state = MockState()
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        self.port = sock.getsockname()[1]
        sock.close()
        self._server = uvicorn.Server(uvicorn.Config(
            create_app(config, self.state), host="127.0.0.1", port=self.port, log_level="warning",
            lifespan="off"))
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def start(self) -> "ThreadedMock":
        if self._thread.is_alive():
            return self
        self._thread.start()
        deadline = time.monotonic() + 10
        while not self._server.started:
            if time.monotonic() > deadline:  # pragma: no cover
                raise RuntimeError("mock server did not start")
            time.sleep(0.02)
        return self

    def stop(self) -> None:
        self._server.should_exit = True
        self._thread.join(timeout=10)

    def __enter__(self) -> "ThreadedMock":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()


def serve_in_thread(config: MockConfig) -> ThreadedMock:
    return ThreadedMock(config).start()


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8199)
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--auth", choices=("bearer", "none"), default="bearer")
    parser.add_argument("--token-env", default="MOCK_TOKEN", help="variable holding the accepted token")
    parser.add_argument("--unauth-status", type=int, default=401)
    parser.add_argument("--no-version", action="store_true")
    parser.add_argument("--no-tokenize", action="store_true")
    parser.add_argument("--no-models", action="store_true")
    parser.add_argument("--drop-chat-template-kwargs", action="store_true")
    parser.add_argument("--drop-documents", action="store_true")
    parser.add_argument("--sleeping", type=int, default=0)
    parser.add_argument("--cold-start", type=float, default=0.0)
    parser.add_argument("--cold-start-path", default=None)
    a = parser.parse_args()
    config = MockConfig(
        model_id=a.model_id, auth=a.auth, token=os.environ.get(a.token_env, "mock-token"),
        unauth_status=a.unauth_status, version=not a.no_version, tokenize=not a.no_tokenize,
        models=not a.no_models, drop_chat_template_kwargs=a.drop_chat_template_kwargs,
        drop_documents=a.drop_documents, sleeping=a.sleeping, cold_start=a.cold_start,
        cold_start_path=a.cold_start_path)
    uvicorn.run(create_app(config), host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
