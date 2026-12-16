# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""The HTTP app: streamable HTTP MCP, a REST mirror of the tools and the checks page.

| Route | Access | Purpose |
|---|---|---|
| ``/mcp`` | token, when set | streamable HTTP MCP endpoint (stateless) |
| ``POST /v1/tools/{tool}`` | token, when set | one tool over REST: the body is its arguments, the result its structured content plus ``next_step`` |
| ``GET /`` | open | the checks page: try each tool in the browser |
| ``GET /adapters`` | open | the backend, the default model and every configured model with its tools and adapters |
| ``GET /auth`` | open | for the page: whether a server token is required (never the token) |
| ``GET /version`` | open | the server version |
| ``GET /health`` | open | ready when the backend was built (503 with the problems otherwise) |
| ``GET /livez`` | open | liveness only |

``MCP_AUTH_TOKEN`` protects ``/mcp`` and ``/v1/tools/*``: send it as
``Authorization: Bearer <token>`` or in the ``X-MCP-Token`` header. Without
it the server is open, so it binds to ``127.0.0.1`` by default and accepts
only localhost ``Host`` headers (``SWITCH_ALLOWED_HOSTS`` widens this);
set a token on any server others can reach. The endpoint key (``SWITCH_API_KEY``) stays on the
server and is never returned.

Errors: an invalid request is a 400 (422 for a body that is not an object),
a missing or wrong server token a 401, a host outside ``SWITCH_ALLOWED_HOSTS``
a 421, a rejected endpoint key or a failing endpoint a 502, an unreachable or
overloaded endpoint a 503. Messages name fields and failure kinds, never content.

Log records carry tool, adapter, model, status, latency and sizes only.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from importlib.resources import files
from typing import Any

from fastapi import Body, FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.requests import Request
from fastapi.responses import HTMLResponse, JSONResponse
from mcp.server.streamable_http_manager import StreamableHTTPASGIApp
from mcp.server.transport_security import TransportSecuritySettings
from starlette.routing import Route
from starlette.types import Receive, Scope, Send

from .auth import HostAllowMiddleware, TokenAuthMiddleware
from .backends.base import AdapterBackend, AdapterCall, AdapterResult, BackendError, BackendNotConfigured
from .config import Settings, resolve_version
from .core import Deps, ToolBackendError, ToolError, ToolInputError, ToolUnavailableError, make_backend, run_tool
from .probe import EndpointProbe
from .server import SERVER_NAME, adapters_resource, build_server
from .switch_models import SwitchModelMiddleware, SwitchModelRegistry, load_switch_models
from .tools import TOOL_SPECS

logger = logging.getLogger(__name__)

MCP_PATH = "/mcp"
TOOLS_PATH = "/v1/tools"


class UnavailableBackend:
    """Stands in for a backend that could not be built, so the app still starts and reports why."""

    name = "unavailable"
    selects_models = True  # so the configured models are still listed, as unavailable

    def __init__(self, reason: str, models: SwitchModelRegistry | None = None) -> None:
        self.reason = reason
        self.models = models

    async def call(self, call: AdapterCall) -> AdapterResult:
        raise BackendNotConfigured(f"The Switch backend is unavailable: {self.reason}")

    def info(self) -> dict[str, Any]:
        return {"backend": self.name, "model": None, "revision": None, "selector_key": None, "adapters": [], "models": []}

    async def aclose(self) -> None:
        """Nothing to release."""


def _status_for(exc: ToolError) -> int:
    if isinstance(exc, ToolInputError):
        return 400
    if isinstance(exc, ToolUnavailableError):
        return 503
    if isinstance(exc, ToolBackendError):
        # The endpoint key is the server's, so a rejected key is a bad gateway, never the caller's 401.
        return 503 if exc.retryable else 502
    return 500


def _index_html() -> str:
    return files(__package__).joinpath("static", "index.html").read_text(encoding="utf-8")


class _ASGIEndpoint:
    """Wraps an ASGI callable so Starlette's ``Route`` serves it as a raw ASGI app (all methods)."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        await self.app(scope, receive, send)


def build_app(
    settings: Settings,
    backend: AdapterBackend | None = None,
    problems: list[str] | None = None,
) -> FastAPI:
    """Build the FastAPI app.

    Args:
        settings: The server settings.
        backend: The Switch backend; built from ``settings`` when None. A
            backend that cannot be built is replaced by one that reports why,
            so the app still starts and ``/health`` says what is wrong.
        problems: Startup problems to report in ``/health``.
    """
    startup_problems = list(problems or [])
    if backend is None:
        models = None
        if settings.backend != "fake":
            try:
                models = load_switch_models(settings)  # once: the backend and the model list share it
            except ValueError as exc:
                logger.error("cannot load the Switch models: %s", exc)
                startup_problems.append(f"models: {exc}")
        try:
            backend = make_backend(settings, models)
        except BackendError as exc:
            logger.error("the Switch backend is unavailable: %s", exc)
            startup_problems.append(f"backend: {exc}")
            backend = UnavailableBackend(str(exc), models)
    deps = Deps(backend=backend, settings=settings)
    server = build_server(deps)
    state: dict[str, StreamableHTTPASGIApp] = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # The MCP route is appended, not mounted, so its session manager is driven here.
        server.streamable_http_app(
            streamable_http_path=MCP_PATH,
            stateless_http=True,
            transport_security=TransportSecuritySettings(
                enable_dns_rebinding_protection=False, allowed_hosts=["*"], allowed_origins=["*"]
            ),
        )
        state["mcp"] = StreamableHTTPASGIApp(server.session_manager)
        async with server.session_manager.run():
            try:
                yield
            finally:
                await backend.aclose()

    app = FastAPI(
        title=SERVER_NAME,
        description="Granite Switch adapters as MCP tools (at /mcp), also available as REST calls under /v1/tools.",
        version=resolve_version(),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url=None,
    )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        # FastAPI's default handler echoes the input; return field paths and messages only.
        detail = [{"loc": list(e.get("loc", ())), "msg": e.get("msg", ""), "type": e.get("type", "")} for e in exc.errors()]
        return JSONResponse({"detail": detail}, status_code=422)

    @app.get("/version", tags=["health"])
    def version() -> dict:
        return {"version": app.version}

    probe = EndpointProbe(ttl=settings.probe_interval, timeout=settings.probe_timeout)

    @app.get("/adapters", tags=["catalog"])
    async def adapters() -> dict[str, Any]:
        """The backend, the default model and every configured model with its tools and adapters; no keys or endpoints.

        Each model's ``endpoint`` reports whether its endpoint answers now (see ``probe.py``), checked at most
        once per ``SWITCH_PROBE_INTERVAL`` seconds.
        """
        body = adapters_resource(deps)
        if deps.models is not None:
            results = await probe.check_all(list(deps.models.models))
            for entry in body.get("models", []):
                if entry["name"] in results:
                    entry["endpoint"] = results[entry["name"]].as_dict()
        return body

    @app.get("/auth", tags=["catalog"])
    def auth_info() -> dict[str, Any]:
        """For the page: whether it must ask for the server token. Never the token itself."""
        return {"server_token": bool(settings.mcp_auth_token), "header": settings.auth_header}

    @app.get("/livez", tags=["health"])
    def livez() -> JSONResponse:
        """Liveness only: the process answers HTTP."""
        return JSONResponse({"status": "alive"})

    @app.get("/health", tags=["health"])
    def health() -> JSONResponse:
        """Ready when the backend was built and the default model has its adapter configs."""
        found = list(startup_problems)
        body = {"status": "ok" if not found else "not_ready", "version": app.version, "backend": backend.name}
        if deps.models is not None:
            body["default_model"] = deps.models.default.name
        if found:
            body["problems"] = found
        return JSONResponse(body, status_code=200 if not found else 503)

    @app.post(TOOLS_PATH + "/{tool}", tags=["tools"])
    async def call_tool(tool: str, body: dict[str, Any] | None = Body(default=None)) -> Any:
        """Run one tool over REST. The body is the tool's arguments; the result is its structured content."""
        if tool not in TOOL_SPECS:
            raise HTTPException(status_code=404, detail=f"Unknown tool {tool!r}; available: {', '.join(TOOL_SPECS)}")
        try:
            outcome = await run_tool(tool, body or {}, deps)
        except ToolError as exc:
            raise HTTPException(status_code=_status_for(exc), detail=str(exc)) from None
        # The MCP structured content, plus the next step that MCP clients get in the text block.
        return {**outcome.structured(), "next_step": outcome.next_step}

    html = _index_html()

    @app.get("/", include_in_schema=False)
    def landing() -> HTMLResponse:
        return HTMLResponse(html)

    async def mcp_endpoint(scope: Scope, receive: Receive, send: Send) -> None:
        mcp_app = state.get("mcp")
        if mcp_app is None:  # pragma: no cover - the lifespan always starts it
            raise RuntimeError("the MCP session manager is not running")
        await mcp_app(scope, receive, send)

    app.router.routes.append(Route(MCP_PATH, endpoint=_ASGIEndpoint(mcp_endpoint)))
    app.add_middleware(
        HostAllowMiddleware,
        allowed=settings.effective_allowed_hosts,
        protected_prefixes=(MCP_PATH, TOOLS_PATH),
    )
    app.add_middleware(
        TokenAuthMiddleware,
        token=settings.mcp_auth_token,
        header=settings.auth_header,
        protected_prefixes=(MCP_PATH, TOOLS_PATH),
    )
    # Outermost, so the model choice is set for every handler, MCP included.
    app.add_middleware(SwitchModelMiddleware)
    if not settings.mcp_auth_token:
        logger.warning(
            "MCP_AUTH_TOKEN is unset: %s and %s are open to anyone who can reach this server", MCP_PATH, TOOLS_PATH
        )
    return app


def build_app_from_settings(settings: Settings) -> FastAPI:
    """Build the app for ``serve --transport http``."""
    return build_app(settings)
