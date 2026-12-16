# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Optional server token, as pure ASGI middleware.

When ``MCP_AUTH_TOKEN`` is set, the protected paths (``/mcp`` and
``/v1/tools/*``) need it, as ``Authorization: Bearer <token>`` (what most MCP
clients send) or in the ``X-MCP-Token`` header (for a host that consumes
``Authorization`` itself). When it is not set, the server is open, so
``HostAllowMiddleware`` accepts only localhost ``Host`` headers unless
``SWITCH_ALLOWED_HOSTS`` says otherwise. Set a token on any server others can
reach.

A pure ASGI middleware is used rather than Starlette's
``BaseHTTPMiddleware``, because the streamable HTTP transport streams its
responses (SSE) and ``BaseHTTPMiddleware`` buffers the body. The token is
compared in constant time.
"""

from __future__ import annotations

import hmac
from collections.abc import Iterable

from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

DEFAULT_HEADER = "X-MCP-Token"


def supplied_token(headers: Iterable[tuple[bytes, bytes]], header: bytes) -> bytes | None:
    """The token a request carries: the ``header`` value, else the ``Authorization: Bearer`` credentials."""
    configured = None
    bearer = None
    for name, value in headers:
        if name == header and configured is None and value.strip():
            configured = value
        elif name == b"authorization" and bearer is None:
            scheme, _, credentials = value.partition(b" ")
            if scheme.lower() == b"bearer":
                bearer = credentials.strip()
    return configured if configured is not None else bearer


LOCAL_HOSTS = ("127.0.0.1:*", "localhost:*", "[::1]:*")


def host_allowed(host: str, allowed: Iterable[str]) -> bool:
    """Whether the ``Host`` header value matches an entry: ``*``, an exact host, or ``name:*`` for any port."""
    host = host.lower()
    bare = host.rsplit(":", 1)[0] if not host.endswith("]") else host
    for entry in allowed:
        entry = entry.lower()
        if entry == "*" or entry == host:
            return True
        if entry.endswith(":*") and entry[:-2] == bare:
            return True
    return False


class HostAllowMiddleware:
    """Refuse requests to ``protected_prefixes`` whose ``Host`` is not allowed (DNS rebinding protection).

    A web page the user visits could otherwise point a domain it controls at
    a server on the user's machine and call the tools. ``allowed`` of
    ``("*",)`` turns the check off.
    """

    def __init__(self, app: ASGIApp, allowed: Iterable[str], protected_prefixes: Iterable[str]) -> None:
        self.app = app
        self.allowed = tuple(allowed)
        self.prefixes = tuple(protected_prefixes)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and "*" not in self.allowed and scope["path"].startswith(self.prefixes):
            host = dict(scope.get("headers") or []).get(b"host", b"").decode("latin-1")
            if not host_allowed(host, self.allowed):
                response = JSONResponse(
                    {"detail": "Host not allowed; set SWITCH_ALLOWED_HOSTS (or MCP_AUTH_TOKEN) to serve other hosts"},
                    status_code=421,
                )
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


class TokenAuthMiddleware:
    """Require the server token on paths under ``protected_prefixes``; other paths pass through.

    With an empty ``token`` every request passes (the server is open).
    """

    def __init__(
        self,
        app: ASGIApp,
        token: str,
        header: str = DEFAULT_HEADER,
        protected_prefixes: Iterable[str] = ("/mcp", "/v1/tools"),
    ) -> None:
        self.app = app
        self.token = token.encode()
        self.header = header.lower().encode("latin-1")
        self.header_name = header
        self.protected_prefixes = tuple(p.rstrip("/") for p in protected_prefixes)

    def is_protected(self, path: str) -> bool:
        return any(path == p or path.startswith(p + "/") for p in self.protected_prefixes)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if not self.token or scope["type"] != "http" or not self.is_protected(scope.get("path", "")):
            await self.app(scope, receive, send)
            return
        supplied = supplied_token(scope.get("headers", []), self.header)
        if supplied and hmac.compare_digest(supplied, self.token):
            await self.app(scope, receive, send)
            return
        response = JSONResponse(
            {
                "error": "unauthorized",
                "detail": f"Send the server token as Authorization: Bearer or in the {self.header_name} header.",
            },
            status_code=401,
            headers={"WWW-Authenticate": "Bearer"},
        )
        await response(scope, receive, send)
