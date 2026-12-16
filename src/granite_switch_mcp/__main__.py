# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Command line entry point.

    granite-switch-mcp serve [--transport stdio|http] [--backend NAME] [--host HOST] [--port PORT]
    granite-switch-mcp call TOOL --file REQUEST.json [--backend NAME] [--include-request] [--model NAME]

``call`` runs one tool through ``core.run_tool`` and prints the structured
result and the text block as JSON on stdout. ``serve`` runs the MCP server;
under stdio (the default, for desktop MCP clients), stdout carries only the
MCP stream and every log line goes to stderr. ``serve --transport http``
runs the HTTP app (``api.py``): the streamable HTTP MCP endpoint at
``/mcp``, the REST mirror under ``/v1/tools`` and the checks page at ``/``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from . import logging_setup
from .config import Settings, resolve_version

BACKENDS = ("mellea_switch", "fake")


def _settings(args: argparse.Namespace) -> Settings:
    settings = Settings()
    if args.backend:
        settings = settings.model_copy(update={"backend": args.backend})
    return settings


async def _call(args: argparse.Namespace) -> int:
    from .backends.base import BackendError
    from .core import Deps, ToolError, make_backend, run_tool

    try:
        request = json.loads(Path(args.file).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"error: cannot read {args.file}: {type(exc).__name__}", file=sys.stderr)
        return 2
    if not isinstance(request, dict):
        print("error: the request file must hold a JSON object", file=sys.stderr)
        return 2
    if args.include_request:
        request["include_request"] = True
    if args.model:
        request["model"] = args.model
    try:
        backend = make_backend(_settings(args))
    except BackendError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        outcome = await run_tool(args.tool, request, Deps(backend=backend, settings=_settings(args)))
    except ToolError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        await backend.aclose()
    print(json.dumps({"structured": outcome.structured(), "text": outcome.text()}, indent=2, ensure_ascii=False))
    return 0


def _serve_http(args: argparse.Namespace) -> int:
    import uvicorn

    from .api import build_app_from_settings

    settings = _settings(args)
    updates = {}
    if args.host:
        updates["http_host"] = args.host
    if args.port:
        updates["port"] = args.port
    if updates:
        settings = settings.model_copy(update=updates)
    app = build_app_from_settings(settings)
    uvicorn.run(app, host=settings.http_host, port=settings.port, log_config=None, access_log=False)
    return 0


def _serve(args: argparse.Namespace) -> int:
    from .backends.base import BackendError
    from .core import Deps, make_backend
    from .server import build_server

    if args.transport == "http":
        return _serve_http(args)
    settings = _settings(args)
    try:
        backend = make_backend(settings)
    except BackendError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    server = build_server(Deps(backend=backend, settings=settings))
    server.run("stdio")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser."""
    from .tools import TOOL_SPECS

    parser = argparse.ArgumentParser(prog="granite-switch-mcp", description=__doc__.splitlines()[0])
    parser.add_argument("--version", action="version", version=resolve_version())
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="run the MCP server")
    serve.add_argument("--transport", choices=("stdio", "http"), default="stdio")
    serve.add_argument("--backend", choices=BACKENDS, help="override SWITCH_BACKEND")
    serve.add_argument("--host", help="HTTP bind address (override SWITCH_HTTP_HOST)")
    serve.add_argument("--port", type=int, help="HTTP port (override PORT)")

    call = sub.add_parser("call", help="run one tool on a JSON request file")
    call.add_argument("tool", choices=sorted(TOOL_SPECS))
    call.add_argument("--file", required=True, help="JSON file with the tool input")
    call.add_argument("--backend", choices=BACKENDS, help="override SWITCH_BACKEND")
    call.add_argument("--include-request", action="store_true", help="also return the request sent to Switch")
    call.add_argument("--model", help="the Switch model (short name or model ID; default SWITCH_MODEL)")
    return parser


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and run the command."""
    # Logging first: Mellea writes to stdout unless it is configured before use.
    logging_setup.configure_logging()
    args = build_parser().parse_args(argv)
    if args.command == "call":
        raise SystemExit(asyncio.run(_call(args)))
    raise SystemExit(_serve(args))


if __name__ == "__main__":
    main()
