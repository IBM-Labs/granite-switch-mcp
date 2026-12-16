# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""MCP server assembly: instructions, the five check tools, a prompt and two resources.

An ``mcp`` 2.x ``MCPServer`` built from a ``Deps`` object, with every tool
delegating to the framework independent core (``core.run_tool``).

Surface:

- Instructions: the base prompt, the pipeline order and a note that the
  order is advisory.
- Tools ``clarify_query``, ``rewrite_query``, ``check_answerability``,
  ``detect_hallucination`` and ``generate_citations``. Each description is
  the tool's prompt spec (summary, when to use, when not to, how to read the
  output); each result has ``structuredContent`` (the verdict, with an
  output schema) and a text block with the summary and the matching next
  step.
- Prompt ``grounded_answer``: the full composed system prompt.
- Resources ``switch://adapters`` (backend description, with every
  configured Switch model) and ``switch://system-prompt`` (the same prompt
  as text).

Model choice: each check tool takes an optional ``model`` (a short name or
model ID from ``switch_models``); over HTTP the ``X-Switch-Model`` header
sets it for every call of the request. The argument wins over the header,
and the header over the server default. Each tool description ends with a
note naming the models that have its adapter.
"""

from __future__ import annotations

import json
from typing import Annotated, Any

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError as MCPToolError
from mcp_types import CallToolResult, TextContent, ToolAnnotations
from pydantic import Field, ValidationError
from pydantic_core import to_jsonable_python

from .config import resolve_version
from .core import Deps, ToolError, _validation_message, run_tool
from .guidance.render import build_instructions, build_system_prompt
from .models import (
    MODEL_DESCRIPTION,
    AnswerabilityResult,
    CheckAnswerabilityRequest,
    CitationsResult,
    ClarificationResult,
    ClarifyQueryRequest,
    ConversationInput,
    DetectHallucinationRequest,
    DocumentInput,
    GenerateCitationsRequest,
    HallucinationResult,
    RewriteQueryRequest,
    RewriteResult,
)
from .tools import SERVED_GUIDANCE, TOOL_SPECS

SERVER_NAME = "granite-switch-mcp"


def _field(model: type, name: str) -> Any:
    """Reuse a request model's field description for the tool parameter."""
    return Field(description=model.model_fields[name].description)


def system_prompt() -> str:
    """The full system prompt: base prompt and every served tool block."""
    return build_system_prompt(SERVED_GUIDANCE)


def models_overview(deps: Deps) -> dict[str, Any]:
    """Every configured Switch model with its status, tools and adapters, and the default.

    Model ``status``: ``available``, ``missing_configs`` (its
    ``adapter_index.json`` could not be loaded), ``no_endpoint`` or
    ``unavailable`` (the backend could not be built). Adapter ``status``:
    ``available`` (a tool runs it on this model), ``unavailable`` (a tool
    exposes it, but it cannot run on this model here) or ``not_exposed``.
    Neither the endpoint nor any credential is shown.
    """
    registry = deps.models
    if registry is None:
        return {"default_model": None, "models": []}
    info = deps.backend.info()
    listed = "models" in info  # a backend that lists its models; any model it omits is unavailable
    per_model = {m["name"]: m for m in info.get("models") or []}
    supported = set(info.get("adapters") or [])
    selects = getattr(deps.backend, "selects_models", False)
    by_adapter = {spec.adapter: spec.name for spec in TOOL_SPECS.values()}
    models = []
    for m in registry.models:
        if m.name in per_model:
            status = per_model[m.name].get("status") or "unavailable"
            runnable = set(per_model[m.name].get("adapters") or [])
        elif selects and not listed:
            status = "available" if m.configs_present else "missing_configs"
            runnable = supported & set(m.adapters) if m.configs_present else set()
        else:
            status, runnable = "unavailable", set()
        adapters = []
        for item in m.index.get("adapters") or []:
            name = item.get("adapter_name")
            tool = by_adapter.get(name)
            adapters.append({
                "index": item.get("adapter_index"),
                "name": name,
                "technology": item.get("technology"),
                "tool": tool,
                "status": "not_exposed" if tool is None else ("available" if name in runnable else "unavailable"),
            })
        models.append({
            "name": m.name,
            "model_id": m.model_id,
            "default": m is registry.default,
            "status": status,
            "revision": m.revision,
            "adapter_source": m.adapter_ref,
            "base_model": (m.index.get("model_info") or {}).get("base_model"),
            "note": m.note,
            "error": m.config_error,
            "tools": [{"tool": s.name, "adapter": s.adapter, "enabled": s.adapter in runnable} for s in TOOL_SPECS.values()],
            "adapters": adapters,
        })
    return {"default_model": registry.default.name, "models": models}


def adapters_resource(deps: Deps) -> dict[str, Any]:
    """Content of ``switch://adapters``: the default model's backend description, then every model."""
    info = dict(deps.backend.info())
    info.pop("models", None)
    info["server_version"] = resolve_version()
    info["tools"] = [
        {"tool": s.name, "adapter": s.adapter, "mellea_function": s.mellea_function, "enabled": s.adapter in info.get("adapters", [])}
        for s in TOOL_SPECS.values()
    ]
    info.update(models_overview(deps))
    return info


def model_description(deps: Deps, adapter: str) -> str:
    """The ``model`` parameter description for a tool, naming the models that have its adapter."""
    if deps.models is None:
        return "Not supported by this server's backend; omit it."
    return (
        f"{MODEL_DESCRIPTION} Models with this check: {deps.models.describe_names(adapter)}. "
        "An unknown name is an error that lists the models."
    )


def model_note(deps: Deps, adapter: str) -> str:
    """The note appended to a check tool's description."""
    if deps.models is None:
        return ""
    lacking = [m.name for m in deps.models.models if adapter not in m.adapters]
    note = (
        f"\n\nModel: this check runs on Granite Switch {deps.models.default.name} unless the call passes "
        f"`model` or the session sends the `X-Switch-Model` header; models with this check: "
        f"{deps.models.describe_names(adapter)}."
    )
    if lacking:
        note += f" Not available on: {', '.join(lacking)}."
    return note


def server_instructions(deps: Deps) -> str:
    """The server instructions."""
    return build_instructions()


class SwitchMCPServer(MCPServer):
    """``MCPServer`` whose argument validation errors name fields and rules, never the values.

    The stock message is pydantic's, which repeats the rejected input (for
    example a conversation turn with an unknown role). Here it is replaced
    by the field paths and messages only, as ``core.run_tool`` reports them.
    """

    async def call_tool(self, name: str, arguments: dict[str, Any], context: Any = None) -> Any:
        try:
            return await super().call_tool(name, arguments, context)
        except MCPToolError as exc:
            cause = exc.__cause__
            if isinstance(cause, ValidationError):
                raise MCPToolError(f"Error executing tool {name}: {_validation_message(cause)}") from cause
            raise


def build_server(deps: Deps) -> MCPServer:
    """Build the MCP server on ``deps``."""
    mcp = SwitchMCPServer(SERVER_NAME, instructions=server_instructions(deps), version=resolve_version())

    async def _run(name: str, arguments: dict[str, Any]) -> CallToolResult:
        try:
            outcome = await run_tool(name, to_jsonable_python(arguments), deps)
        except ToolError as exc:
            # The message is already sanitized (fields, IDs and failure kinds only).
            raise MCPToolError(str(exc)) from None
        return CallToolResult(
            content=[TextContent(type="text", text=outcome.text())],
            structured_content=outcome.structured(),
        )

    def _register(name: str, fn: Any) -> None:
        spec = TOOL_SPECS[name]
        fn.__annotations__["model"] = Annotated[str | None, Field(description=model_description(deps, spec.adapter))]
        mcp.add_tool(
            fn,
            name=spec.name,
            title=spec.title,
            description=spec.description + model_note(deps, spec.adapter),
            annotations=ToolAnnotations(title=spec.title, read_only_hint=True, idempotent_hint=True),
        )

    async def clarify_query(
        conversation: Annotated[ConversationInput, _field(ClarifyQueryRequest, "conversation")],
        documents: Annotated[list[DocumentInput] | None, _field(ClarifyQueryRequest, "documents")] = None,
        include_request: Annotated[bool, _field(ClarifyQueryRequest, "include_request")] = False,
        model: str | None = None,
    ) -> Annotated[CallToolResult, ClarificationResult]:
        return await _run(
            "clarify_query",
            {"conversation": conversation, "documents": documents, "include_request": include_request, "model": model},
        )

    async def rewrite_query(
        conversation: Annotated[ConversationInput, _field(RewriteQueryRequest, "conversation")],
        include_request: Annotated[bool, _field(RewriteQueryRequest, "include_request")] = False,
        model: str | None = None,
    ) -> Annotated[CallToolResult, RewriteResult]:
        return await _run("rewrite_query", {"conversation": conversation, "include_request": include_request, "model": model})

    async def check_answerability(
        conversation: Annotated[ConversationInput, _field(CheckAnswerabilityRequest, "conversation")],
        documents: Annotated[list[DocumentInput], _field(CheckAnswerabilityRequest, "documents")],
        include_request: Annotated[bool, _field(CheckAnswerabilityRequest, "include_request")] = False,
        model: str | None = None,
    ) -> Annotated[CallToolResult, AnswerabilityResult]:
        return await _run(
            "check_answerability",
            {"conversation": conversation, "documents": documents, "include_request": include_request, "model": model},
        )

    async def detect_hallucination(
        conversation: Annotated[ConversationInput, _field(DetectHallucinationRequest, "conversation")],
        documents: Annotated[list[DocumentInput], _field(DetectHallucinationRequest, "documents")],
        response: Annotated[str, _field(DetectHallucinationRequest, "response")],
        include_request: Annotated[bool, _field(DetectHallucinationRequest, "include_request")] = False,
        model: str | None = None,
    ) -> Annotated[CallToolResult, HallucinationResult]:
        return await _run(
            "detect_hallucination",
            {"conversation": conversation, "documents": documents, "response": response,
             "include_request": include_request, "model": model},
        )

    async def generate_citations(
        conversation: Annotated[ConversationInput, _field(GenerateCitationsRequest, "conversation")],
        documents: Annotated[list[DocumentInput], _field(GenerateCitationsRequest, "documents")],
        response: Annotated[str, _field(GenerateCitationsRequest, "response")],
        include_request: Annotated[bool, _field(GenerateCitationsRequest, "include_request")] = False,
        model: str | None = None,
    ) -> Annotated[CallToolResult, CitationsResult]:
        return await _run(
            "generate_citations",
            {"conversation": conversation, "documents": documents, "response": response,
             "include_request": include_request, "model": model},
        )

    for fn in (clarify_query, rewrite_query, check_answerability, detect_hallucination, generate_citations):
        _register(fn.__name__, fn)

    @mcp.prompt(
        name="grounded_answer",
        title="Grounded answer",
        description=(
            "The full system prompt for answering from documents with these checks: "
            "tool philosophy, response guidelines and every tool's usage notes, grouped by pipeline stage."
        ),
    )
    def grounded_answer() -> str:
        return system_prompt()

    @mcp.resource(
        "switch://adapters",
        name="adapters",
        title="Switch adapters",
        description=(
            "Backend, default model, adapter revision, selector key and the adapter behind each tool; "
            "then every selectable Switch model with its status and adapters."
        ),
        mime_type="application/json",
    )
    def adapters() -> str:
        return json.dumps(adapters_resource(deps), indent=2)

    @mcp.resource(
        "switch://system-prompt",
        name="system-prompt",
        title="System prompt",
        description="The grounded_answer prompt text: the system prompt for these tools.",
        mime_type="text/markdown",
    )
    def system_prompt_resource() -> str:
        return system_prompt()

    return mcp
