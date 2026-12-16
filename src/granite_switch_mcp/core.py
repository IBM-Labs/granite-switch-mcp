# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Framework independent core: ``run_tool(name, request, deps)``.

Shared by the MCP server, the CLI and the REST mirror. It validates and
coerces the inputs, builds the adapter call, calls the backend, normalizes
the processed output into the tool's verdict and adds a one line summary and
the matching next step.

Errors reach callers as ``ToolError`` with a message that is safe to show
a client: it names fields, IDs and failure kinds, never content. Log
records carry tool, adapter, status, latency and sizes only.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError

from .backends.base import AdapterBackend, BackendError
from .config import Settings
from .switch_models import SwitchModel, SwitchModelRegistry, UnknownSwitchModel, caller_switch_model, load_switch_models
from .tools import TOOL_SPECS
from .tools.inputs import InputError, coerce_conversation, coerce_documents, resolve_documents
from .tools.specs import Prepared, ToolSpec
from .verdicts.display import summary_text
from .verdicts.errors import VerdictFormatError

logger = logging.getLogger(__name__)


class ToolError(Exception):
    """A tool call failed. ``str(error)`` is safe to return to a client."""

    kind = "internal"


class ToolInputError(ToolError):
    """The request is invalid."""

    kind = "input"


class ToolUnavailableError(ToolError):
    """Something the tool needs (such as the model's adapter configs) is unavailable."""

    kind = "unavailable"


class ToolBackendError(ToolError):
    """The Switch backend failed or returned an output that could not be used."""

    kind = "backend"

    def __init__(self, message: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


@dataclass
class Deps:
    """Dependencies of ``run_tool``, injected so tests can pass fakes.

    Attributes:
        backend: The Switch backend.
        settings: The settings the backend was built from.
        models: The Switch models a call may choose. Defaults to the
            backend's registry, else one loaded from ``settings``, for a
            backend that selects models; None for any other backend.
    """

    backend: AdapterBackend
    settings: Settings = field(default_factory=Settings)
    models: SwitchModelRegistry | None = None

    def __post_init__(self) -> None:
        if self.models is None and getattr(self.backend, "selects_models", False):
            self.models = getattr(self.backend, "models", None)
            if self.models is None:
                try:
                    self.models = load_switch_models(self.settings)
                except ValueError as exc:
                    logger.error("cannot load the Switch models: %s", exc)


@dataclass
class ToolOutcome:
    """The result of one tool call."""

    tool: str
    verdict: dict[str, Any]
    summary: str | None
    next_step: str
    request: dict[str, Any] | None = None
    model: str | None = None

    def structured(self) -> dict[str, Any]:
        """The structured result: the verdict, its summary, the model that ran and the request if asked for."""
        return {**self.verdict, "summary": self.summary, "model": self.model, "request": self.request}

    def text(self) -> str:
        """The text block: the summary and the guidance for this verdict."""
        verdict = self.summary or "no verdict (unexpected adapter output)"
        return f"{self.tool} verdict: {verdict}\nNext step: {self.next_step}"


def make_backend(settings: Settings, models: SwitchModelRegistry | None = None) -> AdapterBackend:
    """Build the backend named by ``settings.backend``.

    Raises:
        BackendError: When the backend is not configured (no endpoint, or
            no adapter configs for the default model).
    """
    if settings.backend == "fake":
        from .backends.fake import FakeBackend

        return FakeBackend(model=settings.switch_model)
    from .backends.mellea_switch import MelleaSwitchBackend

    return MelleaSwitchBackend(settings, models=models)


def _validation_message(exc: ValidationError) -> str:
    """Describe a validation error by field and message type, without input values."""
    parts = []
    for err in exc.errors(include_input=False, include_url=False):
        loc = ".".join(str(p) for p in err["loc"]) or "request"
        parts.append(f"{loc}: {err['msg']}")
    return "Invalid input: " + "; ".join(parts)


def _validate(spec: ToolSpec, request: BaseModel | dict[str, Any]) -> BaseModel:
    raw = request.model_dump() if isinstance(request, BaseModel) else dict(request)
    try:
        if "conversation" in raw:
            raw["conversation"] = coerce_conversation(raw["conversation"])
        if "documents" in raw:
            raw["documents"] = coerce_documents(raw["documents"])
    except InputError as exc:
        raise ToolInputError(f"Invalid input: {exc}") from None
    try:
        return spec.request_model.model_validate(raw)
    except ValidationError as exc:
        raise ToolInputError(_validation_message(exc)) from None


def resolve_model(spec: ToolSpec, requested: str | None, deps: Deps) -> SwitchModel | None:
    """The Switch model for this call: ``requested`` (the tool argument), else the ``X-Switch-Model`` header, else the default.

    Raises:
        ToolInputError: The name is unknown, the backend cannot choose a
            model, or the model has no adapter for this tool.
        ToolUnavailableError: The model's adapter configs are missing.
    """
    wanted = (requested or "").strip() or (caller_switch_model.get() or "").strip() or None
    if deps.models is None:
        if wanted:
            raise ToolInputError(
                f"This server's {getattr(deps.backend, 'name', 'Switch')} backend cannot choose a Switch model; "
                "omit model and the X-Switch-Model header."
            )
        return None
    try:
        model = deps.models.resolve(wanted)
    except UnknownSwitchModel as exc:
        raise ToolInputError(str(exc)) from None
    if not model.configs_present:
        raise ToolUnavailableError(
            f"The adapter configs of the Switch model {model.name} could not be loaded"
            f" ({model.config_error or 'adapter_index.json not found'}); "
            f"available: {deps.models.describe_names(spec.adapter)}."
        )
    if spec.adapter not in model.adapters:
        raise ToolInputError(
            f"The Switch model {model.name} has no {spec.adapter} adapter, so {spec.name} cannot run on it; "
            f"models with it: {deps.models.describe_names(spec.adapter)}."
        )
    return model


def _check_conversation(spec: ToolSpec, conversation: list[dict[str, str]]) -> None:
    if not conversation:
        raise ToolInputError("Invalid input: conversation must contain at least one turn")
    if spec.requires_response:
        if not any(t["role"] == "user" for t in conversation):
            raise ToolInputError(
                "Invalid input: conversation must include the user's question that prompted the response"
            )
    elif conversation[-1]["role"] != "user":
        raise ToolInputError("Invalid input: conversation must end with the user query to check")


async def run_tool(name: str, request: BaseModel | dict[str, Any], deps: Deps) -> ToolOutcome:
    """Run one check tool.

    Args:
        name: Tool name (``clarify_query``, ``check_answerability``,
            ``detect_hallucination`` or ``generate_citations``).
        request: The tool input, as a dict or the tool's request model.
        deps: Backend, settings and models.

    Raises:
        ToolInputError: The tool name or the input is invalid.
        ToolBackendError: The backend failed or its output had the wrong shape.
        ToolError: Any other failure (the cause is logged by type only).
    """
    spec = TOOL_SPECS.get(name)
    if spec is None:
        raise ToolInputError(f"Unknown tool {name!r}; available: {', '.join(TOOL_SPECS)}")
    started = time.perf_counter()
    status = "error"
    model_name = "-"
    sizes: dict[str, int] = {}
    try:
        model = _validate(spec, request)
        conversation = [t.model_dump() for t in model.conversation]  # type: ignore[attr-defined]
        _check_conversation(spec, conversation)
        switch_model = resolve_model(spec, getattr(model, "model", None), deps)
        if switch_model is not None:
            model_name = switch_model.name
        try:
            documents = resolve_documents(getattr(model, "documents", None) or None)
        except InputError as exc:
            raise ToolInputError(f"Invalid input: {exc}") from None
        prepared = Prepared(conversation=conversation, documents=documents, response=getattr(model, "response", None))
        sizes = {
            "turns": len(conversation),
            "documents": len(documents or []),
            "document_chars": sum(len(d["text"]) for d in documents or []),
            "response_chars": len(prepared.response or ""),
        }
        call = dataclasses.replace(spec.build_call(prepared), model=switch_model)
        if model.include_request:  # type: ignore[attr-defined]
            call = dataclasses.replace(call, include_request=True)
        try:
            result = await deps.backend.call(call)
        except BackendError as exc:
            status = f"backend_{type(exc).__name__}"
            raise ToolBackendError(
                str(exc), retryable=exc.retryable
            ) from None
        try:
            verdict = spec.normalize(prepared, result.output)
        except VerdictFormatError as exc:
            status = "bad_output"
            raise ToolBackendError(f"The {spec.adapter} adapter output could not be used: {exc}") from None
        summary = summary_text(spec.describe(verdict))
        outcome = ToolOutcome(
            tool=spec.name,
            verdict=verdict,
            summary=summary,
            next_step=spec.next_step(prepared, verdict),
            request=result.request if model.include_request else None,  # type: ignore[attr-defined]
            model=result.model or (switch_model.model_id if switch_model is not None else None),
        )
        status = "ok"
        return outcome
    except ToolInputError:
        status = "invalid_input"
        raise
    except ToolError:
        raise
    except Exception as exc:
        status = f"internal_{type(exc).__name__}"
        logger.error("tool=%s internal error of type %s", name, type(exc).__name__)
        raise ToolError(f"Internal error while running {name}.") from None
    finally:
        logger.info(
            "tool=%s adapter=%s status=%s model=%s latency_ms=%d %s",
            name,
            spec.adapter,
            status,
            model_name,
            (time.perf_counter() - started) * 1000,
            " ".join(f"{k}={v}" for k, v in sizes.items()),
        )
