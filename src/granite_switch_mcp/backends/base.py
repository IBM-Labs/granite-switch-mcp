# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""The AdapterBackend protocol shared by every Switch backend.

A backend runs one RAG adapter on one prepared call and returns the
processed output. The tools never see transport details; they normalize the
processed output with the verdict functions.

Processed output contract, per adapter (the shape the verdict
normalizers consume):

| ``adapter`` | Processed output |
|---|---|
| ``answerability`` | ``{"answerability": "answerable" or "unanswerable"}`` |
| ``query_clarification`` | ``{"clarification": "CLEAR" or a clarifying question}`` |
| ``query_rewrite`` | ``{"rewritten_question": the self contained question}`` |
| ``hallucination_detection`` | list of ``{response_begin, response_end, response_text, faithfulness, explanation}`` |
| ``citations`` | list of ``{response_begin, response_end, response_text, citation_doc_id, citation_begin, citation_end, citation_text}`` |

Mellea's ``check_answerability``, ``clarify_query`` and ``rewrite_question``
return the bare string, so a Mellea backend wraps it in the one key dict
above.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

if TYPE_CHECKING:
    from ..switch_models import SwitchModel

AdapterName = Literal["answerability", "query_clarification", "query_rewrite", "hallucination_detection", "citations"]

# Characters of document text kept in a returned request (include_request).
REQUEST_DOC_CHARS = 200


@dataclass(frozen=True)
class AdapterCall:
    """One adapter call, built by a tool from the client's inputs.

    Attributes:
        adapter: The Switch adapter to run.
        messages: ``{role, content}`` turns. For answerability and query
            clarification the last turn is the user query; for hallucination
            detection and citations the last turn is the assistant response
            under test.
        documents: ``{doc_id, text}`` items, or None for query clarification
            without documents (no ``documents`` field is sent then).
        include_request: Whether the backend should return the request it sent.
        model: The Switch model to run on (resolved by ``core.run_tool``),
            or None for the backend's default.
    """

    adapter: AdapterName
    messages: list[dict[str, str]]
    documents: list[dict[str, str]] | None
    include_request: bool = False
    model: "SwitchModel | None" = None


@dataclass
class AdapterResult:
    """What a backend returns for one call.

    Attributes:
        output: The processed adapter output (see the module docstring).
        request: The request sent, with document text truncated, when
            ``include_request`` was set; otherwise None. Never logged.
        model: The ID of the model that ran the adapter, when known.
    """

    output: Any
    request: dict[str, Any] | None = field(default=None)
    model: str | None = None


@runtime_checkable
class AdapterBackend(Protocol):
    """A Switch backend.

    Implementations: ``fake.FakeBackend`` (tests and local trials),
    ``mellea_switch.MelleaSwitchBackend`` (Granite Switch through Mellea).
    """

    name: str
    """Backend identifier, for example "mellea_switch"."""

    # Backends that run on a chosen Switch model (``AdapterCall.model``) also
    # set ``selects_models = True`` and may expose ``models``, the
    # ``SwitchModelRegistry`` they were built with.

    async def call(self, call: AdapterCall) -> AdapterResult:
        """Run one adapter call.

        Raises:
            BackendError: On any failure, as one of its subclasses. The
                message must not contain conversation, document or response
                content.
        """
        ...

    def info(self) -> dict[str, Any]:
        """Describe the backend for the ``switch://adapters`` resource.

        Keys: ``backend``, ``model``, ``revision`` (adapter config revision,
        or None), ``selector_key`` (or None) and ``adapters`` (adapter names
        the backend can run), all for the default model; a backend that
        selects models adds ``models``, one ``{name, model_id, status,
        adapters, adapter_source}`` item per configured model. Never an
        endpoint URL or a key.
        """
        ...

    async def aclose(self) -> None:
        """Release clients and worker threads."""
        ...


class BackendError(Exception):
    """A backend failure. ``str(error)`` is safe to show a client and to log."""

    retryable: bool = False


class BackendTimeout(BackendError):
    """Every attempt timed out (an adapter can take a minute to load when cold)."""

    retryable = True


class BackendUnavailable(BackendError):
    """The endpoint could not be reached, or answered 5xx on every attempt."""

    retryable = True


class BackendRejected(BackendError):
    """The endpoint refused the request (4xx): credentials, quota or a bad request."""


class BackendCredentialsError(BackendRejected):
    """The Switch endpoint rejected the key (401 or 403)."""


class BackendOutputError(BackendError):
    """The endpoint answered, but the output could not be parsed or validated."""


class BackendNotConfigured(BackendError):
    """The backend is missing configuration (endpoint, key) or is not implemented."""


def from_mellea_output(adapter: str, value: Any) -> Any:
    """Convert a Mellea adapter function's return value into the processed output contract.

    ``check_answerability`` and ``clarify_query`` return a bare string, which
    is wrapped in the one key dict the verdict normalizers read; the list
    returned by ``flag_hallucinated_content`` and ``find_citations`` is
    already in the contract shape.
    """
    if adapter == "answerability":
        return {"answerability": value}
    if adapter == "query_clarification":
        return {"clarification": value}
    if adapter == "query_rewrite":
        return {"rewritten_question": value}
    return value


def truncate_documents(documents: list[dict[str, str]] | None, limit: int = REQUEST_DOC_CHARS) -> list[dict[str, str]] | None:
    """Return copies of ``documents`` with text cut to ``limit`` characters."""
    if documents is None:
        return None
    out = []
    for doc in documents:
        text = doc.get("text", "")
        if len(text) > limit:
            text = text[:limit] + f"... [{len(doc['text'])} characters]"
        out.append({**doc, "text": text})
    return out
