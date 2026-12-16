# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Granite Switch through Mellea (``mellea[switch]==0.9.0``).

One ``mellea.backends.openai.OpenAIBackend`` per Switch model, built on first
use against that model's endpoint with its adapter configs
(``switch_models.SwitchModelRegistry``). The call names its model
(``AdapterCall.model``, resolved by ``core.run_tool``); without one the
default runs.

- The adapter is selected with ``chat_template_kwargs.adapter_name``, which
  Mellea sends and the Granite Switch chat template honours.
- The endpoint key (``SWITCH_API_KEY``) is sent as ``Authorization: Bearer``,
  and ``SWITCH_HEADERS`` as extra headers. The OpenAI client needs some key,
  so an endpoint without one gets a placeholder. Mellea's constructor makes
  one ``GET /version`` request, which may fail harmlessly on servers that do
  not serve it.
- Mellea prints INFO lines to stdout, which carries the stdio MCP stream, so
  ``configure_mellea_logging()`` runs before Mellea is imported.

Timeouts and retries: the ``openai`` client is built with ``max_retries=0``
and a timeout of the longest entry in ``settings.retry_timeouts`` (a cold
adapter load can take a minute or more); this module retries timeouts,
connection errors and 5xx up to ``len(settings.retry_timeouts)`` attempts,
waiting ``settings.retry_backoff_seconds`` between them, and never retries a
4xx.

Request capture (``include_request``): a hook on the HTTP client records chat
completion bodies only while a capturing call is in flight; the body whose
last message matches the call is returned, with document text truncated.
Captured bodies are never logged.
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import threading
from collections.abc import Callable
from typing import Any

from ..config import Settings
from ..logging_setup import configure_mellea_logging
from ..switch_models import SwitchModel, SwitchModelRegistry, load_switch_models
from .base import (
    AdapterCall,
    AdapterResult,
    BackendCredentialsError,
    BackendError,
    BackendNotConfigured,
    BackendOutputError,
    BackendRejected,
    BackendTimeout,
    BackendUnavailable,
    from_mellea_output,
    truncate_documents,
)

MELLEA_FUNCTIONS = {
    "answerability": "check_answerability",
    "query_clarification": "clarify_query",
    "query_rewrite": "rewrite_question",
    "hallucination_detection": "flag_hallucinated_content",
    "citations": "find_citations",
}


class _Capture:
    """Records the chat completion request bodies one call sends through ``httpx2``.

    The ``httpx2`` hook is process wide, so each call records into its own
    list, named by a context variable set in the worker thread that runs the
    call. A request from any other call, or from a thread the variable did
    not reach, is never recorded, so a call gets its own request or none.
    """

    def __init__(self) -> None:
        self._sink: contextvars.ContextVar[list[dict[str, Any]] | None] = contextvars.ContextVar(
            "switch_request_sink", default=None
        )
        self._installed = False

    def install(self) -> None:
        """Wrap ``httpx2`` client ``send`` once per process."""
        if self._installed:
            return
        try:
            import httpx2  # type: ignore[import-not-found]
        except ImportError:  # pragma: no cover - present with openai 3.x
            return
        capture = self
        orig_async, orig_sync = httpx2.AsyncClient.send, httpx2.Client.send

        async def _async_send(client, request, **kwargs):
            capture._record(request)
            return await orig_async(client, request, **kwargs)

        def _sync_send(client, request, **kwargs):
            capture._record(request)
            return orig_sync(client, request, **kwargs)

        httpx2.AsyncClient.send = _async_send
        httpx2.Client.send = _sync_send
        self._installed = True

    def _record(self, request: Any) -> None:
        sink = self._sink.get()
        if sink is None or not str(request.url).endswith("/chat/completions"):
            return
        try:
            sink.append(json.loads(request.content))
        except (ValueError, TypeError):
            return

    def run(self, fn: Callable[[], Any]) -> tuple[Any, dict[str, Any] | None]:
        """Run ``fn`` in this thread with recording on; return its value and the last body it sent."""
        sink: list[dict[str, Any]] = []
        token = self._sink.set(sink)
        try:
            value = fn()
        finally:
            self._sink.reset(token)
        return value, (sink[-1] if sink else None)


_CAPTURE = _Capture()




def _shape_request(body: dict[str, Any]) -> dict[str, Any]:
    """Keep the fields that show how a Switch call looks, with document text truncated."""
    keep = {k: v for k, v in body.items() if k not in ("documents",)}
    if "documents" in body:
        keep["documents"] = truncate_documents(body.get("documents"))
    return keep


class MelleaSwitchBackend:
    """Granite Switch adapters through Mellea's ``OpenAIBackend``."""

    name = "mellea_switch"

    selects_models = True

    def __init__(self, settings: Settings, models: SwitchModelRegistry | None = None) -> None:
        self.models = models or load_switch_models(settings)
        default = self.models.default
        if not default.base_url:
            raise BackendNotConfigured("The mellea_switch backend needs SWITCH_BASE_URL (the Switch endpoint).")
        if not default.configs_present:
            raise BackendNotConfigured(
                f"No adapter configs for {default.name}: {default.config_error or 'adapter_index.json not found'}."
            )
        self.settings = settings
        self._backends: dict[str, Any] = {}
        self._backends_lock = threading.Lock()
        configure_mellea_logging()
        _CAPTURE.install()
        self._semaphore = asyncio.Semaphore(settings.max_concurrency)

    def _backend_for(self, model: SwitchModel) -> Any:
        """The Mellea backend for ``model``, built on first use (runs in a worker thread)."""
        with self._backends_lock:
            backend = self._backends.get(model.name)
            if backend is not None:
                return backend
        from mellea.backends.openai import OpenAIBackend

        try:
            backend = OpenAIBackend(
                model_id=model.model_id,
                base_url=model.base_url,
                api_key=model.api_key or "none",
                default_headers=model.headers or None,
                load_embedded_adapters=True,
                adapter_source=str(model.adapter_source),
                timeout=max(self.settings.retry_timeouts),
                max_retries=0,
            )
        except (ValueError, TypeError, OSError) as exc:  # Mellea rejected the adapter configs
            raise BackendOutputError(
                f"cannot load the adapter configs of {model.name} from {model.adapter_ref} ({type(exc).__name__}); "
                "check SWITCH_ADAPTER_SOURCE"
            ) from None
        except Exception as exc:  # construction calls GET /version
            raise _map_error(exc, f"building the Switch backend for {model.name}") from None
        with self._backends_lock:
            existing = self._backends.get(model.name)
            if existing is not None:
                _close_quietly(backend)
                return existing
            self._backends[model.name] = backend
        return backend

    @staticmethod
    def check_model(model: SwitchModel, adapter: str) -> None:
        """Raise ``BackendNotConfigured`` unless ``adapter`` can run on ``model`` (no network)."""
        if not model.configs_present:
            raise BackendNotConfigured(
                f"The adapter configs of the Switch model {model.name} are missing"
                f" ({model.config_error or 'adapter_index.json not found'})."
            )
        if adapter not in model.adapters:
            raise BackendNotConfigured(f"The Switch model {model.name} has no {adapter} adapter.")
        if not model.base_url:
            raise BackendNotConfigured(f"No endpoint is configured for the Switch model {model.name}.")

    async def call(self, call: AdapterCall) -> AdapterResult:
        """Run one adapter call in a worker thread, with retries."""
        if call.adapter not in MELLEA_FUNCTIONS:
            raise BackendRejected(f"Adapter {call.adapter!r} is not supported by this backend.")
        model = call.model or self.models.default
        self.check_model(model, call.adapter)
        attempts = len(self.settings.retry_timeouts)
        backoff = self.settings.retry_backoff_seconds
        async with self._semaphore:
            for attempt in range(attempts):
                try:
                    if call.include_request:
                        value, body = await asyncio.to_thread(_CAPTURE.run, lambda: self._run(call, model))
                    else:
                        value, body = await asyncio.to_thread(self._run, call, model), None
                except Exception as exc:
                    error = _map_error(exc, call.adapter)
                    if not error.retryable or attempt == attempts - 1:
                        raise error from None
                    await asyncio.sleep(backoff[min(attempt, len(backoff) - 1)] if backoff else 0)
                    continue
                request = _shape_request(body) if body is not None else None
                return AdapterResult(
                    output=from_mellea_output(call.adapter, value), request=request, model=model.model_id
                )
        raise BackendUnavailable(f"{call.adapter}: no attempt made")  # pragma: no cover

    def _run(self, call: AdapterCall, model: SwitchModel) -> Any:
        backend = self._backend_for(model)
        from mellea.stdlib.components import Document, Message
        from mellea.stdlib.components.intrinsic import rag
        from mellea.stdlib.context import ChatContext

        context = ChatContext()
        for turn in call.messages[:-1]:
            context = context.add(Message(turn["role"], turn["content"]))
        target = call.messages[-1]["content"]
        documents = [
            Document(text=d["text"], doc_id=d["doc_id"], title=d.get("title")) for d in call.documents or []
        ]
        fn = getattr(rag, MELLEA_FUNCTIONS[call.adapter])
        if call.adapter == "query_rewrite":  # rewrite_question takes no documents
            return fn(target, context, backend)
        return fn(target, documents, context, backend)

    def info(self) -> dict[str, Any]:
        """Describe the backend for ``switch://adapters``: the default model, then every model."""
        default = self.models.default
        models = []
        for m in self.models.models:
            status = "missing_configs" if not m.configs_present else "no_endpoint" if not m.base_url else "available"
            runnable = [a for a in MELLEA_FUNCTIONS if a in m.adapters] if status == "available" else []
            models.append(
                {
                    "name": m.name,
                    "model_id": m.model_id,
                    "status": status,
                    "adapters": runnable,
                    "adapter_source": m.adapter_ref,
                    **({"note": m.note} if m.note else {}),
                    **({"error": m.config_error} if m.config_error else {}),
                }
            )
        return {
            "backend": self.name,
            "model": default.model_id,
            "revision": default.revision,
            "selector_key": "adapter_name",
            "adapters": [a for a in MELLEA_FUNCTIONS if a in default.adapters],
            "models": models,
        }

    async def aclose(self) -> None:
        """Close every cached Mellea backend."""
        with self._backends_lock:
            backends = list(self._backends.values())
            self._backends.clear()
        for backend in backends:
            await asyncio.to_thread(_close_quietly, backend)


def _close_quietly(backend: Any) -> None:
    close = getattr(backend, "close", None)
    if close is not None:
        try:
            close()
        except Exception:  # pragma: no cover - best effort
            pass


def _map_error(exc: Exception, what: str) -> BackendError:
    """Map an exception to a ``BackendError`` whose message carries no content."""
    if isinstance(exc, BackendError):
        return exc
    import openai

    try:
        from mellea.backends.adapters._core import AdapterSchemaMismatchError
    except ImportError:  # pragma: no cover
        AdapterSchemaMismatchError = ()  # type: ignore[assignment]

    if isinstance(exc, openai.APITimeoutError):
        return BackendTimeout(f"{what}: the Switch endpoint timed out.")
    if isinstance(exc, openai.APIConnectionError):
        return BackendUnavailable(f"{what}: the Switch endpoint could not be reached.")
    if isinstance(exc, openai.APIStatusError):
        status = exc.status_code
        if status in (401, 403):
            return BackendCredentialsError(
                f"{what}: the Switch endpoint rejected the key (HTTP {status}); check SWITCH_API_KEY."
            )
        if status >= 500:
            return BackendUnavailable(f"{what}: the Switch endpoint returned HTTP {status}.")
        return BackendRejected(f"{what}: the Switch endpoint rejected the request (HTTP {status}).")
    if isinstance(exc, (AdapterSchemaMismatchError, ValueError, TypeError)):
        return BackendOutputError(f"{what}: the adapter output could not be parsed ({type(exc).__name__}).")
    if isinstance(exc, TimeoutError):
        return BackendTimeout(f"{what}: the Switch endpoint timed out.")
    if isinstance(exc, (ConnectionError, OSError)):
        return BackendUnavailable(f"{what}: the Switch endpoint could not be reached.")
    return BackendOutputError(f"{what}: unexpected {type(exc).__name__}.")
