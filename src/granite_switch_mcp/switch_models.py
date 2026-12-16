# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""The Granite Switch models a caller can choose, and the per request choice.

The default model comes from the environment: ``SWITCH_BASE_URL``,
``SWITCH_MODEL``, ``SWITCH_API_KEY``, ``SWITCH_HEADERS`` and
``SWITCH_ADAPTER_SOURCE``. An optional YAML file (``SWITCH_MODELS_FILE``,
see ``config/models.example.yaml``) adds more models; an entry whose name or
model ID matches ``SWITCH_MODEL`` becomes the default.

Adapter configs: each model needs its ``adapter_index.json`` and
``io_configs/<adapter>/io.yaml`` files, which say which adapters the model
has and how Mellea formats each call and parses its output. They come from a
local directory, or from a Hugging Face model repository (by default the
repository named by the model ID). Only those small files are downloaded,
once, into the Hugging Face cache; the model weights never are.

Per call choice, highest first: the tool's ``model`` argument, the
``X-Switch-Model`` request header (``SwitchModelMiddleware`` places it in
``caller_switch_model`` for the duration of the request), then the default.
"""

from __future__ import annotations

import json
import logging
import os
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from starlette.types import ASGIApp, Receive, Scope, Send

if TYPE_CHECKING:
    from .config import Settings

logger = logging.getLogger(__name__)

HEADER_NAME = b"x-switch-model"

# The adapter config files; the weights are never downloaded.
CONFIG_PATTERNS = ["adapter_index.json", "io_configs/*/io.yaml"]

caller_switch_model: ContextVar[str | None] = ContextVar("caller_switch_model", default=None)


class UnknownSwitchModel(ValueError):
    """The requested model is not configured. ``str(error)`` lists the available models."""


@dataclass(frozen=True)
class SwitchModel:
    """One Granite Switch model.

    Attributes:
        name: Short name (for example ``granite-switch-4.1-8b-preview``).
        model_id: The model name the endpoint serves.
        base_url: The OpenAI compatible endpoint, or None when not configured.
        adapter_source: The local directory holding the adapter configs.
        adapter_ref: Where the configs were found: the directory or ``repo@revision``.
        revision: The Hugging Face revision of the configs, when they came from the Hub.
        adapters: The adapter names in ``adapter_index.json``.
        index: The ``adapter_index.json`` content (empty when missing).
        note: A remark shown in ``/adapters``.
        config_error: Why the adapter configs could not be loaded, if they could not.
        api_key: Sent to the endpoint as ``Authorization: Bearer``.
        headers: Extra request headers for the endpoint.
    """

    name: str
    model_id: str
    base_url: str | None
    adapter_source: Path | None
    adapter_ref: str = ""
    revision: str | None = None
    adapters: frozenset[str] = frozenset()
    index: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)
    note: str | None = None
    config_error: str | None = None
    api_key: str = field(default="", repr=False, compare=False, hash=False)
    headers: dict[str, str] = field(default_factory=dict, repr=False, compare=False, hash=False)

    @property
    def configs_present(self) -> bool:
        return bool(self.index)

    def matches(self, wanted: str) -> bool:
        wanted = wanted.strip().lower()
        return wanted in {self.name.lower(), self.model_id.lower(), self.model_id.rsplit("/", 1)[-1].lower()}


class SwitchModelRegistry:
    """The configured models and the default."""

    def __init__(self, models: list[SwitchModel], default: SwitchModel) -> None:
        self.models = tuple(models)
        self.default = default

    def find(self, wanted: str | None) -> SwitchModel | None:
        if not wanted or not wanted.strip():
            return None
        return next((m for m in self.models if m.matches(wanted)), None)

    def resolve(self, wanted: str | None) -> SwitchModel:
        """The model named by ``wanted`` (short name or model ID), else the default when ``wanted`` is empty.

        Raises:
            UnknownSwitchModel: ``wanted`` names no configured model.
        """
        if not wanted or not wanted.strip():
            return self.default
        found = self.find(wanted)
        if found is None:
            raise UnknownSwitchModel(
                f"Unknown Switch model {wanted.strip()[:80]!r}; available: {self.describe_names()} "
                "(short names or model IDs)."
            )
        return found

    def describe_names(self, adapter: str | None = None) -> str:
        """``a, b (default), c``, limited to the models with ``adapter`` when given."""
        picked = [m for m in self.models if adapter is None or adapter in m.adapters]
        return ", ".join(m.name + (" (default)" if m is self.default else "") for m in picked) or "none"


def read_index(adapter_source: Path | None) -> dict[str, Any]:
    if adapter_source is None:
        return {}
    try:
        return json.loads((adapter_source / "adapter_index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def resolve_adapter_source(source: str, revision: str | None = None) -> tuple[Path, str, str | None]:
    """The local directory of the adapter configs named by ``source``.

    ``source`` is a local directory, or a Hugging Face model repository whose
    ``adapter_index.json`` and ``io_configs/`` are downloaded (once, into the
    Hugging Face cache; with ``HF_HUB_OFFLINE=1`` only the cache is read).

    Returns:
        The directory, a description (``local:<directory name>`` or ``repo@revision``) and
        the revision (None for a local directory).

    Raises:
        OSError: The directory does not exist and the download failed.
    """
    path = Path(source).expanduser()
    if path.is_dir():
        return path, f"local:{path.name}", None  # never the absolute path: it shows on open routes
    if "/" in source and (source.startswith((".", "/", "~")) or source.count("/") > 1):
        raise OSError(f"the adapter config directory local:{path.name} does not exist; check SWITCH_ADAPTER_SOURCE")
    from huggingface_hub import snapshot_download

    try:
        local = snapshot_download(repo_id=source, revision=revision, allow_patterns=CONFIG_PATTERNS)
    except Exception as exc:
        raise OSError(
            f"cannot get the adapter configs of {source!r} ({type(exc).__name__}); set SWITCH_ADAPTER_SOURCE "
            "to a local directory or a Hugging Face model repository"
        ) from None
    snapshot = Path(local)
    commit = snapshot.name  # the cache names each snapshot directory by its commit
    return _plain_copy(snapshot, source, commit), f"{source}@{commit[:12]}", revision or commit


def _plain_copy(snapshot: Path, repo_id: str, commit: str) -> Path:
    """A copy of a Hub cache snapshot with real files in place of its symlinks.

    The cache links each file to a blob outside the snapshot directory, and
    Mellea refuses an io config whose resolved path leaves the model
    directory. Only the files matching ``CONFIG_PATTERNS`` are copied. The
    copy sits beside the Hugging Face cache, one directory per commit, and
    is made once.
    """
    import shutil

    from huggingface_hub import constants

    target = Path(constants.HF_HOME) / "granite-switch-mcp" / repo_id.replace("/", "--") / commit
    if (target / "adapter_index.json").is_file():
        return target
    staging = target.with_name(f"{commit}.tmp-{os.getpid()}")
    shutil.rmtree(staging, ignore_errors=True)
    # Only the config files: the snapshot may also link the model weights, when the same cache serves the model.
    for pattern in CONFIG_PATTERNS:
        for source in snapshot.glob(pattern):
            if source.is_file():
                dest = staging / source.relative_to(snapshot)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, dest)  # follows the symlink to the blob
    try:
        staging.rename(target)
    except OSError:  # another process made it first
        shutil.rmtree(staging, ignore_errors=True)
    return target


def build_model(
    *,
    name: str,
    model_id: str,
    base_url: str | None,
    adapter_source: str,
    revision: str | None = None,
    note: str | None = None,
    api_key: str = "",
    headers: dict[str, str] | None = None,
) -> SwitchModel:
    """Build one model, loading its adapter configs. A failed load leaves the model without adapters, with the reason."""
    local: Path | None = None
    ref = adapter_source
    error = None
    try:
        local, ref, revision = resolve_adapter_source(adapter_source, revision)
    except OSError as exc:
        error = str(exc)
        logger.error("model %s: %s", name, error)
    index = read_index(local)
    if local is not None and not index:
        error = f"no adapter_index.json in {ref}"
        logger.error("model %s: %s", name, error)
    names = frozenset(a.get("adapter_name") for a in index.get("adapters") or [] if a.get("adapter_name"))
    return SwitchModel(
        name=name,
        model_id=model_id,
        base_url=(base_url or "").strip() or None,
        adapter_source=local,
        adapter_ref=ref,
        revision=revision,
        adapters=names,
        index=index,
        note=note,
        config_error=error,
        api_key=api_key,
        headers=dict(headers or {}),
    )


def short_name(model_id: str) -> str:
    return model_id.strip().rsplit("/", 1)[-1]


def _read_file(path: Path) -> list[dict[str, Any]]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except OSError as exc:
        raise ValueError(f"{path}: cannot read ({type(exc).__name__})") from None
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: not valid YAML ({type(exc).__name__})") from None
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping with 'models'")
    entries = data.get("models") or []
    if not isinstance(entries, list):
        raise ValueError(f"{path}: 'models' must be a list")
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("model_id"), str) or not entry["model_id"].strip():
            raise ValueError(f"{path}: every model needs a model_id")
    return entries


def load_switch_models(settings: "Settings") -> SwitchModelRegistry:
    """Build the registry from ``settings`` and the optional models file.

    Raises:
        ValueError: The models file is malformed.
    """
    wanted = settings.switch_model.strip().lower()

    def is_default(name: str, model_id: str) -> bool:
        return wanted in {name.lower(), model_id.lower(), short_name(model_id).lower()}

    models: list[SwitchModel] = []
    default: SwitchModel | None = None
    seen: set[str] = set()
    entries = _read_file(settings.switch_models_file) if settings.switch_models_file else []
    for entry in entries:
        model_id = entry["model_id"].strip()
        name = str(entry.get("name") or short_name(model_id)).strip()
        if name.lower() in seen:
            raise ValueError(f"{settings.switch_models_file}: model name {name!r} is listed twice")
        seen.add(name.lower())
        if default is None and is_default(name, model_id):
            # The default model: the environment fills in what the entry leaves out.
            default = build_model(
                name=name,
                model_id=model_id,
                base_url=entry.get("base_url") or _env(entry.get("base_url_env")) or settings.switch_base_url,
                adapter_source=str(entry.get("adapter_source") or settings.adapter_source.strip() or model_id),
                revision=entry.get("adapter_revision") or settings.adapter_revision,
                note=entry.get("note"),
                api_key=_env(entry.get("api_key_env")) or settings.switch_api_key,
                headers={**settings.switch_headers, **_headers(entry)},
            )
            models.append(default)
            continue
        models.append(
            build_model(
                name=name,
                model_id=model_id,
                base_url=entry.get("base_url") or _env(entry.get("base_url_env")),
                adapter_source=str(entry.get("adapter_source") or model_id),
                revision=entry.get("adapter_revision"),
                note=entry.get("note"),
                api_key=_env(entry.get("api_key_env")),
                headers=_headers(entry),
            )
        )
    if default is None:
        default = build_model(
            name=short_name(settings.switch_model),
            model_id=settings.switch_model.strip(),
            base_url=settings.switch_base_url,
            adapter_source=settings.effective_adapter_source,
            revision=settings.adapter_revision,
            api_key=settings.switch_api_key,
            headers=settings.switch_headers,
        )
        models.insert(0, default)
    return SwitchModelRegistry(models, default)


def _env(name: Any) -> str:
    return os.environ.get(str(name), "").strip() if name else ""


def _headers(entry: dict[str, Any]) -> dict[str, str]:
    """The entry's ``headers``, then those in the JSON object held by its ``headers_env`` variable."""
    headers = entry.get("headers") or {}
    if not isinstance(headers, dict):
        raise ValueError(f"model {entry.get('model_id')!r}: headers must be a mapping")
    out = {str(k): str(v) for k, v in headers.items()}
    raw = _env(entry.get("headers_env"))
    if raw:
        try:
            extra = json.loads(raw)
        except ValueError:
            extra = None
        if not isinstance(extra, dict):  # never echo the value: it holds keys
            raise ValueError(f"model {entry.get('model_id')!r}: {entry['headers_env']} must hold a JSON object")
        out.update({str(k): str(v) for k, v in extra.items()})
    return out


class SwitchModelMiddleware:
    """Pure ASGI middleware: reads ``X-Switch-Model`` into ``caller_switch_model`` for the request."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        wanted = None
        for name, value in scope.get("headers", []):
            if name.lower() == HEADER_NAME and value.strip():
                wanted = value.strip().decode("latin-1")
                break
        token = caller_switch_model.set(wanted)
        try:
            await self.app(scope, receive, send)
        finally:
            caller_switch_model.reset(token)
