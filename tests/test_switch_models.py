# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""The model registry: the environment default, the models file and the per request choice."""

from __future__ import annotations

import pytest
from conftest import ADAPTERS, make_settings

from granite_switch_mcp.switch_models import load_switch_models


def test_default_from_environment(monkeypatch):
    registry = load_switch_models(make_settings(switch_base_url="http://x/v1", switch_api_key="sekret-77",
                                                switch_headers={"X-Extra": "1"}))
    model = registry.default
    assert model.name == "granite-switch-4.1-8b-preview" or model.model_id.endswith("8b-preview")
    assert model.base_url == "http://x/v1" and model.api_key == "sekret-77" and model.headers == {"X-Extra": "1"}
    assert {"answerability", "citations", "hallucination_detection", "query_clarification", "query_rewrite"} <= set(model.adapters)
    assert "sekret-77" not in repr(model)
    assert model.adapter_ref == f"local:{ADAPTERS.name}"  # never the absolute path
    from granite_switch_mcp.config import Settings

    monkeypatch.setenv("SWITCH_HEADERS", '{"X-Provider-Key": "abc"}')
    assert Settings(_env_file=None).switch_headers == {"X-Provider-Key": "abc"}




def test_models_file(tmp_path, monkeypatch):
    monkeypatch.setenv("OTHER_KEY", "other-secret")
    monkeypatch.setenv("OTHER_HEADERS", '{"X-Key": "hdr-secret"}')
    path = tmp_path / "models.yaml"
    path.write_text(f"""
models:
  - name: 8b
    model_id: ibm-granite/granite-switch-4.1-8b-preview
  - name: other
    model_id: example/other-switch
    base_url: http://other/v1
    adapter_source: {ADAPTERS}
    api_key_env: OTHER_KEY
    headers_env: OTHER_HEADERS
""")
    registry = load_switch_models(make_settings(switch_base_url="http://default/v1", switch_models_file=path))
    assert [m.name for m in registry.models] == ["8b", "other"]
    assert registry.default.name == "8b" and registry.default.base_url == "http://default/v1"
    other = registry.resolve("other")
    assert other.base_url == "http://other/v1" and other.api_key == "other-secret"
    assert other.headers == {"X-Key": "hdr-secret"}
    assert registry.resolve("example/other-switch") is other
    with pytest.raises(Exception) as err:
        registry.resolve("missing")
    assert "8b" in str(err.value) and "other" in str(err.value)
    monkeypatch.setenv("OTHER_HEADERS", "not json hdr-secret")
    with pytest.raises(ValueError) as bad:
        load_switch_models(make_settings(switch_base_url="http://default/v1", switch_models_file=path))
    assert "hdr-secret" not in str(bad.value)


def test_missing_configs_are_recorded(tmp_path):
    registry = load_switch_models(make_settings(adapter_source=str(tmp_path / "nowhere")))
    assert registry.default.config_error


def test_hub_snapshot_is_copied_without_symlinks(tmp_path, monkeypatch):
    """The Hub cache links files to blobs outside the snapshot, which Mellea refuses; the server copies them."""
    import shutil

    import huggingface_hub
    from huggingface_hub import constants

    from granite_switch_mcp.switch_models import resolve_adapter_source

    blobs = tmp_path / "blobs"
    shutil.copytree(ADAPTERS, blobs)
    snapshot = tmp_path / "snapshots" / "abc123def4567890"
    for f in blobs.rglob("*"):
        if f.is_file():
            link = snapshot / f.relative_to(blobs)
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(f)
    weights = tmp_path / "blobs-weights"
    weights.write_bytes(b"0" * 1024)
    (snapshot / "model.safetensors").symlink_to(weights)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kw: str(snapshot))
    monkeypatch.setattr(constants, "HF_HOME", str(tmp_path / "home"))
    path, ref, revision = resolve_adapter_source("example/switch")
    assert ref == "example/switch@abc123def456" and revision == "abc123def4567890"
    assert not any(p.is_symlink() for p in path.rglob("*"))
    assert (path / "io_configs" / "answerability" / "io.yaml").is_file()
    assert not (path / "model.safetensors").exists()  # weights are never copied
    assert resolve_adapter_source("example/switch")[0] == path  # made once



