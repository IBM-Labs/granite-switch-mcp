# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Shared fixtures. Every test runs offline: adapter configs come from a local copy."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ADAPTERS = Path(__file__).parent / "fixtures" / "adapters-8b-preview"
sys.path.insert(0, str(ROOT / "scripts"))  # the mock endpoint

DOCS = [
    {"doc_id": "history", "text": "The Vellmere Lake Observatory opened to the public in 1931. "
     "Its main instrument is a 2.4 metre reflecting telescope named Kestrel."},
    {"doc_id": "visiting", "text": "Admission to public nights costs 12 euros for adults and 5 euros for students."},
]
CONVERSATION = [
    {"role": "user", "content": "I am planning a visit to the Vellmere Lake Observatory."},
    {"role": "assistant", "content": "That sounds like a good trip. What would you like to know?"},
    {"role": "user", "content": "How much does admission cost for adults?"},
]


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """No settings leak in from the developer's environment or a .env file."""
    import os

    for key in list(os.environ):
        if key.startswith("SWITCH_") or key in {"MCP_AUTH_TOKEN", "PORT"}:
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("SWITCH_ADAPTER_SOURCE", str(ADAPTERS))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


def make_settings(**kw):
    from granite_switch_mcp.config import Settings

    base = {"_env_file": None, "adapter_source": str(ADAPTERS)}
    base.update(kw)
    return Settings(**base)
