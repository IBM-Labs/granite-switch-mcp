# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Check that a Granite Switch endpoint works with this server.

It reads the same settings as the server (``SWITCH_BASE_URL``,
``SWITCH_MODEL``, ``SWITCH_API_KEY``, ``SWITCH_HEADERS``,
``SWITCH_ADAPTER_SOURCE``, ``SWITCH_MODELS_FILE``), then:

1. ``models``: asks the endpoint's ``/models`` route whether it serves the model.
2. ``configs``: loads the model's adapter configs and lists the checks they offer.
3. One line per check: runs it on a small synthetic example about a fictional
   observatory and compares the verdict with the expected one. A check that
   fails with an error usually means the endpoint ignores
   ``chat_template_kwargs.adapter_name``, so the adapter never runs; a
   different verdict is only a warning, since models differ.

Usage::

    SWITCH_BASE_URL=http://localhost:8000/v1 uv run python scripts/check_endpoint.py
    uv run python scripts/check_endpoint.py --model 3b-preview

Exits 1 when any step fails. Only the synthetic examples are ever sent.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from typing import Any

import httpx

from granite_switch_mcp.config import Settings
from granite_switch_mcp.core import Deps, ToolError, run_tool
from granite_switch_mcp.switch_models import load_switch_models

DOCS = [
    {"doc_id": "history", "text": "The Vellmere Lake Observatory opened to the public in 1931. "
     "Its first instrument was a 24 inch refracting telescope, in service until 1978."},
    {"doc_id": "visiting", "text": "Public viewing nights are held every Friday from April to October. "
     "Admission is 8 euros for adults and 5 euros for students."},
]
CASES: list[tuple[str, dict[str, Any], str, Any]] = [
    ("clarify_query", {"conversation": "Tell me about it."}, "is_ambiguous", True),
    ("rewrite_query", {"conversation": [
        {"role": "user", "content": "When are public viewing nights at the Vellmere Lake Observatory?"},
        {"role": "assistant", "content": "Every Friday from April to October."},
        {"role": "user", "content": "How much is it for students?"}]}, "changed", True),
    ("check_answerability", {"conversation": "When did the Vellmere Lake Observatory open?", "documents": DOCS},
     "is_answerable", True),
    ("detect_hallucination", {"conversation": "When did the Vellmere Lake Observatory open?", "documents": DOCS,
     "response": "The observatory opened in 1931. Its first telescope was donated by the king."},
     "num_unfaithful", lambda n: n >= 1),
    ("generate_citations", {"conversation": "When did the Vellmere Lake Observatory open?", "documents": DOCS,
     "response": "The observatory opened to the public in 1931."}, "num_citations", lambda n: n >= 1),
]


def report(status: str, step: str, detail: str) -> None:
    print(f"{status:5} {step:22} {detail}")


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help="a model name from SWITCH_MODELS_FILE; default SWITCH_MODEL")
    args = parser.parse_args()

    settings = Settings()
    try:
        registry = load_switch_models(settings)
        model = registry.resolve(args.model) if args.model else registry.default
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        report("FAIL", "configs", str(exc))
        return 1
    if not model.base_url:
        report("FAIL", "models", "no endpoint: set SWITCH_BASE_URL")
        return 1

    failed = False
    headers = {**model.headers}
    if model.api_key:
        headers["Authorization"] = f"Bearer {model.api_key}"
    try:
        r = httpx.get(model.base_url.rstrip("/") + "/models", headers=headers, timeout=60)
        if r.status_code == 200:
            ids = [m.get("id") for m in r.json().get("data", [])]
            ok = model.model_id in ids
            report("ok" if ok else "warn", "models", f"{model.model_id} {'is' if ok else 'is not'} listed ({len(ids)} models)")
        elif r.status_code in (401, 403):
            report("FAIL", "models", f"HTTP {r.status_code}: the endpoint rejected the key; check SWITCH_API_KEY")
            failed = True
        else:
            report("warn", "models", f"HTTP {r.status_code}; some hosts do not serve /models")
    except httpx.HTTPError as exc:
        report("FAIL", "models", f"cannot reach the endpoint: {type(exc).__name__}")
        return 1

    if model.config_error or not model.adapters:
        report("FAIL", "configs", model.config_error or "no adapters in adapter_index.json")
        return 1
    report("ok", "configs", f"{len(model.adapters)} adapters from {model.adapter_ref}")

    from granite_switch_mcp.backends.mellea_switch import MelleaSwitchBackend

    backend = MelleaSwitchBackend(settings, models=registry)
    deps = Deps(backend=backend, settings=settings, models=registry)
    for tool, body, field, expected in CASES:
        try:
            outcome = await run_tool(tool, {**body, "model": model.name}, deps)
        except ToolError as exc:
            message = str(exc)
            if "no adapter" in message.lower() or "not available" in message.lower():
                report("skip", tool, message)
            else:
                report("FAIL", tool, message)
                failed = True
            continue
        got = outcome.verdict.get(field)
        good = expected(got) if callable(expected) else got == expected
        report("ok" if good else "warn", tool, f"{field}={got!r}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
