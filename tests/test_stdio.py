# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""serve --transport stdio writes nothing but MCP protocol messages to stdout."""

from __future__ import annotations

import json
import subprocess
import sys

from conftest import ADAPTERS
from mcp_types import LATEST_PROTOCOL_VERSION


def _message(id_, method, params=None):
    msg = {"jsonrpc": "2.0", "method": method}
    if id_ is not None:
        msg["id"] = id_
    if params is not None:
        msg["params"] = params
    return json.dumps(msg) + "\n"


def test_stdio_stdout_is_protocol_only():
    requests = "".join([
        _message(1, "initialize", {"protocolVersion": LATEST_PROTOCOL_VERSION, "capabilities": {},
                                   "clientInfo": {"name": "test", "version": "0"}}),
        _message(None, "notifications/initialized"),
        _message(2, "tools/list", {}),
        _message(3, "tools/call", {"name": "check_answerability", "arguments": {
            "conversation": "When are the public nights?",
            "documents": [{"doc_id": "0", "text": "Public viewing nights are held every second Saturday."}]}}),
    ])
    env = {"PATH": "/usr/bin:/bin", "SWITCH_ADAPTER_SOURCE": str(ADAPTERS), "HF_HUB_OFFLINE": "1"}
    proc = subprocess.Popen([sys.executable, "-m", "granite_switch_mcp", "serve", "--backend", "fake"],
                            env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    proc.stdin.write(requests)
    proc.stdin.flush()
    lines = []
    for line in proc.stdout:
        lines.append(line)
        if line.strip() and json.loads(line).get("id") == 3:
            break
    proc.stdin.close()
    proc.wait(timeout=60)
    stderr = proc.stderr.read()
    messages = [json.loads(line) for line in lines if line.strip()]
    assert messages, stderr
    assert all(m.get("jsonrpc") == "2.0" for m in messages)
    by_id = {m.get("id"): m for m in messages}
    assert by_id[1]["result"]["serverInfo"]["name"] == "granite-switch-mcp"
    assert len(by_id[2]["result"]["tools"]) == 5
    assert by_id[3]["result"]["structuredContent"]["is_answerable"] is not None
