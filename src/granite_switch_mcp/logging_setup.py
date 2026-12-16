# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Logging setup: everything goes to stderr, and Mellea is kept quiet.

Under the stdio transport, stdout carries the MCP stream, so no log line may
reach it. Mellea attaches a stdout handler to its ``mellea`` logger and logs
at INFO on every call, so ``configure_mellea_logging`` must run before
Mellea is imported or used.

Log records from this package carry tool names, adapters, latencies, status
and sizes only, never conversation, document or response content.
"""

from __future__ import annotations

import logging
import os
import sys

MELLEA_LOGGER = "mellea"


def configure_mellea_logging(level: int = logging.WARNING) -> None:
    """Keep Mellea off stdout and at ``level`` or above.

    Sets ``MELLEA_LOGS_CONSOLE=false`` (unless already set) so Mellea attaches
    no console handler when its logger is first created, raises the level of
    the ``mellea`` logger, and removes any handler on it that writes to
    stdout. Its records then reach the root handlers, which write to stderr.
    """
    os.environ.setdefault("MELLEA_LOGS_CONSOLE", "false")
    logger = logging.getLogger(MELLEA_LOGGER)
    logger.setLevel(level)
    for handler in list(logger.handlers):
        if isinstance(handler, logging.StreamHandler) and getattr(handler, "stream", None) is sys.stdout:
            logger.removeHandler(handler)


def configure_logging(level: int = logging.INFO) -> None:
    """Send all logging to stderr and quiet Mellea. Safe to call more than once."""
    root = logging.getLogger()
    if not any(getattr(h, "_granite_switch_mcp", False) for h in root.handlers):
        handler = logging.StreamHandler(stream=sys.stderr)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        handler._granite_switch_mcp = True  # type: ignore[attr-defined]
        root.addHandler(handler)
    root.setLevel(level)
    # HTTP clients log every request URL at INFO; endpoint URLs stay out of the logs.
    for name in ("httpx", "httpx2", "httpcore", "httpcore2"):
        logging.getLogger(name).setLevel(logging.WARNING)
    configure_mellea_logging()
