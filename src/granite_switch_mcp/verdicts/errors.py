# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Errors raised when a processed adapter output has an unexpected shape."""

from __future__ import annotations


class VerdictFormatError(ValueError):
    """The processed adapter output cannot be normalized into a verdict.

    The message names the expected and actual types only. It never quotes
    the output, so it is safe to return to a client and to log.
    """
