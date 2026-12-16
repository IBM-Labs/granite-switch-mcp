# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""The repository mentions nothing internal (see scripts/check_public.sh)."""

from __future__ import annotations

import shutil
import subprocess

import pytest
from conftest import ROOT


@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="needs a git checkout")
def test_check_public():
    result = subprocess.run(["bash", str(ROOT / "scripts" / "check_public.sh")], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
