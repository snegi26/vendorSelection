"""Keeps the list of known defects in step with the tests."""

from __future__ import annotations

import re
from pathlib import Path

from support import KNOWN_DEFECTS


def test_every_known_defect_has_a_test() -> None:
    tests = "\n".join(
        p.read_text(encoding="utf-8") for p in sorted(Path(__file__).parent.glob("test_*.py"))
    )
    assert set(re.findall(r'known_defect\(\s*"(VS-\d\d)"', tests)) == set(KNOWN_DEFECTS)
