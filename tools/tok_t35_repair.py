#!/usr/bin/env python3
"""Thin entry point for the T3.5 decoder-only repair (``wavear.tok_t35``)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wavear.tok_t35 import main as repair_main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(repair_main())
