#!/usr/bin/env python3
"""Thin entry point for the T4 MRTC training loop (``wavear.tok_t4``)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wavear.tok_t4 import main as train_main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(train_main())
