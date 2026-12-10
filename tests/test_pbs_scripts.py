"""PBS requires a pure-ASCII script: qsub rejects UTF-8 ('file must be an ascii script').

A stray section sign in a comment costs a submission round-trip; check it here.
"""

from __future__ import annotations

import pathlib

PBS_DIR = pathlib.Path(__file__).resolve().parents[1] / "wavear" / "pbs"


def test_pbs_scripts_are_ascii() -> None:
    scripts = sorted(PBS_DIR.glob("*.pbs"))
    assert scripts, "no pbs scripts found"
    for script in scripts:
        data = script.read_bytes()
        bad = [(i, b) for i, b in enumerate(data) if b > 127]
        assert not bad, f"{script.name} has non-ASCII bytes at {bad[:3]}"
