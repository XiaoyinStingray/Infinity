"""Tokenizer handle: the pin is recorded, mismatches fail loudly."""

from __future__ import annotations

import hashlib

import pytest
import torch

from wavear.tokenizer import Tokenizer, load_tokenizer, sha256_file


def test_sha256_file_matches_hashlib(tmp_path) -> None:
    path = tmp_path / "blob.bin"
    payload = b"r03" * 1000
    path.write_bytes(payload)
    assert sha256_file(str(path)) == hashlib.sha256(payload).hexdigest()


def test_load_tokenizer_requires_the_ckpt_to_exist(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_tokenizer("missing-vae.pth", ckpt=str(tmp_path / "nope.pth"))


def test_describe_records_the_pin() -> None:
    tok = Tokenizer(vae=torch.nn.Identity(), temporal=True, kind="t3",
                    ckpt="/x/ckpt.pth", sha256="abc", chunk=2)
    info = tok.describe()
    assert info["tokenizer"] == "t3"
    assert info["tokenizer_ckpt"] == "/x/ckpt.pth"
    assert info["tokenizer_sha256"] == "abc"
    assert info["tokenizer_temporal"] is True
