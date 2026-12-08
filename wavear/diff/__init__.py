"""Diffusion-group helpers (measurement side only).

Nothing here trains or changes the AR / tokenizer; it only reads frozen
artefacts (VAE, AR bitstreams) and computes numbers.

Modules
-------
- :mod:`wavear.diff.testset` — HEVC-B / UVG raw-YUV reader with the v1
  protocol (1080p -> 720p, resample to 16 fps).
"""
