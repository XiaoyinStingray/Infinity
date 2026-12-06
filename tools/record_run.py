#!/usr/bin/env python3
"""Create a run directory and append a RESULT block.

This is the deterministic half of the experiment log, so the agent does not
hand-edit numbers or paths.

Example:
    python tools/record_run.py \
      --group ar \
      --run-id 20261206_ar_smoke \
      --command "python -m wavear.smoke --frames 5" \
      --metrics nll=1.234 bpp=0.012 \
      --conclusion "shape smoke passed"
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from datetime import date
from pathlib import Path

GROUPS = ("ar", "tokenizer", "diffusion", "ar_enhance")


def _parse_metrics(items: list[str]) -> dict[str, object]:
    metrics: dict[str, object] = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"metric must be key=value, got {item!r}")
        key, raw = item.split("=", 1)
        key = key.strip()
        raw = raw.strip()
        if not key:
            raise SystemExit(f"empty metric key in {item!r}")
        try:
            value: object = float(raw) if ("." in raw or "e" in raw.lower()) else int(raw)
        except ValueError:
            value = raw
        metrics[key] = value
    return metrics


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", required=True, choices=GROUPS)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--command", required=True)
    parser.add_argument("--metrics", nargs="*", default=[], help="key=value ...")
    parser.add_argument("--conclusion", required=True)
    parser.add_argument("--config", default=None, help="optional config file to copy")
    parser.add_argument("--exp-root", default="exp")
    parser.add_argument("--docs-root", default="docs")
    parser.add_argument("--date", default=None)
    args = parser.parse_args()

    run_date = args.date or date.today().isoformat()
    exp_dir = Path(args.exp_root) / args.run_id
    exp_dir.mkdir(parents=True, exist_ok=True)

    (exp_dir / "command.txt").write_text(args.command + "\n", encoding="utf-8")
    (exp_dir / "git_commit.txt").write_text(_git_commit() + "\n", encoding="utf-8")
    metrics = _parse_metrics(args.metrics)
    (exp_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if args.config:
        config_path = Path(args.config)
        if not config_path.exists():
            raise SystemExit(f"config not found: {config_path}")
        shutil.copy2(config_path, exp_dir / "config.yaml")

    result_path = Path(args.docs_root) / "groups" / args.group / "RESULT.md"
    if not result_path.exists():
        raise SystemExit(f"RESULT.md not found: {result_path}")

    metrics_text = " ".join(f"{k}={v}" for k, v in metrics.items()) or "n/a"
    config_text = f"{exp_dir.as_posix()}/config.yaml" if args.config else "n/a"
    block = (
        f"\n### {args.run_id} | {run_date} | {args.group}\n"
        f"- config: {config_text}\n"
        f"- command: {exp_dir.as_posix()}/command.txt\n"
        f"- metrics: {exp_dir.as_posix()}/metrics.json\n"
        f"- result: {metrics_text}\n"
        f"- conclusion: {args.conclusion}\n"
    )
    with result_path.open("a", encoding="utf-8") as fp:
        fp.write(block)

    print(f"[record_run] exp: {exp_dir}")
    print(f"[record_run] result: {result_path}")


if __name__ == "__main__":
    main()
