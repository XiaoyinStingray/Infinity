#!/usr/bin/env python3
"""Create a campaign run directory and append a RESULT block.

Run directory: ``exp/<group>/<campaign>/<run>/``.
Runs are ``r01``, ``r02``, ...; never date-named. If ``--run`` is omitted,
the next free ``rNN`` is chosen automatically.

Example:
    python tools/record_run.py \
      --group ar \
      --campaign v1_wavefront_720p \
      --command "python -m wavear.smoke --frames 5" \
      --metrics nll=1.234 bpp=0.012 \
      --conclusion "shape smoke passed"
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
from datetime import date
from pathlib import Path

GROUPS = ("ar", "tokenizer", "diffusion", "ar_enhance")
RUN_RE = re.compile(r"^r(\d+)$")
CAMPAIGN_RE = re.compile(r"^[A-Za-z0-9._-]+$")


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


def _next_run(campaign_dir: Path) -> str:
    numbers: list[int] = []
    if campaign_dir.exists():
        for path in campaign_dir.iterdir():
            if path.is_dir():
                match = RUN_RE.match(path.name)
                if match:
                    numbers.append(int(match.group(1)))
    return f"r{max(numbers, default=0) + 1:02d}"


def _update_index(
    campaign_dir: Path,
    group: str,
    campaign: str,
    entry: dict[str, object],
) -> None:
    index_path = campaign_dir / "index.json"
    if index_path.exists():
        data = json.loads(index_path.read_text(encoding="utf-8"))
    else:
        data = {"group": group, "campaign": campaign, "runs": [], "latest": None}

    runs = [r for r in data.get("runs", []) if r.get("run") != entry["run"]]
    runs.append(entry)
    runs.sort(key=lambda r: str(r["run"]))
    data["runs"] = runs
    data["latest"] = entry["run"]
    index_path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", required=True, choices=GROUPS)
    parser.add_argument("--campaign", required=True, help="stable purpose/version, no date")
    parser.add_argument("--run", default=None, help="rNN; omit to auto-increment")
    parser.add_argument("--command", required=True)
    parser.add_argument("--metrics", nargs="*", default=[], help="key=value ...")
    parser.add_argument("--conclusion", required=True)
    parser.add_argument("--config", default=None, help="optional config file to copy")
    parser.add_argument("--exp-root", default="exp")
    parser.add_argument("--docs-root", default="docs")
    parser.add_argument("--date", default=None)
    args = parser.parse_args()

    if not CAMPAIGN_RE.fullmatch(args.campaign):
        raise SystemExit(
            "--campaign must use only A-Z a-z 0-9 . _ - "
            "(e.g. v1_wavefront_720p)"
        )

    if args.run is not None and not RUN_RE.fullmatch(args.run):
        raise SystemExit(f"--run must look like r01, got {args.run!r}")

    run_date = args.date or date.today().isoformat()
    campaign_dir = Path(args.exp_root) / args.group / args.campaign
    campaign_dir.mkdir(parents=True, exist_ok=True)

    run = args.run or _next_run(campaign_dir)
    exp_dir = campaign_dir / run
    if exp_dir.exists():
        raise SystemExit(f"run dir already exists: {exp_dir} (do not overwrite)")
    exp_dir.mkdir(parents=True)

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

    run_id = f"{args.group}/{args.campaign}/{run}"
    metrics_text = " ".join(f"{k}={v}" for k, v in metrics.items()) or "n/a"
    config_text = f"{exp_dir.as_posix()}/config.yaml" if args.config else "n/a"
    block = (
        f"\n### {run_id} | {run_date} | {args.group}\n"
        f"- config: {config_text}\n"
        f"- command: {exp_dir.as_posix()}/command.txt\n"
        f"- metrics: {exp_dir.as_posix()}/metrics.json\n"
        f"- result: {metrics_text}\n"
        f"- conclusion: {args.conclusion}\n"
    )
    with result_path.open("a", encoding="utf-8") as fp:
        fp.write(block)

    _update_index(
        campaign_dir,
        args.group,
        args.campaign,
        {
            "run": run,
            "date": run_date,
            "status": "recorded",
            "config": config_text,
            "metrics": metrics,
            "conclusion": args.conclusion,
        },
    )

    print(f"[record_run] exp: {exp_dir}")
    print(f"[record_run] index: {campaign_dir / 'index.json'}")
    print(f"[record_run] result: {result_path}")


if __name__ == "__main__":
    main()
