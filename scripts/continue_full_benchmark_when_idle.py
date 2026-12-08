"""Continue the full benchmark once an already-running stage becomes idle.

This is useful when a long Codex/tool session has already started writing
checkpoints. The script avoids duplicate API calls by waiting while checkpoint
files are still being updated, then delegates to run_full_model_benchmark.py.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
TARGET_BASELINE_CASES = 750


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _baseline_status(root: Path) -> tuple[int, float | None]:
    completed = 0
    latest_mtime: float | None = None
    for path in root.glob("*/*/*.json"):
        latest_mtime = max(latest_mtime or 0.0, path.stat().st_mtime)
        try:
            if json.loads(path.read_text(encoding="utf-8")).get("status") == "completed":
                completed += 1
        except Exception:
            continue
    return completed, latest_mtime


def _log(path: Path, message: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"[{_now()}] {message}\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Wait for active baseline checkpoints to go idle, then continue full benchmark.")
    parser.add_argument("--watch-dir", type=Path, default=REPO_ROOT / "logs" / "baseline_checkpoints_gpt4o")
    parser.add_argument("--idle-sec", type=int, default=900)
    parser.add_argument("--poll-sec", type=int, default=60)
    parser.add_argument("--log", type=Path, default=REPO_ROOT / "logs" / "full_benchmark_runs" / "handoff.log")
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="Optional command to run after the watched stage is idle.")
    args = parser.parse_args()

    while True:
        completed, latest = _baseline_status(args.watch_dir)
        age = None if latest is None else time.time() - latest
        _log(args.log, f"watch completed={completed}/{TARGET_BASELINE_CASES} latest_age_sec={None if age is None else round(age, 1)}")
        if completed >= TARGET_BASELINE_CASES:
            break
        if age is None or age >= args.idle_sec:
            break
        time.sleep(args.poll_sec)

    cmd = args.cmd or [
        sys.executable,
        "scripts/run_full_model_benchmark.py",
        "--models",
        "gpt-4o",
        "gpt-3.5-turbo",
    ]
    _log(args.log, "handoff command: " + " ".join(cmd))
    return subprocess.call(cmd, cwd=REPO_ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
