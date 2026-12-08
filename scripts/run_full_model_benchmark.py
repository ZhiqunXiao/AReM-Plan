"""Orchestrate full VirtualHome benchmark runs across models and methods.

This wrapper does not change planner behavior. It only runs the existing
checkpointed benchmark scripts in a reproducible order and evaluates each
completed stage into a model-specific result file.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
TASKS_PER_MODEL = 150
BASELINE_COUNT = 5


def _slug_model(model: str) -> str:
    return (
        model.lower()
        .replace(".", "")
        .replace("-", "")
        .replace("_", "")
        .replace("turbo", "turbo")
    )


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _completed_count(pattern: str) -> int:
    count = 0
    for path in REPO_ROOT.glob(pattern):
        try:
            if _load_json(path).get("status") == "completed":
                count += 1
        except Exception:
            continue
    return count


def _run(cmd: list[str], log_path: Path, dry_run: bool = False) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    line = " ".join(cmd)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(f"\n[{_now()}] $ {line}\n")
        handle.flush()
        if dry_run:
            handle.write("[dry-run] skipped\n")
            return 0
        proc = subprocess.run(
            cmd,
            cwd=REPO_ROOT,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
            env=os.environ.copy(),
        )
        handle.write(f"[{_now()}] exit_code={proc.returncode}\n")
        return proc.returncode


def _stage_done(stage: str, checkpoint_dir: Path) -> bool:
    if stage == "baselines":
        return _completed_count(str(checkpoint_dir.relative_to(REPO_ROOT) / "*" / "scene_*" / "*.json")) >= (
            TASKS_PER_MODEL * BASELINE_COUNT
        )
    if stage == "heusym":
        return _completed_count(str(checkpoint_dir.relative_to(REPO_ROOT) / "scene_*" / "*.json")) >= TASKS_PER_MODEL
    raise ValueError(stage)


def _baseline_cmd(args: argparse.Namespace, model: str, checkpoint_dir: Path) -> list[str]:
    return [
        args.python,
        "scripts/run_baseline_benchmark.py",
        "--all",
        "--scene-start",
        str(args.scene_start),
        "--scene-end",
        str(args.scene_end),
        "--checkpoint-dir",
        str(checkpoint_dir),
        "--model",
        model,
        "--max-steps",
        str(args.baseline_max_steps),
        "--num-candidates",
        str(args.baseline_num_candidates),
    ]


def _heusym_cmd(args: argparse.Namespace, model: str, checkpoint_dir: Path) -> list[str]:
    return [
        args.python,
        "scripts/run_virtualhome_benchmark.py",
        "--all",
        "--scene-start",
        str(args.scene_start),
        "--scene-end",
        str(args.scene_end),
        "--planner-mode",
        args.planner_mode,
        "--checkpoint-dir",
        str(checkpoint_dir),
        "--model",
        model,
        "--max-iter",
        str(args.heusym_max_iter),
        "--num-candidates",
        str(args.heusym_num_candidates),
    ]


def _eval_baseline_cmd(args: argparse.Namespace, checkpoint_dir: Path, output_path: Path) -> list[str]:
    return [
        args.python,
        "scripts/evaluate_baseline_checkpoints.py",
        "--checkpoint-dir",
        str(checkpoint_dir),
        "--output",
        str(output_path),
    ]


def _eval_heusym_cmd(args: argparse.Namespace, checkpoint_dir: Path, output_path: Path) -> list[str]:
    return [
        args.python,
        "scripts/evaluate_virtualhome_checkpoints.py",
        "--checkpoint-dir",
        str(checkpoint_dir),
        "--output",
        str(output_path),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full Huiyan model benchmarks with resumable checkpoints.")
    parser.add_argument("--models", nargs="+", default=["gpt-4o", "gpt-3.5-turbo"])
    parser.add_argument("--stage", choices=["all", "baselines", "heusym"], default="all")
    parser.add_argument("--scene-start", type=int, default=0)
    parser.add_argument("--scene-end", type=int, default=49)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--baseline-max-steps", type=int, default=30)
    parser.add_argument("--baseline-num-candidates", type=int, default=3)
    parser.add_argument("--heusym-max-iter", type=int, default=60)
    parser.add_argument("--heusym-num-candidates", type=int, default=2)
    parser.add_argument("--planner-mode", choices=["tot", "agenda"], default="agenda")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    log_root = REPO_ROOT / "logs" / "full_benchmark_runs"
    result_root = REPO_ROOT / "results"

    for model in args.models:
        slug = _slug_model(model)
        baseline_ckpt = REPO_ROOT / "logs" / f"baseline_checkpoints_{slug}"
        heusym_ckpt = REPO_ROOT / "logs" / f"heusym_checkpoints_{slug}"
        baseline_metrics = result_root / f"baseline_metrics_{slug}.json"
        heusym_metrics = result_root / f"heusym_metrics_{slug}.json"
        log_path = log_root / f"{slug}.log"

        if args.stage in {"all", "baselines"}:
            if not _stage_done("baselines", baseline_ckpt):
                rc = _run(_baseline_cmd(args, model, baseline_ckpt), log_path, args.dry_run)
                if rc != 0:
                    return rc
            _run(_eval_baseline_cmd(args, baseline_ckpt, baseline_metrics), log_path, args.dry_run)

        if args.stage in {"all", "heusym"}:
            if not _stage_done("heusym", heusym_ckpt):
                rc = _run(_heusym_cmd(args, model, heusym_ckpt), log_path, args.dry_run)
                if rc != 0:
                    return rc
            _run(_eval_heusym_cmd(args, heusym_ckpt, heusym_metrics), log_path, args.dry_run)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
