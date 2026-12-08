"""Run adapted baselines on the VirtualHome benchmark with checkpoints."""
from __future__ import annotations

import argparse
import os
import sys
from contextlib import contextmanager
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "envs" / "virtualhome"))

from baselines.common import (
    DEFAULT_CHECKPOINT_DIR,
    DEFAULT_SCENE_DIR,
    DEFAULT_TASK_DIR,
    TASK_TYPES,
    BaselineRun,
    build_case,
    checkpoint_path,
)
from baselines.methods import PLANNERS


@contextmanager
def _llm_context_env(*, baseline: str, scene_id: int, task_type: str, checkpoint: Path):
    updates = {
        "HEUSYM_CONTEXT_METHOD": "baseline",
        "HEUSYM_CONTEXT_BASELINE": baseline,
        "HEUSYM_CONTEXT_CASE_ID": f"{baseline}_scene_{scene_id:02d}_{task_type}",
        "HEUSYM_CONTEXT_SCENE_ID": str(scene_id),
        "HEUSYM_CONTEXT_TASK_TYPE": task_type,
        "HEUSYM_CONTEXT_CHECKPOINT": str(checkpoint),
    }
    old = {key: os.environ.get(key) for key in updates}
    os.environ.update(updates)
    try:
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _iter_cases(args) -> list[tuple[str, int, str]]:
    baselines = args.baseline if args.baseline else sorted(PLANNERS)
    if args.all:
        cases = [
            (baseline, scene_id, task_type)
            for baseline in baselines
            for scene_id in range(args.scene_start, args.scene_end + 1)
            for task_type in TASK_TYPES
        ]
    else:
        cases = [(baseline, args.scene_id, args.task_type) for baseline in baselines]
    if args.limit is not None:
        cases = cases[: args.limit]
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description="Run baseline planners on VirtualHome benchmark cases.")
    parser.add_argument("--baseline", action="append", choices=sorted(PLANNERS), help="Baseline to run; repeatable. Defaults to all.")
    parser.add_argument("--all", action="store_true", help="Run selected baselines on all selected scenes and task types.")
    parser.add_argument("--scene-id", type=int, default=0)
    parser.add_argument("--task-type", choices=TASK_TYPES, default="short_horizon")
    parser.add_argument("--scene-start", type=int, default=0)
    parser.add_argument("--scene-end", type=int, default=49)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--scene-dir", type=Path, default=DEFAULT_SCENE_DIR)
    parser.add_argument("--task-dir", type=Path, default=DEFAULT_TASK_DIR)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--model", default=os.getenv("HEUSYM_MODEL", "gpt-4o"))
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--num-candidates", type=int, default=3)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    cases = _iter_cases(args)
    for index, (baseline_name, scene_id, task_type) in enumerate(cases, start=1):
        path = checkpoint_path(args.checkpoint_dir, baseline_name, scene_id, task_type)
        print(f"[*] ({index}/{len(cases)}) {baseline_name} scene_{scene_id:02d}/{task_type} -> {path}")
        if path.exists() and not args.no_resume:
            existing = path.read_text(encoding="utf-8")
            if '"status": "completed"' in existing:
                print("[*] already completed, skipping")
                continue
        case = build_case(
            scene_id=scene_id,
            task_type=task_type,
            scene_dir=args.scene_dir,
            task_dir=args.task_dir,
            model=args.model,
            max_steps=args.max_steps,
        )
        run = BaselineRun(case, baseline_name, path, resume=not args.no_resume)
        planner = PLANNERS[baseline_name]
        try:
            with _llm_context_env(
                baseline=baseline_name,
                scene_id=scene_id,
                task_type=task_type,
                checkpoint=path,
            ):
                output = planner.plan(case, run, model=args.model, max_steps=args.max_steps, num_candidates=args.num_candidates)
            payload = run.complete(output.plan, output.raw_outputs, output.metrics)
            print(
                "[*] completed "
                f"plan_len={len(payload.get('plan', []))} "
                f"goal_reached={payload.get('result', {}).get('goal_reached', False)} "
                f"llm_calls={payload.get('metrics', {}).get('llm_calls_estimated', 0)}"
            )
        except Exception as exc:
            run.payload["error"] = {"type": exc.__class__.__name__, "message": str(exc)}
            run.save("interrupted")
            raise


if __name__ == "__main__":
    main()
