#!/usr/bin/env python3
"""Build repaired-script checkpoints from saved full-sequence baseline checkpoints.

This is an offline diagnostic: it reads an existing baseline checkpoint, turns
the saved low-level script into a repair agenda, and applies the same
deterministic agenda compiler used by AReM-Plan. It does not call an LLM.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "envs" / "virtualhome"))

from baselines.common import TASK_TYPES, BaselineRun, build_case, checkpoint_path
from baselines.methods import _script_actions_to_repair_agenda
from planner.agenda_planner import compile_agenda_to_plan


DEFAULT_TARGET = {
    "cot": "cot_repair",
    "progprompt": "progprompt_repair",
}


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _source_plan(payload: dict) -> list[str]:
    return [str(action) for action in payload.get("plan", [])]


def _source_llm_calls(payload: dict) -> int:
    metrics = payload.get("metrics", {})
    calls = metrics.get("llm_calls_estimated", 1)
    try:
        return int(calls)
    except (TypeError, ValueError):
        return 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-checkpoint-dir", type=Path, required=True)
    parser.add_argument("--source-method", choices=sorted(DEFAULT_TARGET), required=True)
    parser.add_argument("--target-method", default=None)
    parser.add_argument("--scene-start", type=int, default=0)
    parser.add_argument("--scene-end", type=int, default=49)
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--model", default="gpt-4o")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    target_method = args.target_method or DEFAULT_TARGET[args.source_method]
    total = 0
    completed = 0
    missing = 0
    skipped = 0

    for scene_id in range(args.scene_start, args.scene_end + 1):
        for task_type in TASK_TYPES:
            src_path = checkpoint_path(args.source_checkpoint_dir, args.source_method, scene_id, task_type)
            out_path = checkpoint_path(args.output_checkpoint_dir, target_method, scene_id, task_type)
            total += 1

            if out_path.exists() and not args.overwrite:
                existing = _load_json(out_path)
                if existing.get("status") == "completed":
                    skipped += 1
                    print(f"[*] skip completed {out_path}")
                    continue
            if not src_path.exists():
                missing += 1
                print(f"[!] missing source {src_path}")
                continue

            source = _load_json(src_path)
            case = build_case(
                scene_id=scene_id,
                task_type=task_type,
                model=args.model,
                max_steps=args.max_steps,
            )
            source_plan = _source_plan(source)
            repair_agenda = _script_actions_to_repair_agenda(source_plan)
            repaired_plan = compile_agenda_to_plan(repair_agenda, case.initial_state, case.goal_predicates)
            if len(repaired_plan) > args.max_steps:
                repaired_plan = repaired_plan[: args.max_steps]

            raw_outputs = [
                {
                    "stage": "offline_script_source",
                    "source_method": args.source_method,
                    "target_method": target_method,
                    "source_checkpoint": str(src_path),
                    "source_status": source.get("status"),
                    "source_plan": source_plan,
                    "source_raw_outputs": source.get("raw_outputs", []),
                },
                {
                    "stage": "script_to_symbolic_repair",
                    "repair_agenda": repair_agenda,
                    "repaired_plan": repaired_plan,
                },
            ]
            metrics = {
                "llm_calls_estimated": _source_llm_calls(source),
                "raw_script_len": len(source_plan),
                "repaired_script_len": len(repaired_plan),
                "script_repair": 1,
                "uses_llm_agenda": 0,
                "offline_repair": 1,
                "source_method": args.source_method,
            }

            run = BaselineRun(case, target_method, out_path, resume=False)
            payload = run.complete(repaired_plan, raw_outputs, metrics)
            completed += 1
            print(
                f"[*] ({total}) {target_method} scene_{scene_id:02d}/{task_type} "
                f"len={len(repaired_plan)} goal={payload.get('result', {}).get('goal_reached')}"
            )

    print(json.dumps({
        "source_method": args.source_method,
        "target_method": target_method,
        "total": total,
        "completed": completed,
        "skipped": skipped,
        "missing": missing,
        "output_checkpoint_dir": str(args.output_checkpoint_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
