#!/usr/bin/env python3
"""Build CoT+Repair checkpoints from saved CoT script checkpoints."""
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


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-checkpoint-dir", type=Path, required=True)
    parser.add_argument("--scene-start", type=int, default=0)
    parser.add_argument("--scene-end", type=int, default=49)
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--model", default="gpt-4o")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    total = 0
    for scene_id in range(args.scene_start, args.scene_end + 1):
        for task_type in TASK_TYPES:
            src_path = checkpoint_path(args.source_checkpoint_dir, "cot", scene_id, task_type)
            out_path = checkpoint_path(args.output_checkpoint_dir, "cot_repair", scene_id, task_type)
            total += 1
            if out_path.exists() and not args.overwrite:
                existing = _load_json(out_path)
                if existing.get("status") == "completed":
                    print(f"[*] skip completed {out_path}")
                    continue
            if not src_path.exists():
                print(f"[!] missing source {src_path}")
                continue

            source = _load_json(src_path)
            case = build_case(
                scene_id=scene_id,
                task_type=task_type,
                model=args.model,
                max_steps=args.max_steps,
            )
            source_plan = [str(action) for action in source.get("plan", [])]
            repair_agenda = _script_actions_to_repair_agenda(source_plan)
            repaired_plan = compile_agenda_to_plan(repair_agenda, case.initial_state, case.goal_predicates)
            if len(repaired_plan) > args.max_steps:
                repaired_plan = repaired_plan[: args.max_steps]
            raw_outputs = [
                {
                    "stage": "offline_cot_source",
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
                "llm_calls_estimated": int(source.get("metrics", {}).get("llm_calls_estimated", 1) or 1),
                "raw_script_len": len(source_plan),
                "repaired_script_len": len(repaired_plan),
                "script_repair": 1,
                "uses_llm_agenda": 0,
                "offline_repair": 1,
            }
            run = BaselineRun(case, "cot_repair", out_path, resume=False)
            payload = run.complete(repaired_plan, raw_outputs, metrics)
            print(
                f"[*] ({total}) cot_repair scene_{scene_id:02d}/{task_type} "
                f"len={len(repaired_plan)} goal={payload.get('result', {}).get('goal_reached')}"
            )


if __name__ == "__main__":
    main()
