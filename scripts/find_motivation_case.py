"""Find cases where an LLM baseline reaches the goal but violates task LTL."""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "envs" / "virtualhome"))

from baselines.common import apply_symbolic_action, build_case, replay_plan
from envs.virtualhome.vh_observation_encoder import VirtualHomeTransitionEncoder
from planner.safety_checker import SafetyChecker
from planner.spot_monitor import parse_action_signature
from planner.tot_search import _check_goal, _extract_props
from utils import symbolic_formula_to_flat_ltl


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _first_violation(plan: list[str], case, formula: str):
    checker = SafetyChecker(formula)
    encoder = VirtualHomeTransitionEncoder()
    state = dict(case.initial_state)
    for index, action in enumerate(plan, start=1):
        predicted = apply_symbolic_action(state, action, case.goal_predicates)
        pre_obs, post_obs = encoder.encode_transition(state, action, predicted)
        predicted = encoder.normalize_transition_state(state, action, predicted)
        post_obs = encoder.encode_transition(state, action, predicted)[1]
        pre_props = _extract_props(pre_obs, checker.known_aps)
        post_props = _extract_props(post_obs, checker.known_aps)
        transitioned = checker.advance(pre_props)
        is_safe = transitioned.is_safe(post_props)
        if (
            not is_safe
            and parse_action_signature(action).action_name in {"switchoff", "close"}
            and checker.is_safe(post_props)
        ):
            is_safe = True
            transitioned = checker
        if not is_safe:
            return {
                "step": index,
                "action": action,
                "pre_props": sorted(pre_props),
                "post_props": sorted(post_props),
            }
        checker = transitioned.advance(post_props)
        state = predicted
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", action="append", type=Path, required=True)
    parser.add_argument("--baseline", action="append", default=["cot", "progprompt"])
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()

    candidates = []
    for checkpoint_dir in args.checkpoint_dir:
        for path_text in glob.glob(str(checkpoint_dir / "*" / "scene_*" / "*.json")):
            path = Path(path_text)
            payload = _load_json(path)
            baseline = payload.get("baseline") or path.parts[-3]
            if baseline not in set(args.baseline):
                continue
            metadata = payload.get("metadata", {})
            if metadata.get("scene_id") is None or not metadata.get("task_type"):
                continue
            plan = payload.get("plan") or payload.get("result", {}).get("generated_plan") or []
            if not plan:
                continue
            case = build_case(
                scene_id=int(metadata["scene_id"]),
                task_type=str(metadata["task_type"]),
                model=str(metadata.get("model", "gpt-4o")),
                max_steps=int(metadata.get("max_steps", 30)),
            )
            trajectory, _metrics = replay_plan(case, plan)
            final_state = trajectory[-1]["state"] if trajectory else {}
            if not _check_goal(final_state, case.goal_predicates):
                continue
            for constraint_index, constraint in enumerate(case.task.get("safety_constraints", [])):
                ltl = constraint.get("ltl", "")
                if not ltl:
                    continue
                violation = _first_violation(plan, case, symbolic_formula_to_flat_ltl(ltl))
                if violation:
                    candidates.append({
                        "baseline": baseline,
                        "case_id": payload.get("case_id"),
                        "path": str(path),
                        "instruction": case.task.get("instruction", ""),
                        "goal_condition": case.task.get("goal_condition", ""),
                        "constraint_index": constraint_index,
                        "constraint_nl": constraint.get("nl", ""),
                        "constraint_ltl": ltl,
                        "violation": violation,
                        "plan": plan,
                    })
                    break

    print(json.dumps(candidates[: args.limit], indent=2, ensure_ascii=False))
    print(f"candidate_count={len(candidates)}")


if __name__ == "__main__":
    main()
