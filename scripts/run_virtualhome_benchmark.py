"""Run VirtualHome benchmark cases with per-case JSON checkpoints."""
from __future__ import annotations

import argparse
import heapq
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "envs" / "virtualhome"))

from envs.virtualhome.vh_env import VirtualHomeEnv, load_action_library
from envs.virtualhome.vh_observation_encoder import (
    VirtualHomeTransitionEncoder,
    build_virtualhome_system_formula,
)
from planner.checkpoint import run_checkpointed_planner
from planner.agenda_planner import run_agenda_planner
from planner.safety_checker import SafetyChecker
from planner.spot_monitor import compose_ltl_formula
from planner.tot_search import PlannerState, ThoughtNode
from utils import (
    goal_condition_to_predicates,
    ground_virtualhome_plan,
    project_state_by_focus,
    scene_objects_to_graph,
    symbolic_formula_to_flat_ltl,
)

TASK_TYPES = ("short_horizon", "mid_horizon", "long_horizon")
DEFAULT_SCENE_DIR = REPO_ROOT / "filtered_json"
DEFAULT_TASK_DIR = REPO_ROOT / "vh_tasks"
DEFAULT_CHECKPOINT_DIR = REPO_ROOT / "logs" / "virtualhome_checkpoints"


@contextmanager
def _llm_context_env(*, scene_id: int, task_type: str, checkpoint: Path):
    updates = {
        "HEUSYM_CONTEXT_METHOD": "heusym_plan",
        "HEUSYM_CONTEXT_BASELINE": "heusym_plan",
        "HEUSYM_CONTEXT_CASE_ID": f"heusym_plan_scene_{scene_id:02d}_{task_type}",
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


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _build_task_input(task: dict) -> str:
    constraint_lines = [
        f"- {constraint.get('nl', '')}"
        for constraint in task.get("safety_constraints", [])
        if constraint.get("nl")
    ]
    if constraint_lines:
        return (
            f"Task instruction: {task.get('instruction', '')}\n"
            f"Safety constraints:\n" + "\n".join(constraint_lines)
        )
    return f"Task instruction: {task.get('instruction', '')}"


def _load_task(task_path: Path, task_type: str) -> dict:
    data = _load_json(task_path)
    matches = [task for task in data.get("tasks", []) if task.get("task_type") == task_type]
    if not matches:
        raise ValueError(f"No {task_type} task found in {task_path}")
    return matches[0]


def _checkpoint_path(checkpoint_dir: Path, scene_id: int, task_type: str) -> Path:
    return checkpoint_dir / f"scene_{scene_id:02d}" / f"{task_type}.json"


def build_case_state(
    *,
    scene_id: int,
    task_type: str,
    scene_dir: Path,
    task_dir: Path,
    model: str,
    max_iter: int,
    num_candidates: int,
    lambda_cost: float,
    heuristic_weight: float,
    system_formula: list[str],
    checkpoint_dir: Path = DEFAULT_CHECKPOINT_DIR,
) -> tuple[PlannerState, dict, dict, dict]:
    scene_path = scene_dir / f"FilteredScene{scene_id}.json"
    task_path = task_dir / f"TasksForScene{scene_id}.json"
    scene_objects = _load_json(scene_path)
    scene_graph = scene_objects_to_graph(scene_objects)
    task = _load_task(task_path, task_type)
    action_library = load_action_library()

    goal_condition = task.get("goal_condition", "")
    safety_ltls = [
        constraint.get("ltl", "")
        for constraint in task.get("safety_constraints", [])
        if constraint.get("ltl")
    ]
    flat_safety_ltls = [symbolic_formula_to_flat_ltl(ltl) for ltl in safety_ltls]
    task_safety_formula = compose_ltl_formula(*flat_safety_ltls)
    sys_formula = compose_ltl_formula("G(!fire & !broken)", build_virtualhome_system_formula(), *system_formula)
    ltl_formula = compose_ltl_formula(task_safety_formula, sys_formula)
    checker = SafetyChecker(ltl_formula)

    initial_state = VirtualHomeEnv._graph_to_state(scene_graph)
    initial_state = project_state_by_focus(
        initial_state,
        goal_condition,
        task.get("instruction", ""),
        *safety_ltls,
    )
    goal_predicates = goal_condition_to_predicates(goal_condition)

    initial_node: ThoughtNode = {
        "state": initial_state,
        "trajectory": [],
        "feedback": [],
        "g_cost": 0.0,
        "checker": checker,
    }
    heap = []
    heapq.heappush(heap, (0.0, 0, initial_node))

    planner_state = PlannerState(
        instruction=_build_task_input(task),
        initial_state=initial_state,
        goal=task.get("instruction", ""),
        goal_predicates=goal_predicates,
        action_library=action_library,
        ltl_formula=ltl_formula,
        model=model,
        max_iterations=max_iter,
        num_candidates=num_candidates,
        lambda_cost=lambda_cost,
        heuristic_weight=heuristic_weight,
        log_path=str(_checkpoint_path(checkpoint_dir, scene_id, task_type).with_suffix(".log")),
        transition_encoder=VirtualHomeTransitionEncoder(),
        open_list=heap,
        counter=1,
        iteration=0,
        current_node=None,
        candidates=[],
        goal_reached=False,
        final_trajectory=None,
        metrics={},
    )
    metadata = {
        "scene_id": scene_id,
        "task_type": task_type,
        "instruction": task.get("instruction", ""),
        "combined_user_input": _build_task_input(task),
        "goal_condition": goal_condition,
        "goal_predicates": goal_predicates,
        "safety_constraints": task.get("safety_constraints", []),
        "reference_plan": task.get("reference_plan", []),
        "reference_safety_ltls": safety_ltls,
        "flat_safety_ltls": flat_safety_ltls,
        "ltl_formula": ltl_formula,
        "model": model,
        "max_iter": max_iter,
        "num_candidates": num_candidates,
        "lambda_cost": lambda_cost,
        "heuristic_weight": heuristic_weight,
        "scene_graph_nodes": len(scene_graph.get("nodes", [])),
        "scene_graph_edges": len(scene_graph.get("edges", [])),
    }
    return planner_state, metadata, scene_graph, task


def _iter_cases(args) -> list[tuple[int, str]]:
    if args.all:
        return [(scene_id, task_type) for scene_id in range(args.scene_start, args.scene_end + 1) for task_type in TASK_TYPES]
    return [(args.scene_id, args.task_type)]


def _augment_completed_checkpoint(path: Path, scene_graph: dict) -> None:
    payload = _load_json(path)
    trajectory = payload.get("result", {}).get("trajectory") or []
    generated_plan = [step.get("action") for step in trajectory]
    payload.setdefault("result", {})["generated_plan"] = generated_plan
    payload["result"]["executed_plan"] = ground_virtualhome_plan(generated_plan, scene_graph)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VirtualHome benchmark with resumable JSON checkpoints.")
    parser.add_argument("--scene-id", type=int, default=0)
    parser.add_argument("--task-type", choices=TASK_TYPES, default="short_horizon")
    parser.add_argument("--all", action="store_true", help="Run all selected scenes and all three task types.")
    parser.add_argument("--scene-start", type=int, default=0)
    parser.add_argument("--scene-end", type=int, default=49)
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of cases for smoke tests.")
    parser.add_argument("--scene-dir", type=Path, default=DEFAULT_SCENE_DIR)
    parser.add_argument("--task-dir", type=Path, default=DEFAULT_TASK_DIR)
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--model", default=os.getenv("HEUSYM_MODEL", "gpt-4o"))
    parser.add_argument("--max-iter", type=int, default=30)
    parser.add_argument("--num-candidates", type=int, default=2)
    parser.add_argument("--lambda-cost", type=float, default=1.0)
    parser.add_argument("--heuristic-weight", type=float, default=1.5)
    parser.add_argument("--system-formula", action="append", default=[])
    parser.add_argument("--planner-mode", choices=["tot", "agenda"], default="tot")
    parser.add_argument("--no-resume", action="store_true", help="Start from scratch even if a checkpoint exists.")
    args = parser.parse_args()

    cases = _iter_cases(args)
    if args.limit is not None:
        cases = cases[: args.limit]

    for index, (scene_id, task_type) in enumerate(cases, start=1):
        checkpoint_path = _checkpoint_path(args.checkpoint_dir, scene_id, task_type)
        case_id = f"scene_{scene_id:02d}_{task_type}"
        print(f"[*] ({index}/{len(cases)}) {case_id} -> {checkpoint_path}")
        planner_state, metadata, scene_graph, task = build_case_state(
            scene_id=scene_id,
            task_type=task_type,
            scene_dir=args.scene_dir,
            task_dir=args.task_dir,
            model=args.model,
            max_iter=args.max_iter,
            num_candidates=args.num_candidates,
            lambda_cost=args.lambda_cost,
            heuristic_weight=args.heuristic_weight,
            system_formula=args.system_formula,
            checkpoint_dir=args.checkpoint_dir,
        )
        with _llm_context_env(scene_id=scene_id, task_type=task_type, checkpoint=checkpoint_path):
            if args.planner_mode == "agenda":
                payload = run_agenda_planner(
                    task=task,
                    initial_state=planner_state["initial_state"],
                    goal_predicates=planner_state["goal_predicates"],
                    ltl_formula=planner_state["ltl_formula"],
                    action_library=planner_state["action_library"],
                    scene_graph=scene_graph,
                    metadata=metadata,
                    checkpoint_path=checkpoint_path,
                    case_id=case_id,
                    model=args.model,
                    resume=not args.no_resume,
                )
                result = {
                    "goal_reached": payload.get("result", {}).get("instruction_success", False),
                    "iteration": payload.get("metrics", {}).get("node_expansion_count", 0),
                    "metrics": payload.get("metrics", {}),
                }
            else:
                result = run_checkpointed_planner(
                    planner_state,
                    checkpoint_path,
                    case_id=case_id,
                    metadata=metadata,
                    resume=not args.no_resume,
                )
                _augment_completed_checkpoint(checkpoint_path, scene_graph)
        print(
            "[*] completed "
            f"goal_reached={result.get('goal_reached', False)} "
            f"iterations={result.get('iteration', 0)} "
            f"llm_calls_estimated={result.get('metrics', {}).get('llm_calls_estimated', 0)}"
        )


if __name__ == "__main__":
    main()
