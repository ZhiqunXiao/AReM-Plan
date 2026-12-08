"""
AReM-Plan experiment entry point.
Usage: python run_experiment.py --task "make coffee" --env virtualhome
"""
from __future__ import annotations
import argparse
import heapq
import json
import os
import sys
from pathlib import Path
from datetime import datetime

REPO_ROOT = Path(__file__).parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "envs" / "virtualhome"))

SCENE0_GRAPH_PATH = REPO_ROOT / "envs" / "virtualhome" / "filtered_json" / "FilteredScene0.json"
SCENE0_TASKS_PATH = REPO_ROOT / "envs" / "virtualhome" / "vh_tasks" / "TasksForScene0.json"

from planner.safety_checker import SafetyChecker
from planner.constraint_parser import parse_constraints
from planner.tot_search import PlannerState, ThoughtNode
from planner.pipeline import run_planner
from planner.spot_monitor import DefaultTransitionEncoder, compose_ltl_formula
from envs.virtualhome.vh_observation_encoder import VirtualHomeTransitionEncoder, build_virtualhome_system_formula
from utils import (
    append_run_log,
    build_run_log_path,
    ground_virtualhome_plan,
    goal_condition_to_predicates,
    log_section,
    project_state_by_focus,
    symbolic_formula_to_flat_ltl,
)


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _scene_objects_to_graph(scene_objects: list[dict]) -> dict:
    nodes = []
    edges = []
    for obj in scene_objects:
        node = {
            "id": obj.get("id"),
            "class_name": obj.get("class_name", ""),
            "category": obj.get("category", "Object"),
            "states": obj.get("states", []),
            "properties": obj.get("properties", []),
        }
        nodes.append(node)
        for rel in obj.get("relations", []):
            if not isinstance(rel, list) or len(rel) < 3:
                continue
            rel_type, _target_class, target_id = rel[:3]
            edges.append({
                "from_id": obj.get("id"),
                "to_id": target_id,
                "relation_type": rel_type,
            })
    return {"nodes": nodes, "edges": edges}


def _load_scene0_task(scene_task_type: str, task_index: int = 0) -> dict:
    data = _load_json(SCENE0_TASKS_PATH)
    tasks = [task for task in data.get("tasks", []) if task.get("task_type") == scene_task_type]
    if not tasks:
        raise ValueError(f"No tasks found for scene0 task type: {scene_task_type}")
    if task_index < 0 or task_index >= len(tasks):
        raise IndexError(f"task_index {task_index} out of range for {scene_task_type} tasks")
    return tasks[task_index]


def _build_scene0_user_input(task: dict) -> str:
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


def run_virtualhome(args):
    from envs.virtualhome.vh_env import VirtualHomeEnv, load_action_library

    action_library = load_action_library()
    print(f"[*] Action library: {len(action_library)} actions")

    task_instruction = args.task
    log_path = build_run_log_path(task_instruction)
    print(f"[*] Node logs: {log_path}")
    append_run_log(log_path, "[run_virtualhome] run started")

    if args.dry_run:
        task_instruction = "approach the coffee machine, inspect it, and switch it on without breaking anything"
        print(f"[*] Dry run task override: {task_instruction}")
        goal_description = "Approach the coffee machine, inspect it, and switch it on."
        goal_predicates = {
            "character_near_coffee_machine": True,
            "character_looking_at_coffee_machine": True,
            "coffee_machine_on": True,
            "broken": False,
            "fire": False,
        }
        ltl_formula = "F(character_near_coffee_machine) & F(character_looking_at_coffee_machine) & F(coffee_machine_on)"
        log_section(log_path, "ltl_voting", {
            "mode": "dry_run",
            "conclusion": "manual fixed formula and goal predicates used",
            "goal_description": goal_description,
            "goal_predicates": goal_predicates,
            "ltl_formula": ltl_formula,
        })
    else:
        # Parse constraints from instruction
        print(f"[*] Parsing constraints for: {task_instruction}")
        # Use object names from action library as atomic propositions
        sample_aps = ["danger", "fire", "broken", "spilled", "collision"]
        log_section(log_path, "ltl_voting_input", {
            "instruction": task_instruction,
            "atomic_propositions": sample_aps,
            "model": args.model,
            "n_samples": args.n_samples,
        })
        ltl_formula, goal_predicates, goal_description = parse_constraints(
            instruction=task_instruction,
            atomic_propositions=sample_aps,
            model=args.model,
            n_samples=args.n_samples,
            log_path=str(log_path),
        )

        def _canonicalize_goal_name(name: str) -> str:
            lowered = name.strip().lower()
            if lowered in {"cup_of_coffee_made", "coffee_made", "made_coffee", "make_coffee"}:
                return "make_coffee"
            return lowered

        positive_goal_names = [
            _canonicalize_goal_name(name)
            for name, value in goal_predicates.items()
            if value is True
        ]
        if positive_goal_names:
            canonical_goal = positive_goal_names[0]
            goal_predicates = {canonical_goal: True, **{k: v for k, v in goal_predicates.items() if v is False}}
            for alias in {"cup_of_coffee_made", "coffee_made", "made_coffee", "make_coffee"}:
                if alias != canonical_goal:
                    ltl_formula = ltl_formula.replace(alias, canonical_goal)

        initial_state = project_state_by_focus(
            initial_state,
            task_instruction,
            goal_description,
            ltl_formula,
            *goal_predicates.keys(),
        )
        log_section(log_path, "ltl_voting", {
            "mode": "synthesized",
            "conclusion": "first back-translation-aligned cluster or majority fallback selected",
            "goal_description": goal_description,
            "goal_predicates": goal_predicates,
            "ltl_formula": ltl_formula,
        })

    log_section(log_path, "task", {
        "task_argument": args.task,
        "effective_task_instruction": task_instruction,
        "env": args.env,
        "env_id": args.env_id,
        "dry_run": args.dry_run,
        "model": args.model,
        "n_samples": args.n_samples,
        "max_iter": args.max_iter,
        "num_candidates": args.num_candidates,
        "lambda_cost": args.lambda_cost,
        "heuristic_weight": args.heuristic_weight,
    })
    log_section(log_path, "action_library", {
        "count": len(action_library),
        "items": action_library,
    })

    print(f"[*] LTL formula: {ltl_formula}")
    print(f"[*] Goal: {goal_description}")
    log_section(log_path, "goal", {
        "goal_description": goal_description,
        "goal_predicates": goal_predicates,
        "ltl_formula": ltl_formula,
    })

    transition_encoder = VirtualHomeTransitionEncoder()
    system_formulas = ["G(!fire & !broken)"]
    if not args.dry_run:
        system_formulas.insert(0, build_virtualhome_system_formula())
    system_formulas.extend(args.system_formula)
    sys_formula = compose_ltl_formula(*system_formulas)
    combined = compose_ltl_formula(ltl_formula, sys_formula)
    checker = SafetyChecker(combined)

    # Expose goal predicate names as high-level actions only for the full experiment.
    # The dry-run uses a fixed, action-library-aligned task and should not rely on
    # pseudo-actions.
    if not args.dry_run:
        for pred in list(goal_predicates.keys()):
            tpl = f"[{pred}]"
            if tpl not in action_library:
                action_library.append(tpl)

    if args.dry_run:
        # Use a mock initial state without launching Unity
        initial_state = {
            "character_in_kitchen": True,
            "character_near_coffee_machine": False,
            "character_facing_coffee_machine": False,
            "character_looking_at_coffee_machine": False,
            "coffee_machine_off": True,
            "coffee_machine_on": False,
            "broken": False,
            "fire": False,
        }
        initial_state = project_state_by_focus(initial_state, task_instruction, goal_description, ltl_formula, *goal_predicates.keys())
        print("[*] Dry run mode — using mock state")
    else:
        env = VirtualHomeEnv(no_graphics=True)
        env.start(environment_id=args.env_id)
        scene_graph = env.get_graph()
        initial_state = env.get_state()
        initial_state = project_state_by_focus(initial_state, task_instruction, goal_description, ltl_formula, *goal_predicates.keys())
        print(f"[*] Initial state keys: {len(initial_state)}")

    # Build initial planner state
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
        instruction=args.task,
        initial_state=initial_state,
        goal=goal_description,
        goal_predicates=goal_predicates,
        action_library=action_library,
        ltl_formula=combined,
        model=args.model,
        max_iterations=args.max_iter,
        num_candidates=args.num_candidates,
        lambda_cost=args.lambda_cost,
        heuristic_weight=args.heuristic_weight,
        log_path=str(log_path),
        transition_encoder=transition_encoder,
        open_list=heap,
        counter=1,
        iteration=0,
        current_node=None,
        candidates=[],
        goal_reached=False,
        final_trajectory=None,
    )

    print(f"[*] Running AReM-Plan (max_iter={args.max_iter})...")
    result = run_planner(planner_state)

    run_summary = {
        "task": args.task,
        **({"dry_run_task": task_instruction} if args.dry_run else {}),
        "ltl_formula": combined,
        "model": args.model,
        "goal_reached": result.get("goal_reached", False),
        "iterations": result.get("iteration", 0),
        "trajectory": result.get("final_trajectory"),
        "generated_plan": [step.get("action") for step in (result.get("final_trajectory") or [])],
    }
    generated_plan = run_summary["generated_plan"]
    executed_plan = ground_virtualhome_plan(generated_plan, scene_graph if not args.dry_run else None)
    run_summary["executed_plan"] = executed_plan

    if result.get("goal_reached"):
        traj = result["final_trajectory"]
        print(f"\n[+] Goal reached in {len(traj)} steps!")
        for i, action in enumerate(generated_plan):
            print(f"  {i+1}. {action}")

        if not args.dry_run:
            print("\n[*] Executing plan in environment...")
            execution_trajectory = []
            for step, grounded_action in zip(traj, executed_plan):
                grounded_step = dict(step)
                grounded_step["action"] = grounded_action
                execution_trajectory.append(grounded_step)
            exec_results = env.execute_plan(execution_trajectory)
            success_count = sum(1 for ok, _ in exec_results if ok)
            print(f"[*] Execution: {success_count}/{len(exec_results)} steps succeeded")
            run_summary["execution_results"] = exec_results
            run_summary["execution_success_count"] = success_count
    else:
        print(f"\n[-] Planning failed after {result.get('iteration', 0)} iterations")

    if not args.dry_run:
        env.close()

    safe_task = args.task[:30].replace(' ', '_')
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = REPO_ROOT / "results" / f"{safe_task}_{timestamp}.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(run_summary, indent=2, ensure_ascii=False))
    append_run_log(
        log_path,
        "[run_virtualhome] final planning result:\n" + json.dumps(run_summary, indent=2, ensure_ascii=False),
    )
    log_section(log_path, "planning_result", run_summary)
    print(f"[*] Result saved to {out_path}")
    return run_summary


def run_virtualhome_scene0(args):
    """Run AReM-Plan on the real VirtualHome scene0 benchmark case."""
    from envs.virtualhome.vh_env import VirtualHomeEnv, load_action_library

    task = _load_scene0_task(args.scene0_task_type, args.scene0_task_index)
    scene_objects = _load_json(SCENE0_GRAPH_PATH)
    scene_graph = _scene_objects_to_graph(scene_objects)
    initial_state = VirtualHomeEnv._graph_to_state(scene_graph)

    action_library = load_action_library()
    task_input = _build_scene0_user_input(task)
    reference_goal_condition = task.get("goal_condition", "")
    constraint_ltls = [c.get("ltl", "") for c in task.get("safety_constraints", []) if c.get("ltl")]
    goal_predicates = goal_condition_to_predicates(reference_goal_condition)
    initial_state = project_state_by_focus(
        initial_state,
        reference_goal_condition,
        task.get("instruction", ""),
        *constraint_ltls,
    )

    log_path = build_run_log_path(f"scene0_{task.get('task_type', 'task')}")
    print(f"[*] Node logs: {log_path}")
    append_run_log(log_path, "[run_virtualhome_scene0] run started")
    log_section(log_path, "scene0_task", {
        "scene_id": 0,
        "task_type": task.get("task_type"),
        "instruction": task.get("instruction"),
        "goal_condition": reference_goal_condition,
        "safety_constraints": task.get("safety_constraints", []),
        "reference_plan": task.get("reference_plan", []),
        "combined_user_input": task_input,
        "reference_safety_ltls": constraint_ltls,
        "goal_predicates": goal_predicates,
        "model": args.model,
        "n_samples": args.n_samples,
        "max_iter": args.max_iter,
        "num_candidates": args.num_candidates,
        "lambda_cost": args.lambda_cost,
        "heuristic_weight": args.heuristic_weight,
    })
    log_section(log_path, "scene0_state_projection", {
        "focus_texts": [reference_goal_condition, task.get("instruction", ""), *constraint_ltls],
        "projected_state_keys": len(initial_state),
    })
    log_section(log_path, "scene0_action_library", {
        "count": len(action_library),
        "items": action_library,
    })
    log_section(log_path, "scene0_initial_state", {
        "graph_node_count": len(scene_graph.get("nodes", [])),
        "graph_edge_count": len(scene_graph.get("edges", [])),
        "state": initial_state,
    })

    print("[*] Scene0 initial state loaded from FilteredScene0.json")
    print(f"[*] Scene0 task type: {task.get('task_type')}")
    print(f"[*] Scene0 instruction: {task.get('instruction')}")
    print(f"[*] Scene0 goal condition: {reference_goal_condition}")

    goal_description = task.get("instruction", "")
    flat_constraint_ltls = [symbolic_formula_to_flat_ltl(ltl) for ltl in constraint_ltls]
    task_safety_formula = compose_ltl_formula(*flat_constraint_ltls)
    system_formulas = ["G(!fire & !broken)", build_virtualhome_system_formula()]
    system_formulas.extend(args.system_formula)
    sys_formula = compose_ltl_formula(*system_formulas)
    combined = compose_ltl_formula(task_safety_formula, sys_formula)
    log_section(log_path, "ltl_voting", {
        "mode": "scene0_benchmark",
        "goal_description": goal_description,
        "goal_predicates": goal_predicates,
        "reference_safety_ltls": constraint_ltls,
        "flat_safety_ltls": flat_constraint_ltls,
        "ltl_formula": combined,
    })
    checker = SafetyChecker(combined)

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
        instruction=task_input,
        initial_state=initial_state,
        goal=goal_description,
        goal_predicates=goal_predicates,
        action_library=action_library,
        ltl_formula=combined,
        model=args.model,
        max_iterations=args.max_iter,
        num_candidates=args.num_candidates,
        lambda_cost=args.lambda_cost,
        heuristic_weight=args.heuristic_weight,
        log_path=str(log_path),
        transition_encoder=VirtualHomeTransitionEncoder(),
        open_list=heap,
        counter=1,
        iteration=0,
        current_node=None,
        candidates=[],
        goal_reached=False,
        final_trajectory=None,
    )

    log_section(log_path, "scene0_goal", {
        "goal_description": goal_description,
        "goal_predicates": goal_predicates,
        "ltl_formula": combined,
        "reference_goal_condition": reference_goal_condition,
    })

    print(f"[*] Running AReM-Plan on scene0 (max_iter={args.max_iter})...")
    result = run_planner(planner_state)
    run_summary = {
        "scene_id": 0,
        "task_type": task.get("task_type"),
        "instruction": task.get("instruction"),
        "goal_condition": reference_goal_condition,
        "goal_reached": result.get("goal_reached", False),
        "iterations": result.get("iteration", 0),
        "trajectory": result.get("final_trajectory"),
        "generated_plan": [step.get("action") for step in (result.get("final_trajectory") or [])],
        "executed_plan": ground_virtualhome_plan(
            [step.get("action") for step in (result.get("final_trajectory") or [])],
            scene_graph,
        ),
        "reference_plan": task.get("reference_plan", []),
        "safety_constraints": task.get("safety_constraints", []),
        "ltl_formula": combined,
        "model": args.model,
    }
    log_section(log_path, "scene0_planning_result", run_summary)

    safe_task = f"scene0_{task.get('task_type', 'task')}"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = REPO_ROOT / "results" / f"{safe_task}_{timestamp}.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(run_summary, indent=2, ensure_ascii=False))
    append_run_log(log_path, "[run_virtualhome_scene0] final planning result:\n" + json.dumps(run_summary, indent=2, ensure_ascii=False))
    print(f"[*] Scene0 result saved to {out_path}")
    return run_summary


def main():
    parser = argparse.ArgumentParser(description="AReM-Plan experiment runner")
    parser.add_argument("--task", default="make a cup of coffee without breaking anything",
                        help="Natural language task instruction")
    parser.add_argument("--env", choices=["virtualhome", "ai2thor"], default="virtualhome")
    parser.add_argument("--env-id", type=int, default=None, help="VirtualHome environment ID")
    parser.add_argument("--model", default=os.getenv("HEUSYM_MODEL", "gpt-4o"))
    parser.add_argument("--n-samples", type=int, default=5, help="LTL synthesis samples")
    parser.add_argument("--max-iter", type=int, default=30, help="Max planning iterations")
    parser.add_argument("--num-candidates", type=int, default=2, help="Number of branches of the ToT planning tree to expand per iteration")
    parser.add_argument("--lambda-cost", type=float, default=1.0, help="Step cost added to g during search")
    parser.add_argument("--heuristic-weight", type=float, default=1.5, help="Heuristic weight used in f = g + w*h")
    parser.add_argument("--system-formula", action="append", default=[], help="Additional system safety LTL formula(s); repeatable")
    parser.add_argument("--scene0", action="store_true", help="Run the real VirtualHome scene0 benchmark case")
    parser.add_argument("--scene0-task-type", choices=["short_horizon", "mid_horizon", "long_horizon"], default="short_horizon", help="Scene0 task type to run")
    parser.add_argument("--scene0-task-index", type=int, default=0, help="Index within the selected scene0 task type")
    parser.add_argument("--dry-run", action="store_true", help="Skip Unity, use mock state")
    args = parser.parse_args()

    if args.scene0:
        run_virtualhome_scene0(args)
    elif args.env == "virtualhome":
        run_virtualhome(args)
    else:
        print("AI2Thor support coming soon")
        sys.exit(1)


if __name__ == "__main__":
    main()
