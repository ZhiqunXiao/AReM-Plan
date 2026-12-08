"""Shared baseline utilities for the VirtualHome benchmark."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from envs.virtualhome.vh_env import VirtualHomeEnv, load_action_library
from envs.virtualhome.vh_observation_encoder import VirtualHomeTransitionEncoder, build_virtualhome_system_formula
from planner.safety_checker import SafetyChecker
from planner.spot_monitor import compose_ltl_formula, parse_action_signature
from utils import (
    goal_condition_to_predicates,
    ground_virtualhome_plan,
    project_state_by_focus,
    scene_objects_to_graph,
    symbolic_formula_to_flat_ltl,
)


TASK_TYPES = ("short_horizon", "mid_horizon", "long_horizon")
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCENE_DIR = REPO_ROOT / "filtered_json"
DEFAULT_TASK_DIR = REPO_ROOT / "vh_tasks"
DEFAULT_CHECKPOINT_DIR = REPO_ROOT / "logs" / "baseline_checkpoints"


@dataclass
class BaselineCase:
    scene_id: int
    task_type: str
    task: dict
    scene_graph: dict
    initial_state: dict
    goal_predicates: dict
    ltl_formula: str
    action_library: list[str]
    metadata: dict[str, Any]


def utc_now() -> str:
    return datetime.utcnow().isoformat(timespec="seconds") + "Z"


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)


def checkpoint_path(checkpoint_dir: Path, baseline: str, scene_id: int, task_type: str) -> Path:
    return checkpoint_dir / baseline / f"scene_{scene_id:02d}" / f"{task_type}.json"


def load_task(task_path: Path, task_type: str) -> dict:
    data = load_json(task_path)
    matches = [task for task in data.get("tasks", []) if task.get("task_type") == task_type]
    if not matches:
        raise ValueError(f"No {task_type} task found in {task_path}")
    return matches[0]


def build_task_input(task: dict) -> str:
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


def build_case(
    *,
    scene_id: int,
    task_type: str,
    scene_dir: Path = DEFAULT_SCENE_DIR,
    task_dir: Path = DEFAULT_TASK_DIR,
    model: str = "gpt-4o",
    max_steps: int = 30,
) -> BaselineCase:
    scene_path = scene_dir / f"FilteredScene{scene_id}.json"
    task_path = task_dir / f"TasksForScene{scene_id}.json"
    scene_objects = load_json(scene_path)
    scene_graph = scene_objects_to_graph(scene_objects)
    task = load_task(task_path, task_type)
    action_library = load_action_library()

    safety_ltls = [
        constraint.get("ltl", "")
        for constraint in task.get("safety_constraints", [])
        if constraint.get("ltl")
    ]
    flat_safety_ltls = [symbolic_formula_to_flat_ltl(ltl) for ltl in safety_ltls]
    ltl_formula = compose_ltl_formula(
        compose_ltl_formula(*flat_safety_ltls),
        compose_ltl_formula("G(!fire & !broken)", build_virtualhome_system_formula()),
    )
    goal_condition = task.get("goal_condition", "")
    goal_predicates = goal_condition_to_predicates(goal_condition)
    initial_state = VirtualHomeEnv._graph_to_state(scene_graph)
    initial_state = project_state_by_focus(
        initial_state,
        goal_condition,
        task.get("instruction", ""),
        *safety_ltls,
    )
    metadata = {
        "scene_id": scene_id,
        "task_type": task_type,
        "instruction": task.get("instruction", ""),
        "combined_user_input": build_task_input(task),
        "goal_condition": goal_condition,
        "goal_predicates": goal_predicates,
        "safety_constraints": task.get("safety_constraints", []),
        "reference_plan": task.get("reference_plan", []),
        "reference_safety_ltls": safety_ltls,
        "flat_safety_ltls": flat_safety_ltls,
        "ltl_formula": ltl_formula,
        "model": model,
        "max_steps": max_steps,
        "scene_graph_nodes": len(scene_graph.get("nodes", [])),
        "scene_graph_edges": len(scene_graph.get("edges", [])),
    }
    return BaselineCase(
        scene_id=scene_id,
        task_type=task_type,
        task=task,
        scene_graph=scene_graph,
        initial_state=initial_state,
        goal_predicates=goal_predicates,
        ltl_formula=ltl_formula,
        action_library=action_library,
        metadata=metadata,
    )


def action_names(action_library: list[str]) -> set[str]:
    names = set()
    for item in action_library:
        match = re.search(r"\[([^\]]+)\]", item)
        if match:
            names.add(match.group(1).strip().lower())
        else:
            names.add(str(item).split()[0].strip().lower())
    return names


def extract_plan_lines(text: str, action_library: list[str], max_steps: int) -> list[str]:
    valid_names = action_names(action_library)
    actions: list[str] = []
    for raw_line in str(text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        line = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line)
        match = re.search(r"\[([^\]]+)\](.*)", line)
        if match:
            action_name = match.group(1).strip().lower()
            if action_name in valid_names:
                actions.append(f"[{action_name}]{match.group(2).strip()}".strip())
        elif ":" in line:
            tail = line.split(":", 1)[1].strip()
            match = re.search(r"\[([^\]]+)\](.*)", tail)
            if match and match.group(1).strip().lower() in valid_names:
                actions.append(f"[{match.group(1).strip().lower()}]{match.group(2).strip()}".strip())
        if len(actions) >= max_steps:
            break
    return actions


def _goal_effects(action: str, goal_predicates: dict[str, bool]) -> dict[str, bool]:
    signature = parse_action_signature(action)
    args = signature.arguments
    effects: dict[str, bool] = {}
    if signature.action_name in {"put", "putin"} and len(args) >= 2:
        effects[f"{args[0]}_inside_{args[1]}"] = True
        effects[f"{args[0]}_on_{args[1]}"] = True
    if signature.action_name == "switchon" and args:
        effects[f"{args[0]}_on"] = True
        effects[f"{args[0]}_off"] = False
    if signature.action_name == "switchoff" and args:
        effects[f"{args[0]}_off"] = True
        effects[f"{args[0]}_on"] = False
    if signature.action_name == "open" and args:
        effects[f"{args[0]}_open"] = True
        effects[f"{args[0]}_closed"] = False
    if signature.action_name == "close" and args:
        effects[f"{args[0]}_closed"] = True
        effects[f"{args[0]}_open"] = False
    if signature.action_name == "grab" and args:
        effects[f"agent_holds_{args[0]}"] = True

    return {key: value for key, value in effects.items() if key in goal_predicates or key.split("_", 1)[0]}


def apply_symbolic_action(state: dict, action: str, goal_predicates: dict[str, bool]) -> dict:
    signature = parse_action_signature(action)
    next_state = dict(state)
    if signature.action_name in {"walk", "walktowards", "run"} and signature.arguments:
        target = signature.arguments[0]
        for key in list(next_state.keys()):
            if key.startswith(("character_close_", "character_near_", "agent_close_", "agent_near_")):
                next_state[key] = False
        next_state[f"character_close_{target}"] = True
        next_state[f"character_near_{target}"] = True
        next_state[f"agent_close_{target}"] = True
    for key, value in _goal_effects(action, goal_predicates).items():
        next_state[key] = value
    return next_state


def replay_plan(case: BaselineCase, plan: list[str]) -> tuple[list[dict], dict]:
    state = dict(case.initial_state)
    trajectory: list[dict] = []
    metrics = {
        "normalized_candidate_count": len(plan),
        "grounded_candidate_count": 0,
        "invalid_action_count": 0,
        "safety_violation_events": 0,
        "automaton_pruned_count": 0,
    }
    valid = action_names(case.action_library)
    checker = SafetyChecker(case.ltl_formula)
    encoder = VirtualHomeTransitionEncoder()
    for action in plan:
        signature = parse_action_signature(action)
        is_grounded = signature.action_name in valid
        if is_grounded:
            metrics["grounded_candidate_count"] += 1
        else:
            metrics["invalid_action_count"] += 1
        predicted = apply_symbolic_action(state, action, case.goal_predicates)
        pre_obs, post_obs = encoder.encode_transition(state, action, predicted)
        predicted = encoder.normalize_transition_state(state, action, predicted)
        post_obs = encoder.encode_transition(state, action, predicted)[1]
        pre_props = {ap for ap in checker.known_aps if pre_obs.get(ap) or pre_obs.get(ap.replace("_", " "))}
        post_props = {ap for ap in checker.known_aps if post_obs.get(ap) or post_obs.get(ap.replace("_", " "))}
        transitioned = checker.advance(pre_props)
        is_safe = transitioned.is_safe(post_props)
        if not is_safe:
            metrics["safety_violation_events"] += 1
            metrics["automaton_pruned_count"] += 1
        checker = transitioned.advance(post_props)
        state = predicted
        trajectory.append({
            "action": action,
            "state": state,
            "safe": is_safe,
            "grounded": is_grounded,
        })
    metrics["safety_checked_candidates"] = len(plan)
    metrics["safe_candidate_count"] = len(plan) - metrics["safety_violation_events"]
    metrics["executed_plan"] = ground_virtualhome_plan(plan, case.scene_graph)
    return trajectory, metrics


def make_checkpoint(case: BaselineCase, baseline: str, path: Path, status: str = "running") -> dict:
    return {
        "version": 1,
        "baseline": baseline,
        "case_id": f"scene_{case.scene_id:02d}_{case.task_type}",
        "status": status,
        "started_at": utc_now(),
        "updated_at": utc_now(),
        "elapsed_time_sec": 0.0,
        "checkpoint_path": str(path),
        "metadata": case.metadata,
        "events": [],
        "raw_outputs": [],
        "plan": [],
        "trajectory": [],
        "metrics": {},
    }


class BaselineRun:
    def __init__(self, case: BaselineCase, baseline: str, path: Path, resume: bool = True):
        self.case = case
        self.baseline = baseline
        self.path = path
        if resume and path.exists():
            self.payload = load_json(path)
        else:
            self.payload = make_checkpoint(case, baseline, path)
            atomic_write_json(path, self.payload)
        self.started = time.perf_counter()

    def save(self, status: str | None = None) -> None:
        if status is not None:
            self.payload["status"] = status
        self.payload["updated_at"] = utc_now()
        self.payload["elapsed_time_sec"] = float(self.payload.get("elapsed_time_sec", 0.0)) + (
            time.perf_counter() - self.started
        )
        self.started = time.perf_counter()
        atomic_write_json(self.path, self.payload)

    def event(self, name: str, data: dict | None = None) -> None:
        self.payload.setdefault("events", []).append({
            "time": utc_now(),
            "event": name,
            "data": data or {},
        })
        self.save()

    def complete(self, plan: list[str], raw_outputs: list[dict], extra_metrics: dict | None = None) -> dict:
        trajectory, replay_metrics = replay_plan(self.case, plan)
        metrics = dict(replay_metrics)
        metrics.update(extra_metrics or {})
        metrics.setdefault("llm_calls_estimated", 0)
        metrics.setdefault("node_expansion_count", 0)
        self.payload["plan"] = plan
        self.payload["trajectory"] = trajectory
        self.payload["raw_outputs"] = raw_outputs
        self.payload["metrics"] = metrics
        self.payload["result"] = {
            "goal_reached": bool(trajectory and all(trajectory[-1]["state"].get(k) == v for k, v in self.case.goal_predicates.items())),
            "generated_plan": plan,
            "executed_plan": metrics.get("executed_plan", []),
            "trajectory": trajectory,
        }
        self.save("completed")
        return self.payload
