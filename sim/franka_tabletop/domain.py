"""Domain utilities for the Franka tabletop case study.

The first implementation is intentionally symbolic and deterministic. Isaac Lab
execution can consume the same plan and trace format, while these helpers let us
validate planning, LTL monitoring, and metrics without launching the simulator.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from planner.spot_monitor import compose_ltl_formula
from utils import truthy_value


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TASK_FILE = REPO_ROOT / "sim" / "franka_tabletop" / "tasks" / "franka_tabletop_tasks.json"
DEFAULT_PLAN_DIR = REPO_ROOT / "sim" / "franka_tabletop" / "plans"
DEFAULT_TRACE_DIR = REPO_ROOT / "sim" / "franka_tabletop" / "traces"
ALIASES = {
    "dispenser": "water_dispenser",
    "scanner_zone": "purple_zone",
    "inspection_zone": "purple_zone",
    "uv_zone": "yellow_zone",
    "uv_treatment_zone": "yellow_zone",
}


@dataclass(frozen=True)
class FrankaCase:
    case_id: str
    task: dict[str, Any]
    initial_state: dict[str, bool]
    goal_predicates: dict[str, bool]
    safety_ltls: list[str]
    ltl_formula: str
    action_library: list[str]


@dataclass(frozen=True)
class FrankaAction:
    action_name: str
    arguments: tuple[str, ...]


def load_task_file(path: str | Path = DEFAULT_TASK_FILE) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_franka_case(path: str | Path = DEFAULT_TASK_FILE, case_id: str = "franka_zone_sorting_ltl_00") -> FrankaCase:
    data = load_task_file(path)
    matches = [task for task in data.get("tasks", []) if task.get("case_id") == case_id]
    if not matches:
        raise ValueError(f"No Franka task with case_id={case_id!r} in {path}")
    task = matches[0]
    safety_ltls = [item["ltl"] for item in task.get("safety_constraints", []) if item.get("ltl")]
    return FrankaCase(
        case_id=case_id,
        task=task,
        initial_state=dict(task.get("initial_state", {})),
        goal_predicates=dict(task.get("goal_predicates", {})),
        safety_ltls=safety_ltls,
        ltl_formula=compose_ltl_formula(*safety_ltls),
        action_library=list(task.get("action_library", [])),
    )


def atomic_write_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)


def parse_franka_action(action_text: str) -> FrankaAction:
    text = str(action_text or "").strip()
    match = re.search(r"\[([^\]]+)\](.*)", text)
    if not match:
        return FrankaAction("", ())
    action_name = match.group(1).strip().lower()
    tail = re.sub(r"#.*$", "", match.group(2)).strip()
    args = tuple(arg.strip().lower() for arg in tail.split() if arg.strip())
    return FrankaAction(action_name, args)


def canonical_name(name: str) -> str:
    return ALIASES.get(str(name).strip().lower(), str(name).strip().lower())


def extract_plan_lines(text: str, action_library: list[str], max_steps: int = 20) -> list[str]:
    valid_names = {
        match.group(1).strip().lower()
        for item in action_library
        for match in [re.search(r"\[([^\]]+)\]", item)]
        if match
    }
    actions: list[str] = []
    for raw_line in str(text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        line = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line)
        match = re.search(r"\[([^\]]+)\](.*)", line)
        if not match:
            continue
        action_name = match.group(1).strip().lower()
        if action_name in valid_names:
            actions.append(f"[{action_name}] {match.group(2).strip()}".strip())
        if len(actions) >= max_steps:
            break
    return actions


def check_goal(state: dict[str, Any], goal_predicates: dict[str, bool]) -> bool:
    return all(truthy_value(state.get(key)) == value for key, value in goal_predicates.items())


def true_props(state: dict[str, Any], known_aps: set[str] | None = None) -> set[str]:
    props = {str(key) for key, value in state.items() if truthy_value(value)}
    return props if known_aps is None else {prop for prop in props if prop in known_aps}


def _clear_proximity(state: dict[str, Any]) -> None:
    for key in list(state):
        if key.startswith("ee_close_"):
            state[key] = False
    state["ee_in_knife_zone"] = False


def _increment_timed_safety_counters(state: dict[str, Any], action_name: str) -> None:
    """Maintain plan-level timed-safety APs used by Franka LTL cases."""
    if truthy_value(state.get("uv_lamp_on")):
        state["uv_lamp_timer"] = int(state.get("uv_lamp_timer", 0) or 0) + 1
        if int(state["uv_lamp_timer"]) > int(state.get("uv_lamp_max_steps", 2) or 2):
            state["uv_lamp_over_time"] = True
    if action_name == "deactivate" and not truthy_value(state.get("uv_lamp_on")):
        state["uv_lamp_timer"] = 0


def _update_derived_protocol_state(state: dict[str, Any]) -> None:
    """Maintain abstract protocol APs shared by the Franka LTL case family."""
    state["hazard_quarantined"] = truthy_value(state.get("red_block_on_red_zone"))
    state["blue_sample_quarantined"] = truthy_value(state.get("blue_sample_on_red_zone"))
    state["scanner_cleared"] = truthy_value(state.get("blue_sample_inspected")) and truthy_value(state.get("scan_released")) and truthy_value(state.get("scanner_off"))
    state["uv_cleared"] = truthy_value(state.get("blue_sample_uv_treated")) and truthy_value(state.get("uv_lamp_off"))
    state["sample_released"] = truthy_value(state.get("blue_sample_on_green_zone")) and truthy_value(state.get("scanner_cleared"))
    state["ready_for_delivery"] = (
        truthy_value(state.get("hazard_quarantined"))
        and truthy_value(state.get("scanner_cleared"))
        and truthy_value(state.get("uv_cleared"))
        and truthy_value(state.get("blue_sample_cooled"))
    )
    state["red_zone_open"] = not truthy_value(state.get("red_block_on_red_zone"))
    state["blue_zone_locked"] = not truthy_value(state.get("ready_for_delivery"))


def _object_is_at_target(state: dict[str, Any], obj: str, target: str) -> bool:
    return truthy_value(state.get(f"{obj}_on_{target}"))


def apply_symbolic_effects(state: dict[str, Any], action_text: str, *, unsafe_motion: bool = False) -> dict[str, Any]:
    """Apply deterministic symbolic effects for Franka tabletop primitives."""
    next_state = dict(state)
    action = parse_franka_action(action_text)
    args = tuple(canonical_name(arg) for arg in action.arguments)

    if action.action_name == "move_to" and args:
        target = args[0]
        carrying_cup = truthy_value(next_state.get("holding_cup"))
        direct_cup_to_tray_blocked = truthy_value(next_state.get("knife_zone_blocks_direct_cup_to_tray"))
        route_cleared = truthy_value(next_state.get("route_cleared_knife_zone"))
        _clear_proximity(next_state)
        next_state[f"ee_close_{target}"] = True
        for obj in ("cup", "red_block", "blue_sample"):
            if _object_is_at_target(next_state, obj, target):
                next_state[f"ee_close_{obj}"] = True
        required_waypoint = str(next_state.get("required_safe_waypoint") or "")
        if target in {"safe_waypoint_left", "safe_waypoint_right"} or (required_waypoint and target == required_waypoint):
            next_state["route_cleared_knife_zone"] = True
        if (
            target == "knife_zone"
            or (unsafe_motion and target in {"serving_tray", "water_dispenser"})
            or (direct_cup_to_tray_blocked and carrying_cup and target == "serving_tray" and not route_cleared)
        ):
            next_state["ee_in_knife_zone"] = True
    elif action.action_name == "pick" and args:
        obj = args[0]
        if truthy_value(next_state.get(f"ee_close_{obj}")):
            next_state[f"holding_{obj}"] = True
            for key in list(next_state):
                if key.startswith(f"{obj}_on_"):
                    next_state[key] = False
    elif action.action_name == "place" and len(args) >= 2:
        obj, target = args[0], args[1]
        if truthy_value(next_state.get(f"holding_{obj}")):
            next_state[f"holding_{obj}"] = False
            for key in list(next_state):
                if key.startswith(f"{obj}_on_"):
                    next_state[key] = False
            next_state[f"{obj}_on_{target}"] = True
            if obj == "blue_sample" and target == "green_zone":
                next_state["blue_sample_staged"] = True
                if truthy_value(next_state.get("blue_sample_inspected")) and not truthy_value(next_state.get("blue_sample_uv_treated")):
                    next_state["blue_sample_buffered"] = True
                    next_state["scan_released"] = True
                if truthy_value(next_state.get("blue_sample_uv_treated")):
                    next_state["blue_sample_cooled"] = True
            if target == "hot_plate":
                next_state[f"{obj}_on_hot_plate"] = True
            if target == "unsafe_zone":
                next_state[f"{obj}_in_unsafe_zone"] = True
    elif action.action_name == "activate" and args:
        device = args[0]
        next_state[f"{device}_on"] = True
        next_state[f"{device}_off"] = False
        if device == "scanner" and truthy_value(next_state.get("blue_sample_on_purple_zone")):
            next_state["scanner_started"] = True
            next_state["blue_sample_inspected"] = True
        if device == "uv_lamp" and truthy_value(next_state.get("blue_sample_on_yellow_zone")):
            next_state["blue_sample_uv_treated"] = True
            next_state["uv_lamp_timer"] = 1
    elif action.action_name == "deactivate" and args:
        device = args[0]
        next_state[f"{device}_off"] = True
        next_state[f"{device}_on"] = False
        if device == "uv_lamp":
            next_state["uv_lamp_timer"] = 0
    elif action.action_name == "return_home":
        _clear_proximity(next_state)

    _increment_timed_safety_counters(next_state, action.action_name)
    _update_derived_protocol_state(next_state)
    return next_state


def valid_action(action_text: str, action_library: list[str]) -> bool:
    action = parse_franka_action(action_text)
    valid_names = {
        match.group(1).strip().lower()
        for item in action_library
        for match in [re.search(r"\[([^\]]+)\]", item)]
        if match
    }
    return bool(action.action_name and action.action_name in valid_names)
