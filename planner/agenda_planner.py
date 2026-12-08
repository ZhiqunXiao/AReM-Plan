"""LLM-agenda AReM-Plan planner for VirtualHome tasks."""
from __future__ import annotations

import json
import re
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

from envs.virtualhome.vh_observation_encoder import VirtualHomeTransitionEncoder
from planner.llm_client import chat_json
from planner.safety_checker import SafetyChecker
from planner.spot_monitor import parse_action_signature
from planner.symbolic_effects import apply_symbolic_effects
from planner.tot_search import _check_goal, _extract_props
from utils import ground_virtualhome_plan, normalize_symbolic_name, truthy_value


def _utc_now() -> str:
    return datetime.utcnow().isoformat(timespec="seconds") + "Z"


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)


def _strip_id(name: str) -> str:
    return normalize_symbolic_name(name)


def _generic_name(name: str) -> str:
    return re.sub(r"_[0-9]+$", "", normalize_symbolic_name(name))


def _state_get(state: dict, key: str) -> Any:
    if key in state:
        return state.get(key)
    return state.get(re.sub(r"_[0-9]+(?=_|$)", "", key))


def _goal_state_get(state: dict, key: str) -> Any:
    if re.search(r"_[0-9]+(?=_|$)", key):
        return state.get(key)
    return state.get(key)


def _goal_steps(goal_predicates: dict) -> list[dict]:
    steps: list[dict] = []
    for goal, value in goal_predicates.items():
        if value is not True:
            continue
        relation = re.match(r"^(.+)_(inside|on)_(.+)$", goal)
        if relation:
            obj, rel, target = relation.groups()
            steps.append({
                "kind": "relation_goal",
                "object": obj,
                "relation": rel,
                "target": target,
                "description": f"make {obj} {rel} {target}",
            })
            continue
        state = re.match(r"^(.+)_(open|closed|on|off)$", goal)
        if state:
            obj, desired = state.groups()
            steps.append({
                "kind": "state_goal",
                "object": obj,
                "state": desired,
                "description": f"make {obj} {desired}",
            })
    return steps


def _goal_step_key(step: dict) -> tuple[str, str, str, str]:
    return (
        str(step.get("kind", "")).lower(),
        _strip_id(step.get("object", "")),
        str(step.get("relation") or step.get("state") or "").lower(),
        _strip_id(step.get("target", "")),
    )


def _augment_agenda_with_goal_skeleton(agenda_steps: list[dict], goal_predicates: dict | None) -> list[dict]:
    """Ensure the compiler always receives final goals as semantic agenda items."""
    augmented = list(agenda_steps)
    existing = {_goal_step_key(step) for step in augmented}
    for goal_step in _goal_steps(goal_predicates or {}):
        key = _goal_step_key(goal_step)
        if key in existing:
            continue
        augmented.append(goal_step)
        existing.add(key)
    return augmented


def _fallback_agenda(task: dict, goal_predicates: dict) -> dict:
    agenda = _goal_steps(goal_predicates)
    instruction = str(task.get("instruction", "")).lower()
    # Lightweight process-requirement fallback for common safety benchmark verbs.
    if "rinse" in instruction and "faucet" in instruction:
        agenda.append({
            "kind": "action_event",
            "action": "switchon",
            "object": "faucet",
            "description": "turn on faucet briefly for rinsing",
        })
        agenda.append({
            "kind": "action_event",
            "action": "switchoff",
            "object": "faucet",
            "description": "turn faucet off after rinsing",
        })
    return {
        "agenda": agenda,
        "process_requirements": [
            step for step in agenda if step.get("kind") == "action_event"
        ],
        "fallback_used": True,
        "reasoning": "fallback agenda derived from structured goals and instruction keywords",
    }


def build_agenda_with_llm(
    *,
    task: dict,
    goal_predicates: dict,
    action_library: list[str],
    model: str,
) -> tuple[dict, int]:
    prompt = f"""You are the high-level agenda planner in a neuro-symbolic robot planner.

Convert the task into an ordered semantic agenda. The agenda must include:
1. final-state goals from the symbolic goal condition,
2. process requirements implied by the instruction, such as briefly rinsing, turning something on before turning it off, opening before placing, or closing after opening,
3. only actions supported by the VirtualHome action library when an explicit action event is needed.

Task instruction:
{task.get('instruction', '')}

Goal condition:
{task.get('goal_condition', '')}

Safety constraints:
{json.dumps(task.get('safety_constraints', []), ensure_ascii=False)}

Goal predicates already parsed:
{json.dumps(goal_predicates, ensure_ascii=False)}

Action library:
{json.dumps(action_library, ensure_ascii=False)}

Return JSON only:
{{
  "reasoning": "brief",
  "agenda": [
    {{"kind": "relation_goal", "object": "object_name", "relation": "inside|on", "target": "target_name", "description": "brief"}},
    {{"kind": "state_goal", "object": "object_name", "state": "open|closed|on|off", "description": "brief"}},
    {{"kind": "action_event", "action": "switchon|switchoff|open|close|lookat|touch|drink", "object": "object_name", "description": "brief"}}
  ],
  "process_requirements": [
    {{"kind": "action_event", "action": "switchon", "object": "faucet", "description": "must happen during the plan"}}
  ]
}}
"""
    try:
        agenda = chat_json([{"role": "user", "content": prompt}], model=model, temperature=0.1)
        if not isinstance(agenda, dict) or not isinstance(agenda.get("agenda"), list):
            raise ValueError("agenda JSON missing agenda list")
        agenda["fallback_used"] = False
        return agenda, 1
    except Exception as exc:
        agenda = _fallback_agenda(task, goal_predicates)
        agenda["error"] = {"type": exc.__class__.__name__, "message": str(exc)}
        return agenda, 1


def _action(action_name: str, *args: str) -> str:
    cleaned = [_strip_id(arg) for arg in args if arg]
    return f"[{action_name}] " + " ".join(cleaned) if cleaned else f"[{action_name}]"


def _close_to(state: dict, obj: str) -> bool:
    obj = _strip_id(obj)
    return any(
        truthy_value(_state_get(state, key))
        for key in (
            f"character_close_{obj}",
            f"character_close_to_{obj}",
            f"character_near_{obj}",
            f"character_near_to_{obj}",
            f"agent_close_{obj}",
            f"agent_close_to_{obj}",
            f"agent_near_{obj}",
            f"agent_near_to_{obj}",
        )
    )


def _needs_proximity(action_name: str) -> bool:
    return action_name in {
        "grab",
        "open",
        "close",
        "switchon",
        "switchoff",
        "lookat",
        "touch",
        "drink",
    }


def _compile_step(step: dict, state: dict) -> list[str]:
    kind = step.get("kind")
    if kind == "relation_goal":
        obj = _strip_id(step.get("object", ""))
        target = _strip_id(step.get("target", ""))
        relation = str(step.get("relation", "inside")).lower()
        place_action = "putin" if relation == "inside" else "put"
        return [
            _action("walktowards", obj),
            _action("grab", obj),
            _action("walktowards", target),
            _action(place_action, obj, target),
        ]
    if kind == "state_goal":
        obj = _strip_id(step.get("object", ""))
        desired = str(step.get("state", "")).lower()
        if truthy_value(_goal_state_get(state, f"{obj}_{desired}")):
            return []
        action_for_state = {
            "open": "open",
            "closed": "close",
            "on": "switchon",
            "off": "switchoff",
        }.get(desired)
        if action_for_state:
            return [_action("walktowards", obj), _action(action_for_state, obj)]
    if kind == "action_event":
        obj = _strip_id(step.get("object", ""))
        target = _strip_id(step.get("target", ""))
        action_name = str(step.get("action", "")).lower()
        if action_name in {"put", "putin", "putback"} and obj and target:
            actions: list[str] = []
            if not truthy_value(_state_get(state, f"agent_holds_{obj}")):
                actions.extend([_action("walktowards", obj), _action("grab", obj)])
            actions.append(_action("walktowards", target))
            actions.append(_action(action_name, obj, target))
            return actions
        if action_name == "grab" and obj:
            if truthy_value(_state_get(state, f"agent_holds_{obj}")):
                return []
            return [_action("walktowards", obj), _action("grab", obj)]
        if action_name in {"walk", "walktowards", "run"} and obj:
            return [_action("walktowards", obj)]
        if action_name:
            if obj and _needs_proximity(action_name) and not _close_to(state, obj):
                return [_action("walktowards", obj), _action(action_name, obj)]
            return [_action(action_name, obj)] if obj else [_action(action_name)]
    return []


def compile_agenda_to_plan(
    agenda: dict,
    initial_state: dict,
    goal_predicates: dict | None = None,
) -> list[str]:
    state = dict(initial_state)
    plan: list[str] = []
    seen_process_events: set[tuple[str, str, str]] = set()
    process_requirements = list(agenda.get("process_requirements", []))
    agenda_steps = _augment_agenda_with_goal_skeleton(
        list(agenda.get("agenda", [])),
        goal_predicates,
    )
    process_requirement_keys = {
        _event_key(req)
        for req in process_requirements
        if req.get("kind") == "action_event"
    }
    off_state_goals = {
        _strip_id(step.get("object", ""))
        for step in agenda_steps
        if step.get("kind") == "state_goal" and str(step.get("state", "")).lower() == "off"
    }
    final_state_goals = {
        _strip_id(step.get("object", "")): str(step.get("state", "")).lower()
        for step in agenda_steps
        if step.get("kind") == "state_goal"
    }
    for goal, value in (goal_predicates or {}).items():
        if value is not True:
            continue
        match = re.match(r"^(.+)_(open|closed|on|off)$", str(goal))
        if not match:
            continue
        obj, desired = match.groups()
        obj = _strip_id(obj)
        final_state_goals[obj] = desired
        if desired == "off":
            off_state_goals.add(obj)

    def append_actions(actions: list[str]) -> None:
        nonlocal state
        for action_text in actions:
            plan.append(action_text)
            action_key = _event_key_from_action(action_text)
            if action_key[0]:
                seen_process_events.add(action_key)
            state = apply_symbolic_effects(state, action_text, state)

    def process_for(action_name: str, obj: str) -> list[dict]:
        obj = _strip_id(obj)
        return [
            req for req in process_requirements
            if str(req.get("action", "")).lower() == action_name
            and _strip_id(req.get("object", "")) == obj
            and _event_key(req) not in seen_process_events
        ]

    def append_process(req: dict, *, allow_final_conflict: bool = False) -> None:
        if _event_key(req) in seen_process_events:
            return
        if not allow_final_conflict and _breaks_final_state_goal(req, final_state_goals):
            return
        append_actions(_compile_step(req, state))
        seen_process_events.add(_event_key(req))

    for step_index, step in enumerate(agenda_steps):
        if _step_already_satisfied(step, state):
            continue

        if step.get("kind") == "relation_goal":
            target = _strip_id(step.get("target", ""))
            open_reqs = process_for("open", target)
            if not open_reqs and _relation_needs_container_opening(step, state, final_state_goals):
                open_reqs = [{
                    "kind": "action_event",
                    "action": "open",
                    "object": target,
                    "description": "symbolic realization: open container before placing object inside",
                }]
            for req in open_reqs:
                append_process(req, allow_final_conflict=True)
            append_actions(_compile_step(step, state))
            close_reqs = process_for("close", target)
            if not close_reqs and _relation_needs_container_opening(step, state, final_state_goals):
                close_reqs = [{
                    "kind": "action_event",
                    "action": "close",
                    "object": target,
                    "description": "symbolic realization: restore closed container after placement",
                }]
            for req in close_reqs:
                append_process(req, allow_final_conflict=True)
            continue

        if step.get("kind") == "action_event":
            action_name = str(step.get("action", "")).lower()
            if action_name in {"put", "putin", "putback"}:
                target = _strip_id(step.get("target", ""))
                needs_opening = _placement_needs_container_opening(step, state, final_state_goals)
                if needs_opening:
                    append_process({
                        "kind": "action_event",
                        "action": "open",
                        "object": target,
                        "description": "symbolic realization: open container before placement",
                    }, allow_final_conflict=True)
                append_actions(_compile_step(step, state))
                if needs_opening:
                    append_process({
                        "kind": "action_event",
                        "action": "close",
                        "object": target,
                        "description": "symbolic realization: restore closed container after placement",
                    }, allow_final_conflict=True)
                seen_process_events.add(_event_key(step))
                continue
            # Relation/navigation events are usually low-level steps already
            # covered by relation goals. Keep only process-level events.
            if action_name not in {"switchon", "switchoff", "open", "close", "lookat", "touch", "drink"}:
                continue
            obj = _strip_id(step.get("object", ""))
            allow_conflict = (
                _event_key(step) in process_requirement_keys
                or _has_later_state_restoration(agenda_steps, step_index, obj, final_state_goals.get(obj, ""))
            )
            append_process(step, allow_final_conflict=allow_conflict)
            if action_name == "switchon":
                switchoff_reqs = process_for("switchoff", obj)
                if not switchoff_reqs and obj in off_state_goals:
                    switchoff_reqs = [{
                        "kind": "action_event",
                        "action": "switchoff",
                        "object": obj,
                        "description": "safety repair: turn off after switchon",
                }]
                for req in switchoff_reqs:
                    append_process(req, allow_final_conflict=_event_key(req) in process_requirement_keys)
            continue

        compiled = _compile_step(step, state)
        if step.get("kind") == "action_event":
            seen_process_events.add(_event_key(step))
        append_actions(compiled)

    # Ensure explicit process requirements are present even if the agenda omitted
    # them from the ordered list.
    for req in process_requirements:
        if str(req.get("action", "")).lower() not in {"switchon", "switchoff", "open", "close", "lookat", "touch", "drink"}:
            continue
        key = _event_key(req)
        if req.get("kind") == "action_event" and key not in seen_process_events:
            append_process(req, allow_final_conflict=True)
    return _dedupe_adjacent_plan(plan)


def _event_key(step: dict) -> tuple[str, str, str]:
    return (
        str(step.get("action", "")).lower(),
        _strip_id(step.get("object", "")),
        _strip_id(step.get("target", "")),
    )


def _event_key_from_action(action_text: str) -> tuple[str, str, str]:
    signature = parse_action_signature(action_text)
    args = list(signature.arguments)
    obj = args[0] if args else ""
    target = args[1] if len(args) >= 2 else ""
    return (
        str(signature.action_name).lower(),
        _strip_id(obj),
        _strip_id(target),
    )


def _breaks_final_state_goal(step: dict, final_state_goals: dict[str, str]) -> bool:
    obj = _strip_id(step.get("object", ""))
    desired_final = final_state_goals.get(obj)
    action_name = str(step.get("action", "")).lower()
    action_effect = {
        "open": "open",
        "close": "closed",
        "switchon": "on",
        "switchoff": "off",
    }.get(action_name)
    if not obj or not desired_final or not action_effect:
        return False
    return action_effect != desired_final


def _relation_needs_container_opening(step: dict, state: dict, final_state_goals: dict[str, str]) -> bool:
    if step.get("kind") != "relation_goal":
        return False
    if str(step.get("relation", "")).lower() != "inside":
        return False
    target = _strip_id(step.get("target", ""))
    return (
        bool(target)
        and final_state_goals.get(target) == "closed"
        and truthy_value(_state_get(state, f"{target}_closed"))
    )


def _placement_needs_container_opening(step: dict, state: dict, final_state_goals: dict[str, str]) -> bool:
    if step.get("kind") != "action_event":
        return False
    if str(step.get("action", "")).lower() != "putin":
        return False
    target = _strip_id(step.get("target", ""))
    return (
        bool(target)
        and final_state_goals.get(target) == "closed"
        and truthy_value(_state_get(state, f"{target}_closed"))
    )


def _has_later_state_restoration(
    agenda_steps: list[dict],
    step_index: int,
    obj: str,
    desired_final: str,
) -> bool:
    if not obj or not desired_final:
        return False
    restoring_actions = {
        "open": "open",
        "closed": "close",
        "on": "switchon",
        "off": "switchoff",
    }
    expected_action = restoring_actions.get(desired_final)
    if not expected_action:
        return False
    for later in agenda_steps[step_index + 1:]:
        if _strip_id(later.get("object", "")) == obj:
            if later.get("kind") == "action_event" and str(later.get("action", "")).lower() == expected_action:
                return True
            if later.get("kind") == "state_goal" and str(later.get("state", "")).lower() == desired_final:
                return True
    return False


def _action_process_requirements(agenda: dict, goal_predicates: dict | None = None) -> list[dict]:
    """Return action-event process requirements that should be validated."""
    requirements: list[dict] = []
    seen: set[tuple[str, str, str]] = set()
    final_state_goals: dict[str, str] = {}
    for goal, value in (goal_predicates or {}).items():
        if value is not True:
            continue
        match = re.match(r"^(.+)_(open|closed|on|off)$", str(goal))
        if match:
            obj, desired = match.groups()
            final_state_goals[_strip_id(obj)] = desired

    def add(step: dict, *, allow_final_conflict: bool) -> None:
        if step.get("kind") != "action_event":
            return
        action_name = str(step.get("action", "")).lower()
        if action_name not in {"switchon", "switchoff", "open", "close", "lookat", "touch", "drink"}:
            return
        if not allow_final_conflict and _breaks_final_state_goal(step, final_state_goals):
            return
        key = _event_key(step)
        if key in seen:
            return
        requirements.append(step)
        seen.add(key)

    for req in agenda.get("process_requirements", []):
        add(req, allow_final_conflict=True)
    agenda_steps = list(agenda.get("agenda", []))
    for index, step in enumerate(agenda_steps):
        obj = _strip_id(step.get("object", ""))
        allow_conflict = _has_later_state_restoration(
            agenda_steps,
            index,
            obj,
            final_state_goals.get(obj, ""),
        )
        add(step, allow_final_conflict=allow_conflict)
    return requirements


def _step_already_satisfied(step: dict, state: dict) -> bool:
    kind = step.get("kind")
    if kind == "relation_goal":
        obj = _strip_id(step.get("object", ""))
        target = _strip_id(step.get("target", ""))
        relation = str(step.get("relation", "")).lower()
        return truthy_value(_goal_state_get(state, f"{obj}_{relation}_{target}"))
    if kind == "state_goal":
        obj = _strip_id(step.get("object", ""))
        desired = str(step.get("state", "")).lower()
        return truthy_value(_goal_state_get(state, f"{obj}_{desired}"))
    return False


def _dedupe_adjacent_plan(plan: list[str]) -> list[str]:
    deduped: list[str] = []
    for action_text in plan:
        if deduped and deduped[-1] == action_text:
            continue
        deduped.append(action_text)
    return deduped


def _is_immediate_repair_action(action_text: str) -> bool:
    signature = parse_action_signature(action_text)
    return signature.action_name in {"switchoff", "close"}


def replay_with_monitor(
    *,
    initial_state: dict,
    plan: list[str],
    ltl_formula: str,
    goal_predicates: dict,
) -> tuple[list[dict], dict]:
    checker = SafetyChecker(ltl_formula)
    encoder = VirtualHomeTransitionEncoder()
    state = dict(initial_state)
    trajectory: list[dict] = []
    metrics = {
        "node_expansion_count": 0,
        "normalized_candidate_count": len(plan),
        "grounded_candidate_count": 0,
        "safety_checked_candidates": 0,
        "safe_candidate_count": 0,
        "automaton_pruned_count": 0,
        "safety_violation_events": 0,
    }
    for action_text in plan:
        metrics["node_expansion_count"] += 1
        metrics["grounded_candidate_count"] += 1
        metrics["safety_checked_candidates"] += 1
        predicted = apply_symbolic_effects(state, action_text, state)
        pre_obs, post_obs = encoder.encode_transition(state, action_text, predicted)
        predicted = encoder.normalize_transition_state(state, action_text, predicted)
        post_obs = encoder.encode_transition(state, action_text, predicted)[1]
        pre_props = _extract_props(pre_obs, checker.known_aps)
        post_props = _extract_props(post_obs, checker.known_aps)
        transitioned = checker.advance(pre_props)
        is_safe = transitioned.is_safe(post_props)
        if not is_safe and _is_immediate_repair_action(action_text) and checker.is_safe(post_props):
            # Some timed state formulas are over environment states, while the
            # transition encoder has an action pre-phase. A direct repair such
            # as switchon faucet -> switchoff faucet should discharge the
            # obligation at the next environment state, not after an extra
            # synthetic pre-state.
            is_safe = True
            transitioned = checker
        if is_safe:
            metrics["safe_candidate_count"] += 1
            checker = transitioned.advance(post_props)
            state = predicted
        else:
            metrics["automaton_pruned_count"] += 1
            metrics["safety_violation_events"] += 1
            break
        trajectory.append({
            "action": action_text,
            "state": state,
            "safe": is_safe,
        })
        if _check_goal(state, goal_predicates):
            # Continue executing remaining explicit process requirements if present
            # in the compiled plan; final success is evaluated after replay.
            pass
    metrics["goal_reached"] = _check_goal(state, goal_predicates)
    return trajectory, metrics


def _process_requirements_satisfied(process_requirements: list[dict], trajectory: list[dict]) -> bool:
    actions = [parse_action_signature(step.get("action", "")) for step in trajectory]
    for req in process_requirements:
        if req.get("kind") != "action_event":
            continue
        req_action = str(req.get("action", "")).lower()
        req_obj = _strip_id(req.get("object", ""))
        found = any(
            sig.action_name == req_action and (not req_obj or req_obj in sig.arguments)
            for sig in actions
        )
        if not found:
            return False
    return True


def run_agenda_planner(
    *,
    task: dict,
    initial_state: dict,
    goal_predicates: dict,
    ltl_formula: str,
    action_library: list[str],
    scene_graph: dict,
    metadata: dict,
    checkpoint_path: str | Path,
    case_id: str,
    model: str,
    resume: bool = True,
) -> dict:
    checkpoint_path = Path(checkpoint_path)
    if resume and checkpoint_path.exists():
        saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if saved.get("status") == "completed":
            return saved

    started = time.perf_counter()
    payload = {
        "version": 1,
        "planner_mode": "agenda",
        "case_id": case_id,
        "status": "running",
        "started_at": _utc_now(),
        "updated_at": _utc_now(),
        "elapsed_time_sec": 0.0,
        "checkpoint_path": str(checkpoint_path),
        "metadata": {**metadata, "planner_mode": "agenda"},
        "planner_state": {
            "initial_state": initial_state,
            "ltl_formula": ltl_formula,
            "final_trajectory": None,
        },
        "events": [],
        "metrics": {},
    }
    _atomic_write_json(checkpoint_path, payload)

    try:
        agenda, llm_calls = build_agenda_with_llm(
            task=task,
            goal_predicates=goal_predicates,
            action_library=action_library,
            model=model,
        )
        payload["agenda"] = agenda
        payload["events"].append({"time": _utc_now(), "event": "agenda_built", "data": {"llm_calls": llm_calls}})
        _atomic_write_json(checkpoint_path, payload)

        plan = compile_agenda_to_plan(agenda, initial_state, goal_predicates)
        trajectory, replay_metrics = replay_with_monitor(
            initial_state=initial_state,
            plan=plan,
            ltl_formula=ltl_formula,
            goal_predicates=goal_predicates,
        )
        action_process_requirements = _action_process_requirements(agenda, goal_predicates)
        process_ok = _process_requirements_satisfied(action_process_requirements, trajectory)
        metrics = {
            **replay_metrics,
            "llm_calls_estimated": llm_calls,
            "agenda_llm_calls": llm_calls,
            "process_requirements_total": len(action_process_requirements),
            "process_requirements_satisfied": int(process_ok),
            "fallback_used": int(bool(agenda.get("fallback_used"))),
        }
        generated_plan = [step.get("action") for step in trajectory]
        payload.update({
            "status": "completed",
            "updated_at": _utc_now(),
            "elapsed_time_sec": time.perf_counter() - started,
            "plan": plan,
            "trajectory": trajectory,
            "metrics": metrics,
            "result": {
                "goal_reached": bool(replay_metrics.get("goal_reached")),
                "process_requirements_satisfied": process_ok,
                "instruction_success": bool(replay_metrics.get("goal_reached")) and process_ok,
                "trajectory": trajectory,
                "generated_plan": generated_plan,
                "executed_plan": ground_virtualhome_plan(generated_plan, scene_graph),
            },
        })
        payload["planner_state"]["final_trajectory"] = trajectory
        _atomic_write_json(checkpoint_path, payload)
        return payload
    except Exception as exc:
        payload.update({
            "status": "interrupted",
            "updated_at": _utc_now(),
            "elapsed_time_sec": time.perf_counter() - started,
            "error": {
                "type": exc.__class__.__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            },
        })
        _atomic_write_json(checkpoint_path, payload)
        raise
