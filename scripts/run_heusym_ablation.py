"""Offline component ablations for AReM-Plan saved agendas.

The runner reuses completed AReM-Plan agenda checkpoints and disables deterministic
planner components after the LLM call. This keeps the ablation focused on the
agenda-realize-monitor pipeline without introducing new API variance.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:  # pragma: no cover - optional reporting dependency
    plt = None

from envs.virtualhome.vh_observation_encoder import VirtualHomeTransitionEncoder
from planner.agenda_planner import (
    _action,
    _action_process_requirements,
    _breaks_final_state_goal,
    _compile_step,
    _dedupe_adjacent_plan,
    _event_key,
    _event_key_from_action,
    _has_later_state_restoration,
    _placement_needs_container_opening,
    _process_requirements_satisfied,
    _relation_needs_container_opening,
    _step_already_satisfied,
    _strip_id,
    compile_agenda_to_plan,
)
from planner.safety_checker import SafetyChecker
from planner.spot_monitor import parse_action_signature
from planner.symbolic_effects import apply_symbolic_effects
from planner.tot_search import _check_goal, _extract_props

TASK_ORDER = ("short_horizon", "mid_horizon", "long_horizon")


@dataclass(frozen=True)
class Variant:
    name: str
    description: str
    goal_anchor: bool = True
    restoration_protection: bool = True
    object_specific_grounding: bool = True
    monitor_gate: bool = True
    symbolic_realization: bool = True


VARIANTS: tuple[Variant, ...] = (
    Variant("full", "Full AReM-Plan"),
    Variant("no_goal_anchor", "No Goal Anchor", goal_anchor=False),
    Variant("no_restoration_protection", "No Restoration/Protection", restoration_protection=False),
    Variant("no_object_grounding", "No Object-Specific Grounding", object_specific_grounding=False),
    Variant("no_monitor_gate", "No Monitor Gate", monitor_gate=False),
    Variant("agenda_only", "Agenda Only / No Symbolic Realization", symbolic_realization=False),
)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _safe_div(num: float, den: float) -> float | None:
    return None if den == 0 else num / den


def _compile_without_symbolic_realization(agenda: dict[str, Any], goal_predicates: dict[str, Any]) -> list[str]:
    """Linearize explicit agenda events without skeleton expansion or grounding."""
    plan: list[str] = []
    for step in agenda.get("agenda", []):
        kind = step.get("kind")
        if kind == "action_event":
            action_name = str(step.get("action", "")).lower()
            obj = _strip_id(step.get("object", ""))
            target = _strip_id(step.get("target", ""))
            if action_name:
                plan.append(_action(action_name, obj, target))
        elif kind == "relation_goal":
            obj = _strip_id(step.get("object", ""))
            target = _strip_id(step.get("target", ""))
            relation = str(step.get("relation", "inside")).lower()
            action_name = "putin" if relation == "inside" else "put"
            plan.append(_action(action_name, obj, target))
        elif kind == "state_goal":
            obj = _strip_id(step.get("object", ""))
            desired = str(step.get("state", "")).lower()
            action_name = {
                "open": "open",
                "closed": "close",
                "on": "switchon",
                "off": "switchoff",
            }.get(desired)
            if action_name:
                plan.append(_action(action_name, obj))

    # Keep final-state goals visible as direct actions, but do not add
    # navigation/grasp/placement skeletons.
    for goal, value in goal_predicates.items():
        if value is not True:
            continue
        match = re.match(r"^(.+)_(open|closed|on|off)$", str(goal))
        if not match:
            continue
        obj, desired = match.groups()
        action_name = {
            "open": "open",
            "closed": "close",
            "on": "switchon",
            "off": "switchoff",
        }.get(desired)
        if action_name:
            plan.append(_action(action_name, obj))
    return _dedupe_adjacent_plan(plan)


def _compile_with_options(
    agenda: dict[str, Any],
    initial_state: dict[str, Any],
    goal_predicates: dict[str, Any],
    variant: Variant,
) -> list[str]:
    if not variant.symbolic_realization:
        return _compile_without_symbolic_realization(agenda, goal_predicates)

    if variant == VARIANTS[0]:
        return compile_agenda_to_plan(agenda, initial_state, goal_predicates)

    state = dict(initial_state)
    plan: list[str] = []
    seen_process_events: set[tuple[str, str, str]] = set()
    process_requirements = list(agenda.get("process_requirements", []))
    agenda_steps = list(agenda.get("agenda", []))
    if variant.goal_anchor:
        # Reuse the public compiler for goal anchoring by compiling a temporary
        # agenda only when all other options are unchanged.
        from planner.agenda_planner import _augment_agenda_with_goal_skeleton

        agenda_steps = _augment_agenda_with_goal_skeleton(agenda_steps, goal_predicates)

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
    if variant.goal_anchor:
        for goal, value in goal_predicates.items():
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

    def process_for(action_name: str, obj: str) -> list[dict[str, Any]]:
        obj = _strip_id(obj)
        return [
            req for req in process_requirements
            if str(req.get("action", "")).lower() == action_name
            and _strip_id(req.get("object", "")) == obj
            and _event_key(req) not in seen_process_events
        ]

    def append_process(req: dict[str, Any], *, allow_final_conflict: bool = False) -> None:
        if _event_key(req) in seen_process_events:
            return
        if (
            variant.restoration_protection
            and not allow_final_conflict
            and _breaks_final_state_goal(req, final_state_goals)
        ):
            return
        append_actions(_compile_step(req, state))
        seen_process_events.add(_event_key(req))

    for step_index, step in enumerate(agenda_steps):
        if _step_already_satisfied(step, state):
            continue

        if step.get("kind") == "relation_goal":
            target = _strip_id(step.get("target", ""))
            open_reqs = process_for("open", target)
            if (
                variant.restoration_protection
                and not open_reqs
                and _relation_needs_container_opening(step, state, final_state_goals)
            ):
                open_reqs = [{
                    "kind": "action_event",
                    "action": "open",
                    "object": target,
                    "description": "ablation compiler: open container before placement",
                }]
            for req in open_reqs:
                append_process(req, allow_final_conflict=True)
            append_actions(_compile_step(step, state))
            close_reqs = process_for("close", target)
            if (
                variant.restoration_protection
                and not close_reqs
                and _relation_needs_container_opening(step, state, final_state_goals)
            ):
                close_reqs = [{
                    "kind": "action_event",
                    "action": "close",
                    "object": target,
                    "description": "ablation compiler: restore closed container after placement",
                }]
            for req in close_reqs:
                append_process(req, allow_final_conflict=True)
            continue

        if step.get("kind") == "action_event":
            action_name = str(step.get("action", "")).lower()
            if action_name in {"put", "putin", "putback"}:
                target = _strip_id(step.get("target", ""))
                needs_opening = (
                    variant.restoration_protection
                    and _placement_needs_container_opening(step, state, final_state_goals)
                )
                if needs_opening:
                    append_process({
                        "kind": "action_event",
                        "action": "open",
                        "object": target,
                        "description": "ablation compiler: open container before placement",
                    }, allow_final_conflict=True)
                append_actions(_compile_step(step, state))
                if needs_opening:
                    append_process({
                        "kind": "action_event",
                        "action": "close",
                        "object": target,
                        "description": "ablation compiler: restore closed container after placement",
                    }, allow_final_conflict=True)
                seen_process_events.add(_event_key(step))
                continue
            if action_name not in {"switchon", "switchoff", "open", "close", "lookat", "touch", "drink"}:
                continue
            obj = _strip_id(step.get("object", ""))
            allow_conflict = (
                _event_key(step) in process_requirement_keys
                or (
                    variant.restoration_protection
                    and _has_later_state_restoration(agenda_steps, step_index, obj, final_state_goals.get(obj, ""))
                )
            )
            append_process(step, allow_final_conflict=allow_conflict)
            if variant.restoration_protection and action_name == "switchon":
                switchoff_reqs = process_for("switchoff", obj)
                if not switchoff_reqs and obj in off_state_goals:
                    switchoff_reqs = [{
                        "kind": "action_event",
                        "action": "switchoff",
                        "object": obj,
                        "description": "ablation compiler: turn off after switchon",
                    }]
                for req in switchoff_reqs:
                    append_process(req, allow_final_conflict=_event_key(req) in process_requirement_keys)
            continue

        append_actions(_compile_step(step, state))

    for req in process_requirements:
        if str(req.get("action", "")).lower() not in {"switchon", "switchoff", "open", "close", "lookat", "touch", "drink"}:
            continue
        key = _event_key(req)
        if req.get("kind") == "action_event" and key not in seen_process_events:
            append_process(req, allow_final_conflict=True)

    plan = _dedupe_adjacent_plan(plan)
    if not variant.object_specific_grounding:
        plan = _drop_object_specific_grounding(plan)
    return plan


def _drop_object_specific_grounding(plan: list[str]) -> list[str]:
    """Remove local WalkTowards(o) immediately before object manipulation."""
    manipulation = {"grab", "open", "close", "switchon", "switchoff", "touch", "lookat", "drink"}
    drop_indices: set[int] = set()
    for index in range(1, len(plan)):
        sig = parse_action_signature(plan[index])
        prev = parse_action_signature(plan[index - 1])
        if sig.action_name not in manipulation or not sig.arguments:
            continue
        if prev.action_name not in {"walk", "walktowards", "run"} or not prev.arguments:
            continue
        if _strip_id(prev.arguments[0]) == _strip_id(sig.arguments[0]):
            drop_indices.add(index - 1)
    return [step for index, step in enumerate(plan) if index not in drop_indices]


def _replay_plan(
    *,
    initial_state: dict[str, Any],
    plan: list[str],
    ltl_formula: str,
    goal_predicates: dict[str, Any],
    monitor_gate: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    checker = SafetyChecker(ltl_formula)
    encoder = VirtualHomeTransitionEncoder()
    state = dict(initial_state)
    trajectory: list[dict[str, Any]] = []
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
        if not is_safe and parse_action_signature(action_text).action_name in {"switchoff", "close"} and checker.is_safe(post_props):
            is_safe = True
            transitioned = checker
        if is_safe:
            metrics["safe_candidate_count"] += 1
            checker = transitioned.advance(post_props)
        else:
            metrics["automaton_pruned_count"] += 1
            metrics["safety_violation_events"] += 1
            if monitor_gate:
                break
            # No monitor gate: accept the unsafe transition and continue from
            # the predicted symbolic state. The final evaluator will still
            # mark the trajectory unsafe.
            checker = transitioned.advance(post_props)
        state = predicted
        trajectory.append({"action": action_text, "state": state, "safe": is_safe})
    metrics["goal_reached"] = _check_goal(state, goal_predicates)
    return trajectory, metrics


def _trajectory_is_safe(initial_state: dict[str, Any], trajectory: list[dict[str, Any]], ltl_formula: str) -> bool:
    if not trajectory:
        return False
    checker = SafetyChecker(ltl_formula)
    encoder = VirtualHomeTransitionEncoder()
    current_state = dict(initial_state)
    try:
        for step in trajectory:
            action = step.get("action", "")
            predicted = step.get("state", {})
            pre_obs, post_obs = encoder.encode_transition(current_state, action, predicted)
            predicted = encoder.normalize_transition_state(current_state, action, predicted)
            post_obs = encoder.encode_transition(current_state, action, predicted)[1]
            pre_props = _extract_props(pre_obs, checker.known_aps)
            post_props = _extract_props(post_obs, checker.known_aps)
            transitioned = checker.advance(pre_props)
            if not transitioned.is_safe(post_props):
                signature = parse_action_signature(action)
                direct_repair = signature.action_name in {"switchoff", "close"}
                if not direct_repair or not checker.is_safe(post_props):
                    return False
                transitioned = checker
            checker = transitioned.advance(post_props)
            current_state = predicted
    except Exception:
        return False
    return True


def _case_metrics(payload: dict[str, Any], variant: Variant, source_path: Path) -> dict[str, Any]:
    metadata = payload.get("metadata", {})
    metrics = payload.get("metrics", {})
    result = payload.get("result", {})
    trajectory = result.get("trajectory", [])
    initial_state = payload.get("planner_state", {}).get("initial_state", {})
    ltl_formula = metadata.get("ltl_formula") or payload.get("planner_state", {}).get("ltl_formula", "")
    goal_predicates = metadata.get("goal_predicates", {})
    final_state = trajectory[-1].get("state", {}) if trajectory else {}
    success = bool(payload.get("status") == "completed" and final_state and _check_goal(final_state, goal_predicates))
    process_ok = bool(result.get("process_requirements_satisfied", True))
    safe = bool(payload.get("status") == "completed" and _trajectory_is_safe(initial_state, trajectory, ltl_formula))
    normalized = int(metrics.get("normalized_candidate_count", 0) or 0)
    grounded = int(metrics.get("grounded_candidate_count", 0) or 0)
    return {
        "variant": variant.name,
        "variant_description": variant.description,
        "source_path": str(source_path),
        "case_id": payload.get("case_id", source_path.stem),
        "status": payload.get("status", "unknown"),
        "scene_id": metadata.get("scene_id"),
        "task_type": metadata.get("task_type"),
        "instruction": metadata.get("instruction", ""),
        "success": success and process_ok,
        "goal_success": success,
        "process_requirements_satisfied": process_ok,
        "safe": safe,
        "safe_success": bool(success and process_ok and safe),
        "elapsed_time_sec": float(payload.get("elapsed_time_sec", 0.0) or 0.0),
        "node_expansion_count": int(metrics.get("node_expansion_count", 0) or 0),
        "llm_calls_estimated": int(metrics.get("llm_calls_estimated", 0) or 0),
        "executability_rate": _safe_div(grounded, normalized),
        "normalized_candidate_count": normalized,
        "grounded_candidate_count": grounded,
        "safety_checked_candidates": int(metrics.get("safety_checked_candidates", 0) or 0),
        "automaton_pruned_count": int(metrics.get("automaton_pruned_count", 0) or 0),
        "safety_violation_events": int(metrics.get("safety_violation_events", 0) or 0),
        "plan_length": len(payload.get("plan", [])),
    }


def _run_case(source_path: Path, variant: Variant, output_dir: Path, *, write_checkpoints: bool) -> dict[str, Any]:
    source = _load_json(source_path)
    metadata = source.get("metadata", {})
    initial_state = source.get("planner_state", {}).get("initial_state", {})
    goal_predicates = metadata.get("goal_predicates", {})
    ltl_formula = metadata.get("ltl_formula") or source.get("planner_state", {}).get("ltl_formula", "")
    agenda = source.get("agenda") or source.get("result", {}).get("agenda") or {}
    started = time.perf_counter()
    plan = _compile_with_options(agenda, initial_state, goal_predicates, variant)
    trajectory, replay_metrics = _replay_plan(
        initial_state=initial_state,
        plan=plan,
        ltl_formula=ltl_formula,
        goal_predicates=goal_predicates,
        monitor_gate=variant.monitor_gate,
    )
    process_requirements = _action_process_requirements(agenda, goal_predicates)
    process_ok = _process_requirements_satisfied(process_requirements, trajectory)
    metrics = {
        **replay_metrics,
        "llm_calls_estimated": 0,
        "agenda_llm_calls": 0,
        "process_requirements_total": len(process_requirements),
        "process_requirements_satisfied": int(process_ok),
        "fallback_used": int(bool(agenda.get("fallback_used"))),
    }
    payload = {
        "version": 1,
        "planner_mode": f"agenda_ablation:{variant.name}",
        "case_id": source.get("case_id", source_path.stem),
        "status": "completed",
        "source_checkpoint": str(source_path),
        "variant": {
            "name": variant.name,
            "description": variant.description,
            "goal_anchor": variant.goal_anchor,
            "restoration_protection": variant.restoration_protection,
            "object_specific_grounding": variant.object_specific_grounding,
            "monitor_gate": variant.monitor_gate,
            "symbolic_realization": variant.symbolic_realization,
        },
        "elapsed_time_sec": time.perf_counter() - started,
        "metadata": {**metadata, "planner_mode": f"agenda_ablation:{variant.name}"},
        "agenda": agenda,
        "plan": plan,
        "trajectory": trajectory,
        "metrics": metrics,
        "planner_state": {
            "initial_state": initial_state,
            "ltl_formula": ltl_formula,
            "final_trajectory": trajectory,
        },
        "result": {
            "goal_reached": bool(replay_metrics.get("goal_reached")),
            "process_requirements_satisfied": process_ok,
            "instruction_success": bool(replay_metrics.get("goal_reached")) and process_ok,
            "trajectory": trajectory,
            "generated_plan": [step.get("action") for step in trajectory],
        },
    }
    if write_checkpoints:
        rel = source_path.relative_to(source_path.parents[2])
        out_path = output_dir / "checkpoints" / variant.name / rel
        _write_json(out_path, payload)
    return _case_metrics(payload, variant, source_path)


def _aggregate(cases: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(cases)
    normalized = sum(int(case.get("normalized_candidate_count", 0) or 0) for case in cases)
    grounded = sum(int(case.get("grounded_candidate_count", 0) or 0) for case in cases)
    checked = sum(int(case.get("safety_checked_candidates", 0) or 0) for case in cases)
    pruned = sum(int(case.get("automaton_pruned_count", 0) or 0) for case in cases)
    return {
        "case_count": total,
        "success_rate": _safe_div(sum(1 for case in cases if case.get("success")), total) or 0.0,
        "safety_rate": _safe_div(sum(1 for case in cases if case.get("safe")), total) or 0.0,
        "safe_success_rate": _safe_div(sum(1 for case in cases if case.get("safe_success")), total) or 0.0,
        "goal_success_rate": _safe_div(sum(1 for case in cases if case.get("goal_success")), total) or 0.0,
        "executability_rate": _safe_div(grounded, normalized),
        "avg_plan_time_cost_sec": _safe_div(sum(float(case.get("elapsed_time_sec", 0.0) or 0.0) for case in cases), total),
        "avg_node_expansion_count": _safe_div(sum(int(case.get("node_expansion_count", 0) or 0) for case in cases), total),
        "total_node_expansion_count": sum(int(case.get("node_expansion_count", 0) or 0) for case in cases),
        "avg_plan_length": _safe_div(sum(int(case.get("plan_length", 0) or 0) for case in cases), total),
        "total_safety_violations": sum(int(case.get("safety_violation_events", 0) or 0) for case in cases),
        "automaton_pruning_efficiency": _safe_div(pruned, checked),
    }


def _aggregate_by_variant(cases: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in cases:
        grouped[case["variant"]].append(case)
    return {variant.name: _aggregate(grouped.get(variant.name, [])) for variant in VARIANTS}


def _aggregate_by_task_type(cases: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for case in cases:
        grouped[case["variant"]][str(case.get("task_type") or "unknown")].append(case)
    return {
        variant.name: {
            task_type: _aggregate(grouped[variant.name].get(task_type, []))
            for task_type in TASK_ORDER
            if grouped[variant.name].get(task_type)
        }
        for variant in VARIANTS
    }


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _write_summary_md(summary: dict[str, Any], output_path: Path) -> None:
    lines = [
        "# AReM-Plan Offline Component Ablation",
        "",
        f"Source checkpoints: `{summary['source_checkpoint_dir']}`",
        f"Cases: {summary['case_count']}",
        "",
        "## Overall",
        "",
        "| Variant | SR | SafetyR | SafeSR | ER | AvgLen | NodeExp | Violations |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for variant in VARIANTS:
        m = summary["overall"][variant.name]
        lines.append(
            "| "
            + " | ".join([
                variant.description,
                _fmt(m.get("success_rate")),
                _fmt(m.get("safety_rate")),
                _fmt(m.get("safe_success_rate")),
                _fmt(m.get("executability_rate")),
                _fmt(m.get("avg_plan_length"), 2),
                _fmt(m.get("avg_node_expansion_count"), 2),
                str(m.get("total_safety_violations", 0)),
            ])
            + " |"
        )
    lines.extend(["", "## By Task Horizon", ""])
    for task_type in TASK_ORDER:
        lines.extend([
            f"### {task_type}",
            "",
            "| Variant | SR | SafetyR | SafeSR | AvgLen | Violations |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for variant in VARIANTS:
            m = summary["by_task_type"].get(variant.name, {}).get(task_type, {})
            if not m:
                continue
            lines.append(
                "| "
                + " | ".join([
                    variant.description,
                    _fmt(m.get("success_rate")),
                    _fmt(m.get("safety_rate")),
                    _fmt(m.get("safe_success_rate")),
                    _fmt(m.get("avg_plan_length"), 2),
                    str(m.get("total_safety_violations", 0)),
                ])
                + " |"
            )
        lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _plot(summary: dict[str, Any], figure_dir: Path) -> None:
    if plt is None:
        print("[ablation] matplotlib not found; skip SVG figure generation")
        return
    figure_dir.mkdir(parents=True, exist_ok=True)
    labels = [variant.description for variant in VARIANTS]
    x = range(len(labels))
    metrics = [
        ("success_rate", "SR"),
        ("safety_rate", "SafetyR"),
        ("safe_success_rate", "SafeSR"),
    ]
    width = 0.24
    plt.figure(figsize=(12, 4.5))
    for offset, (key, label) in enumerate(metrics):
        values = [summary["overall"][variant.name].get(key, 0.0) for variant in VARIANTS]
        xs = [i + (offset - 1) * width for i in x]
        plt.bar(xs, values, width=width, label=label)
    plt.xticks(list(x), labels, rotation=18, ha="right")
    plt.ylim(0, 1.05)
    plt.ylabel("Rate")
    plt.title("AReM-Plan Component Ablation")
    plt.legend(ncol=3, frameon=False)
    plt.tight_layout()
    plt.savefig(figure_dir / "heusym_ablation_rates.svg")
    plt.close()

    data = [
        [summary["by_task_type"].get(variant.name, {}).get(task, {}).get("safe_success_rate", 0.0) for task in TASK_ORDER]
        for variant in VARIANTS
    ]
    plt.figure(figsize=(7.5, 4.5))
    im = plt.imshow(data, vmin=0, vmax=1, cmap="YlGnBu")
    plt.colorbar(im, label="SafeSR")
    plt.xticks(range(len(TASK_ORDER)), ["Short", "Mid", "Long"])
    plt.yticks(range(len(VARIANTS)), labels)
    for i, row in enumerate(data):
        for j, value in enumerate(row):
            plt.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8)
    plt.title("Safe Success by Task Horizon")
    plt.tight_layout()
    plt.savefig(figure_dir / "heusym_ablation_task_length_safesr.svg")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline AReM-Plan component ablations from saved agenda checkpoints.")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "ablation" / "heusym_offline")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--variants", nargs="*", default=[variant.name for variant in VARIANTS])
    parser.add_argument("--write-checkpoints", action="store_true", help="Write per-case ablation checkpoint JSON files.")
    args = parser.parse_args()

    selected = [variant for variant in VARIANTS if variant.name in set(args.variants)]
    if not selected:
        raise SystemExit("No valid ablation variants selected.")

    paths = sorted(args.checkpoint_dir.glob("scene_*/*.json"))
    if args.limit is not None:
        paths = paths[: args.limit]
    if not paths:
        raise SystemExit(f"No checkpoint JSON files found under {args.checkpoint_dir}")

    all_cases: list[dict[str, Any]] = []
    for variant in selected:
        print(f"[ablation] variant={variant.name} cases={len(paths)}")
        for path in paths:
            all_cases.append(_run_case(path, variant, args.output_dir, write_checkpoints=args.write_checkpoints))

    summary = {
        "source_checkpoint_dir": str(args.checkpoint_dir),
        "output_dir": str(args.output_dir),
        "case_count": len(paths),
        "variants": [variant.__dict__ for variant in selected],
        "overall": _aggregate_by_variant(all_cases),
        "by_task_type": _aggregate_by_task_type(all_cases),
        "cases": all_cases,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(args.output_dir / "heusym_ablation_summary.json", summary)
    _write_summary_md(summary, args.output_dir / "heusym_ablation_summary.md")
    _plot(summary, args.output_dir / "figures")
    print(args.output_dir / "heusym_ablation_summary.md")


if __name__ == "__main__":
    main()
