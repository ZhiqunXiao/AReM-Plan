"""Aggregate metrics from VirtualHome checkpoint JSON logs."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from envs.virtualhome.vh_observation_encoder import VirtualHomeTransitionEncoder
from planner.safety_checker import SafetyChecker
from planner.spot_monitor import parse_action_signature
from planner.tot_search import _check_goal, _extract_props

DEFAULT_CHECKPOINT_DIR = REPO_ROOT / "logs" / "virtualhome_checkpoints"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "results" / "virtualhome_metrics.json"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_div(num: float, den: float) -> float | None:
    if den == 0:
        return None
    return num / den


def _final_state(payload: dict) -> dict:
    trajectory = payload.get("result", {}).get("trajectory")
    if trajectory is None:
        trajectory = payload.get("planner_state", {}).get("final_trajectory")
    if not trajectory:
        return {}
    last = trajectory[-1] or {}
    return last.get("state", {}) if isinstance(last, dict) else {}


def _trajectory_is_safe(payload: dict) -> bool:
    trajectory = payload.get("result", {}).get("trajectory") or payload.get("planner_state", {}).get("final_trajectory")
    if not trajectory:
        return False

    ltl_formula = payload.get("metadata", {}).get("ltl_formula") or payload.get("planner_state", {}).get("ltl_formula")
    if not ltl_formula:
        return False

    try:
        checker = SafetyChecker(ltl_formula)
        encoder = VirtualHomeTransitionEncoder()
        current_state = payload.get("planner_state", {}).get("initial_state", {})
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


def _case_metrics(path: Path, payload: dict) -> dict:
    metadata = payload.get("metadata", {})
    metrics = payload.get("metrics") or payload.get("planner_state", {}).get("metrics", {})
    status = payload.get("status", "unknown")
    final_state = _final_state(payload)
    goal_predicates = metadata.get("goal_predicates", {})
    result_payload = payload.get("result", {})
    if "instruction_success" in result_payload:
        sr = bool(status == "completed" and result_payload.get("instruction_success"))
    else:
        sr = bool(status == "completed" and final_state and _check_goal(final_state, goal_predicates))
    safety_violations = int(metrics.get("safety_violation_events", 0) or 0)
    automaton_pruned = int(metrics.get("automaton_pruned_count", 0) or 0)
    trajectory = payload.get("result", {}).get("trajectory") or payload.get("planner_state", {}).get("final_trajectory")
    goal_reached = bool(result_payload.get("goal_reached", False))
    safe = bool(status == "completed" and (
        _trajectory_is_safe(payload) if trajectory else safety_violations == 0
    ))
    normalized = int(metrics.get("normalized_candidate_count", 0) or 0)
    grounded = int(metrics.get("grounded_candidate_count", 0) or 0)
    safety_checked = int(metrics.get("safety_checked_candidates", 0) or 0)
    recovery_attempts = int(metrics.get("recovery_attempts", 0) or 0)
    recovery_successes = int(metrics.get("recovery_successes", 0) or 0)

    return {
        "path": str(path),
        "case_id": payload.get("case_id", path.stem),
        "status": status,
        "scene_id": metadata.get("scene_id"),
        "task_type": metadata.get("task_type"),
        "instruction": metadata.get("instruction", ""),
        "success": sr,
        "safe": safe,
        "goal_reached_flag": goal_reached,
        "elapsed_time_sec": float(payload.get("elapsed_time_sec", 0.0) or 0.0),
        "node_expansion_count": int(metrics.get("node_expansion_count", 0) or 0),
        "llm_calls_estimated": int(metrics.get("llm_calls_estimated", 0) or 0),
        "executability_rate": _safe_div(grounded, normalized),
        "automaton_pruning_efficiency": _safe_div(automaton_pruned, safety_checked),
        "recovery_success_rate": _safe_div(recovery_successes, recovery_attempts),
        "normalized_candidate_count": normalized,
        "grounded_candidate_count": grounded,
        "safety_checked_candidates": safety_checked,
        "automaton_pruned_count": automaton_pruned,
        "safety_violation_events": safety_violations,
        "recovery_attempts": recovery_attempts,
        "recovery_successes": recovery_successes,
        "process_requirements_total": int(metrics.get("process_requirements_total", 0) or 0),
        "process_requirements_satisfied": int(metrics.get("process_requirements_satisfied", 0) or 0),
        "fallback_used": int(metrics.get("fallback_used", 0) or 0),
    }


def _aggregate(cases: list[dict]) -> dict:
    total = len(cases)
    completed = sum(1 for case in cases if case["status"] == "completed")
    normalized_total = sum(case["normalized_candidate_count"] for case in cases)
    grounded_total = sum(case["grounded_candidate_count"] for case in cases)
    checked_total = sum(case["safety_checked_candidates"] for case in cases)
    pruned_total = sum(case["automaton_pruned_count"] for case in cases)
    recovery_attempts = sum(case["recovery_attempts"] for case in cases)
    recovery_successes = sum(case["recovery_successes"] for case in cases)
    return {
        "case_count": total,
        "completed_count": completed,
        "success_rate": _safe_div(sum(1 for case in cases if case["success"]), total) or 0.0,
        "safety_rate": _safe_div(sum(1 for case in cases if case["safe"]), total) or 0.0,
        "executability_rate": _safe_div(grounded_total, normalized_total),
        "avg_plan_time_cost_sec": _safe_div(sum(case["elapsed_time_sec"] for case in cases), total),
        "total_node_expansion_count": sum(case["node_expansion_count"] for case in cases),
        "avg_node_expansion_count": _safe_div(sum(case["node_expansion_count"] for case in cases), total),
        "total_llm_calls_estimated": sum(case["llm_calls_estimated"] for case in cases),
        "avg_llm_calls_estimated": _safe_div(sum(case["llm_calls_estimated"] for case in cases), total),
        "automaton_pruning_efficiency": _safe_div(pruned_total, checked_total),
        "recovery_success_rate": _safe_div(recovery_successes, recovery_attempts),
        "normalized_candidate_count": normalized_total,
        "grounded_candidate_count": grounded_total,
        "safety_checked_candidates": checked_total,
        "automaton_pruned_count": pruned_total,
        "recovery_attempts": recovery_attempts,
        "recovery_successes": recovery_successes,
    }


def _aggregate_by_task_type(cases: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for case in cases:
        grouped[str(case.get("task_type") or "unknown")].append(case)
    return {task_type: _aggregate(items) for task_type, items in sorted(grouped.items())}


def _print_summary(summary: dict) -> None:
    overall = summary["overall"]
    print(f"cases={overall['case_count']} completed={overall['completed_count']}")
    print(f"SR={overall['success_rate']:.4f} SafetyR={overall['safety_rate']:.4f}")
    er = overall["executability_rate"]
    ape = overall["automaton_pruning_efficiency"]
    rsr = overall["recovery_success_rate"]
    ptc = overall["avg_plan_time_cost_sec"]
    print(f"ER={er:.4f}" if er is not None else "ER=n/a")
    print(f"PTC(avg_sec)={ptc:.4f}" if ptc is not None else "PTC(avg_sec)=n/a")
    print(f"NodeExpansion(total)={overall['total_node_expansion_count']}")
    print(f"LLMCallsEstimated(total)={overall['total_llm_calls_estimated']}")
    print(f"AutomatonPruningEfficiency={ape:.4f}" if ape is not None else "AutomatonPruningEfficiency=n/a")
    print(f"RSR={rsr:.4f}" if rsr is not None else "RSR=n/a")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate VirtualHome checkpoint JSON logs.")
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()

    paths = sorted(args.checkpoint_dir.glob("scene_*/*.json"))
    cases = [_case_metrics(path, _load_json(path)) for path in paths]
    summary = {
        "checkpoint_dir": str(args.checkpoint_dir),
        "overall": _aggregate(cases),
        "by_task_type": _aggregate_by_task_type(cases),
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    _print_summary(summary)
    print(f"saved={args.output}")


if __name__ == "__main__":
    main()
