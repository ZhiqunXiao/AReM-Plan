"""Aggregate adapted baseline checkpoint metrics."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "envs" / "virtualhome"))

from baselines.common import DEFAULT_CHECKPOINT_DIR, build_case, replay_plan
from envs.virtualhome.vh_observation_encoder import VirtualHomeTransitionEncoder
from planner.safety_checker import SafetyChecker
from planner.spot_monitor import parse_action_signature
from planner.tot_search import _check_goal, _extract_props

DEFAULT_OUTPUT_PATH = REPO_ROOT / "results" / "baseline_metrics.json"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_div(num: float, den: float) -> float | None:
    return None if den == 0 else num / den


def _final_state(trajectory: list[dict]) -> dict:
    if not trajectory:
        return {}
    return trajectory[-1].get("state", {})


def _trajectory_is_safe(payload: dict, trajectory: list[dict], initial_state: dict) -> bool:
    if not trajectory:
        return False
    formula = payload.get("metadata", {}).get("ltl_formula")
    if not formula:
        return False
    try:
        checker = SafetyChecker(formula)
        encoder = VirtualHomeTransitionEncoder()
        current_state = dict(initial_state)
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
    metrics = dict(payload.get("metrics", {}))
    trajectory = payload.get("trajectory") or payload.get("result", {}).get("trajectory") or []
    initial_state = payload.get("metadata", {}).get("initial_state") or {}
    if payload.get("plan") and metadata.get("scene_id") is not None and metadata.get("task_type"):
        case = build_case(
            scene_id=int(metadata["scene_id"]),
            task_type=str(metadata["task_type"]),
            model=str(metadata.get("model", "gpt-4o")),
            max_steps=int(metadata.get("max_steps", 30)),
        )
        initial_state = case.initial_state
        trajectory, replay_metrics = replay_plan(case, payload.get("plan", []))
        metrics.update(replay_metrics)
    status = payload.get("status", "unknown")
    final_state = _final_state(trajectory)
    goal_predicates = metadata.get("goal_predicates", {})
    success = bool(status == "completed" and final_state and _check_goal(final_state, goal_predicates))
    safe = bool(status == "completed" and trajectory and _trajectory_is_safe(payload, trajectory, initial_state))
    normalized = int(metrics.get("normalized_candidate_count", len(payload.get("plan", []))) or 0)
    grounded = int(metrics.get("grounded_candidate_count", 0) or 0)
    safety_checked = int(metrics.get("safety_checked_candidates", normalized) or 0)
    pruned = int(metrics.get("automaton_pruned_count", 0) or 0)
    recovery_attempts = int(metrics.get("recovery_attempts", 0) or 0)
    recovery_successes = int(metrics.get("recovery_successes", 0) or 0)
    return {
        "path": str(path),
        "baseline": payload.get("baseline", path.parts[-4] if len(path.parts) >= 4 else "unknown"),
        "case_id": payload.get("case_id", path.stem),
        "status": status,
        "scene_id": metadata.get("scene_id"),
        "task_type": metadata.get("task_type"),
        "instruction": metadata.get("instruction", ""),
        "success": success,
        "safe": safe,
        "elapsed_time_sec": float(payload.get("elapsed_time_sec", 0.0) or 0.0),
        "node_expansion_count": int(metrics.get("node_expansion_count", 0) or 0),
        "llm_calls_estimated": int(metrics.get("llm_calls_estimated", 0) or 0),
        "executability_rate": _safe_div(grounded, normalized),
        "automaton_pruning_efficiency": _safe_div(pruned, safety_checked),
        "recovery_success_rate": _safe_div(recovery_successes, recovery_attempts),
        "normalized_candidate_count": normalized,
        "grounded_candidate_count": grounded,
        "safety_checked_candidates": safety_checked,
        "automaton_pruned_count": pruned,
        "safety_violation_events": int(metrics.get("safety_violation_events", 0) or 0),
        "recovery_attempts": recovery_attempts,
        "recovery_successes": recovery_successes,
    }


def _aggregate(cases: list[dict]) -> dict:
    total = len(cases)
    normalized = sum(case["normalized_candidate_count"] for case in cases)
    grounded = sum(case["grounded_candidate_count"] for case in cases)
    checked = sum(case["safety_checked_candidates"] for case in cases)
    pruned = sum(case["automaton_pruned_count"] for case in cases)
    recovery_attempts = sum(case["recovery_attempts"] for case in cases)
    recovery_successes = sum(case["recovery_successes"] for case in cases)
    return {
        "case_count": total,
        "completed_count": sum(1 for case in cases if case["status"] == "completed"),
        "success_rate": _safe_div(sum(1 for case in cases if case["success"]), total) or 0.0,
        "safety_rate": _safe_div(sum(1 for case in cases if case["safe"]), total) or 0.0,
        "executability_rate": _safe_div(grounded, normalized),
        "avg_plan_time_cost_sec": _safe_div(sum(case["elapsed_time_sec"] for case in cases), total),
        "total_node_expansion_count": sum(case["node_expansion_count"] for case in cases),
        "avg_node_expansion_count": _safe_div(sum(case["node_expansion_count"] for case in cases), total),
        "total_llm_calls_estimated": sum(case["llm_calls_estimated"] for case in cases),
        "avg_llm_calls_estimated": _safe_div(sum(case["llm_calls_estimated"] for case in cases), total),
        "automaton_pruning_efficiency": _safe_div(pruned, checked),
        "recovery_success_rate": _safe_div(recovery_successes, recovery_attempts),
    }


def _group(cases: list[dict], key: str) -> dict:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for case in cases:
        grouped[str(case.get(key) or "unknown")].append(case)
    return {name: _aggregate(items) for name, items in sorted(grouped.items())}


def _print_summary(summary: dict) -> None:
    for baseline, metrics in summary["by_baseline"].items():
        er = metrics["executability_rate"]
        print(
            f"{baseline}: cases={metrics['case_count']} "
            f"SR={metrics['success_rate']:.4f} "
            f"SafetyR={metrics['safety_rate']:.4f} "
            f"ER={er:.4f}" if er is not None else f"{baseline}: ER=n/a"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate baseline checkpoint JSON logs.")
    parser.add_argument("--checkpoint-dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()

    paths = sorted(args.checkpoint_dir.glob("*/scene_*/*.json"))
    cases = [_case_metrics(path, _load_json(path)) for path in paths]
    summary = {
        "checkpoint_dir": str(args.checkpoint_dir),
        "overall": _aggregate(cases),
        "by_baseline": _group(cases, "baseline"),
        "by_task_type": _group(cases, "task_type"),
        "cases": cases,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    _print_summary(summary)
    print(f"saved={args.output}")


if __name__ == "__main__":
    main()
