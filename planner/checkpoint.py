"""JSON checkpointing for resumable AReM-Plan runs."""
from __future__ import annotations

import json
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

from planner.safety_checker import SafetyChecker
from planner.spot_monitor import DefaultTransitionEncoder
from planner.tot_search import (
    PlannerState,
    ThoughtNode,
    node_extract_frontier,
    node_heuristic_evaluate,
    node_llm_expand,
    node_verify_safety,
)


CHECKPOINT_VERSION = 1


def _utc_now() -> str:
    return datetime.utcnow().isoformat(timespec="seconds") + "Z"


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)


def _make_checker(formula: str, state_number: int | None = None) -> SafetyChecker:
    checker = SafetyChecker(formula)
    if state_number is not None:
        checker._state = int(state_number)
    return checker


def _checker_state(checker: Any) -> int | None:
    if checker is None:
        return None
    try:
        return int(checker.current_state)
    except Exception:
        return None


def _serialize_node(node: ThoughtNode | None) -> dict | None:
    if node is None:
        return None
    return {
        "state": node.get("state", {}),
        "trajectory": node.get("trajectory", []),
        "feedback": node.get("feedback", []),
        "g_cost": node.get("g_cost", 0.0),
        "checker_state": _checker_state(node.get("checker")),
    }


def _restore_node(payload: dict | None, formula: str) -> ThoughtNode | None:
    if payload is None:
        return None
    return {
        "state": payload.get("state", {}),
        "trajectory": payload.get("trajectory", []),
        "feedback": payload.get("feedback", []),
        "g_cost": payload.get("g_cost", 0.0),
        "checker": _make_checker(formula, payload.get("checker_state")),
    }


def _serialize_candidate(candidate: dict) -> dict:
    payload = dict(candidate)
    checker = payload.pop("checker", None)
    checker_state = _checker_state(checker)
    if checker_state is not None:
        payload["checker_state"] = checker_state
    for key, value in list(payload.items()):
        if isinstance(value, set):
            payload[key] = sorted(value)
    return payload


def _restore_candidate(payload: dict, formula: str) -> dict:
    candidate = dict(payload)
    checker_state = candidate.pop("checker_state", None)
    if checker_state is not None:
        candidate["checker"] = _make_checker(formula, checker_state)
    if isinstance(candidate.get("true_props"), list):
        candidate["true_props"] = set(candidate["true_props"])
    return candidate


def _serialize_open_list(open_list: list) -> list[dict]:
    serialized = []
    for f_score, counter, node in open_list:
        serialized.append({
            "f_score": f_score,
            "counter": counter,
            "node": _serialize_node(node),
        })
    return serialized


def _restore_open_list(payload: list[dict], formula: str) -> list:
    return [
        (item.get("f_score", 0.0), item.get("counter", 0), _restore_node(item.get("node"), formula))
        for item in payload
    ]


def _transition_encoder_name(encoder: Any) -> str:
    if encoder is None:
        return "DefaultTransitionEncoder"
    return encoder.__class__.__name__


def _restore_transition_encoder(name: str, fallback: Any = None) -> Any:
    if fallback is not None and _transition_encoder_name(fallback) == name:
        return fallback
    if name == "VirtualHomeTransitionEncoder":
        from envs.virtualhome.vh_observation_encoder import VirtualHomeTransitionEncoder

        return VirtualHomeTransitionEncoder()
    return DefaultTransitionEncoder()


def serialize_planner_state(state: PlannerState) -> dict:
    return {
        "instruction": state.get("instruction", ""),
        "initial_state": state.get("initial_state", {}),
        "goal": state.get("goal", ""),
        "goal_predicates": state.get("goal_predicates", {}),
        "action_library": state.get("action_library", []),
        "ltl_formula": state.get("ltl_formula", ""),
        "model": state.get("model", ""),
        "max_iterations": state.get("max_iterations", 50),
        "num_candidates": state.get("num_candidates", 2),
        "lambda_cost": state.get("lambda_cost", 1.0),
        "heuristic_weight": state.get("heuristic_weight", 1.5),
        "log_path": state.get("log_path", ""),
        "transition_encoder": _transition_encoder_name(state.get("transition_encoder")),
        "open_list": _serialize_open_list(state.get("open_list", [])),
        "counter": state.get("counter", 0),
        "iteration": state.get("iteration", 0),
        "current_node": _serialize_node(state.get("current_node")),
        "candidates": [_serialize_candidate(c) for c in state.get("candidates", [])],
        "goal_reached": state.get("goal_reached", False),
        "final_trajectory": state.get("final_trajectory"),
        "metrics": state.get("metrics", {}),
    }


def restore_planner_state(payload: dict, fallback_state: PlannerState | None = None) -> PlannerState:
    formula = payload.get("ltl_formula", "")
    fallback_encoder = fallback_state.get("transition_encoder") if fallback_state else None
    return PlannerState(
        instruction=payload.get("instruction", ""),
        initial_state=payload.get("initial_state", {}),
        goal=payload.get("goal", ""),
        goal_predicates=payload.get("goal_predicates", {}),
        action_library=payload.get("action_library", []),
        ltl_formula=formula,
        model=payload.get("model", ""),
        max_iterations=payload.get("max_iterations", 50),
        num_candidates=payload.get("num_candidates", 2),
        lambda_cost=payload.get("lambda_cost", 1.0),
        heuristic_weight=payload.get("heuristic_weight", 1.5),
        log_path=payload.get("log_path", ""),
        transition_encoder=_restore_transition_encoder(payload.get("transition_encoder", ""), fallback_encoder),
        open_list=_restore_open_list(payload.get("open_list", []), formula),
        counter=payload.get("counter", 0),
        iteration=payload.get("iteration", 0),
        current_node=_restore_node(payload.get("current_node"), formula),
        candidates=[_restore_candidate(c, formula) for c in payload.get("candidates", [])],
        goal_reached=payload.get("goal_reached", False),
        final_trajectory=payload.get("final_trajectory"),
        metrics=payload.get("metrics", {}),
    )


def _should_continue(state: PlannerState) -> bool:
    if state.get("goal_reached"):
        return False
    if state.get("current_node") is None:
        return False
    if state.get("iteration", 0) >= state.get("max_iterations", 50):
        return False
    return True


def _checkpoint_payload(
    *,
    state: PlannerState,
    checkpoint_path: Path,
    case_id: str,
    metadata: dict,
    next_step: str,
    status: str,
    started_at: str,
    elapsed_time_sec: float,
    events: list[dict],
    result: dict | None = None,
    error: dict | None = None,
) -> dict:
    payload = {
        "version": CHECKPOINT_VERSION,
        "case_id": case_id,
        "status": status,
        "started_at": started_at,
        "updated_at": _utc_now(),
        "elapsed_time_sec": elapsed_time_sec,
        "checkpoint_path": str(checkpoint_path),
        "next_step": next_step,
        "metadata": metadata,
        "metrics": state.get("metrics", {}),
        "planner_state": serialize_planner_state(state),
        "events": events,
    }
    if result is not None:
        payload["result"] = result
    if error is not None:
        payload["error"] = error
    return payload


def _run_step(step: str, state: PlannerState) -> tuple[PlannerState, str]:
    if step == "extract_frontier":
        state.update(node_extract_frontier(state))
        return state, "llm_expand" if _should_continue(state) else "done"
    if step == "llm_expand":
        state.update(node_llm_expand(state))
        return state, "verify_safety"
    if step == "verify_safety":
        state.update(node_verify_safety(state))
        return state, "heuristic_evaluate"
    if step == "heuristic_evaluate":
        state.update(node_heuristic_evaluate(state))
        return state, "increment" if _should_continue(state) else "done"
    if step == "increment":
        state.update({"iteration": state.get("iteration", 0) + 1})
        return state, "extract_frontier"
    if step == "done":
        return state, "done"
    raise ValueError(f"Unknown checkpoint step: {step}")


def run_checkpointed_planner(
    initial_state: PlannerState,
    checkpoint_path: str | Path,
    *,
    case_id: str,
    metadata: dict | None = None,
    resume: bool = True,
) -> PlannerState:
    checkpoint_path = Path(checkpoint_path)
    metadata = dict(metadata or {})
    events: list[dict] = []
    started_at = _utc_now()
    elapsed_before = 0.0
    next_step = "extract_frontier"
    state = initial_state

    if resume and checkpoint_path.exists():
        saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if saved.get("status") == "completed":
            return restore_planner_state(saved["planner_state"], initial_state)
        state = restore_planner_state(saved["planner_state"], initial_state)
        next_step = saved.get("next_step", "extract_frontier")
        started_at = saved.get("started_at", started_at)
        elapsed_before = float(saved.get("elapsed_time_sec", 0.0))
        events = list(saved.get("events", []))
        metadata = {**saved.get("metadata", {}), **metadata}
    else:
        _atomic_write_json(
            checkpoint_path,
            _checkpoint_payload(
                state=state,
                checkpoint_path=checkpoint_path,
                case_id=case_id,
                metadata=metadata,
                next_step=next_step,
                status="running",
                started_at=started_at,
                elapsed_time_sec=0.0,
                events=events,
            ),
        )

    run_started = time.perf_counter()
    try:
        while next_step != "done":
            previous_step = next_step
            state, next_step = _run_step(next_step, state)
            elapsed = elapsed_before + time.perf_counter() - run_started
            events.append({
                "time": _utc_now(),
                "completed_step": previous_step,
                "next_step": next_step,
                "iteration": state.get("iteration", 0),
                "goal_reached": state.get("goal_reached", False),
                "metrics": state.get("metrics", {}),
            })
            _atomic_write_json(
                checkpoint_path,
                _checkpoint_payload(
                    state=state,
                    checkpoint_path=checkpoint_path,
                    case_id=case_id,
                    metadata=metadata,
                    next_step=next_step,
                    status="running",
                    started_at=started_at,
                    elapsed_time_sec=elapsed,
                    events=events,
                ),
            )
    except Exception as exc:
        elapsed = elapsed_before + time.perf_counter() - run_started
        _atomic_write_json(
            checkpoint_path,
            _checkpoint_payload(
                state=state,
                checkpoint_path=checkpoint_path,
                case_id=case_id,
                metadata=metadata,
                next_step=next_step,
                status="interrupted",
                started_at=started_at,
                elapsed_time_sec=elapsed,
                events=events,
                error={
                    "type": exc.__class__.__name__,
                    "message": str(exc),
                    "traceback": traceback.format_exc(),
                },
            ),
        )
        raise

    elapsed = elapsed_before + time.perf_counter() - run_started
    result = {
        "goal_reached": state.get("goal_reached", False),
        "iterations": state.get("iteration", 0),
        "trajectory": state.get("final_trajectory"),
        "generated_plan": [step.get("action") for step in (state.get("final_trajectory") or [])],
        "metrics": state.get("metrics", {}),
    }
    _atomic_write_json(
        checkpoint_path,
        _checkpoint_payload(
            state=state,
            checkpoint_path=checkpoint_path,
            case_id=case_id,
            metadata=metadata,
            next_step="done",
            status="completed",
            started_at=started_at,
            elapsed_time_sec=elapsed,
            events=events,
            result=result,
        ),
    )
    return state
