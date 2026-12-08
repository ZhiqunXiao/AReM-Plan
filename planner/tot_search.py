"""
Tree of Thoughts search nodes for LangGraph.
State schema: PlannerState (TypedDict).
"""
from __future__ import annotations
import heapq
import json
import math
import re
from pathlib import Path
from typing import Any, TypedDict

from planner.llm_client import chat, chat_json
from planner.spot_monitor import DefaultTransitionEncoder, TransitionEncoder, parse_action_signature
from planner.safety_checker import SafetyChecker
from planner.symbolic_effects import apply_symbolic_effects, goal_directed_candidates, symbolic_progress_score
from utils import build_run_log_path, format_node_for_log, log_message, truthy_value

PROMPTS_DIR = Path(__file__).parent.parent / "prompts"
_WORLD_PROMPT = (PROMPTS_DIR / "world_modeler.txt").read_text()
_HEURISTIC_PROMPT = (PROMPTS_DIR / "heuristic_evaluator.txt").read_text()

DEFAULT_LAMBDA = 1.0   # step cost
DEFAULT_W = 1.5        # heuristic weight
DEFAULT_NUM_CANDIDATES = 2


def _resolve_log_path(state: dict) -> str:
    log_path = state.get("log_path")
    if log_path:
        return str(log_path)
    task_name = state.get("instruction") or state.get("goal") or "planner"
    log_path = str(build_run_log_path(task_name))
    state["log_path"] = log_path
    return log_path


def _canonical_action_name(name: str) -> str:
    return str(name).strip().lower()


class ThoughtNode(TypedDict):
    state: dict
    trajectory: list[dict]   # list of {"action": str, "state": dict}
    feedback: list[str]      # safety violation messages
    g_cost: float
    checker: Any             # SafetyChecker instance


class PlannerState(TypedDict):
    # Inputs
    instruction: str
    initial_state: dict
    goal: str
    goal_predicates: dict
    action_library: list[str]
    ltl_formula: str
    model: str
    max_iterations: int
    num_candidates: int
    lambda_cost: float
    heuristic_weight: float
    log_path: str
    transition_encoder: Any
    metrics: dict
    # Search state
    open_list: list          # heap: (f, counter, ThoughtNode)
    counter: int
    iteration: int
    # Outputs
    current_node: ThoughtNode | None
    candidates: list[dict]   # expanded candidates for current node
    goal_reached: bool
    final_trajectory: list[dict] | None


def _copy_metrics(state: dict) -> dict:
    return dict(state.get("metrics") or {})


def _bump_metric(metrics: dict, key: str, amount: int | float = 1) -> None:
    metrics[key] = metrics.get(key, 0) + amount


def _state_to_str(state: dict) -> str:
    # Compact representation for LLM
    items = {k: v for k, v in state.items() if not k.startswith("_")}
    return json.dumps(items, ensure_ascii=False)


def _extract_props(state: dict, known_aps: set[str]) -> set[str]:
    """Map state dict to true atomic propositions."""
    true_props = set()
    for ap in known_aps:
        # Check if ap key exists and is truthy
        if truthy_value(state.get(ap)) or truthy_value(state.get(ap.replace("_", " "))):
            true_props.add(ap)
    return true_props


def _parse_candidate_array(raw: str) -> list[dict]:
    """Best-effort parsing for LLM JSON arrays.

    Handles common formatting errors such as code fences, trailing commas,
    and extra text around the array.
    """
    text = raw.strip()
    text = re.sub(r"^```(?:json|python)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return []

    text = text[start : end + 1]
    text = re.sub(r",(\s*[}\]])", r"\1", text)

    try:
        parsed = json.loads(text)
    except Exception:
        return []

    return parsed if isinstance(parsed, list) else []


def _fallback_candidates(action_library: list[str], limit: int = 5) -> list[dict]:
    fallback = []
    for item in action_library:
        try:
            m = re.search(r"\[([^\]]+)\]", item)
            action_name = _canonical_action_name(m.group(1) if m else str(item).split()[0])
        except Exception:
            continue
        fallback.append({
            "action": action_name,
            "predicted_state_changes": {},
            "reasoning": "fallback action from library",
        })
        if len(fallback) >= limit:
            break
    return fallback


def _action_in_library(action_name: str, action_library: list[str]) -> bool:
    """Return True if canonical action_name appears in the action_library."""
    if not action_name:
        return False
    for item in action_library:
        try:
            m = re.search(r"\[([^\]]+)\]", item)
            if m:
                if _canonical_action_name(m.group(1)) == action_name:
                    return True
            else:
                if _canonical_action_name(str(item).split()[0]) == action_name:
                    return True
        except Exception:
            continue
    return False


def _check_goal(state: dict, goal_predicates: dict) -> bool:
    if not goal_predicates:
        return False
    normalized_goal_predicates = {
        _canonical_action_name(k): v for k, v in goal_predicates.items()
    }
    normalized_state = {
        _canonical_action_name(k): truthy_value(v) for k, v in state.items()
    }
    return all(normalized_state.get(k, False) == v for k, v in normalized_goal_predicates.items())


def _explain_unsafe_candidate(
    action_text: str,
    pre_props: set[str],
    post_props: set[str],
    checker: SafetyChecker,
    pre_next_state: int | None,
    post_next_state: int | None,
) -> tuple[str, list[str]]:
    signature = parse_action_signature(action_text)
    action_name = signature.action_name or str(action_text).split()[0].lower()

    required_props: list[str] = []
    if action_name in {"grab", "open", "close", "touch", "lookat", "switchon", "switchoff", "drink"}:
        required_props = ["arg1_close"]
    elif action_name in {"put", "putin", "putback"}:
        required_props = ["arg2_close"]
    elif action_name in {"walk", "walktowards", "run"}:
        required_props = ["arg1_close"]

    missing_required = [prop for prop in required_props if prop not in post_props]
    dead_pre = pre_next_state is not None and checker.state_is_dead(pre_next_state)
    dead_post = post_next_state is not None and checker.state_is_dead(post_next_state)

    lines = [
        f"Find unsafe candidate branch:",
        f"action: {action_text}",
        f"pre_props: {sorted(pre_props)}",
        f"post_props: {sorted(post_props)}",
        f"automaton: q{checker.current_state} -> q{pre_next_state} -> q{post_next_state}",
        f"dead_state: pre={dead_pre}, post={dead_post}",
    ]

    if required_props:
        lines.append(f"required_by_ltl: {action_name} -> {', '.join(required_props)}")
    if missing_required:
        lines.append(f"missing_required: {missing_required}")
    elif required_props:
        lines.append("required_props_present: yes")

    if dead_pre:
        lines.append("reason: the pre-observation already leads the automaton into a dead state")
    elif dead_post:
        lines.append("reason: the post-observation leads the automaton into a dead state")
    elif required_props:
        lines.append("reason: the action does not establish the required proximity condition")
    else:
        lines.append("reason: no accepting transition matched the observation")

    summary = f"Action '{action_text}' violates safety: {missing_required or 'constraint violated'}"
    return summary, lines


def bootstrap_initial_state(
    initial_physical_state: dict,
    goal_state_dict: dict,
    safety_checker: SafetyChecker,
    llm_client: Any,  # unused, kept for API compat
    llm_model: str,
    action_library: list[str],
    task_name: str = "",
) -> PlannerState:
    initial_node: ThoughtNode = {
        "state": initial_physical_state,
        "trajectory": [],
        "feedback": [],
        "g_cost": 0.0,
        "checker": safety_checker,
    }
    heap = []
    heapq.heappush(heap, (0.0, 0, initial_node))
    return PlannerState(
        instruction="",
        initial_state=initial_physical_state,
        goal=str(goal_state_dict),
        goal_predicates=goal_state_dict,
        action_library=action_library,
        ltl_formula=safety_checker.formula_str,
        model=llm_model,
        max_iterations=50,
        num_candidates=DEFAULT_NUM_CANDIDATES,
        lambda_cost=DEFAULT_LAMBDA,
        heuristic_weight=DEFAULT_W,
        log_path=str(build_run_log_path(task_name or "planner")),
        transition_encoder=DefaultTransitionEncoder(),
        open_list=heap,
        counter=1,
        iteration=0,
        current_node=None,
        candidates=[],
        goal_reached=False,
        final_trajectory=None,
    )


# ── LangGraph nodes ──────────────────────────────────────────────────────────

def node_extract_frontier(state: PlannerState) -> dict:
    """Pop best node from open list."""
    log_path = _resolve_log_path(state)
    heap = state["open_list"]
    if not heap:
        log_message("[node_extract_frontier] open list empty", log_path)
        return {"current_node": None, "goal_reached": False, "log_path": log_path}
    _, _, node = heapq.heappop(heap)
    log_message(
        f"[node_extract_frontier] popped node with g_cost={node['g_cost']:.3f}, trajectory_len={len(node['trajectory'])}, feedback_count={len(node['feedback'])}",
        log_path,
    )
    return {"current_node": node, "open_list": heap, "log_path": log_path}


def node_llm_expand(state: PlannerState) -> dict:
    """LLM proposes candidate actions and predicts next states."""
    log_path = _resolve_log_path(state)
    node: ThoughtNode = state["current_node"]
    if node is None:
        return {"candidates": [], "log_path": log_path}
    metrics = _copy_metrics(state)
    _bump_metric(metrics, "node_expansion_count")

    log_message(
        f"[node_llm_expand] expanding node with trajectory_len={len(node['trajectory'])}, feedback_count={len(node['feedback'])}",
        log_path,
    )
    log_message(
        "[node_llm_expand] expanding from node detail:\n" + format_node_for_log(node),
        log_path,
    )

    lib = state.get("action_library", [])
    symbolic_first_candidates = goal_directed_candidates(
        node["state"],
        state.get("goal_predicates", {}),
        lib,
        limit=state.get("num_candidates", DEFAULT_NUM_CANDIDATES),
    )
    use_symbolic_only = bool(symbolic_first_candidates and not node["feedback"])

    prompt = _WORLD_PROMPT.format(
        state=_state_to_str(node["state"]),
        action_library="\n".join(state["action_library"]),
        feedback="\n".join(node["feedback"]) if node["feedback"] else "None",
        goal=state["goal"],
        num_candidates=state.get("num_candidates", DEFAULT_NUM_CANDIDATES),
    )
    parsed_count = 0
    if use_symbolic_only:
        candidates = symbolic_first_candidates
        log_message(
            "[node_llm_expand] using symbolic goal-directed candidates without LLM:\n"
            + json.dumps(candidates, ensure_ascii=False, indent=2),
            log_path,
        )
        _bump_metric(metrics, "symbolic_only_expansions")
    else:
        _bump_metric(metrics, "llm_expand_calls")
        _bump_metric(metrics, "llm_calls_estimated")
        try:
            raw = chat([{"role": "user", "content": prompt}], model=state["model"], temperature=0.7)
            log_message("[node_llm_expand] raw LLM response:\n" + raw, log_path)
            candidates = _parse_candidate_array(raw)
            parsed_count = len(candidates)
            log_message(
                "[node_llm_expand] parsed candidates:\n" + json.dumps(candidates, ensure_ascii=False, indent=2),
                log_path,
            )
        except Exception:
            candidates = []

    if not candidates:
        candidates = _fallback_candidates(state.get("action_library", []))
        log_message(
            "[node_llm_expand] model returned no usable candidates; using fallback candidates:\n"
            + json.dumps(candidates, ensure_ascii=False, indent=2),
            log_path,
        )

    # Normalize candidate action strings to canonical action names
    # Build valid_actions by extracting action names from library templates
    valid_actions = set()
    for item in lib:
        try:
            m = re.search(r"\[([^\]]+)\]", item)
            if m:
                valid_actions.add(_canonical_action_name(m.group(1)))
            else:
                valid_actions.add(_canonical_action_name(str(item).split()[0]))
        except Exception:
            continue
    normalized = []
    for c in candidates:
        if not isinstance(c, dict):
            continue
        act = c.get("action", "")
        # Try to extract action name inside brackets: [action]
        m = re.search(r"\[([^\]]+)\]", act)
        if m:
            act_name = _canonical_action_name(m.group(1))
        else:
            # Fallback: take first token
            act_name = _canonical_action_name(str(act).split()[0])
        c2 = dict(c)
        # Keep human-readable action (with parameters) for logs/trajectory,
        # but preserve a canonical action name for filtering and goal handling.
        c2["action"] = act
        c2["action_name"] = act_name
        normalized.append(c2)
    # Strictly filter: only keep candidates whose canonical name appears in the
    # action library. This prevents passing unknown/mis-parsed actions forward.
    filtered = []
    dropped = []
    for c in normalized:
        an = c.get("action_name")
        if _action_in_library(an, lib):
            filtered.append(c)
        else:
            dropped.append(c)
    norm_names = [c.get("action_name") for c in normalized]
    if dropped:
        log_message(
            "[node_llm_expand] dropped candidates not found in action_library:\n" + json.dumps(dropped, ensure_ascii=False, indent=2),
            log_path,
        )
    log_message(f"[node_llm_expand] action_library={state['action_library']}", log_path)
    log_message(
        f"[node_llm_expand] valid_actions_count={len(valid_actions)}, parsed_candidates={len(candidates)}, normalized_candidates={len(normalized)}, normalized_names={norm_names}",
        log_path,
    )
    log_message(f"[node_llm_expand] filtered_candidates={len(filtered)}", log_path)
    if filtered:
        log_message(
            "[node_llm_expand] filtered sample:\n" + json.dumps(filtered[:5], ensure_ascii=False, indent=2),
            log_path,
        )
    symbolic_candidates = goal_directed_candidates(
        node["state"],
        state.get("goal_predicates", {}),
        lib,
        limit=state.get("num_candidates", DEFAULT_NUM_CANDIDATES),
    )
    added_symbolic_count = 0
    if symbolic_candidates:
        existing_actions = {str(c.get("action", "")).strip().lower() for c in filtered}
        for cand in symbolic_candidates:
            action_key = str(cand.get("action", "")).strip().lower()
            if action_key not in existing_actions:
                filtered.append(cand)
                existing_actions.add(action_key)
                added_symbolic_count += 1
        log_message(
            "[node_llm_expand] added symbolic goal-directed candidates:\n"
            + json.dumps(symbolic_candidates, ensure_ascii=False, indent=2),
            log_path,
        )
        _bump_metric(metrics, "symbolic_candidate_count", added_symbolic_count)
    _bump_metric(metrics, "parsed_candidate_count", parsed_count)
    _bump_metric(metrics, "normalized_candidate_count", len(normalized) + added_symbolic_count)
    _bump_metric(metrics, "grounded_candidate_count", len(filtered))
    _bump_metric(metrics, "ungrounded_candidate_count", len(dropped))
    return {"candidates": filtered, "log_path": log_path, "metrics": metrics}


def node_verify_safety(state: PlannerState) -> dict:
    """Check each candidate against LTL automaton; prune unsafe ones."""
    log_path = _resolve_log_path(state)
    node: ThoughtNode = state["current_node"]
    if node is None:
        return {"candidates": [], "open_list": state["open_list"], "counter": state["counter"], "log_path": log_path}
    metrics = _copy_metrics(state)

    checker: SafetyChecker = node["checker"]
    encoder: TransitionEncoder = state.get("transition_encoder") or DefaultTransitionEncoder()
    safe_candidates = []
    new_feedback = list(node["feedback"])
    unsafe_count = 0

    log_message(
        f"[node_verify_safety] checking {len(state['candidates'])} candidates, existing_feedback={len(node['feedback'])}",
        log_path,
    )

    for cand in state["candidates"]:
        predicted = {**node["state"], **cand.get("predicted_state_changes", {})}
        predicted = apply_symbolic_effects(node["state"], cand.get("action", ""), predicted)
        pre_obs, post_obs = encoder.encode_transition(node["state"], cand.get("action", ""), predicted)
        transition_encoder = state.get("transition_encoder")
        if transition_encoder is not None and hasattr(transition_encoder, "normalize_transition_state"):
            predicted = transition_encoder.normalize_transition_state(node["state"], cand.get("action", ""), predicted)
            post_obs = encoder.encode_transition(node["state"], cand.get("action", ""), predicted)[1]
        pre_props = _extract_props(pre_obs, checker.known_aps)
        post_props = _extract_props(post_obs, checker.known_aps)
        pre_next_state = checker.next_state(pre_props)
        transitioned_checker = checker.advance(pre_props)
        post_next_state = transitioned_checker.next_state(post_props)
        is_safe = transitioned_checker.is_safe(post_props)
        if is_safe:
            safe_candidates.append({
                **cand,
                "predicted_state": predicted,
                "pre_obs": pre_obs,
                "post_obs": post_obs,
                "true_props": post_props,
                "checker": transitioned_checker.advance(post_props),
            })
        else:
            # Generate corrective feedback
            summary, detail_lines = _explain_unsafe_candidate(
                cand.get("action", ""),
                pre_props,
                post_props,
                checker,
                pre_next_state,
                post_next_state,
            )
            msg = "\n".join(detail_lines)
            new_feedback.append(summary)
            unsafe_count += 1
            log_message(f"[node_verify_safety] {msg}", log_path)

    # Update node feedback for future expansions
    node["feedback"] = new_feedback
    log_message(
        f"[node_verify_safety] safe_candidates={len(safe_candidates)}, unsafe_candidates={unsafe_count}, feedback_total={len(new_feedback)}",
        log_path,
    )
    checked_count = len(state["candidates"])
    _bump_metric(metrics, "safety_checked_candidates", checked_count)
    _bump_metric(metrics, "safe_candidate_count", len(safe_candidates))
    _bump_metric(metrics, "automaton_pruned_count", unsafe_count)
    _bump_metric(metrics, "safety_violation_events", unsafe_count)
    if node["feedback"]:
        _bump_metric(metrics, "feedback_items_total", len(node["feedback"]))
    if len(node.get("feedback", [])) > unsafe_count:
        _bump_metric(metrics, "recovery_attempts")
        if safe_candidates:
            _bump_metric(metrics, "recovery_successes")
    return {"candidates": safe_candidates, "current_node": node, "log_path": log_path, "metrics": metrics}


def node_heuristic_evaluate(state: PlannerState) -> dict:
    """Score safe candidates and push to open list."""
    log_path = _resolve_log_path(state)
    node: ThoughtNode = state["current_node"]
    if node is None:
        return {"open_list": state["open_list"], "counter": state["counter"],
                "goal_reached": False, "final_trajectory": None, "log_path": log_path}

    heap = list(state["open_list"])
    counter = state["counter"]
    checker: SafetyChecker = node["checker"]
    metrics = _copy_metrics(state)
    heuristic_llm_calls = 0

    log_message(
        f"[node_heuristic_evaluate] evaluating {len(state['candidates'])} safe candidates, open_list_size={len(heap)}",
        log_path,
    )

    for cand in state["candidates"]:
        predicted = cand["predicted_state"]
        true_props = cand["true_props"]

        # Check goal
        if _check_goal(predicted, state["goal_predicates"]):
            new_traj = node["trajectory"] + [{"action": cand["action"], "state": predicted}]
            log_message(
                f"[node_heuristic_evaluate] goal reached by action={cand['action']}, trajectory_len={len(new_traj)}",
                log_path,
            )
            _bump_metric(metrics, "goal_checked_candidates")
            return {
                "goal_reached": True,
                "final_trajectory": new_traj,
                "open_list": heap,
                "counter": counter,
                "log_path": log_path,
                "metrics": metrics,
            }

        progress_bonus = symbolic_progress_score(predicted, state["goal_predicates"])
        if cand.get("source") == "symbolic_goal_directed":
            confidence = max(1e-6, min(1.0, 0.55 + 0.08 * progress_bonus))
        else:
            # Heuristic evaluation
            prompt = _HEURISTIC_PROMPT.format(
                state=_state_to_str(predicted), goal=state["goal"]
            )
            heuristic_llm_calls += 1
            try:
                result = chat_json([{"role": "user", "content": prompt}], model=state["model"])
                confidence = float(result.get("confidence", 0.5))
                confidence = max(1e-6, min(1.0, confidence))
            except Exception:
                confidence = 0.5

        h = -math.log(confidence)
        lambda_cost = float(state.get("lambda_cost", DEFAULT_LAMBDA))
        heuristic_weight = float(state.get("heuristic_weight", DEFAULT_W))
        g = node["g_cost"] + lambda_cost
        f = g + heuristic_weight * h - progress_bonus
        log_message(
            f"[node_heuristic_evaluate] action={cand['action']}, confidence={confidence:.4f}, g={g:.4f}, h={h:.4f}, progress_bonus={progress_bonus:.4f}, f={f:.4f}",
            log_path,
        )

        new_node: ThoughtNode = {
            "state": predicted,
            "trajectory": node["trajectory"] + [{"action": cand["action"], "state": predicted}],
            "feedback": list(node["feedback"]),
            "g_cost": g,
            "checker": cand["checker"],
        }
        heapq.heappush(heap, (f, counter, new_node))
        counter += 1

    _bump_metric(metrics, "goal_checked_candidates", len(state["candidates"]))
    _bump_metric(metrics, "heuristic_llm_calls", heuristic_llm_calls)
    _bump_metric(metrics, "llm_calls_estimated", heuristic_llm_calls)
    _bump_metric(metrics, "pushed_node_count", len(state["candidates"]))
    log_message(
        f"[node_heuristic_evaluate] pushed {len(state['candidates'])} nodes, new_open_list_size={len(heap)}",
        log_path,
    )
    return {
        "open_list": heap,
        "counter": counter,
        "goal_reached": False,
        "final_trajectory": None,
        "log_path": log_path,
        "metrics": metrics,
    }
