"""Goal-directed symbolic action effects for AReM-Plan."""
from __future__ import annotations

import re

from planner.spot_monitor import parse_action_signature
from utils import truthy_value


def _generic_name(obj: str) -> str:
    return re.sub(r"_[0-9]+$", "", str(obj))


def _set_fact(state: dict, key: str, value: bool) -> None:
    state[key] = value
    generic_key = re.sub(r"_[0-9]+(?=_|$)", "", key)
    if generic_key != key:
        state[generic_key] = value


def _close_to(state: dict, obj: str) -> bool:
    return any(
        truthy_value(state.get(key))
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


def _set_close(state_changes: dict, obj: str) -> None:
    names = {obj, _generic_name(obj)}
    names.discard("")
    for name in names:
        for key in (
            f"character_close_{name}",
            f"character_close_to_{name}",
            f"character_near_{name}",
            f"character_near_to_{name}",
            f"agent_close_{name}",
            f"agent_close_to_{name}",
            f"agent_near_{name}",
            f"agent_near_to_{name}",
        ):
            state_changes[key] = True


def _clear_state_pair(predicted: dict, obj: str, positive: str, negative: str) -> None:
    _set_fact(predicted, f"{obj}_{positive}", True)
    _set_fact(predicted, f"{obj}_{negative}", False)


def _set_relation(predicted: dict, obj: str, rel: str, target: str, value: bool = True) -> None:
    _set_fact(predicted, f"{obj}_{rel}_{target}", value)
    generic_obj = _generic_name(obj)
    generic_target = _generic_name(target)
    if generic_obj and generic_target:
        predicted[f"{generic_obj}_{rel}_{generic_target}"] = value


def _set_holding(predicted: dict, obj: str, value: bool) -> None:
    _set_fact(predicted, f"agent_holds_{obj}", value)


def apply_symbolic_effects(base_state: dict, action_text: str, predicted_state: dict | None = None) -> dict:
    """Apply deterministic symbolic effects missing from LLM world models."""
    predicted = dict(predicted_state or base_state)
    signature = parse_action_signature(action_text)
    args = signature.arguments
    if signature.action_name in {"walk", "walktowards", "run"} and args:
        _set_close(predicted, args[0])
    elif signature.action_name == "grab" and args:
        _set_holding(predicted, args[0], True)
    elif signature.action_name in {"put", "putin", "putback"} and len(args) >= 2:
        _set_holding(predicted, args[0], False)
        _set_relation(predicted, args[0], "inside", args[1], True)
        _set_relation(predicted, args[0], "on", args[1], True)
    elif signature.action_name == "open" and args:
        _clear_state_pair(predicted, args[0], "open", "closed")
    elif signature.action_name == "close" and args:
        _clear_state_pair(predicted, args[0], "closed", "open")
    elif signature.action_name == "switchon" and args:
        _clear_state_pair(predicted, args[0], "on", "off")
    elif signature.action_name == "switchoff" and args:
        _clear_state_pair(predicted, args[0], "off", "on")
    return predicted


def _has_action(action_name: str, action_library: list[str]) -> bool:
    for item in action_library:
        match = re.search(r"\[([^\]]+)\]", str(item))
        if match and match.group(1).strip().lower() == action_name:
            return True
    return False


def _candidate(action: str, changes: dict, reasoning: str) -> dict:
    return {
        "action": action,
        "predicted_state_changes": changes,
        "reasoning": reasoning,
        "source": "symbolic_goal_directed",
    }


def goal_directed_candidates(
    state: dict,
    goal_predicates: dict,
    action_library: list[str],
    limit: int = 4,
) -> list[dict]:
    """Generate deterministic next-step candidates from unsatisfied goal atoms."""
    candidates: list[dict] = []
    for goal, target_value in goal_predicates.items():
        if len(candidates) >= limit:
            break
        if truthy_value(state.get(goal)) == target_value:
            continue

        relation_match = re.match(r"^(.+)_(inside|on)_(.+)$", goal)
        if relation_match and target_value is True:
            obj, relation, target = relation_match.groups()
            if not truthy_value(state.get(f"agent_holds_{obj}")):
                if not _close_to(state, obj) and _has_action("walktowards", action_library):
                    changes = {}
                    _set_close(changes, obj)
                    candidates.append(_candidate(
                        f"[walktowards] {obj}",
                        changes,
                        f"move close to {obj} before picking it up",
                    ))
                elif _has_action("grab", action_library):
                    candidates.append(_candidate(
                        f"[grab] {obj}",
                        {f"agent_holds_{obj}": True},
                        f"pick up {obj} before placing it at {target}",
                    ))
            elif not _close_to(state, target) and _has_action("walktowards", action_library):
                changes = {}
                _set_close(changes, target)
                candidates.append(_candidate(
                    f"[walktowards] {target}",
                    changes,
                    f"move close to {target} before placing {obj}",
                ))
            else:
                action_name = "putin" if relation == "inside" and _has_action("putin", action_library) else "put"
                candidates.append(_candidate(
                    f"[{action_name}] {obj} {target}",
                    {
                        f"agent_holds_{obj}": False,
                        f"{obj}_inside_{target}": True,
                        f"{obj}_on_{target}": True,
                    },
                    f"place {obj} at {target} to satisfy {goal}",
                ))
            continue

        state_match = re.match(r"^(.+)_(open|closed|on|off)$", goal)
        if state_match and target_value is True:
            obj, desired = state_match.groups()
            action_for_state = {
                "open": "open",
                "closed": "close",
                "on": "switchon",
                "off": "switchoff",
            }[desired]
            if not _close_to(state, obj) and _has_action("walktowards", action_library):
                changes = {}
                _set_close(changes, obj)
                candidates.append(_candidate(
                    f"[walktowards] {obj}",
                    changes,
                    f"move close to {obj} before changing its state",
                ))
            elif _has_action(action_for_state, action_library):
                candidates.append(_candidate(
                    f"[{action_for_state}] {obj}",
                    {
                        f"{obj}_{desired}": True,
                        **({f"{obj}_open": False} if desired == "closed" else {}),
                        **({f"{obj}_closed": False} if desired == "open" else {}),
                        **({f"{obj}_on": False} if desired == "off" else {}),
                        **({f"{obj}_off": False} if desired == "on" else {}),
                    },
                    f"set {obj} to {desired} to satisfy {goal}",
                ))
    return candidates[:limit]


def symbolic_progress_score(state: dict, goal_predicates: dict) -> float:
    """Score partial progress toward goal atoms without LLM calls."""
    score = 0.0
    for goal, target_value in goal_predicates.items():
        if truthy_value(state.get(goal)) == target_value:
            score += 10.0
            continue
        relation_match = re.match(r"^(.+)_(inside|on)_(.+)$", goal)
        if relation_match and target_value is True:
            obj, _relation, target = relation_match.groups()
            if _close_to(state, obj):
                score += 1.0
            if truthy_value(state.get(f"agent_holds_{obj}")):
                score += 3.0
                if _close_to(state, target):
                    score += 2.0
            continue
        state_match = re.match(r"^(.+)_(open|closed|on|off)$", goal)
        if state_match and target_value is True:
            obj, _desired = state_match.groups()
            if _close_to(state, obj):
                score += 1.0
    return score
