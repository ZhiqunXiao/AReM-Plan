"""Generic Spot-facing constraint monitoring utilities."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from utils import truthy_value


@dataclass(frozen=True)
class ActionSignature:
    action_name: str
    arguments: tuple[str, ...]


def canonical_action_name(name: str) -> str:
    return str(name).strip().lower()


def canonical_argument_name(name: str) -> str:
    text = canonical_action_name(name)
    text = text.strip("<>[](){}.,;:")
    text = re.sub(r"\s+", "_", text)
    text = re.sub(r"(?:_to){2,}", "_to", text)
    text = re.sub(r"^(?:to_)+", "", text)
    text = re.sub(r"_(?:inside|on|in|near|close)(?:_to)?_.*$", "", text)
    text = re.sub(r"__+", "_", text)
    return text.strip("_")


def parse_action_signature(action_text: str) -> ActionSignature:
    """Parse an action string into a canonical action name and object arguments."""
    raw_text = str(action_text or "").strip()
    if not raw_text:
        return ActionSignature(action_name="", arguments=())

    bracket_match = re.search(r"\[([^\]]+)\]", raw_text)
    if bracket_match:
        action_name = canonical_action_name(bracket_match.group(1))
    else:
        action_name = canonical_action_name(raw_text.split()[0])

    arguments: list[str] = []
    for match in re.finditer(r"<([^>]+)>\s*\(([^)]+)\)|\b([A-Za-z][A-Za-z0-9_]*)\b\s*\(([^)]+)\)", raw_text):
        obj_name = match.group(1) or match.group(3)
        if obj_name:
            arguments.append(canonical_argument_name(obj_name))

    if not arguments:
        tokens = raw_text.split()
        if len(tokens) > 1:
            for token in tokens[1:]:
                cleaned = canonical_argument_name(token)
                if cleaned:
                    arguments.append(cleaned)

    return ActionSignature(action_name=action_name, arguments=tuple(arguments))


def state_atoms(state: dict) -> dict[str, bool]:
    # Build initial truthy map
    raw = {str(key): truthy_value(value) for key, value in state.items()}
    # Canonicalize predicate names and merge variants (e.g. character_/agent_, near/close, duplicate 'to')
    def _canonical_key(k: str) -> str:
        # collapse repeated '_to' sequences
        k = re.sub(r'(?:_to){2,}', '_to', k)
        # normalize separators and lowercase
        k = k.strip().lower()
        # map character_* -> agent_* (they refer to the same actor in this project)
        k = re.sub(r'^character_', 'agent_', k)
        # unify near/near_to/close/close_to -> close
        k = re.sub(r'_(near_to|near|close_to)_', '_close_', k)
        # also remove leftover '_to_' occurrences (prefer 'agent_close_obj')
        k = k.replace('_to_', '_')
        # trim accidental repeated underscores
        k = re.sub(r'__+', '_', k)
        return k

    canonical: dict[str, bool] = {}
    for k, v in raw.items():
        if not isinstance(k, str):
            k = str(k)
        canon = _canonical_key(k)
        # merge by OR: if any variant is True, canonical is True
        canonical[canon] = canonical.get(canon, False) or bool(v)

    return canonical


class TransitionEncoder(Protocol):
    def encode_transition(self, base_state: dict, action_text: str, predicted_state: dict) -> tuple[dict[str, bool], dict[str, bool]]:
        ...


class DefaultTransitionEncoder:
    """Generic encoder that exposes state atoms and an action event atom."""

    def encode_transition(self, base_state: dict, action_text: str, predicted_state: dict) -> tuple[dict[str, bool], dict[str, bool]]:
        signature = parse_action_signature(action_text)
        pre_obs = state_atoms(base_state)
        post_obs = state_atoms(predicted_state)
        if signature.action_name:
            pre_obs[f"action_{signature.action_name}"] = True
        if signature.action_name in {"walk", "walktowards", "run"} and signature.arguments:
            post_obs["arg1_close"] = True
            if len(signature.arguments) >= 2:
                post_obs["arg2_close"] = True
        return pre_obs, post_obs


def compose_ltl_formula(*formulas: str) -> str:
    clauses = [f"({formula})" for formula in formulas if formula]
    if not clauses:
        return ""
    if len(clauses) == 1:
        return clauses[0]
    return " & ".join(clauses)
