"""Shared utilities for logging and run metadata."""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path


def sanitize_task_name(text: str) -> str:
    text = re.sub(r"[^0-9a-zA-Z]+", "_", str(text).strip().lower())
    text = re.sub(r"_+", "_", text).strip("_")
    return text or "task"


def build_run_log_path(task_name: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = Path(__file__).resolve().parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / f"{sanitize_task_name(task_name)}_{timestamp}.log"


def append_run_log(log_path: Path, message: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(message)
        if not message.endswith("\n"):
            handle.write("\n")


def log_message(message: str, log_path: str | None = None) -> None:
    print(message, file=sys.stderr)
    if not log_path:
        return
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(message)
        if not message.endswith("\n"):
            handle.write("\n")


def log_section(log_path: Path, title: str, payload) -> None:
    append_run_log(log_path, f"[{title}]")
    append_run_log(log_path, json.dumps(payload, indent=2, ensure_ascii=False) if not isinstance(payload, str) else payload)


def format_node_for_log(node) -> str:
    payload = {
        "state": {k: v for k, v in node.get("state", {}).items() if not str(k).startswith("_")},
        "trajectory": node.get("trajectory", []),
        "feedback": node.get("feedback", []),
        "g_cost": node.get("g_cost"),
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


_SYMBOLIC_ATOM_RE = re.compile(
    r"\b(INSIDE|ON|STATE_OFF|STATE_ON|STATE_CLOSED|STATE_OPEN|HOLDING|HOLDS|HOLDS_RH|HOLDS_LH)\s*\(([^()]*)\)",
    re.IGNORECASE,
)
_SYMBOLIC_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_RESERVED_SYMBOLS = {
    "inside",
    "on",
    "state",
    "off",
    "open",
    "closed",
    "on",
    "holds",
    "holding",
    "and",
    "or",
    "not",
    "true",
    "false",
    "g",
    "f",
    "x",
    "u",
}


def normalize_symbolic_name(text: str) -> str:
    text = str(text).strip().lower()
    text = re.sub(r"[^0-9a-zA-Z_]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text


def _strip_scene_object_id(token: str) -> str:
    return normalize_symbolic_name(token)


def _compact_symbol(text: str) -> str:
    return re.sub(r"[^0-9a-zA-Z]+", "", str(text).lower())


def truthy_value(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if value is None:
        return False
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"", "0", "false", "none", "null", "off"}:
            return False
        if lowered in {"1", "true", "yes", "on"}:
            return True
    return bool(value)


def extract_symbolic_tokens(*texts: str) -> set[str]:
    tokens: set[str] = set()
    for text in texts:
        if not text:
            continue
        text = str(text)
        for atom in _SYMBOLIC_ATOM_RE.finditer(text):
            for raw_arg in atom.group(2).split(","):
                token = _strip_scene_object_id(raw_arg)
                if not token or token.isdigit() or token in _RESERVED_SYMBOLS:
                    continue
                tokens.add(token)
                if "_" in token:
                    tokens.update(part for part in token.split("_") if part and part not in _RESERVED_SYMBOLS)
        for raw_token in _SYMBOLIC_TOKEN_RE.findall(text):
            token = _strip_scene_object_id(raw_token)
            if not token or token.isdigit() or token in _RESERVED_SYMBOLS:
                continue
            tokens.add(token)
            if "_" in token:
                tokens.update(part for part in token.split("_") if part and part not in _RESERVED_SYMBOLS)
    return {token for token in tokens if token and token not in _RESERVED_SYMBOLS and not token.isdigit()}


def goal_condition_to_predicates(goal_condition: str) -> dict[str, bool]:
    predicates: dict[str, bool] = {}
    if not goal_condition:
        return predicates
    for atom in _SYMBOLIC_ATOM_RE.finditer(goal_condition):
        operator = atom.group(1).upper()
        args = [_strip_scene_object_id(part.strip()) for part in atom.group(2).split(",") if part.strip()]
        if operator in {"STATE_OFF", "STATE_ON", "STATE_CLOSED", "STATE_OPEN"}:
            if args:
                predicates[f"{args[0]}_{operator.split('_', 1)[1].lower()}"] = True
        elif operator in {"INSIDE", "ON"}:
            if len(args) >= 2:
                predicates[f"{args[0]}_{operator.lower()}_{args[1]}"] = True
        elif operator in {"HOLDING", "HOLDS", "HOLDS_RH", "HOLDS_LH"}:
            if len(args) >= 2 and args[0] in {"agent", "character"}:
                predicates[f"agent_holds_{args[1]}"] = True
            elif args:
                predicates[f"agent_holds_{args[0]}"] = True
    return predicates


def symbolic_formula_to_flat_ltl(formula: str) -> str:
    if not formula:
        return formula

    def replace_atom(match: re.Match) -> str:
        operator = match.group(1).upper()
        args = [_strip_scene_object_id(part.strip()) for part in match.group(2).split(",") if part.strip()]
        if operator in {"STATE_OFF", "STATE_ON", "STATE_CLOSED", "STATE_OPEN"}:
            if args:
                return f"{args[0]}_{operator.split('_', 1)[1].lower()}"
        if operator in {"INSIDE", "ON"}:
            if len(args) >= 2:
                return f"{args[0]}_{operator.lower()}_{args[1]}"
        if operator in {"HOLDING", "HOLDS", "HOLDS_RH", "HOLDS_LH"}:
            if len(args) >= 2 and args[0] in {"agent", "character"}:
                return f"agent_holds_{args[1]}"
            if args:
                return f"agent_holds_{args[0]}"
        return match.group(0)

    flat = _SYMBOLIC_ATOM_RE.sub(replace_atom, formula)
    flat = re.sub(r"\bSTATE_OFF\b", "", flat)
    flat = re.sub(r"\bSTATE_ON\b", "", flat)
    flat = re.sub(r"\bSTATE_CLOSED\b", "", flat)
    flat = re.sub(r"\bSTATE_OPEN\b", "", flat)
    return flat


def project_state_by_focus(
    state: dict,
    *focus_texts: str,
    keep_prefixes: tuple[str, ...] = ("agent_", "character_close_", "character_near_"),
) -> dict:
    focus_tokens = extract_symbolic_tokens(*focus_texts)
    if not focus_tokens:
        return dict(state)

    compact_tokens = [_compact_symbol(token) for token in focus_tokens if token]
    projected: dict = {}
    for key, value in state.items():
        key_str = str(key)
        if keep_prefixes and any(key_str.startswith(prefix) for prefix in keep_prefixes):
            projected[key] = value
            continue

        compact_key = _compact_symbol(key_str)
        if any(token and (token in compact_key or compact_key in token) for token in compact_tokens):
            projected[key] = value

    return projected or dict(state)


def scene_objects_to_graph(scene_objects: list[dict]) -> dict:
    """Convert the filtered scene-object representation to a graph."""
    nodes = []
    edges = []
    for obj in scene_objects:
        nodes.append(
            {
                "id": obj.get("id"),
                "class_name": obj.get("class_name", ""),
                "category": obj.get("category", "Object"),
                "states": obj.get("states", []),
                "properties": obj.get("properties", []),
            }
        )
        for relation in obj.get("relations", []):
            if not isinstance(relation, list) or len(relation) < 3:
                continue
            relation_type, _target_class, target_id = relation[:3]
            edges.append(
                {
                    "from_id": obj.get("id"),
                    "to_id": target_id,
                    "relation_type": relation_type,
                }
            )
    return {"nodes": nodes, "edges": edges}


def _build_scene_object_id_lookup(scene_graph: dict) -> dict[str, tuple[str, str]]:
    lookup: dict[str, tuple[str, str]] = {}
    for node in scene_graph.get("nodes", []):
        if not isinstance(node, dict):
            continue
        name = normalize_symbolic_name(node.get("class_name", ""))
        if not name:
            continue
        node_id = node.get("id")
        if node_id is None:
            continue
        node_id = str(node_id)
        lookup.setdefault(name, (name, node_id))
        lookup[f"{name}_{node_id}"] = (name, node_id)
    return lookup


def ground_virtualhome_plan(plan: list[str], scene_graph: dict | None) -> list[str]:
    """Ground a symbolic VirtualHome plan against the first matching object ids."""
    if not plan:
        return []
    if not scene_graph:
        return [str(action) for action in plan]

    from planner.spot_monitor import parse_action_signature

    object_id_lookup = _build_scene_object_id_lookup(scene_graph)
    grounded_plan: list[str] = []
    for action_text in plan:
        signature = parse_action_signature(action_text)
        if not signature.action_name:
            grounded_plan.append(str(action_text))
            continue
        if not signature.arguments:
            grounded_plan.append(f"[{signature.action_name}]")
            continue

        grounded_arguments: list[tuple[str, str]] = []
        for argument in signature.arguments:
            grounded = object_id_lookup.get(normalize_symbolic_name(argument))
            if grounded is None:
                grounded_arguments = []
                break
            grounded_arguments.append(grounded)

        if not grounded_arguments:
            grounded_plan.append(str(action_text))
            continue

        rendered_arguments = " ".join(
            f"<{argument}> ({object_id})" for argument, object_id in grounded_arguments
        )
        grounded_plan.append(f"[{signature.action_name}] {rendered_arguments}")

    return grounded_plan
