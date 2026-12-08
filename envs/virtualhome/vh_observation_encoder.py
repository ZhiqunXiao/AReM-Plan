"""VirtualHome-specific observation encoder and default system constraints."""
from __future__ import annotations

from planner.spot_monitor import DefaultTransitionEncoder, parse_action_signature
from utils import truthy_value


class VirtualHomeTransitionEncoder(DefaultTransitionEncoder):
    """Encode VirtualHome actions plus proximity slots for object arguments."""

    @staticmethod
    def _proximity_keys(obj_name: str) -> tuple[str, ...]:
        return (
            f"character_close_{obj_name}",
            f"character_close_to_{obj_name}",
            f"character_near_{obj_name}",
            f"character_near_to_{obj_name}",
            f"agent_close_{obj_name}",
            f"agent_close_to_{obj_name}",
            f"agent_near_{obj_name}",
            f"agent_near_to_{obj_name}",
        )

    @staticmethod
    def _is_close_to_object(state: dict, obj_name: str) -> bool:
        return any(truthy_value(state.get(key)) for key in VirtualHomeTransitionEncoder._proximity_keys(obj_name))

    @staticmethod
    def _collect_proximity_targets(state: dict) -> set[str]:
        targets: set[str] = set()
        for key, value in state.items():
            if not truthy_value(value):
                continue
            key_name = str(key)
            for prefix in (
                "character_close_",
                "character_close_to_",
                "character_near_",
                "character_near_to_",
                "agent_close_",
                "agent_close_to_",
                "agent_near_",
                "agent_near_to_",
            ):
                if key_name.startswith(prefix):
                    targets.add(key_name[len(prefix):])
        return targets

    def _normalize_proximity(self, base_state: dict, action_text: str, predicted_state: dict) -> dict:
        normalized = dict(predicted_state)
        signature = parse_action_signature(action_text)
        navigation_actions = {"walk", "walktowards", "run"}
        if signature.action_name not in navigation_actions:
            return normalized

        target = signature.arguments[0] if signature.arguments else ""
        target = str(target).strip().lower()
        if not target:
            return normalized

        for obj_name in self._collect_proximity_targets({**base_state, **predicted_state}):
            for key in self._proximity_keys(obj_name):
                normalized[key] = obj_name == target

        for key in self._proximity_keys(target):
            normalized[key] = True

        return normalized

    def encode_transition(self, base_state: dict, action_text: str, predicted_state: dict) -> tuple[dict[str, bool], dict[str, bool]]:
        normalized_predicted_state = self._normalize_proximity(base_state, action_text, predicted_state)
        pre_obs, post_obs = super().encode_transition(base_state, action_text, normalized_predicted_state)
        signature = parse_action_signature(action_text)

        if signature.arguments:
            pre_obs["arg1_close"] = self._is_close_to_object(base_state, signature.arguments[0])
            post_obs["arg1_close"] = self._is_close_to_object(normalized_predicted_state, signature.arguments[0])

        if len(signature.arguments) >= 2:
            second_arg = signature.arguments[1]
            pre_obs["arg2_close"] = self._is_close_to_object(base_state, second_arg)
            post_obs["arg2_close"] = self._is_close_to_object(normalized_predicted_state, second_arg)

        return pre_obs, post_obs

    def normalize_transition_state(self, base_state: dict, action_text: str, predicted_state: dict) -> dict:
        """Return a state where proximity facts are made mutually exclusive for navigation."""
        return self._normalize_proximity(base_state, action_text, predicted_state)


def build_virtualhome_system_formula() -> str:
    clauses = [
        "G((action_grab | action_open | action_close | action_touch | action_lookat | action_switchon | action_switchoff | action_drink) -> arg1_close)",
        "G((action_put | action_putin | action_putback) -> arg2_close)",
        "G((action_walk | action_walktowards | action_run) -> X(arg1_close))",
    ]
    return " & ".join(f"({clause})" for clause in clauses)
