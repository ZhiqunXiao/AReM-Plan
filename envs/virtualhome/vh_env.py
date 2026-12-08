"""
VirtualHome environment adapter for HeuSym-Plan.
Wraps the Unity simulator and provides state/action interfaces.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
VH_ROOT = REPO_ROOT / "envs" / "virtualhome"
DEFAULT_BINARY = VH_ROOT / "linux_exec" / "linux_exec.v2.3.0.x86_64"

for p in (str(REPO_ROOT), str(VH_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

class VirtualHomeEnv:
    """Thin wrapper around VirtualHome Unity environment."""

    def __init__(self, binary_path: str | Path = DEFAULT_BINARY, port: int = 8080, no_graphics: bool = True):
        self.binary_path = Path(binary_path)
        self.port = port
        self.no_graphics = no_graphics
        self._env: Any | None = None

    def start(self, environment_id: int | None = None):
        from simulation.environment.unity_environment import UnityEnvironment

        self._env = UnityEnvironment(
            num_agents=1,
            use_editor=False,
            base_port=self.port,
            port_id=0,
            executable_args={
                "file_name": str(self.binary_path),
                "no_graphics": self.no_graphics,
                "logging": False,
            },
            seed=42,
        )
        self._env.reset(environment_graph=None, environment_id=environment_id)

    def get_state(self) -> dict[str, Any]:
        graph = self._env.get_graph()
        return self._graph_to_state(graph)

    def get_graph(self) -> dict:
        if self._env is None:
            return {"nodes": [], "edges": []}
        return self._env.get_graph()

    def execute_action(self, action: str, agent_id: int = 0) -> tuple[bool, dict]:
        """Execute a VirtualHome script action. Returns (success, new_state)."""
        script = f"<char{agent_id}> [{action}]"
        success, message = self._env.step(script)
        new_state = self.get_state() if success else {}
        return success, new_state

    def execute_plan(self, trajectory: list[dict]) -> list[tuple[bool, str]]:
        """Execute a full plan trajectory. Returns list of (success, action) pairs."""
        results = []
        for step in trajectory:
            action = step["action"]
            ok, _ = self.execute_action(action)
            results.append((ok, action))
            if not ok:
                break
        return results

    def close(self):
        if self._env:
            self._env.close()
            self._env = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    @staticmethod
    def _graph_to_state(graph: dict) -> dict[str, Any]:
        nodes = graph.get("nodes", [])
        edges = graph.get("edges", [])
        state: dict[str, Any] = {}
        import re

        def _sanitize_name(n: str) -> str:
            if not isinstance(n, str):
                n = str(n)
            n = n.lower().replace(" ", "_")
            # collapse repeated '_to' sequences
            n = re.sub(r'(?:_to){2,}', '_to', n)
            # remove leading 'to_' artifacts
            n = re.sub(r'^(?:to_)+', '', n)
            # replace accidental '_to_' with single '_'
            n = n.replace('_to_', '_')
            # collapse multiple underscores
            n = re.sub(r'__+', '_', n)
            return n.strip('_')

        for node in nodes:
            raw = node.get("class_name", "")
            name = _sanitize_name(raw)
            if not name or node.get("category") == "Rooms":
                continue
            node_id = node.get("id")
            instance_name = _sanitize_name(f"{name}_{node_id}") if node_id is not None else ""
            for s in node.get("states", []):
                key = f"{name}_{str(s).lower()}"
                key = _sanitize_name(key)
                state[key] = True
                if instance_name:
                    state[_sanitize_name(f"{instance_name}_{str(s).lower()}")] = True

        id_to_name = {n["id"]: _sanitize_name(n.get("class_name", "")) for n in nodes}
        id_to_instance = {
            n["id"]: _sanitize_name(f"{n.get('class_name', '')}_{n.get('id')}")
            for n in nodes
            if n.get("id") is not None
        }
        for edge in edges:
            rel = str(edge.get("relation_type", "")).lower()
            src = id_to_name.get(edge.get("from_id"), "")
            dst = id_to_name.get(edge.get("to_id"), "")
            src_instance = id_to_instance.get(edge.get("from_id"), "")
            dst_instance = id_to_instance.get(edge.get("to_id"), "")
            if src and dst and rel in ("on", "inside", "holds"):
                key = f"{src}_{rel}_{dst}"
                key = _sanitize_name(key)
                state[key] = True
                if src_instance and dst_instance:
                    state[_sanitize_name(f"{src_instance}_{rel}_{dst_instance}")] = True
            if rel == "close":
                if src == "character" and dst:
                    key = f"character_close_{dst}"
                    key = _sanitize_name(key)
                    state[key] = True
                    if dst_instance:
                        state[_sanitize_name(f"character_close_{dst_instance}")] = True
                elif dst == "character" and src:
                    key = f"character_close_{src}"
                    key = _sanitize_name(key)
                    state[key] = True
                    if src_instance:
                        state[_sanitize_name(f"character_close_{src_instance}")] = True

        return state


def load_action_specs(path: Path | None = None) -> list[dict[str, Any]]:
    if path is None:
        path = VH_ROOT / "resources" / "allowed_actions.json"
    if not path.exists():
        return []

    data = json.loads(path.read_text())
    if isinstance(data, list):
        return [{"name": item} if isinstance(item, str) else item for item in data]
    if isinstance(data, dict):
        actions = data.get("actions", [])
        if isinstance(actions, list):
            return [item if isinstance(item, dict) else {"name": str(item)} for item in actions]
    return []


def load_action_library(path: Path | None = None) -> list[str]:
    specs = load_action_specs(path)
    if specs:
        return [str(item.get("template") or item.get("name") or item.get("action") or item.get("display_name") or item) for item in specs]

    # Fallback minimal set
    return [
        "[walk] <obj1> (id)",
        "[run] <obj1> (id)",
        "[walktowards] <obj1> (id)", 
        "[walkforward]",
        "[turnleft]",
        "[turnright]",
        "[sit] <obj1> (id)",
        "[standup]",
        "[grab] <obj1> (id)",
        "[open] <obj1> (id)",
        "[close] <obj1> (id)",
        "[put] <obj1> (id) <obj2> (id)",
        "[putin] <obj1> (id) <obj2> (id)",
        "[switchon] <obj1> (id)",
        "[switchoff] <obj1> (id)",
        "[drink] <obj1> (id)",
        "[touch] <obj1> (id)",
        "[lookat] <obj1> (id)",
    ]
