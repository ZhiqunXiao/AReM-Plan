#!/usr/bin/env python3
"""Revision-focused fairness analysis for final goals vs process events.

The main benchmark metrics historically emphasize final symbolic goals. This
script adds a method-independent instruction-event check: process events are
derived from the public task reference demonstrations and are used only as
evaluation labels, not by any planner.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "envs" / "virtualhome"))

from baselines.common import DEFAULT_TASK_DIR, TASK_TYPES
from planner.spot_monitor import parse_action_signature

PROCESS_ACTIONS = {
    "open",
    "close",
    "switchon",
    "switchoff",
    "lookat",
    "touch",
    "drink",
    "sit",
    "standup",
}


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def _task_path(task_dir: Path, scene_id: int) -> Path:
    return task_dir / f"TasksForScene{scene_id}.json"


def _load_task(task_dir: Path, scene_id: int, task_type: str) -> dict[str, Any]:
    data = _load_json(_task_path(task_dir, scene_id))
    for task in data.get("tasks", []):
        if task.get("task_type") == task_type:
            return task
    raise KeyError(f"No task {scene_id}/{task_type}")


def _event_key(action_text: str) -> tuple[str, str, str]:
    sig = parse_action_signature(action_text)
    args = list(sig.arguments)
    return (
        sig.action_name,
        _generic_arg(args[0]) if args else "",
        _generic_arg(args[1]) if len(args) > 1 else "",
    )


def _generic_arg(arg: str) -> str:
    return re.sub(r"_[0-9]+$", "", str(arg or ""))


def _required_process_events(task: dict[str, Any]) -> list[tuple[str, str, str]]:
    events: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for action in task.get("reference_plan", []):
        key = _event_key(str(action))
        if key[0] not in PROCESS_ACTIONS:
            continue
        if key in seen:
            continue
        seen.add(key)
        events.append(key)
    return events


def _plan_events(plan: list[str]) -> set[tuple[str, str, str]]:
    return {_event_key(action) for action in plan if _event_key(action)[0] in PROCESS_ACTIONS}


def _case_goal_success(case: dict[str, Any]) -> bool:
    if "goal_reached_flag" in case:
        return bool(case.get("goal_reached_flag"))
    if "goal_reached" in case:
        return bool(case.get("goal_reached"))
    if "success" in case:
        return bool(case.get("success"))
    return False


def _case_safe(case: dict[str, Any]) -> bool:
    if "safe" in case:
        return bool(case.get("safe"))
    return int(case.get("safety_violation_events", 0) or 0) == 0


def _plan_from_baseline_checkpoint(case: dict[str, Any]) -> list[str]:
    path = Path(str(case.get("path", "")))
    if not path.exists():
        return []
    payload = _load_json(path)
    return [str(action) for action in payload.get("plan", [])]


def _plan_from_heusym_checkpoint(case: dict[str, Any]) -> list[str]:
    path = Path(str(case.get("path", "")))
    if not path.exists():
        return []
    payload = _load_json(path)
    trajectory = payload.get("result", {}).get("trajectory") or payload.get("trajectory") or []
    if trajectory:
        return [str(step.get("action", "")) for step in trajectory if step.get("action")]
    return [str(action) for action in payload.get("plan", [])]


def _iter_metric_cases(path: Path, method_override: str | None = None) -> list[dict[str, Any]]:
    data = _load_json(path)
    cases = list(data.get("cases", []))
    if method_override:
        for case in cases:
            case["method"] = method_override
    else:
        for case in cases:
            case["method"] = case.get("baseline") or case.get("method") or "heusym_plan"
    return cases


def _analyze_case(case: dict[str, Any], task_dir: Path, source: str) -> dict[str, Any]:
    scene_id = int(case.get("scene_id"))
    task_type = str(case.get("task_type"))
    task = _load_task(task_dir, scene_id, task_type)
    required = _required_process_events(task)
    if source == "heusym":
        plan = _plan_from_heusym_checkpoint(case)
    else:
        plan = _plan_from_baseline_checkpoint(case)
    observed = _plan_events(plan)
    missing = [event for event in required if event not in observed]
    goal_success = _case_goal_success(case)
    safe = _case_safe(case)
    process_success = len(missing) == 0
    return {
        "model": case.get("model", "gpt-4o"),
        "method": case.get("method", "unknown"),
        "case_id": case.get("case_id"),
        "scene_id": scene_id,
        "task_type": task_type,
        "goal_success": int(goal_success),
        "safe": int(safe),
        "process_success": int(process_success),
        "instruction_success": int(goal_success and process_success),
        "safe_instruction_success": int(goal_success and process_success and safe),
        "required_process_events": len(required),
        "missing_process_events": len(missing),
        "missing_events": "; ".join(f"{a}:{o}:{t}" for a, o, t in missing) if missing else "-",
        "plan_len": len(plan),
        "llm_calls": int(case.get("llm_calls_estimated", 0) or 0),
        "ptc_sec": float(case.get("elapsed_time_sec", case.get("plan_time_sec", 0.0)) or 0.0),
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    return {
        "cases": total,
        "goal_sr": _safe_div(sum(r["goal_success"] for r in rows), total),
        "process_r": _safe_div(sum(r["process_success"] for r in rows), total),
        "instruction_sr": _safe_div(sum(r["instruction_success"] for r in rows), total),
        "safety_r": _safe_div(sum(r["safe"] for r in rows), total),
        "safe_instruction_sr": _safe_div(sum(r["safe_instruction_success"] for r in rows), total),
        "avg_required_events": _safe_div(sum(r["required_process_events"] for r in rows), total),
        "avg_missing_events": _safe_div(sum(r["missing_process_events"] for r in rows), total),
        "avg_llm_calls": _safe_div(sum(r["llm_calls"] for r in rows), total),
        "avg_ptc_sec": _safe_div(sum(r["ptc_sec"] for r in rows), total),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _md_table(summary_rows: list[dict[str, Any]]) -> str:
    headers = ["Method", "Cases", "GoalSR", "ProcessR", "InstrSR", "SafetyR", "SafeInstrSR", "Avg Missing", "LLM Calls"]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in summary_rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["method"]),
                    str(row["cases"]),
                    f"{row['goal_sr']:.3f}",
                    f"{row['process_r']:.3f}",
                    f"{row['instruction_sr']:.3f}",
                    f"{row['safety_r']:.3f}",
                    f"{row['safe_instruction_sr']:.3f}",
                    f"{row['avg_missing_events']:.2f}",
                    f"{row['avg_llm_calls']:.2f}",
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-dir", type=Path, default=DEFAULT_TASK_DIR)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "revision_fairness")
    parser.add_argument("--baseline-metrics", action="append", type=Path, default=[])
    parser.add_argument(
        "--heusym-metrics",
        action="append",
        type=Path,
        default=[],
        help="AReM-Plan legacy metrics JSON; repeatable. Defaults to GPT-4o metrics when omitted.",
    )
    args = parser.parse_args()

    metric_sources: list[tuple[Path, str]] = [(path, "baseline") for path in args.baseline_metrics]
    heusym_metrics = args.heusym_metrics or [REPO_ROOT / "results" / "heusym_metrics_gpt4o.json"]
    metric_sources.extend((path, "heusym") for path in heusym_metrics)

    case_rows: list[dict[str, Any]] = []
    for path, source in metric_sources:
        if not path.exists():
            print(f"[!] missing {path}")
            continue
        for case in _iter_metric_cases(path):
            case_rows.append(_analyze_case(case, args.task_dir, source))

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in case_rows:
        grouped[row["method"]].append(row)
    summary_rows = [{"method": method, **_aggregate(rows)} for method, rows in sorted(grouped.items())]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output_dir / "revision_case_level.csv", case_rows)
    _write_csv(args.output_dir / "revision_method_summary.csv", summary_rows)
    payload = {"cases": case_rows, "by_method": {row["method"]: row for row in summary_rows}}
    (args.output_dir / "revision_fairness_summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    missing_counter: Counter[str] = Counter()
    for row in case_rows:
        if row["missing_events"] != "-":
            for item in row["missing_events"].split("; "):
                missing_counter[f"{row['method']}:{item.split(':', 1)[0]}"] += 1
    md = [
        "# Revision Fairness Analysis",
        "",
        "Process events are derived from public task reference demonstrations and are used only as evaluation labels.",
        "",
        _md_table(summary_rows),
        "",
        "## Most Frequent Missing Process Actions",
        "",
    ]
    for key, count in missing_counter.most_common(30):
        md.append(f"- `{key}`: {count}")
    (args.output_dir / "revision_fairness_summary.md").write_text("\n".join(md), encoding="utf-8")
    print(_md_table(summary_rows))
    print(f"saved={args.output_dir}")


if __name__ == "__main__":
    main()
