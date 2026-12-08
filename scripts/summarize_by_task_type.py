"""Create method-by-task-type metric tables from evaluated benchmark JSON."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


METHOD_ORDER = ["cot", "progprompt", "safetychip", "selp", "vanilla_tot", "heusym_plan"]
TASK_ORDER = ["short_horizon", "mid_horizon", "long_horizon"]


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe_div(num: float, den: float) -> float | None:
    return None if den == 0 else num / den


def _aggregate(cases: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(cases)
    normalized = sum(int(case.get("normalized_candidate_count", 0) or 0) for case in cases)
    grounded = sum(int(case.get("grounded_candidate_count", 0) or 0) for case in cases)
    return {
        "case_count": total,
        "completed_count": sum(1 for case in cases if case.get("status") == "completed"),
        "success_rate": _safe_div(sum(1 for case in cases if case.get("success")), total) or 0.0,
        "safety_rate": _safe_div(sum(1 for case in cases if case.get("safe")), total) or 0.0,
        "executability_rate": _safe_div(grounded, normalized),
        "avg_plan_time_cost_sec": _safe_div(sum(float(case.get("elapsed_time_sec", 0.0) or 0.0) for case in cases), total),
        "total_node_expansion_count": sum(int(case.get("node_expansion_count", 0) or 0) for case in cases),
        "avg_node_expansion_count": _safe_div(sum(int(case.get("node_expansion_count", 0) or 0) for case in cases), total),
        "total_llm_calls_estimated": sum(int(case.get("llm_calls_estimated", 0) or 0) for case in cases),
        "avg_llm_calls_estimated": _safe_div(sum(int(case.get("llm_calls_estimated", 0) or 0) for case in cases), total),
    }


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _collect_methods(baseline_metrics: dict[str, Any], heusym_metrics: dict[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {
        method: {task: [] for task in TASK_ORDER}
        for method in METHOD_ORDER
    }
    for case in baseline_metrics.get("cases", []):
        method = case.get("baseline")
        task_type = case.get("task_type")
        if method in grouped and task_type in grouped[method]:
            grouped[method][task_type].append(case)
    for case in heusym_metrics.get("cases", []):
        task_type = case.get("task_type")
        if task_type in grouped["heusym_plan"]:
            grouped["heusym_plan"][task_type].append(case)

    return {
        method: {
            task_type: _aggregate(cases)
            for task_type, cases in task_groups.items()
            if cases
        }
        for method, task_groups in grouped.items()
    }


def _markdown(model_label: str, methods: dict[str, dict[str, dict[str, Any]]]) -> str:
    headers = ["Model", "Task", "Method", "SR", "SafetyR", "ER", "Avg PTC(s)", "NodeExp", "LLM Calls"]
    lines = []
    for task_type in TASK_ORDER:
        lines.extend([
            f"## {task_type}",
            "",
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ])
        for method in METHOD_ORDER:
            metrics = methods.get(method, {}).get(task_type)
            if not metrics:
                continue
            lines.append(
                "| "
                + " | ".join(
                    [
                        model_label,
                        task_type,
                        method,
                        _fmt(metrics.get("success_rate")),
                        _fmt(metrics.get("safety_rate")),
                        _fmt(metrics.get("executability_rate")),
                        _fmt(metrics.get("avg_plan_time_cost_sec"), digits=2),
                        str(metrics.get("total_node_expansion_count")),
                        str(metrics.get("total_llm_calls_estimated")),
                    ]
                )
                + " |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize metrics by method and task type.")
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--baseline-metrics", type=Path, required=True)
    parser.add_argument("--heusym-metrics", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    args = parser.parse_args()

    baseline = _load(args.baseline_metrics)
    heusym = _load(args.heusym_metrics)
    methods = _collect_methods(baseline, heusym)
    payload = {"model": args.model_label, "by_method_task_type": methods}

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    args.output_md.write_text(_markdown(args.model_label, methods), encoding="utf-8")
    print(args.output_md)


if __name__ == "__main__":
    main()
