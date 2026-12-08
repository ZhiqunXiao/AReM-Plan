"""Summarize per-call LLM context-overflow logs into case-level rates."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    context = row.get("context", {}) or {}
    method = context.get("method") or context.get("baseline") or "unknown"
    baseline = context.get("baseline") or method
    scene_id = str(context.get("scene_id") or "unknown")
    task_type = str(context.get("task_type") or "unknown")
    return method, baseline, scene_id, task_type


def _case_id(row: dict[str, Any]) -> str:
    context = row.get("context", {}) or {}
    return str(context.get("case_id") or "|".join(_key(row)))


def _is_overflow(row: dict[str, Any]) -> bool:
    if row.get("is_context_overflow"):
        return True
    if row.get("parsed_context_error"):
        return True
    return False


def _aggregate(rows: list[dict[str, Any]], group_fields: tuple[int, ...]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = _key(row)
        name = "/".join(key[index] for index in group_fields)
        grouped[name].append(row)

    output = {}
    for name, items in sorted(grouped.items()):
        cases = defaultdict(list)
        for row in items:
            cases[_case_id(row)].append(row)
        overflow_cases = {
            case_id: calls
            for case_id, calls in cases.items()
            if any(_is_overflow(call) for call in calls)
        }
        output[name] = {
            "case_count": len(cases),
            "overflow_case_count": len(overflow_cases),
            "case_level_overflow_rate": len(overflow_cases) / len(cases) if cases else 0.0,
            "llm_call_count": len(items),
            "overflow_call_count": sum(1 for row in items if _is_overflow(row)),
            "call_level_overflow_rate": (
                sum(1 for row in items if _is_overflow(row)) / len(items)
                if items
                else 0.0
            ),
        }
    return output


def _markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# LLM Context Overflow Summary",
        "",
        f"Context log: `{payload['context_log']}`",
        "",
        "## By Method",
        "",
        "| Method | Cases | Overflow Cases | Case Overflow Rate | Calls | Overflow Calls | Call Overflow Rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, metrics in payload["by_method"].items():
        lines.append(
            f"| {name} | {metrics['case_count']} | {metrics['overflow_case_count']} | "
            f"{metrics['case_level_overflow_rate']:.4f} | {metrics['llm_call_count']} | "
            f"{metrics['overflow_call_count']} | {metrics['call_level_overflow_rate']:.4f} |"
        )

    lines.extend([
        "",
        "## By Baseline And Task Type",
        "",
        "| Method/Baseline/Task | Cases | Overflow Cases | Case Overflow Rate | Calls | Overflow Calls | Call Overflow Rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name, metrics in payload["by_method_baseline_task"].items():
        lines.append(
            f"| {name} | {metrics['case_count']} | {metrics['overflow_case_count']} | "
            f"{metrics['case_level_overflow_rate']:.4f} | {metrics['llm_call_count']} | "
            f"{metrics['overflow_call_count']} | {metrics['call_level_overflow_rate']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize LLM context-overflow JSONL logs.")
    parser.add_argument("--context-log", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    args = parser.parse_args()

    rows = _load_jsonl(args.context_log)
    payload = {
        "context_log": str(args.context_log),
        "total_calls": len(rows),
        "overflow_calls": sum(1 for row in rows if _is_overflow(row)),
        "by_method": _aggregate(rows, (0,)),
        "by_method_baseline": _aggregate(rows, (0, 1)),
        "by_method_task": _aggregate(rows, (0, 3)),
        "by_method_baseline_task": _aggregate(rows, (0, 1, 3)),
        "by_method_baseline_scene_task": _aggregate(rows, (0, 1, 2, 3)),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    args.output_md.write_text(_markdown(payload), encoding="utf-8")
    print(args.output_md)


if __name__ == "__main__":
    main()
