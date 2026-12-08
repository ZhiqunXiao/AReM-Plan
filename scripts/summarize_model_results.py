"""Create a compact method comparison table for one model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


METHOD_ORDER = ["cot", "progprompt", "safetychip", "selp", "vanilla_tot", "heusym_plan"]


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _method_metrics(baseline_metrics: dict, heusym_metrics: dict) -> dict:
    methods: dict[str, dict] = {}
    for name in METHOD_ORDER:
        if name == "heusym_plan":
            methods[name] = heusym_metrics["overall"]
        else:
            methods[name] = baseline_metrics["by_baseline"][name]
    return methods


def _fmt(value, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _markdown(model_label: str, methods: dict[str, dict]) -> str:
    headers = ["Model", "Method", "SR", "SafetyR", "ER", "Avg PTC(s)", "NodeExp", "LLM Calls"]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for name in METHOD_ORDER:
        metrics = methods[name]
        lines.append(
            "| "
            + " | ".join(
                [
                    model_label,
                    name,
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
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize one model's baseline and AReM-Plan legacy metrics.")
    parser.add_argument("--model-label", required=True)
    parser.add_argument("--baseline-metrics", type=Path, required=True)
    parser.add_argument("--heusym-metrics", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    args = parser.parse_args()

    baseline = _load(args.baseline_metrics)
    heusym = _load(args.heusym_metrics)
    methods = _method_metrics(baseline, heusym)
    payload = {"model": args.model_label, "methods": methods}

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    args.output_md.write_text(_markdown(args.model_label, methods), encoding="utf-8")
    print(args.output_md)


if __name__ == "__main__":
    main()
