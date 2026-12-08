"""Report context-window overflow evidence from benchmark checkpoints.

This script is intentionally conservative:
- confirmed overflow requires an explicit context-window error in checkpoint
  fields, status/metrics, or an optional server log;
- possible overflow is used when an API error is paired with an estimated prompt
  budget that exceeds the configured context window;
- ambiguous API failures are reported separately because OpenAI-compatible SDKs
  can collapse server-side validation errors into APIConnectionError.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any


EXPLICIT_MARKERS = (
    "maximum context length",
    "context length",
    "input_tokens",
    "prompt contains",
    "please reduce the length",
    "vllmvalidationerror",
)
API_ERROR_MARKERS = (
    "badrequesterror",
    "apistatuserror",
    "bad request",
    "apiconnectionerror",
    "api connection",
)


def _load(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _token_count(text: str) -> int:
    # Conservative approximation when the exact tokenizer is not available.
    return math.ceil(len(text or "") / 4)


def _raw_blob(item: dict[str, Any]) -> str:
    pieces = [
        str(item.get("error", "")),
        str(item.get("fallback_response", "")),
    ]
    response = item.get("response")
    if isinstance(response, dict):
        pieces.extend(str(value) for value in response.values())
    else:
        pieces.append(str(response or ""))
    return " ".join(pieces).lower()


def _case_row(path: Path, payload: dict[str, Any], metrics: dict[str, Any], *, reason: str) -> dict[str, Any]:
    return {
        "path": str(path),
        "baseline": payload.get("baseline"),
        "case_id": payload.get("case_id"),
        "scene_id": payload.get("metadata", {}).get("scene_id"),
        "task_type": payload.get("metadata", {}).get("task_type"),
        "status": payload.get("status"),
        "reason": reason,
        "context_overflow_events": metrics.get("context_overflow_events", 0),
        "possible_context_overflow_events": metrics.get("possible_context_overflow_events", 0),
        "max_prompt_tokens_estimated": metrics.get("max_prompt_tokens_estimated", 0),
        "output_token_budget": metrics.get("output_token_budget"),
        "context_window": metrics.get("context_window"),
        "failure_type": metrics.get("failure_type"),
    }


def scan_checkpoints(checkpoint_dir: Path, *, context_window: int, output_tokens: int) -> dict[str, Any]:
    confirmed: list[dict[str, Any]] = []
    possible: list[dict[str, Any]] = []
    ambiguous: list[dict[str, Any]] = []
    max_prompt_by_case: dict[str, int] = {}

    paths = sorted(checkpoint_dir.glob("*/scene_*/*.json"))
    for path in paths:
        payload = _load(path)
        if not payload:
            continue
        metrics = payload.get("metrics", {}) or {}
        raw_outputs = payload.get("raw_outputs") or []
        if not isinstance(raw_outputs, list):
            raw_outputs = []

        metric_confirmed = (
            payload.get("status") == "context_overflow"
            or metrics.get("failure_type") in {"context_overflow", "context_overflow_observed"}
            or bool(metrics.get("context_overflow_observed"))
        )
        metric_possible = (
            metrics.get("failure_type") == "possible_context_overflow"
            or bool(metrics.get("possible_context_overflow_observed"))
        )

        max_prompt = int(metrics.get("max_prompt_tokens_estimated", 0) or 0)
        raw_explicit = False
        raw_possible = False
        raw_ambiguous = False
        for item in raw_outputs:
            if not isinstance(item, dict):
                continue
            prompt_tokens = _token_count(str(item.get("prompt", "")))
            max_prompt = max(max_prompt, prompt_tokens)
            blob = _raw_blob(item)
            has_explicit = any(marker in blob for marker in EXPLICIT_MARKERS)
            has_api_error = any(marker in blob for marker in API_ERROR_MARKERS)
            if has_explicit:
                raw_explicit = True
            elif has_api_error and prompt_tokens + output_tokens > context_window:
                raw_possible = True
            elif has_api_error:
                raw_ambiguous = True

        case_key = str(path)
        max_prompt_by_case[case_key] = max_prompt
        if metric_confirmed or raw_explicit:
            confirmed.append(_case_row(path, payload, metrics, reason="explicit_checkpoint_or_metric"))
        elif metric_possible or raw_possible:
            possible.append(_case_row(path, payload, metrics, reason="api_error_plus_estimated_token_budget"))
        elif raw_ambiguous:
            ambiguous.append(_case_row(path, payload, metrics, reason="api_error_without_original_server_message"))

    return {
        "checkpoint_dir": str(checkpoint_dir),
        "total_cases": len(paths),
        "context_window": context_window,
        "output_token_budget": output_tokens,
        "confirmed_context_overflow_count": len(confirmed),
        "confirmed_context_overflow_rate": (len(confirmed) / len(paths)) if paths else 0.0,
        "possible_context_overflow_count": len(possible),
        "possible_context_overflow_rate": (len(possible) / len(paths)) if paths else 0.0,
        "ambiguous_api_failure_count": len(ambiguous),
        "ambiguous_api_failure_rate": (len(ambiguous) / len(paths)) if paths else 0.0,
        "by_baseline_confirmed": dict(Counter(row["baseline"] for row in confirmed)),
        "by_baseline_possible": dict(Counter(row["baseline"] for row in possible)),
        "by_baseline_ambiguous": dict(Counter(row["baseline"] for row in ambiguous)),
        "max_prompt_tokens_estimated": max(max_prompt_by_case.values(), default=0),
        "confirmed_cases": confirmed,
        "possible_cases": possible,
        "ambiguous_cases": ambiguous,
    }


def scan_server_log(server_log: Path | None) -> dict[str, Any]:
    if not server_log or not server_log.exists():
        return {"server_log": str(server_log) if server_log else "", "available": False, "overflow_events": 0, "examples": []}
    text = server_log.read_text(encoding="utf-8", errors="ignore")
    lines = [line for line in text.splitlines() if "maximum context length" in line.lower()]
    examples = lines[:10]
    extracted = []
    pattern = re.compile(
        r"maximum context length is (?P<context>\d+).*?requested (?P<output>\d+) output tokens.*?prompt contains at least (?P<input>\d+) input tokens",
        re.IGNORECASE,
    )
    for line in lines:
        match = pattern.search(line)
        if match:
            extracted.append({key: int(value) for key, value in match.groupdict().items()})
    return {
        "server_log": str(server_log),
        "available": True,
        "overflow_events": len(lines),
        "parsed_events": extracted,
        "examples": examples,
    }


def _markdown(payload: dict[str, Any]) -> str:
    ckpt = payload["checkpoint_report"]
    server = payload["server_log_report"]
    lines = [
        "# Context Overflow Report",
        "",
        f"Checkpoint dir: `{ckpt['checkpoint_dir']}`",
        f"Total checkpoint cases: {ckpt['total_cases']}",
        f"Context window: {ckpt['context_window']}",
        f"Output token budget: {ckpt['output_token_budget']}",
        "",
        "## Case-Level Rates",
        "",
        "| Category | Count | Rate |",
        "| --- | ---: | ---: |",
        f"| Confirmed context overflow | {ckpt['confirmed_context_overflow_count']} | {ckpt['confirmed_context_overflow_rate']:.4f} |",
        f"| Possible context overflow | {ckpt['possible_context_overflow_count']} | {ckpt['possible_context_overflow_rate']:.4f} |",
        f"| Ambiguous API failure | {ckpt['ambiguous_api_failure_count']} | {ckpt['ambiguous_api_failure_rate']:.4f} |",
        "",
        "## By Baseline",
        "",
        "| Baseline | Confirmed | Possible | Ambiguous API Failure |",
        "| --- | ---: | ---: | ---: |",
    ]
    baselines = sorted(
        set(ckpt["by_baseline_confirmed"])
        | set(ckpt["by_baseline_possible"])
        | set(ckpt["by_baseline_ambiguous"])
    )
    for baseline in baselines:
        lines.append(
            f"| {baseline} | "
            f"{ckpt['by_baseline_confirmed'].get(baseline, 0)} | "
            f"{ckpt['by_baseline_possible'].get(baseline, 0)} | "
            f"{ckpt['by_baseline_ambiguous'].get(baseline, 0)} |"
        )
    lines.extend([
        "",
        "## Server Log",
        "",
        f"Server log available: {server['available']}",
        f"Server-side overflow events: {server['overflow_events']}",
        "",
        "Note: without per-case server-log line offsets captured during execution, server-side overflow events cannot be reliably assigned back to exact benchmark cases after the fact.",
        "",
    ])
    if server.get("examples"):
        lines.extend(["## Server Log Examples", ""])
        for example in server["examples"][:5]:
            lines.append(f"- `{example[:240]}`")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Report context-overflow evidence from checkpoint logs.")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--server-log", type=Path, default=None)
    parser.add_argument("--context-window", type=int, default=8192)
    parser.add_argument("--output-tokens", type=int, default=1024)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument("--append-summary-md", type=Path, default=None)
    args = parser.parse_args()

    payload = {
        "checkpoint_report": scan_checkpoints(
            args.checkpoint_dir,
            context_window=args.context_window,
            output_tokens=args.output_tokens,
        ),
        "server_log_report": scan_server_log(args.server_log),
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md = _markdown(payload)
    args.output_md.write_text(md, encoding="utf-8")
    if args.append_summary_md and args.append_summary_md.exists():
        with args.append_summary_md.open("a", encoding="utf-8") as handle:
            handle.write("\n")
            handle.write(md)
    print(args.output_md)


if __name__ == "__main__":
    main()
