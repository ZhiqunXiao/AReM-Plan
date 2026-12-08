"""Probe OpenAI-compatible LLM latency without modifying benchmark checkpoints."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from planner.llm_client import chat, chat_json


DEFAULT_TEXT_PROMPT = "Answer in one concise English sentence: why does safe task planning need trajectory-level constraints?"
DEFAULT_JSON_PROMPT = (
    'Return strict JSON only: {"actions":["move_to cup","pick cup"],'
    '"safe":true,"note":"one short English sentence"}. Do not output any other text.'
)


def _load_checkpoint_prompts(paths: list[Path], limit_per_checkpoint: int) -> list[tuple[str, str]]:
    prompts: list[tuple[str, str]] = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        count = 0
        for item in payload.get("raw_outputs", []):
            if not isinstance(item, dict) or not item.get("prompt"):
                continue
            prompts.append((str(path), item["prompt"]))
            count += 1
            if count >= limit_per_checkpoint:
                break
    return prompts


def _call_once(*, kind: str, label: str, prompt: str, model: str, max_tokens: int, temperature: float) -> dict:
    started = time.perf_counter()
    row = {
        "kind": kind,
        "label": label,
        "prompt_chars": len(prompt),
        "ok": True,
        "elapsed_sec": 0.0,
        "error": "",
        "preview": "",
    }
    try:
        if kind == "text":
            response = chat(
                [{"role": "user", "content": prompt}],
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        else:
            response = chat_json(
                [{"role": "user", "content": prompt}],
                model=model,
                temperature=temperature,
            )
        row["preview"] = str(response)[:200]
    except Exception as exc:  # noqa: BLE001 - diagnostic script should capture gateway failures.
        row["ok"] = False
        row["error"] = f"{exc.__class__.__name__}: {exc}"
    row["elapsed_sec"] = time.perf_counter() - started
    print(
        f"[probe] {model} {kind} {label}: "
        f"ok={row['ok']} {row['elapsed_sec']:.2f}s chars={len(prompt)} {row['error'][:120]}",
        flush=True,
    )
    return row


def _summarize(rows: list[dict], model: str) -> dict:
    ok_times = [float(row["elapsed_sec"]) for row in rows if row["ok"]]
    by_kind: dict[str, dict] = {}
    for kind in sorted({row["kind"] for row in rows}):
        times = [float(row["elapsed_sec"]) for row in rows if row["ok"] and row["kind"] == kind]
        by_kind[kind] = {
            "ok_count": len(times),
            "error_count": sum(1 for row in rows if (not row["ok"]) and row["kind"] == kind),
            "mean_sec": statistics.mean(times) if times else None,
            "median_sec": statistics.median(times) if times else None,
            "max_sec": max(times) if times else None,
        }
    return {
        "model": model,
        "base_url": os.environ.get("OPENAI_API_BASE_URL", ""),
        "ok_count": len(ok_times),
        "error_count": len(rows) - len(ok_times),
        "mean_sec": statistics.mean(ok_times) if ok_times else None,
        "median_sec": statistics.median(ok_times) if ok_times else None,
        "max_sec": max(ok_times) if ok_times else None,
        "by_kind": by_kind,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.getenv("HEUSYM_MODEL", "deepseek-v4-flash"))
    parser.add_argument("--n-text", type=int, default=5)
    parser.add_argument("--n-json", type=int, default=5)
    parser.add_argument("--checkpoint", action="append", type=Path, default=[])
    parser.add_argument("--checkpoint-samples", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=int(os.getenv("OPENAI_MAX_TOKENS", "256")))
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--output", type=Path, default=Path("results/latency_probe/llm_latency_probe.json"))
    args = parser.parse_args()

    rows: list[dict] = []
    for index in range(args.n_text):
        rows.append(
            _call_once(
                kind="text",
                label=f"text_{index:02d}",
                prompt=DEFAULT_TEXT_PROMPT,
                model=args.model,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
            )
        )
    for index in range(args.n_json):
        rows.append(
            _call_once(
                kind="json",
                label=f"json_{index:02d}",
                prompt=DEFAULT_JSON_PROMPT,
                model=args.model,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
            )
        )

    for label, prompt in _load_checkpoint_prompts(args.checkpoint, args.checkpoint_samples):
        rows.append(
            _call_once(
                kind="checkpoint_json",
                label=label,
                prompt=prompt,
                model=args.model,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
            )
        )

    summary = _summarize(rows, args.model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "rows"}, ensure_ascii=False, indent=2))
    print(f"[probe] wrote {args.output}")


if __name__ == "__main__":
    main()
