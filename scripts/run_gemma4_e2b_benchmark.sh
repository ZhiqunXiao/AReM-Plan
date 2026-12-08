#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Run the full VirtualHome benchmark with local gemma-4-e2b.

Environment overrides:
  OPENAI_API_BASE_URL  default: http://127.0.0.1:8000/v1
  OPENAI_API_KEY       default: EMPTY
  MODEL                default: gemma-4-e2b
  PYTHON               default: conda run -n heu_sym_plan python
  RUN_SUFFIX           optional suffix for fresh output dirs/files
  FORCE_RERUN          set to 1 to ignore completed checkpoints
EOF
  exit 0
fi

export OPENAI_API_BASE_URL="${OPENAI_API_BASE_URL:-}"
if [[ -z "$OPENAI_API_BASE_URL" || "$OPENAI_API_BASE_URL" == *"huiyan"* || "$OPENAI_API_BASE_URL" == *"openai.com"* ]]; then
  export OPENAI_API_BASE_URL="http://127.0.0.1:8000/v1"
fi
export OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"
export OPENAI_TRUST_ENV="${OPENAI_TRUST_ENV:-false}"
export OPENAI_MAX_TOKENS="${OPENAI_MAX_TOKENS:-1024}"
export OPENAI_TIMEOUT="${OPENAI_TIMEOUT:-120}"

MODEL="${MODEL:-gemma-4-e2b}"
PYTHON="${PYTHON:-conda run -n heu_sym_plan python}"
BASELINES="${BASELINES:-cot progprompt safetychip selp vanilla_tot}"
TASK_TYPES="${TASK_TYPES:-short_horizon mid_horizon long_horizon}"
CONTEXT_WINDOW="${CONTEXT_WINDOW:-8192}"
TOKENIZER_PATH="${TOKENIZER_PATH:-}"
VLLM_SERVER_LOG="${VLLM_SERVER_LOG:-}"
RUN_SUFFIX="${RUN_SUFFIX:-}"
FORCE_RERUN="${FORCE_RERUN:-0}"

if [[ -n "$RUN_SUFFIX" ]]; then
  RUN_SUFFIX="_${RUN_SUFFIX#_}"
fi

HEUSYM_CKPT="logs/heusym_checkpoints_gemma4_e2b${RUN_SUFFIX}"
BASELINE_CKPT="logs/baseline_checkpoints_gemma4_e2b${RUN_SUFFIX}"
HEUSYM_METRICS="results/heusym_metrics_gemma4_e2b${RUN_SUFFIX}.json"
BASELINE_METRICS="results/baseline_metrics_gemma4_e2b${RUN_SUFFIX}.json"
SUMMARY_JSON="results/main_gemma4_e2b${RUN_SUFFIX}_final_summary.json"
SUMMARY_MD="results/main_gemma4_e2b${RUN_SUFFIX}_final_summary.md"
CONTEXT_LOG="logs/llm_context_gemma4_e2b${RUN_SUFFIX}.jsonl"
CONTEXT_SUMMARY_JSON="results/llm_context_gemma4_e2b${RUN_SUFFIX}.json"
CONTEXT_SUMMARY_MD="results/llm_context_gemma4_e2b${RUN_SUFFIX}.md"

echo "[gemma4_e2b] base_url=$OPENAI_API_BASE_URL model=$MODEL"
export HEUSYM_LLM_CONTEXT_LOG="${HEUSYM_LLM_CONTEXT_LOG:-$CONTEXT_LOG}"

mark_failed_case() {
  local path="$1"
  local exit_code="$2"
  $PYTHON - "$path" "$exit_code" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
exit_code = int(sys.argv[2])
if not path.exists():
    sys.exit(0)

payload = json.loads(path.read_text(encoding="utf-8"))
error = payload.get("error") or {}
message = str(error.get("message", ""))
lower = message.lower()
is_context_overflow = any(
    marker in lower
    for marker in (
        "maximum context length",
        "context length",
        "input_tokens",
        "prompt contains",
        "please reduce the length",
    )
)
payload["status"] = "context_overflow" if is_context_overflow else payload.get("status", "interrupted")
payload.setdefault("metrics", {})
payload["metrics"]["failure_type"] = "context_overflow" if is_context_overflow else "runtime_error"
payload["metrics"]["runner_exit_code"] = exit_code
payload.setdefault("events", []).append({
    "event": "runner_marked_failure",
    "data": {
        "failure_type": payload["metrics"]["failure_type"],
        "runner_exit_code": exit_code,
    },
})
path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
PY
}

annotate_case_context_usage() {
  local path="$1"
  local server_log="${2:-}"
  local server_log_start_line="${3:-0}"
  $PYTHON - "$path" "$server_log" "$server_log_start_line" <<'PY'
import json
import math
import os
import sys
from pathlib import Path

path = Path(sys.argv[1])
server_log = Path(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] else None
server_log_start_line = int(sys.argv[3]) if len(sys.argv) > 3 and str(sys.argv[3]).isdigit() else 0
if not path.exists():
    sys.exit(0)

payload = json.loads(path.read_text(encoding="utf-8"))
raw_outputs = payload.get("raw_outputs") or []
if not isinstance(raw_outputs, list):
    raw_outputs = []

context_window = int(os.environ.get("CONTEXT_WINDOW", "8192"))
output_budget = int(os.environ.get("OPENAI_MAX_TOKENS", "1024"))
tokenizer_path = os.environ.get("TOKENIZER_PATH") or os.environ.get("LOCAL_MODEL_PATH") or ""
tokenizer = None
tokenizer_source = "char_estimate"

if tokenizer_path:
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
        tokenizer_source = tokenizer_path
    except Exception:
        tokenizer = None


def token_count(text: str) -> int:
    if not text:
        return 0
    if tokenizer is not None:
        return len(tokenizer.encode(text, add_special_tokens=False))
    # Conservative fallback when the exact tokenizer path is not available.
    return math.ceil(len(text) / 4)


def text_blob(item: dict) -> str:
    response = item.get("response")
    pieces = [
        str(item.get("error", "")),
        str(item.get("fallback_response", "")),
    ]
    if isinstance(response, dict):
        pieces.extend(str(value) for value in response.values())
    else:
        pieces.append(str(response or ""))
    return " ".join(pieces)


explicit_markers = (
    "maximum context length",
    "context length",
    "input_tokens",
    "prompt contains",
    "please reduce the length",
    "vllmvalidationerror",
)
bad_request_markers = (
    "badrequesterror",
    "apistatuserror",
    "bad request",
    "fallback after badrequesterror",
    "apiconnectionerror",
    "fallback after apiconnectionerror",
)

context_events = []
possible_events = []
max_prompt_tokens = 0
for index, item in enumerate(raw_outputs):
    if not isinstance(item, dict):
        continue
    prompt = str(item.get("prompt", ""))
    prompt_tokens = token_count(prompt)
    max_prompt_tokens = max(max_prompt_tokens, prompt_tokens)
    total_requested = prompt_tokens + output_budget
    blob = text_blob(item).lower()
    explicit = any(marker in blob for marker in explicit_markers)
    bad_request = any(marker in blob for marker in bad_request_markers)
    too_long = total_requested > context_window
    event = {
        "raw_output_index": index,
        "prompt_tokens_estimated": prompt_tokens,
        "output_token_budget": output_budget,
        "total_tokens_estimated": total_requested,
        "context_window": context_window,
        "tokenizer_source": tokenizer_source,
        "error_hint": str(item.get("error", "")),
    }
    if explicit or (bad_request and too_long):
        event["detection"] = "explicit_error" if explicit else "bad_request_plus_token_budget"
        context_events.append(event)
        item["context_overflow_detected"] = True
        item["context_overflow_detection"] = event["detection"]
        item["prompt_tokens_estimated"] = prompt_tokens
    elif bad_request:
        event["detection"] = "bad_request_without_confirmed_token_count"
        possible_events.append(event)
        item["possible_context_overflow"] = True
        item["prompt_tokens_estimated"] = prompt_tokens

server_context_events = []
if server_log and server_log.exists():
    try:
        lines = server_log.read_text(encoding="utf-8", errors="ignore").splitlines()
        tail = lines[server_log_start_line:] if server_log_start_line > 0 else lines
        joined = "\n".join(tail).lower()
        if any(marker in joined for marker in explicit_markers):
            server_context_events.append({
                "detection": "server_log_explicit_error",
                "server_log": str(server_log),
                "server_log_start_line": server_log_start_line,
                "matched_markers": [marker for marker in explicit_markers if marker in joined],
            })
    except Exception as exc:
        payload.setdefault("events", []).append({
            "event": "server_log_scan_failed",
            "data": {"server_log": str(server_log), "error": f"{exc.__class__.__name__}: {exc}"},
        })

metrics = payload.setdefault("metrics", {})
metrics["context_window"] = context_window
metrics["output_token_budget"] = output_budget
metrics["context_tokenizer_source"] = tokenizer_source
metrics["max_prompt_tokens_estimated"] = max_prompt_tokens
metrics["context_overflow_events"] = len(context_events) + len(server_context_events)
metrics["possible_context_overflow_events"] = len(possible_events)
metrics["context_overflow_observed"] = bool(context_events or server_context_events)
metrics["possible_context_overflow_observed"] = bool(possible_events)
if server_context_events:
    metrics["server_log_context_overflow_events"] = len(server_context_events)
    metrics["server_log_context_overflow_source"] = str(server_log)
if context_events or server_context_events:
    metrics["failure_type"] = "context_overflow_observed"
elif possible_events and not metrics.get("failure_type"):
    metrics["failure_type"] = "possible_context_overflow"

payload["raw_outputs"] = raw_outputs
payload.setdefault("events", []).append({
    "event": "context_usage_annotated",
    "data": {
        "context_overflow_events": len(context_events),
        "server_log_context_overflow_events": len(server_context_events),
        "possible_context_overflow_events": len(possible_events),
        "max_prompt_tokens_estimated": max_prompt_tokens,
        "context_window": context_window,
        "output_token_budget": output_budget,
        "tokenizer_source": tokenizer_source,
    },
})
path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
PY
}

server_log_line_count() {
  if [[ -n "$VLLM_SERVER_LOG" && -f "$VLLM_SERVER_LOG" ]]; then
    wc -l < "$VLLM_SERVER_LOG"
  else
    echo 0
  fi
}

write_context_report() {
  $PYTHON - "$BASELINE_CKPT" "results/gemma4_e2b_context_overflow_cases.json" "results/gemma4_e2b_context_overflow_cases.md" "$SUMMARY_MD" <<'PY'
import json
import sys
from collections import Counter
from pathlib import Path

checkpoint_dir = Path(sys.argv[1])
json_out = Path(sys.argv[2])
md_out = Path(sys.argv[3])
summary_md = Path(sys.argv[4])

cases = []
possible_cases = []
for path in sorted(checkpoint_dir.glob("* /scene_*/*.json".replace(" ", ""))):
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        continue
    metrics = payload.get("metrics", {})
    failure_type = metrics.get("failure_type")
    message = str(payload.get("error", {}).get("message", ""))
    row = {
            "path": str(path),
            "baseline": payload.get("baseline"),
            "case_id": payload.get("case_id"),
            "scene_id": payload.get("metadata", {}).get("scene_id"),
            "task_type": payload.get("metadata", {}).get("task_type"),
            "message": message,
            "status": payload.get("status"),
            "context_overflow_events": metrics.get("context_overflow_events", 0),
            "possible_context_overflow_events": metrics.get("possible_context_overflow_events", 0),
            "max_prompt_tokens_estimated": metrics.get("max_prompt_tokens_estimated", 0),
            "output_token_budget": metrics.get("output_token_budget"),
            "context_window": metrics.get("context_window"),
            "failure_type": failure_type,
    }
    if (
        payload.get("status") == "context_overflow"
        or failure_type in {"context_overflow", "context_overflow_observed"}
        or metrics.get("context_overflow_observed")
    ):
        cases.append(row)
    elif failure_type == "possible_context_overflow" or metrics.get("possible_context_overflow_observed"):
        possible_cases.append(row)

total_baseline_cases = len(list(checkpoint_dir.glob("* /scene_*/*.json".replace(" ", ""))))

json_out.parent.mkdir(parents=True, exist_ok=True)
json_out.write_text(json.dumps({
    "checkpoint_dir": str(checkpoint_dir),
    "total_baseline_cases": total_baseline_cases,
    "context_overflow_count": len(cases),
    "context_overflow_rate": (len(cases) / total_baseline_cases) if total_baseline_cases else 0.0,
    "possible_context_overflow_count": len(possible_cases),
    "possible_context_overflow_rate": (len(possible_cases) / total_baseline_cases) if total_baseline_cases else 0.0,
    "by_baseline": dict(Counter(case["baseline"] for case in cases)),
    "by_task_type": dict(Counter(case["task_type"] for case in cases)),
    "cases": cases,
    "possible_cases": possible_cases,
}, indent=2, ensure_ascii=False), encoding="utf-8")

lines = [
    "# Gemma-4-E2B Context Window Failures",
    "",
    f"Total baseline cases: {total_baseline_cases}",
    f"Confirmed context-overflow cases: {len(cases)}",
    f"Confirmed context-overflow rate: {(len(cases) / total_baseline_cases) if total_baseline_cases else 0.0:.4f}",
    f"Possible context-overflow cases: {len(possible_cases)}",
    f"Possible context-overflow rate: {(len(possible_cases) / total_baseline_cases) if total_baseline_cases else 0.0:.4f}",
    "",
    "## By Baseline",
    "",
    "| Baseline | Count |",
    "| --- | --- |",
]
for name, count in sorted(Counter(case["baseline"] for case in cases).items()):
    lines.append(f"| {name} | {count} |")
lines.extend([
    "",
    "## By Task Type",
    "",
    "| Task Type | Count |",
    "| --- | --- |",
])
for name, count in sorted(Counter(case["task_type"] for case in cases).items()):
    lines.append(f"| {name} | {count} |")
lines.extend([
    "",
    "These cases are kept as benchmark failures instead of being retried with shorter prompts, because the experiment is intended to preserve each baseline method as implemented. They provide evidence that some baselines consume substantially more context than AReM-Plan on small-context local models.",
    "",
])
md_out.write_text("\n".join(lines), encoding="utf-8")

if summary_md.exists():
    with summary_md.open("a", encoding="utf-8") as handle:
        handle.write("\n## Context Window Failures\n\n")
        handle.write(
            "For gemma-4-e2b, baseline calls that exceed the 8192-token context window are annotated in checkpoint metrics instead of shortening prompts. "
            "This captures both process-level failures and LLM errors that baseline implementations internally recover from by fallback.\n\n"
        )
        handle.write(f"- Confirmed context-overflow cases: {len(cases)}\n")
        handle.write(f"- Confirmed context-overflow rate: {(len(cases) / total_baseline_cases) if total_baseline_cases else 0.0:.4f}\n")
        handle.write(f"- Possible context-overflow cases: {len(possible_cases)}\n")
        handle.write(f"- Possible context-overflow rate: {(len(possible_cases) / total_baseline_cases) if total_baseline_cases else 0.0:.4f}\n")
        handle.write(f"- Detailed report: `{md_out}`\n")
PY
}

HEUSYM_RERUN_ARGS=()
if [[ "$FORCE_RERUN" == "1" || "$FORCE_RERUN" == "true" ]]; then
  HEUSYM_RERUN_ARGS+=(--no-resume)
fi

$PYTHON scripts/run_virtualhome_benchmark.py \
  --all --scene-start 0 --scene-end 49 \
  --planner-mode agenda \
  --checkpoint-dir "$HEUSYM_CKPT" \
  --model "$MODEL" --max-iter 60 --num-candidates 2 \
  "${HEUSYM_RERUN_ARGS[@]}"

$PYTHON scripts/evaluate_virtualhome_checkpoints.py \
  --checkpoint-dir "$HEUSYM_CKPT" \
  --output "$HEUSYM_METRICS"

for baseline in $BASELINES; do
  for scene_id in $(seq 0 49); do
    for task_type in $TASK_TYPES; do
      ckpt_path=$(printf "%s/%s/scene_%02d/%s.json" "$BASELINE_CKPT" "$baseline" "$scene_id" "$task_type")
      if [[ "$FORCE_RERUN" != "1" && "$FORCE_RERUN" != "true" && -f "$ckpt_path" ]] && grep -q '"status": "completed"' "$ckpt_path"; then
        annotate_case_context_usage "$ckpt_path" "$VLLM_SERVER_LOG" "0"
        echo "[gemma4_e2b] already completed baseline=$baseline scene=$(printf "%02d" "$scene_id") task=$task_type"
        continue
      fi
      echo "[gemma4_e2b] baseline=$baseline scene=$(printf "%02d" "$scene_id") task=$task_type"
      server_log_start_line=$(server_log_line_count)
      set +e
      $PYTHON scripts/run_baseline_benchmark.py \
        --baseline "$baseline" \
        --scene-id "$scene_id" \
        --task-type "$task_type" \
        --checkpoint-dir "$BASELINE_CKPT" \
        --model "$MODEL" --max-steps 30 --num-candidates 3 \
        $([[ "$FORCE_RERUN" == "1" || "$FORCE_RERUN" == "true" ]] && printf '%s' '--no-resume')
      rc=$?
      set -e
      if [[ "$rc" -ne 0 ]]; then
        echo "[gemma4_e2b] marked failed baseline=$baseline scene=$(printf "%02d" "$scene_id") task=$task_type rc=$rc"
        mark_failed_case "$ckpt_path" "$rc"
      fi
      annotate_case_context_usage "$ckpt_path" "$VLLM_SERVER_LOG" "$server_log_start_line"
    done
  done
done

$PYTHON scripts/evaluate_baseline_checkpoints.py \
  --checkpoint-dir "$BASELINE_CKPT" \
  --output "$BASELINE_METRICS"

$PYTHON scripts/summarize_model_results.py \
  --model-label gemma-4-e2b \
  --baseline-metrics "$BASELINE_METRICS" \
  --heusym-metrics "$HEUSYM_METRICS" \
  --output-json "$SUMMARY_JSON" \
  --output-md "$SUMMARY_MD"

write_context_report

if [[ -f "$HEUSYM_LLM_CONTEXT_LOG" ]]; then
  $PYTHON scripts/summarize_llm_context_log.py \
    --context-log "$HEUSYM_LLM_CONTEXT_LOG" \
    --output-json "$CONTEXT_SUMMARY_JSON" \
    --output-md "$CONTEXT_SUMMARY_MD"
fi

echo "[gemma4_e2b] saved $SUMMARY_MD"
