#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Run the full VirtualHome benchmark with local llama-3.1-8b-instruct.

Environment overrides:
  OPENAI_API_BASE_URL  default: http://127.0.0.1:8001/v1
  OPENAI_API_KEY       default: EMPTY
  MODEL                default: llama-3.1-8b-instruct
  PYTHON               default: conda run -n heu_sym_plan python
EOF
  exit 0
fi

export OPENAI_API_BASE_URL="${OPENAI_API_BASE_URL:-}"
if [[ -z "$OPENAI_API_BASE_URL" || "$OPENAI_API_BASE_URL" == *"huiyan"* || "$OPENAI_API_BASE_URL" == *"openai.com"* ]]; then
  export OPENAI_API_BASE_URL="http://127.0.0.1:8001/v1"
fi
export OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"
export OPENAI_TRUST_ENV="${OPENAI_TRUST_ENV:-false}"
export OPENAI_MAX_TOKENS="${OPENAI_MAX_TOKENS:-1024}"
export OPENAI_TIMEOUT="${OPENAI_TIMEOUT:-120}"

MODEL="${MODEL:-llama-3.1-8b-instruct}"
PYTHON="${PYTHON:-conda run -n heu_sym_plan python}"

HEUSYM_CKPT="logs/heusym_checkpoints_llama31_8b"
BASELINE_CKPT="logs/baseline_checkpoints_llama31_8b"
HEUSYM_METRICS="results/heusym_metrics_llama31_8b.json"
BASELINE_METRICS="results/baseline_metrics_llama31_8b.json"
SUMMARY_JSON="results/main_llama31_8b_final_summary.json"
SUMMARY_MD="results/main_llama31_8b_final_summary.md"

echo "[llama31_8b] base_url=$OPENAI_API_BASE_URL model=$MODEL"

$PYTHON scripts/run_virtualhome_benchmark.py \
  --all --scene-start 0 --scene-end 49 \
  --planner-mode agenda \
  --checkpoint-dir "$HEUSYM_CKPT" \
  --model "$MODEL" --max-iter 60 --num-candidates 2

$PYTHON scripts/evaluate_virtualhome_checkpoints.py \
  --checkpoint-dir "$HEUSYM_CKPT" \
  --output "$HEUSYM_METRICS"

$PYTHON scripts/run_baseline_benchmark.py \
  --all --scene-start 0 --scene-end 49 \
  --checkpoint-dir "$BASELINE_CKPT" \
  --model "$MODEL" --max-steps 30 --num-candidates 3

$PYTHON scripts/evaluate_baseline_checkpoints.py \
  --checkpoint-dir "$BASELINE_CKPT" \
  --output "$BASELINE_METRICS"

$PYTHON scripts/summarize_model_results.py \
  --model-label llama-3.1-8b-instruct \
  --baseline-metrics "$BASELINE_METRICS" \
  --heusym-metrics "$HEUSYM_METRICS" \
  --output-json "$SUMMARY_JSON" \
  --output-md "$SUMMARY_MD"

echo "[llama31_8b] saved $SUMMARY_MD"
