#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Run VirtualHome benchmarks with deepseek-v4-flash through a Huiyan/OpenAI-compatible API.

Environment overrides:
  OPENAI_API_BASE_URL  default: https://api.huiyan-ai.cn/v1
  OPENAI_API_KEY       required unless already exported
  MODEL                default: deepseek-v4-flash
  PYTHON               default: conda run -n heu_sym_plan python
  RUN_MODE             smoke|full, default: smoke
  STAGE                all|heusym|baselines, default: all
  BASELINES            default: cot progprompt safetychip selp vanilla_tot
  RUN_SUFFIX           optional suffix for fresh output dirs/files
  FORCE_RERUN          set to 1 to ignore completed checkpoints
  SCENE_START          default: 0
  SCENE_END            default: 49 for full, 0 for smoke
  SMOKE_LIMIT          default: 3
  BASELINE_CASE_MODE   per_case|bulk, default: per_case
EOF
  exit 0
fi

export OPENAI_API_BASE_URL="${OPENAI_API_BASE_URL:-https://api.huiyan-ai.cn/v1}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-}"
export OPENAI_TRUST_ENV="${OPENAI_TRUST_ENV:-false}"
export OPENAI_MAX_TOKENS="${OPENAI_MAX_TOKENS:-1024}"
export OPENAI_TIMEOUT="${OPENAI_TIMEOUT:-120}"

if [[ -z "$OPENAI_API_KEY" ]]; then
  echo "[deepseek_v4_flash] ERROR: OPENAI_API_KEY is empty. Please export your Huiyan API key first." >&2
  exit 2
fi

MODEL="${MODEL:-deepseek-v4-flash}"
PYTHON="${PYTHON:-conda run -n heu_sym_plan python}"
RUN_MODE="${RUN_MODE:-smoke}"
STAGE="${STAGE:-all}"
BASELINES="${BASELINES:-cot progprompt safetychip selp vanilla_tot}"
TASK_TYPES="${TASK_TYPES:-short_horizon mid_horizon long_horizon}"
RUN_SUFFIX="${RUN_SUFFIX:-}"
FORCE_RERUN="${FORCE_RERUN:-0}"
BASELINE_CASE_MODE="${BASELINE_CASE_MODE:-per_case}"
SCENE_START="${SCENE_START:-0}"
SMOKE_LIMIT="${SMOKE_LIMIT:-3}"

if [[ "$RUN_MODE" != "smoke" && "$RUN_MODE" != "full" ]]; then
  echo "[deepseek_v4_flash] ERROR: RUN_MODE must be smoke or full, got: $RUN_MODE" >&2
  exit 2
fi
if [[ "$STAGE" != "all" && "$STAGE" != "heusym" && "$STAGE" != "baselines" ]]; then
  echo "[deepseek_v4_flash] ERROR: STAGE must be all, heusym, or baselines, got: $STAGE" >&2
  exit 2
fi
if [[ "$BASELINE_CASE_MODE" != "per_case" && "$BASELINE_CASE_MODE" != "bulk" ]]; then
  echo "[deepseek_v4_flash] ERROR: BASELINE_CASE_MODE must be per_case or bulk, got: $BASELINE_CASE_MODE" >&2
  exit 2
fi

if [[ -n "$RUN_SUFFIX" ]]; then
  RUN_SUFFIX="_${RUN_SUFFIX#_}"
fi

if [[ "$RUN_MODE" == "full" ]]; then
  SCENE_END="${SCENE_END:-49}"
  HEUSYM_LIMIT_ARGS=()
else
  SCENE_END="${SCENE_END:-0}"
  HEUSYM_LIMIT_ARGS=()
fi

HEUSYM_CKPT="logs/heusym_checkpoints_deepseek_v4_flash${RUN_SUFFIX}"
BASELINE_CKPT="logs/baseline_checkpoints_deepseek_v4_flash${RUN_SUFFIX}"
HEUSYM_METRICS="results/heusym_metrics_deepseek_v4_flash${RUN_SUFFIX}.json"
BASELINE_METRICS="results/baseline_metrics_deepseek_v4_flash${RUN_SUFFIX}.json"
SUMMARY_JSON="results/main_deepseek_v4_flash${RUN_SUFFIX}_final_summary.json"
SUMMARY_MD="results/main_deepseek_v4_flash${RUN_SUFFIX}_final_summary.md"

RERUN_ARGS=()
if [[ "$FORCE_RERUN" == "1" || "$FORCE_RERUN" == "true" ]]; then
  RERUN_ARGS+=(--no-resume)
fi

echo "[deepseek_v4_flash] mode=$RUN_MODE stage=$STAGE base_url=$OPENAI_API_BASE_URL model=$MODEL"
echo "[deepseek_v4_flash] scenes=$SCENE_START..$SCENE_END suffix=${RUN_SUFFIX:-<none>}"

if [[ "$STAGE" == "all" || "$STAGE" == "heusym" ]]; then
  if [[ "$RUN_MODE" == "full" ]]; then
    $PYTHON scripts/run_virtualhome_benchmark.py \
      --all --scene-start "$SCENE_START" --scene-end "$SCENE_END" \
      --planner-mode agenda \
      --checkpoint-dir "$HEUSYM_CKPT" \
      --model "$MODEL" --max-iter 60 --num-candidates 2 \
      "${RERUN_ARGS[@]}"
  else
    for task_type in short_horizon mid_horizon long_horizon; do
      $PYTHON scripts/run_virtualhome_benchmark.py \
        --scene-id 0 \
        --task-type "$task_type" \
        --planner-mode agenda \
        --checkpoint-dir "$HEUSYM_CKPT" \
        --model "$MODEL" --max-iter 60 --num-candidates 2 \
        "${RERUN_ARGS[@]}"
    done
  fi

  $PYTHON scripts/evaluate_virtualhome_checkpoints.py \
    --checkpoint-dir "$HEUSYM_CKPT" \
    --output "$HEUSYM_METRICS"
fi

if [[ "$STAGE" == "all" || "$STAGE" == "baselines" ]]; then
  if [[ "$RUN_MODE" == "full" && "$BASELINE_CASE_MODE" == "bulk" ]]; then
    $PYTHON scripts/run_baseline_benchmark.py \
      --all --scene-start "$SCENE_START" --scene-end "$SCENE_END" \
      --checkpoint-dir "$BASELINE_CKPT" \
      --model "$MODEL" --max-steps 30 --num-candidates 3 \
      "${RERUN_ARGS[@]}"
  else
    for baseline in $BASELINES; do
      if [[ "$RUN_MODE" == "full" ]]; then
        scene_first="$SCENE_START"
        scene_last="$SCENE_END"
      else
        scene_first=0
        scene_last=0
      fi
      for scene_id in $(seq "$scene_first" "$scene_last"); do
        for task_type in $TASK_TYPES; do
          ckpt_path=$(printf "%s/%s/scene_%02d/%s.json" "$BASELINE_CKPT" "$baseline" "$scene_id" "$task_type")
          if [[ "$FORCE_RERUN" != "1" && "$FORCE_RERUN" != "true" && -f "$ckpt_path" ]] && grep -q '"status": "completed"' "$ckpt_path"; then
            echo "[deepseek_v4_flash] already completed baseline=$baseline scene=$(printf "%02d" "$scene_id") task=$task_type"
            continue
          fi
          echo "[deepseek_v4_flash] baseline=$baseline scene=$(printf "%02d" "$scene_id") task=$task_type"
          $PYTHON scripts/run_baseline_benchmark.py \
            --baseline "$baseline" \
            --scene-id "$scene_id" \
            --task-type "$task_type" \
            --checkpoint-dir "$BASELINE_CKPT" \
            --model "$MODEL" --max-steps 30 --num-candidates 3 \
            "${RERUN_ARGS[@]}"
        done
      done
    done
  fi

  $PYTHON scripts/evaluate_baseline_checkpoints.py \
    --checkpoint-dir "$BASELINE_CKPT" \
    --output "$BASELINE_METRICS"
fi

if [[ -f "$BASELINE_METRICS" && -f "$HEUSYM_METRICS" ]]; then
  $PYTHON scripts/summarize_model_results.py \
    --model-label "$MODEL" \
    --baseline-metrics "$BASELINE_METRICS" \
    --heusym-metrics "$HEUSYM_METRICS" \
    --output-json "$SUMMARY_JSON" \
    --output-md "$SUMMARY_MD"
  echo "[deepseek_v4_flash] saved $SUMMARY_MD"
else
  echo "[deepseek_v4_flash] skipped final summary because one stage is missing."
fi
