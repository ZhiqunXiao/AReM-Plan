#!/usr/bin/env bash
set -euo pipefail

METHOD="${1:-heusym_plan}"
CASE_ID="${2:-${CASE_ID:-franka_zone_sorting_ltl_00}}"

MAX_SKILL_STEPS="${MAX_SKILL_STEPS:-900}"
VIDEO_ROOT="${VIDEO_ROOT:-sim/franka_tabletop/videos/render_product}"
VIDEO_DIR="${VIDEO_DIR:-${VIDEO_ROOT}/${CASE_ID}/${METHOD}}"
VIDEO_FPS="${VIDEO_FPS:-30}"
VIDEO_WIDTH="${VIDEO_WIDTH:-960}"
VIDEO_HEIGHT="${VIDEO_HEIGHT:-540}"
RECORD_EVERY_N_STEPS="${RECORD_EVERY_N_STEPS:-3}"
ENCODE_VIDEO="${ENCODE_VIDEO:-1}"
EXTRACT_KEYFRAMES="${EXTRACT_KEYFRAMES:-1}"
OVERWRITE="${OVERWRITE:-0}"
STOP_ON_PHYSICAL_FAILURE="${STOP_ON_PHYSICAL_FAILURE:-1}"

PLAN="${PLAN:-sim/franka_tabletop/plans_llm_eval/${CASE_ID}/${METHOD}_${CASE_ID}.json}"
SYMBOLIC_TRACE="${SYMBOLIC_TRACE:-sim/franka_tabletop/traces_llm_eval/${CASE_ID}/${METHOD}_${CASE_ID}_trace.json}"
TRACE="${TRACE:-${VIDEO_DIR}/physics_trace.json}"

if [[ ! -f "${PLAN}" ]]; then
  echo "[franka-record] missing plan: ${PLAN}" >&2
  exit 2
fi
if [[ ! -f "${SYMBOLIC_TRACE}" ]]; then
  echo "[franka-record] missing symbolic trace: ${SYMBOLIC_TRACE}" >&2
  exit 2
fi

if [[ -e "${VIDEO_DIR}" ]]; then
  if [[ "${OVERWRITE}" == "1" || "${OVERWRITE}" == "true" ]]; then
    rm -rf "${VIDEO_DIR}"
  else
    echo "[franka-record] output already exists: ${VIDEO_DIR}" >&2
    echo "[franka-record] set OVERWRITE=1 to replace it, or set VIDEO_DIR=... for a new folder" >&2
    exit 3
  fi
fi
mkdir -p "${VIDEO_DIR}"

echo "[franka-record] case_id=${CASE_ID}"
echo "[franka-record] method=${METHOD}"
echo "[franka-record] video_dir=${VIDEO_DIR}"
echo "[franka-record] plan=${PLAN}"
echo "[franka-record] symbolic_trace=${SYMBOLIC_TRACE}"
echo "[franka-record] physics_trace=${TRACE}"
echo "[franka-record] resolution=${VIDEO_WIDTH}x${VIDEO_HEIGHT} fps=${VIDEO_FPS} stride=${RECORD_EVERY_N_STEPS}"
echo "[franka-record] stop_on_physical_failure=${STOP_ON_PHYSICAL_FAILURE}"

CASE_ID="${CASE_ID}" \
PLAN="${PLAN}" \
SYMBOLIC_TRACE="${SYMBOLIC_TRACE}" \
TRACE="${TRACE}" \
RECORD_VIDEO=1 \
RECORD_MODE=render_product \
ENCODE_VIDEO="${ENCODE_VIDEO}" \
VIDEO_DIR="${VIDEO_DIR}" \
VIDEO_FPS="${VIDEO_FPS}" \
VIDEO_WIDTH="${VIDEO_WIDTH}" \
VIDEO_HEIGHT="${VIDEO_HEIGHT}" \
RECORD_EVERY_N_STEPS="${RECORD_EVERY_N_STEPS}" \
STOP_ON_PHYSICAL_FAILURE="${STOP_ON_PHYSICAL_FAILURE}" \
CAMERA_VIEW=overview \
EXTRA_CAMERA_VIEWPORT=1 \
KEEP_OPEN=0 \
MAX_SKILL_STEPS="${MAX_SKILL_STEPS}" \
bash scripts/run_franka_perception_gui.sh "${METHOD}"

if [[ "${EXTRACT_KEYFRAMES}" == "1" || "${EXTRACT_KEYFRAMES}" == "true" ]]; then
  python scripts/extract_franka_keyframes.py "${VIDEO_DIR}"
fi

echo "[franka-record] done: ${VIDEO_DIR}"
