#!/usr/bin/env bash
set -euo pipefail

METHOD="${1:-heusym_plan}"
CASE_ID="${CASE_ID:-franka_zone_sorting_ltl_00}"
OUT_DIR="${OUT_DIR:-sim/franka_tabletop/videos/x11/${CASE_ID}/${METHOD}}"
OUT_FILE="${OUT_FILE:-${OUT_DIR}/overview_window.mp4}"
FPS="${FPS:-30}"
WINDOW_MATCH="${WINDOW_MATCH:-Isaac}"
DISPLAY_NAME="${DISPLAY:-:1}"
FALLBACK_GEOMETRY="${FALLBACK_GEOMETRY:-}"
KEEP_OPEN="${KEEP_OPEN:-0}"
WAIT_FOR_PLAY="${WAIT_FOR_PLAY:-0}"

mkdir -p "${OUT_DIR}"

echo "[franka-x11-record] method=${METHOD}"
echo "[franka-x11-record] case_id=${CASE_ID}"
echo "[franka-x11-record] output=${OUT_FILE}"
echo "[franka-x11-record] fps=${FPS}"
echo "[franka-x11-record] display=${DISPLAY_NAME}"

CASE_ID="${CASE_ID}" \
KEEP_OPEN="${KEEP_OPEN}" \
CAMERA_VIEW="${CAMERA_VIEW:-overview}" \
EXTRA_CAMERA_VIEWPORT="${EXTRA_CAMERA_VIEWPORT:-1}" \
WAIT_FOR_PLAY="${WAIT_FOR_PLAY}" \
POST_HOLD_STEPS="${POST_HOLD_STEPS:-120}" \
MAX_SKILL_STEPS="${MAX_SKILL_STEPS:-900}" \
bash scripts/run_franka_perception_gui.sh "${METHOD}" &
SIM_PID=$!

cleanup() {
  if [[ -n "${FFMPEG_PID:-}" ]] && kill -0 "${FFMPEG_PID}" 2>/dev/null; then
    kill -INT "${FFMPEG_PID}" 2>/dev/null || true
    wait "${FFMPEG_PID}" 2>/dev/null || true
  fi
  if kill -0 "${SIM_PID}" 2>/dev/null; then
    kill -INT "${SIM_PID}" 2>/dev/null || true
    wait "${SIM_PID}" 2>/dev/null || true
  fi
}
trap cleanup INT TERM

find_window_geometry() {
  local line
  line="$(xwininfo -root -tree 2>/dev/null | grep -i "${WINDOW_MATCH}" | grep -E '[0-9]+x[0-9]+[+-][0-9]+[+-][0-9]+' | head -n 1 || true)"
  if [[ -z "${line}" ]]; then
    return 1
  fi
  echo "${line}" | grep -oE '[0-9]+x[0-9]+[+-][0-9]+[+-][0-9]+' | head -n 1
}

geometry=""
for _ in $(seq 1 90); do
  if ! kill -0 "${SIM_PID}" 2>/dev/null; then
    echo "[franka-x11-record] Isaac process exited before a window was found" >&2
    wait "${SIM_PID}"
    exit 1
  fi
  geometry="$(find_window_geometry || true)"
  if [[ -n "${geometry}" ]]; then
    break
  fi
  sleep 1
done

if [[ -z "${geometry}" ]]; then
  if [[ -n "${FALLBACK_GEOMETRY}" ]]; then
    geometry="${FALLBACK_GEOMETRY}"
  else
    display_size="$(xdpyinfo 2>/dev/null | awk '/dimensions:/ {print $2; exit}')"
    if [[ -z "${display_size}" ]]; then
      echo "[franka-x11-record] Could not detect Isaac window or display size." >&2
      echo "[franka-x11-record] Set FALLBACK_GEOMETRY like 1920x1080+0+0 and rerun." >&2
      exit 1
    fi
    geometry="${display_size}+0+0"
  fi
fi

size="${geometry%%+*}"
offset="${geometry#${size}}"
echo "[franka-x11-record] capture_geometry=${geometry}"

ffmpeg -y \
  -f x11grab \
  -framerate "${FPS}" \
  -video_size "${size}" \
  -i "${DISPLAY_NAME}${offset}" \
  -vf "format=yuv420p" \
  -movflags +faststart \
  "${OUT_FILE}" &
FFMPEG_PID=$!

wait "${SIM_PID}"
SIM_STATUS=$?

if [[ -n "${FFMPEG_PID:-}" ]] && kill -0 "${FFMPEG_PID}" 2>/dev/null; then
  kill -INT "${FFMPEG_PID}" 2>/dev/null || true
  wait "${FFMPEG_PID}" 2>/dev/null || true
fi

trap - INT TERM
echo "[franka-x11-record] wrote ${OUT_FILE}"
exit "${SIM_STATUS}"
