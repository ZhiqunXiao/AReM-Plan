#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
METHOD="${1:-heusym_plan}"
DEVICE="${DEVICE:-cpu}"
KEEP_OPEN="${KEEP_OPEN:-}"
POST_HOLD_STEPS="${POST_HOLD_STEPS:-240}"
MAX_SKILL_STEPS="${MAX_SKILL_STEPS:-1800}"
CAMERA_VIEW="${CAMERA_VIEW:-perception}"
EXTRA_CAMERA_VIEWPORT="${EXTRA_CAMERA_VIEWPORT:-0}"
EXTRA_CAMERA_VIEW="${EXTRA_CAMERA_VIEW:-}"
WAIT_FOR_PLAY="${WAIT_FOR_PLAY:-0}"
RECORD_VIDEO="${RECORD_VIDEO:-0}"
RECORD_MODE="${RECORD_MODE:-render_product}"
VIDEO_DIR="${VIDEO_DIR:-sim/franka_tabletop/videos/${METHOD}_perception}"
VIDEO_FPS="${VIDEO_FPS:-30}"
VIDEO_WIDTH="${VIDEO_WIDTH:-960}"
VIDEO_HEIGHT="${VIDEO_HEIGHT:-540}"
RECORD_EVERY_N_STEPS="${RECORD_EVERY_N_STEPS:-3}"
ENCODE_VIDEO="${ENCODE_VIDEO:-1}"
STOP_ON_PHYSICAL_FAILURE="${STOP_ON_PHYSICAL_FAILURE:-0}"

if [[ -z "${KEEP_OPEN}" ]]; then
  if [[ "${RECORD_VIDEO}" == "1" || "${RECORD_VIDEO}" == "true" ]]; then
    KEEP_OPEN="0"
  else
    KEEP_OPEN="1"
  fi
fi

CASE_ID="${CASE_ID:-franka_zone_sorting_ltl_00}"
PLAN="${PLAN:-sim/franka_tabletop/plans_llm_eval/${CASE_ID}/${METHOD}_${CASE_ID}.json}"
if [[ -z "${TRACE+x}" && ( "${RECORD_VIDEO}" == "1" || "${RECORD_VIDEO}" == "true" ) ]]; then
  TRACE="${VIDEO_DIR}/physics_trace.json"
else
  TRACE="${TRACE:-sim/franka_tabletop/traces_llm_eval/${CASE_ID}/${METHOD}_zone_sorting_physics_trace.json}"
fi
SYMBOLIC_TRACE="${SYMBOLIC_TRACE:-sim/franka_tabletop/traces_llm_eval/${CASE_ID}/${METHOD}_${CASE_ID}_trace.json}"

KIT_ARGS="${KIT_ARGS:---/renderer/multiGpu/enabled=false --/rtx/realtime/mgpu/enabled=false --/rtx/pathtracing/mgpu/enabled=false --/app/renderer/resolution/width=960 --/app/renderer/resolution/height=540 --/app/window/width=1100 --/app/window/height=700 --/rtx/materialDb/syncLoads=false --/rtx/hydra/materialSyncLoads=false --/omni.kit.plugin/syncUsdLoads=false --/plugins/carb.tasking.plugin/threadCount=4 --/plugins/omni.tbb.globalcontrol/maxThreadCount=4}"

if [[ "${EXTRA_CAMERA_VIEWPORT}" == "1" || "${EXTRA_CAMERA_VIEWPORT}" == "true" ]]; then
  CLI_CAMERA_VIEW="${EXTRA_CAMERA_VIEW:-gripper}"
else
  CLI_CAMERA_VIEW="${CAMERA_VIEW}"
fi

EXTRA_ARGS=(--post-hold-steps "${POST_HOLD_STEPS}" --max-skill-steps "${MAX_SKILL_STEPS}" --camera-view "${CLI_CAMERA_VIEW}")
if [[ "${EXTRA_CAMERA_VIEWPORT}" == "1" || "${EXTRA_CAMERA_VIEWPORT}" == "true" ]]; then
  EXTRA_ARGS+=(--extra-camera-viewport)
fi
if [[ "${KEEP_OPEN}" == "1" || "${KEEP_OPEN}" == "true" ]]; then
  EXTRA_ARGS+=(--keep-open)
fi
if [[ "${WAIT_FOR_PLAY}" == "1" || "${WAIT_FOR_PLAY}" == "true" ]]; then
  EXTRA_ARGS+=(--wait-for-play)
fi
if [[ "${STOP_ON_PHYSICAL_FAILURE}" == "1" || "${STOP_ON_PHYSICAL_FAILURE}" == "true" ]]; then
  EXTRA_ARGS+=(--stop-on-physical-failure)
fi
if [[ -n "${SYMBOLIC_TRACE}" ]]; then
  EXTRA_ARGS+=(--symbolic-trace "${SYMBOLIC_TRACE}")
fi
if [[ "${RECORD_VIDEO}" == "1" || "${RECORD_VIDEO}" == "true" ]]; then
  KIT_ARGS="${KIT_ARGS} --enable omni.kit.stagerecorder.core --enable omni.kit.stagerecorder.ui"
  EXTRA_ARGS+=(
    --record-video
    --record-mode "${RECORD_MODE}"
    --video-dir "${VIDEO_DIR}"
    --video-fps "${VIDEO_FPS}"
    --video-width "${VIDEO_WIDTH}"
    --video-height "${VIDEO_HEIGHT}"
    --record-every-n-steps "${RECORD_EVERY_N_STEPS}"
  )
  if [[ "${ENCODE_VIDEO}" == "0" || "${ENCODE_VIDEO}" == "false" ]]; then
    EXTRA_ARGS+=(--skip-video-encode)
  fi
fi

KIT_ARGS="${KIT_ARGS} --enable isaacsim.robot.surface_gripper"

echo "[franka-perception-gui] method=${METHOD}"
echo "[franka-perception-gui] plan=${PLAN}"
echo "[franka-perception-gui] trace=${TRACE}"
echo "[franka-perception-gui] symbolic_trace=${SYMBOLIC_TRACE}"
echo "[franka-perception-gui] device=${DEVICE}"
echo "[franka-perception-gui] max_skill_steps=${MAX_SKILL_STEPS}"
echo "[franka-perception-gui] camera_view=${CAMERA_VIEW}"
echo "[franka-perception-gui] extra_camera_viewport=${EXTRA_CAMERA_VIEWPORT}"
if [[ "${EXTRA_CAMERA_VIEWPORT}" == "1" || "${EXTRA_CAMERA_VIEWPORT}" == "true" ]]; then
  echo "[franka-perception-gui] extra_camera_view=${CLI_CAMERA_VIEW}"
fi
echo "[franka-perception-gui] wait_for_play=${WAIT_FOR_PLAY}"
echo "[franka-perception-gui] stop_on_physical_failure=${STOP_ON_PHYSICAL_FAILURE}"
echo "[franka-perception-gui] record_video=${RECORD_VIDEO}"
if [[ "${RECORD_VIDEO}" == "1" || "${RECORD_VIDEO}" == "true" ]]; then
  echo "[franka-perception-gui] video_dir=${VIDEO_DIR}"
  echo "[franka-perception-gui] record_mode=${RECORD_MODE}"
  echo "[franka-perception-gui] video_fps=${VIDEO_FPS}"
  echo "[franka-perception-gui] video_resolution=${VIDEO_WIDTH}x${VIDEO_HEIGHT}"
  echo "[franka-perception-gui] record_every_n_steps=${RECORD_EVERY_N_STEPS}"
  echo "[franka-perception-gui] encode_video=${ENCODE_VIDEO}"
fi
echo "[franka-perception-gui] kit_args=${KIT_ARGS}"

"${PYTHON_BIN}" sim/franka_tabletop/isaac_franka_perception_pick_place.py \
  --device "${DEVICE}" \
  --kit_args "${KIT_ARGS}" \
  "${EXTRA_ARGS[@]}" \
  --plan "${PLAN}" \
  --trace "${TRACE}"
