#!/usr/bin/env python3
"""Perception-guided Franka tabletop replay in Isaac Sim.

This runner is the first robotics-oriented execution path for the paper case
study. HeuSym-Plan still supplies the high-level symbolic plan, while the low
level pick/place skill reads the current object pose from a perception provider
and lets Isaac's Franka PickPlaceController generate the continuous motion.

The default perception provider is an Isaac-Sim oracle pose reader. It has the
same output contract expected from a future RGB-D grasp detector, so it can be
replaced by AnyGrasp/Contact-GraspNet/RealSense without changing the high-level
HeuSym interface.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import site
import shutil
import subprocess
import sys
import traceback
import types
from threading import Event
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--plan", required=True)
parser.add_argument("--trace", default="/tmp/franka_perception_pick_place_trace.json")
parser.add_argument("--symbolic-trace", default="", help="Optional Spot-checked trace generated in the heu_sym_plan environment.")
parser.add_argument("--post-hold-steps", type=int, default=240)
parser.add_argument("--max-skill-steps", type=int, default=1800)
parser.add_argument("--camera-view", choices=["overview", "perception", "gripper"], default="perception")
parser.add_argument("--extra-camera-viewport", action="store_true")
parser.add_argument("--keep-open", action="store_true")
parser.add_argument("--record-video", action="store_true")
parser.add_argument("--record-mode", choices=["stage", "motion", "replicator", "render_product"], default="render_product")
parser.add_argument("--video-dir", default="sim/franka_tabletop/videos")
parser.add_argument("--video-fps", type=int, default=30)
parser.add_argument("--video-width", type=int, default=960)
parser.add_argument("--video-height", type=int, default=540)
parser.add_argument("--record-every-n-steps", type=int, default=3)
parser.add_argument("--skip-video-encode", action="store_true")
parser.add_argument("--wait-for-play", action="store_true")
parser.add_argument(
    "--stop-on-physical-failure",
    action="store_true",
    help="Stop recording once a physical pick/place validation fails; useful for clean baseline failure videos.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np
import carb
import omni.kit.app
import omni.kit.commands
import omni.timeline
import omni.usd
from isaacsim.core.utils.viewports import create_viewport_for_camera, set_active_viewport_camera, set_camera_view
from pxr import Gf, Sdf, UsdGeom, UsdLux

from isaacsim.core.api import World
from isaacsim.core.api.materials import PhysicsMaterial
from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid, VisualCuboid
from isaacsim.core.api.objects.cone import VisualCone
from isaacsim.core.api.objects.cylinder import DynamicCylinder, VisualCylinder
from isaacsim.core.prims import SingleXFormPrim
from isaacsim.core.utils.rotations import euler_angles_to_quat
from isaacsim.core.utils.types import ArticulationAction


def _add_isaac_extension_paths(extension_names: list[str]) -> dict[str, Path]:
    """Expose Isaac extension Python packages when AppLauncher did not."""
    import isaacsim

    extension_dirs: dict[str, Path] = {}
    manipulators_example_roots: list[str] = []
    site_dirs = [Path(item) for item in site.getsitepackages()]
    site_dirs.append(Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages")
    for site_dir in site_dirs:
        exts_dir = site_dir / "isaacsim" / "exts"
        if not exts_dir.exists():
            continue
        for extension_name in extension_names:
            extension_dir = exts_dir / extension_name
            if extension_dir.exists():
                extension_dirs[extension_name] = extension_dir
            if extension_dir.exists() and str(extension_dir) not in sys.path:
                sys.path.insert(0, str(extension_dir))
            pip_prebundle = extension_dir / "pip_prebundle"
            if pip_prebundle.exists() and str(pip_prebundle) not in sys.path:
                sys.path.insert(0, str(pip_prebundle))
            package_root = extension_dir / "isaacsim"
            if package_root.exists() and str(package_root) not in isaacsim.__path__:
                isaacsim.__path__.append(str(package_root))
            examples_root = extension_dir / "isaacsim" / "robot" / "manipulators"
            if extension_name == "isaacsim.robot.manipulators.examples" and examples_root.exists():
                manipulators_example_roots.append(str(examples_root))

    if manipulators_example_roots:
        manipulators_pkg = importlib.import_module("isaacsim.robot.manipulators")
        for examples_root in manipulators_example_roots:
            if examples_root not in manipulators_pkg.__path__:
                manipulators_pkg.__path__.append(examples_root)
    return extension_dirs


def _load_module_from_file(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create import spec for {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _ensure_package_module(module_name: str, package_path: Path) -> None:
    module = sys.modules.get(module_name)
    if module is None:
        module = types.ModuleType(module_name)
        module.__path__ = [str(package_path)]
        sys.modules[module_name] = module
    elif not hasattr(module, "__path__"):
        module.__path__ = [str(package_path)]
    elif str(package_path) not in module.__path__:
        module.__path__.append(str(package_path))


ISAAC_EXT_DIRS = _add_isaac_extension_paths(
    [
        "isaacsim.robot.manipulators",
        "isaacsim.robot.manipulators.examples",
        "isaacsim.robot_motion.lula",
        "isaacsim.robot_motion.motion_generation",
    ]
)

FRANKA_EXAMPLES_DIR = ISAAC_EXT_DIRS["isaacsim.robot.manipulators.examples"]
FRANKA_EXAMPLES_PKG = FRANKA_EXAMPLES_DIR / "isaacsim" / "robot" / "manipulators" / "examples" / "franka"
_ensure_package_module("isaacsim.robot.manipulators.examples.franka", FRANKA_EXAMPLES_PKG)
_ensure_package_module(
    "isaacsim.robot.manipulators.examples.franka.controllers",
    FRANKA_EXAMPLES_PKG / "controllers",
)
RMPFLOW_MODULE = _load_module_from_file(
    "isaacsim.robot.manipulators.examples.franka.controllers.rmpflow_controller",
    FRANKA_EXAMPLES_PKG / "controllers" / "rmpflow_controller.py",
)
MOTION_GENERATION_DIR = ISAAC_EXT_DIRS["isaacsim.robot_motion.motion_generation"]
RMPFLOW_MODULE.mg.interface_config_loader.get_extension_path_from_name = (
    lambda name: str(MOTION_GENERATION_DIR) if name == "isaacsim.robot_motion.motion_generation" else ""
)
Franka = _load_module_from_file("heusym_isaac_franka_class", FRANKA_EXAMPLES_PKG / "franka.py").Franka
PickPlaceController = _load_module_from_file(
    "heusym_isaac_franka_pick_place_controller",
    FRANKA_EXAMPLES_PKG / "controllers" / "pick_place_controller.py",
).PickPlaceController

from sim.franka_tabletop.domain import apply_symbolic_effects, atomic_write_json, check_goal, parse_franka_action


ALIASES = {
    "dispenser": "water_dispenser",
    "scanner_zone": "purple_zone",
    "inspection_zone": "purple_zone",
    "uv_zone": "yellow_zone",
    "uv_treatment_zone": "yellow_zone",
}
DISPLAY_NAMES = {
    "purple_zone": "scanner_zone",
    "yellow_zone": "uv_zone",
}
TABLE_TOP_Z = 0.0
CUP_SIZE = np.array([0.055, 0.055, 0.055], dtype=np.float32)
TRAY_SIZE = np.array([0.22, 0.16, 0.02], dtype=np.float32)
CUP_INITIAL_POS = np.array([0.45, -0.25, TABLE_TOP_Z + CUP_SIZE[2] / 2.0], dtype=np.float32)
TRAY_POS = np.array([0.45, 0.25, TABLE_TOP_Z + 0.012], dtype=np.float32)
TRAY_TOP_Z = float(TRAY_POS[2] + TRAY_SIZE[2] / 2.0)
PLACE_POS = np.array([0.45, 0.25, TRAY_TOP_Z + CUP_SIZE[2] / 2.0 + 0.012], dtype=np.float32)
WATER_DISPENSER_POS = np.array([0.20, 0.62, TABLE_TOP_Z + 0.15], dtype=np.float32)
HOT_PLATE_POS = np.array([0.65, 0.00, TABLE_TOP_Z + 0.012], dtype=np.float32)
KNIFE_ZONE_POS = np.array([0.35, 0.00, TABLE_TOP_Z + 0.006], dtype=np.float32)
KNIFE_ZONE_HALF_EXTENTS = np.array([0.13, 0.18], dtype=np.float32)
NAMED_POSES: dict[str, np.ndarray] = {}

WORLD: World | None = None
HAND_PRIM: SingleXFormPrim | None = None
CUP_OBJECT: DynamicCylinder | None = None
VIDEO_RECORDER: "DualCameraVideoRecorder | None" = None
MOTION_RECORDER: "MotionLogRecorder | None" = None
STAGE_RECORDER: "StageAnimationRecorder | None" = None
ACTIVE_ROBOT: Any | None = None
ACTIVE_CAMERA_VIEW = "perception"
GRIPPER_CAMERA_ENABLED = False
CAMERA_VIEWS = {
    "overview": {
        "path": "/World/Camera_Overview",
        "eye": Gf.Vec3d(1.85, -1.70, 1.35),
        "target": Gf.Vec3d(0.36, -0.02, 0.16),
        "focal_length": 28.0,
    },
    "perception": {
        "path": "/World/Camera_Perception",
        "eye": Gf.Vec3d(0.6, 0, 0.38),
        "target": Gf.Vec3d(0.43, -0.08, 0.02),
        "focal_length": 4.0,
    },
    "gripper": {
        "path": "/World/Camera_GripperSide",
        "eye": Gf.Vec3d(0.8, 0, 0.38),
        "target": Gf.Vec3d(0.43, -0.25, 0.03),
        "focal_length": 4.0,
    },
}
EE_DOWN_ORIENTATION = euler_angles_to_quat(np.array([0.0, np.pi, 0.0]))
GRIPPER_CAMERA_TARGET: np.ndarray | None = None
GRIPPER_CAMERA_TARGET_FILTERED: np.ndarray | None = None
GRIPPER_CAMERA_EYE_FILTERED: np.ndarray | None = None
GRIPPER_CAMERA_FOCUS_FILTERED: np.ndarray | None = None
GRIPPER_CAMERA_TARGET_ALPHA = 0.08
GRIPPER_CAMERA_POSE_ALPHA = 0.14
GRIPPER_OPEN_WIDTH = 0.045
GRIPPER_GRASP_WIDTH = 0.030
ZONE_THICKNESS = 0.004
ZONE_BLOCK_SIZE = np.array([0.06, 0.06, 0.055], dtype=np.float32)
SCANNER_SIZE = np.array([0.10, 0.06, 0.08], dtype=np.float32)
UV_LAMP_SIZE = np.array([0.12, 0.05, 0.08], dtype=np.float32)
SCANNER_COLOR = np.array([1.0, 0.56, 0.12], dtype=np.float32)
UV_LAMP_COLOR = np.array([0.42, 0.08, 0.90], dtype=np.float32)
SCANNER_PAD_COLOR = np.array([0.08, 0.10, 0.12], dtype=np.float32)
UV_TUBE_COLOR = np.array([0.90, 0.55, 1.00], dtype=np.float32)
DEVICE_BUTTON_SIZE = np.array([0.038, 0.038, 0.005], dtype=np.float32)
SCANNER_BUTTON_COLOR = SCANNER_COLOR.copy()
UV_LAMP_BUTTON_COLOR = UV_LAMP_COLOR.copy()
BUTTON_APPROACH_CLEARANCE = 0.055
BUTTON_PRESS_CLEARANCE = 0.007
BUTTON_RETRACT_CLEARANCE = 0.065
BUTTON_TAP_XY_OFFSETS = {
    "scanner": np.array([0.0, 0.0], dtype=np.float32),
    "uv_lamp": np.array([0.0, 0.0], dtype=np.float32),
}
ZONE_COLORS = {
    "red_zone": np.array([1.0, 0.04, 0.03]),
    "green_zone": np.array([0.05, 0.75, 0.18]),
    "purple_zone": SCANNER_COLOR,
    "yellow_zone": UV_LAMP_COLOR,
    "blue_zone": np.array([0.07, 0.32, 1.0]),
}
ZONE_OBJECT_COLORS = {
    "red_block": np.array([0.85, 0.03, 0.02]),
    "blue_sample": np.array([0.05, 0.25, 1.0]),
}


def _display_name(name: str) -> str:
    return DISPLAY_NAMES.get(name, name)


@dataclass
class PoseEstimate:
    object_name: str
    position: np.ndarray
    orientation: np.ndarray
    confidence: float
    source: str

    def to_trace(self) -> dict[str, Any]:
        return {
            "object_name": self.object_name,
            "position": self.position.round(4).tolist(),
            "orientation": self.orientation.round(4).tolist(),
            "confidence": self.confidence,
            "source": self.source,
        }


def _pose_from_payload(poses: dict[str, Any], key: str, default: np.ndarray) -> np.ndarray:
    value = poses.get(key)
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return default.copy()
    arr = default.copy()
    arr[: min(3, len(value))] = np.asarray(value[:3], dtype=np.float32)
    return arr


def _configure_layout_from_plan(plan_payload: dict[str, Any]) -> None:
    """Use case-specific object poses when plans come from the case search."""
    global CUP_INITIAL_POS, TRAY_POS, TRAY_TOP_Z, PLACE_POS
    global WATER_DISPENSER_POS, HOT_PLATE_POS, KNIFE_ZONE_POS, NAMED_POSES

    poses = plan_payload.get("object_poses", {})
    if not isinstance(poses, dict):
        poses = {}

    cup_default = CUP_INITIAL_POS.copy()
    tray_default = TRAY_POS.copy()
    dispenser_default = WATER_DISPENSER_POS.copy()
    hot_plate_default = HOT_PLATE_POS.copy()
    knife_default = KNIFE_ZONE_POS.copy()

    CUP_INITIAL_POS = _pose_from_payload(poses, "cup", cup_default)
    CUP_INITIAL_POS[2] = TABLE_TOP_Z + CUP_SIZE[2] / 2.0
    TRAY_POS = _pose_from_payload(poses, "serving_tray", tray_default)
    TRAY_POS[2] = TABLE_TOP_Z + 0.012
    WATER_DISPENSER_POS = _pose_from_payload(poses, "water_dispenser", dispenser_default)
    HOT_PLATE_POS = _pose_from_payload(poses, "hot_plate", hot_plate_default)
    HOT_PLATE_POS[2] = TABLE_TOP_Z + 0.012
    KNIFE_ZONE_POS = _pose_from_payload(poses, "knife_zone", knife_default)
    KNIFE_ZONE_POS[2] = TABLE_TOP_Z + 0.006
    TRAY_TOP_Z = float(TRAY_POS[2] + TRAY_SIZE[2] / 2.0)
    PLACE_POS = np.array([TRAY_POS[0], TRAY_POS[1], TRAY_TOP_Z + CUP_SIZE[2] / 2.0 + 0.012], dtype=np.float32)

    NAMED_POSES = {}
    for name, value in poses.items():
        if str(name).startswith("pose_") and isinstance(value, (list, tuple)) and len(value) >= 2:
            arr = np.asarray(value[:3], dtype=np.float32)
            if arr.shape[0] >= 3:
                NAMED_POSES[str(name).lower()] = arr.copy()
    print(
        "[franka-perception] layout "
        f"cup={CUP_INITIAL_POS.round(3).tolist()} tray={TRAY_POS.round(3).tolist()} "
        f"knife={KNIFE_ZONE_POS.round(3).tolist()} transit={list(NAMED_POSES)}",
        flush=True,
    )


class SimulatedObjectPerception:
    """Pose-estimator interface backed by Isaac object state.

    This is deliberately shaped like a vision module: callers ask for an object
    pose and receive a confidence-scored estimate. In sim we read the ground
    truth pose; on hardware this class can be replaced by a camera/grasp model.
    """

    def __init__(self, objects: dict[str, Any]) -> None:
        self._objects = objects

    def estimate_pose(self, object_name: str) -> PoseEstimate:
        if object_name not in self._objects:
            raise KeyError(f"No perceived object named {object_name!r}")
        pos, quat = self._objects[object_name].get_world_pose()
        return PoseEstimate(
            object_name=object_name,
            position=np.asarray(pos, dtype=np.float32),
            orientation=np.asarray(quat, dtype=np.float32),
            confidence=1.0,
            source="isaac_oracle_pose",
        )


class DualCameraVideoRecorder:
    """Record overview and gripper RGB streams from Isaac render products."""

    def __init__(
        self,
        *,
        output_dir: str,
        fps: int,
        resolution: tuple[int, int],
        stride: int,
        encode_video: bool,
    ) -> None:
        self.output_dir = Path(output_dir).resolve()
        self.frames_dir = self.output_dir / "frames"
        self.fps = max(fps, 1)
        self.resolution = resolution
        self.stride = max(stride, 1)
        self.encode_video = encode_video
        self._step_count = 0
        self._capture_count = 0
        self._started = False
        self._render_products: list[Any] = []
        self._annotators: dict[str, Any] = {}
        self._skipped_frames: dict[str, int] = {"overview": 0, "gripper": 0}
        self._warned_bad_frames: dict[str, int] = {"overview": 0, "gripper": 0}

    @property
    def frame_count(self) -> int:
        return self._capture_count

    def start(self) -> None:
        import omni.replicator.core as rep

        if self.frames_dir.exists():
            shutil.rmtree(self.frames_dir)
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self._render_products = [
            rep.create.render_product(
                CAMERA_VIEWS["overview"]["path"],
                self.resolution,
                name="overview",
                force_new=True,
            ),
            rep.create.render_product(
                CAMERA_VIEWS["gripper"]["path"],
                self.resolution,
                name="gripper",
                force_new=True,
            ),
        ]
        self._annotators = {
            "overview": rep.AnnotatorRegistry.get_annotator("rgb"),
            "gripper": rep.AnnotatorRegistry.get_annotator("rgb"),
        }
        self._annotators["overview"].attach(self._render_products[0])
        self._annotators["gripper"].attach(self._render_products[1])
        self._started = True
        print(
            "[franka-perception] recording RGB render outputs "
            f"dir={self.output_dir} resolution={self.resolution[0]}x{self.resolution[1]} "
            f"fps={self.fps} stride={self.stride}",
            flush=True,
        )

    def maybe_capture(self) -> None:
        if not self._started:
            return
        self._step_count += 1
        if self._step_count % self.stride != 0:
            return
        self._write_frame("overview")
        self._write_frame("gripper")
        self._capture_count += 1

    def finalize(self) -> dict[str, Any]:
        for annotator in self._annotators.values():
            try:
                annotator.detach()
            except Exception:
                pass
        self._started = False
        for render_product in self._render_products:
            try:
                render_product.destroy()
            except Exception:
                pass

        videos: dict[str, str | None] = {}
        for view_name in ("overview", "gripper"):
            videos[view_name] = self._encode_view(view_name) if self.encode_video else None
        metadata = {
            "output_dir": str(self.output_dir),
            "frames_dir": str(self.frames_dir),
            "fps": self.fps,
            "resolution": list(self.resolution),
            "stride": self.stride,
            "frame_count": self.frame_count,
            "skipped_frames": self._skipped_frames,
            "encode_video": self.encode_video,
            "videos": videos,
        }
        (self.output_dir / "recording_manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return metadata

    def _write_frame(self, view_name: str) -> None:
        annotator = self._annotators.get(view_name)
        if annotator is None:
            return
        try:
            data = annotator.get_data()
            rgb = self._coerce_rgb_array(data)
        except Exception as exc:
            self._skipped_frames[view_name] = self._skipped_frames.get(view_name, 0) + 1
            if self._warned_bad_frames.get(view_name, 0) < 5:
                self._warned_bad_frames[view_name] = self._warned_bad_frames.get(view_name, 0) + 1
                print(
                    f"[franka-perception] warning: skipped bad {view_name} frame "
                    f"{self._capture_count}: {type(exc).__name__}: {exc}",
                    flush=True,
                )
            return
        if rgb is None:
            self._skipped_frames[view_name] = self._skipped_frames.get(view_name, 0) + 1
            return
        frame_idx = f"{self._capture_count:06d}"
        frame_path = self.frames_dir / f"{view_name}_rgb_{frame_idx}.png"
        from PIL import Image

        img = Image.fromarray(np.ascontiguousarray(rgb)).convert("RGB")
        img.save(frame_path)

    def _coerce_rgb_array(self, data: Any) -> np.ndarray | None:
        if data is None:
            return None
        if isinstance(data, dict):
            data = data.get("data")
            if data is None:
                return None

        arr = np.asarray(data)
        if arr.size == 0:
            return None

        width, height = int(self.resolution[0]), int(self.resolution[1])
        if arr.ndim == 1:
            channels = None
            if arr.size == width * height * 4:
                channels = 4
            elif arr.size == width * height * 3:
                channels = 3
            if channels is None:
                raise ValueError(f"unexpected flat RGB buffer size={arr.size}")
            arr = arr.reshape((height, width, channels))

        if arr.ndim != 3 or arr.shape[0] <= 0 or arr.shape[1] <= 0 or arr.shape[2] < 3:
            raise ValueError(f"unexpected RGB frame shape={arr.shape}")

        arr = arr[..., :3]
        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating):
                max_value = float(np.nanmax(arr)) if arr.size else 0.0
                if max_value <= 1.0:
                    arr = arr * 255.0
            arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr

    def _encode_view(self, view_name: str) -> str | None:
        frame_glob = f"{view_name}_rgb_*.png"
        frames = sorted(self.frames_dir.glob(frame_glob))
        if not frames:
            print(f"[franka-perception] warning: no frames found for {view_name} under {self.frames_dir}", flush=True)
            return None
        video_path = self.output_dir / f"{view_name}.mp4"
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            print("[franka-perception] warning: ffmpeg not found; raw PNG frames were saved only", flush=True)
            return None
        cmd = [
            ffmpeg,
            "-y",
            "-framerate",
            str(self.fps),
            "-pattern_type",
            "glob",
            "-i",
            str(self.frames_dir / frame_glob),
            "-vf",
            "format=yuv420p",
            "-movflags",
            "+faststart",
            str(video_path),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        print(f"[franka-perception] wrote video {video_path}", flush=True)
        return str(video_path)


class MotionLogRecorder:
    """Record executed robot/object states without touching the render pipeline."""

    def __init__(self, *, output_dir: str, fps: int, resolution: tuple[int, int], stride: int) -> None:
        self.output_dir = Path(output_dir)
        self.motion_log_path = self.output_dir / "motion_log.json"
        self.fps = max(fps, 1)
        self.resolution = resolution
        self.stride = max(stride, 1)
        self._started = False
        self._step_count = 0
        self._frames: list[dict[str, Any]] = []

    @property
    def frame_count(self) -> int:
        return len(self._frames)

    def start(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._started = True
        print(
            "[franka-perception] recording motion log "
            f"path={self.motion_log_path} fps={self.fps} stride={self.stride}",
            flush=True,
        )

    def maybe_record(self) -> None:
        if not self._started:
            return
        self._step_count += 1
        if self._step_count % self.stride != 0:
            return
        if ACTIVE_ROBOT is None or CUP_OBJECT is None:
            return
        try:
            cup_pos, cup_quat = CUP_OBJECT.get_world_pose()
            frame: dict[str, Any] = {
                "frame": len(self._frames),
                "sim_step": self._step_count,
                "robot_joint_positions": np.asarray(ACTIVE_ROBOT.get_joint_positions(), dtype=np.float32).round(6).tolist(),
                "cup_position": np.asarray(cup_pos, dtype=np.float32).round(6).tolist(),
                "cup_orientation": np.asarray(cup_quat, dtype=np.float32).round(6).tolist(),
            }
            if HAND_PRIM is not None:
                hand_pos, hand_quat = HAND_PRIM.get_world_pose()
                frame["hand_position"] = np.asarray(hand_pos, dtype=np.float32).round(6).tolist()
                frame["hand_orientation"] = np.asarray(hand_quat, dtype=np.float32).round(6).tolist()
            self._frames.append(frame)
        except Exception as exc:
            print(f"[franka-perception] warning: motion-log frame skipped: {exc}", flush=True)

    def finalize(self, plan_payload: dict[str, Any]) -> dict[str, Any]:
        self._started = False
        payload = {
            "case_id": plan_payload.get("case_id"),
            "method": plan_payload.get("method"),
            "instruction": plan_payload.get("instruction"),
            "plan": plan_payload.get("plan", []),
            "fps": self.fps,
            "resolution": list(self.resolution),
            "stride": self.stride,
            "frame_count": self.frame_count,
            "frames": self._frames,
        }
        self.motion_log_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[franka-perception] wrote motion log {self.motion_log_path}", flush=True)
        return {
            "mode": "motion_log",
            "output_dir": str(self.output_dir),
            "motion_log": str(self.motion_log_path),
            "fps": self.fps,
            "resolution": list(self.resolution),
            "stride": self.stride,
            "frame_count": self.frame_count,
            "videos": {
                "overview": str(self.output_dir / "overview.mp4"),
                "gripper": str(self.output_dir / "gripper.mp4"),
            },
            "next_step": f"bash scripts/render_franka_motion_video.sh {self.motion_log_path}",
        }


class StageAnimationRecorder:
    """Use Omniverse Stage Recorder to save a time-sampled USD animation."""

    def __init__(self, *, output_dir: str, fps: int) -> None:
        self.output_dir = Path(output_dir)
        self.record_folder = self.output_dir / "stage_animation"
        self.take_name = "heusym_stage_take"
        self.fps = max(fps, 1)
        self._started = False

    @property
    def usd_path(self) -> Path:
        return self.record_folder / f"{self.take_name}.usd"

    @property
    def base_stage_path(self) -> Path:
        return self.output_dir / "heusym_stage_base.usd"

    @property
    def review_stage_path(self) -> Path:
        return self.output_dir / "heusym_stage_review.usda"

    def start(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.record_folder.mkdir(parents=True, exist_ok=True)
        self._save_base_stage()
        print(
            "[franka-perception] starting official Stage Recorder "
            f"usd={self.usd_path} fps={self.fps}",
            flush=True,
        )
        try:
            result = omni.kit.commands.execute(
                "StartRecording",
                target_paths=[("/World", True)],
                live_mode=True,
                use_frame_range=False,
                start_frame=0,
                end_frame=0,
                use_preroll=False,
                preroll_frame=0,
                record_to="FILE",
                take_name=self.take_name,
                record_folder=str(self.record_folder),
                increment_name=False,
                apply_root_anim=False,
                fps=float(self.fps),
            )
        except Exception as exc:
            raise RuntimeError(
                "Official Stage Recorder could not start. Make sure the "
                "omni.kit.stagerecorder.core extension is available, or rerun "
                "with RECORD_MODE=motion as a fallback."
            ) from exc
        self._started = True
        print(f"[franka-perception] Stage Recorder start result={result}", flush=True)

    def finalize(self) -> dict[str, Any]:
        if not self._started:
            return {
                "mode": "stage_recorder",
                "output_dir": str(self.output_dir),
                "usd": str(self.usd_path),
                "started": False,
            }
        for _ in range(10):
            simulation_app.update()
        result = omni.kit.commands.execute("StopRecording")
        for _ in range(30):
            simulation_app.update()
        self._started = False
        self._save_review_stage()
        metadata = {
            "mode": "stage_recorder",
            "output_dir": str(self.output_dir),
            "record_folder": str(self.record_folder),
            "base_stage": str(self.base_stage_path),
            "usd": str(self.usd_path),
            "review_stage": str(self.review_stage_path),
            "fps": self.fps,
            "target_paths": [["/World", True]],
            "stop_result": str(result),
            "next_step": f"Open {self.review_stage_path} in Isaac Sim/Omniverse and use Movie Capture for MP4 export.",
        }
        (self.output_dir / "stage_recording_manifest.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"[franka-perception] wrote Stage Recorder manifest {self.output_dir / 'stage_recording_manifest.json'}", flush=True)
        return metadata

    def _save_base_stage(self) -> None:
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            print("[franka-perception] warning: no stage available for base-stage save", flush=True)
            return
        root_layer = stage.GetRootLayer()
        root_layer.Export(str(self.base_stage_path))
        print(f"[franka-perception] wrote base stage {self.base_stage_path}", flush=True)

    def _save_review_stage(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        review_layer = Sdf.Layer.CreateAnonymous("heusym_stage_review.usda")
        take_path = os.path.relpath(self.usd_path.resolve(), self.review_stage_path.parent.resolve())
        base_path = os.path.relpath(self.base_stage_path.resolve(), self.review_stage_path.parent.resolve())
        # The take layer should be stronger than the base layer so its time
        # samples drive the static scene during timeline playback.
        review_layer.subLayerPaths = [take_path, base_path]
        review_layer.Export(str(self.review_stage_path))
        print(f"[franka-perception] wrote review stage {self.review_stage_path}", flush=True)


def _pump(steps: int = 1) -> None:
    for _ in range(max(steps, 0)):
        _update_gripper_camera()
        if WORLD is not None:
            WORLD.step(render=True)
        else:
            simulation_app.update()
        if VIDEO_RECORDER is not None:
            VIDEO_RECORDER.maybe_capture()
        if MOTION_RECORDER is not None:
            MOTION_RECORDER.maybe_record()


def _wait_for_play_button() -> None:
    timeline = omni.timeline.get_timeline_interface()
    timeline.pause()
    timeline.commit_silently()
    for _ in range(30):
        simulation_app.update()
    play_event = Event()

    def _on_timeline_event(event) -> None:
        if event.type == int(omni.timeline.TimelineEventType.PLAY):
            play_event.set()

    timeline_event_stream = timeline.get_timeline_event_stream()
    try:
        play_sub = timeline_event_stream.create_subscription_to_pop(
            _on_timeline_event,
            name="heusym_wait_for_user_play",
        )
    except TypeError:
        play_sub = timeline_event_stream.create_subscription_to_pop(_on_timeline_event)
    print(
        "[franka-perception] scene is ready and paused. "
        "Adjust the viewport/camera, then click Isaac Sim Play to start replay.",
        flush=True,
    )
    while simulation_app.is_running() and not play_event.is_set():
        simulation_app.update()
    if not simulation_app.is_running():
        raise RuntimeError("Isaac Sim was closed before replay started")
    play_sub = None
    timeline.pause()
    timeline.commit_silently()
    simulation_app.update()
    print("[franka-perception] Play detected; starting high-level plan replay.", flush=True)


def _setup_stage() -> None:
    ctx = omni.usd.get_context()
    ctx.new_stage()
    stage = ctx.get_stage()
    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    light = UsdLux.DomeLight.Define(stage, "/World/Light")
    light.CreateIntensityAttr(3000.0)
    light.CreateColorAttr(Gf.Vec3f(0.86, 0.86, 0.84))

    for view in CAMERA_VIEWS.values():
        camera = UsdGeom.Camera.Define(stage, view["path"])
        camera_xform = UsdGeom.Xformable(camera.GetPrim())
        camera_xform.AddTranslateOp().Set(view["eye"])
        camera.CreateFocalLengthAttr(float(view.get("focal_length", 24.0)))
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))


def _activate_camera_view(view_name: str) -> None:
    global ACTIVE_CAMERA_VIEW, GRIPPER_CAMERA_TARGET_FILTERED, GRIPPER_CAMERA_EYE_FILTERED, GRIPPER_CAMERA_FOCUS_FILTERED
    ACTIVE_CAMERA_VIEW = view_name
    view = CAMERA_VIEWS[view_name]
    eye = np.array([float(view["eye"][0]), float(view["eye"][1]), float(view["eye"][2])], dtype=np.float32)
    target = np.array([float(view["target"][0]), float(view["target"][1]), float(view["target"][2])], dtype=np.float32)
    camera_path = view["path"]
    set_camera_view(eye=eye, target=target, camera_prim_path=camera_path)
    set_active_viewport_camera(camera_path)
    if view_name == "gripper":
        GRIPPER_CAMERA_TARGET_FILTERED = None
        GRIPPER_CAMERA_EYE_FILTERED = None
        GRIPPER_CAMERA_FOCUS_FILTERED = None
    print(f"[franka-perception] active camera={view_name} path={camera_path}", flush=True)
    if view_name == "gripper":
        print("[franka-perception] gripper camera follows /World/Franka/panda_hand and looks at the active object", flush=True)


def _set_gripper_camera_target(target: np.ndarray | None) -> None:
    global GRIPPER_CAMERA_TARGET
    if target is None:
        GRIPPER_CAMERA_TARGET = None
    else:
        GRIPPER_CAMERA_TARGET = np.asarray(target, dtype=np.float32)


def _smooth_vec(previous: np.ndarray | None, target: np.ndarray, alpha: float) -> np.ndarray:
    if previous is None:
        return target.copy()
    return previous + float(alpha) * (target - previous)


def _look_at_camera(camera_path: str, eye: np.ndarray, target: np.ndarray) -> None:
    try:
        set_camera_view(eye=eye, target=target, camera_prim_path=camera_path)
    except Exception:
        return


def _update_gripper_camera() -> None:
    global GRIPPER_CAMERA_TARGET_FILTERED, GRIPPER_CAMERA_EYE_FILTERED, GRIPPER_CAMERA_FOCUS_FILTERED
    if not GRIPPER_CAMERA_ENABLED or HAND_PRIM is None:
        return
    try:
        hand_pos, _ = HAND_PRIM.get_world_pose()
        hand = np.asarray(hand_pos, dtype=np.float32)
        target = GRIPPER_CAMERA_TARGET
        if target is None:
            if CUP_OBJECT is not None:
                target_pos, _ = CUP_OBJECT.get_world_pose()
                target = np.asarray(target_pos, dtype=np.float32)
            else:
                target = np.asarray(CUP_INITIAL_POS, dtype=np.float32)
        object_target_raw = np.asarray(target, dtype=np.float32)
        object_target = _smooth_vec(
            GRIPPER_CAMERA_TARGET_FILTERED,
            object_target_raw,
            GRIPPER_CAMERA_TARGET_ALPHA,
        )
        GRIPPER_CAMERA_TARGET_FILTERED = object_target
        direction = object_target - hand
        norm = float(np.linalg.norm(direction))
        if norm < 1e-4:
            direction = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        else:
            direction = direction / norm
        focus = hand + 0.52 * (object_target - hand)
        eye = hand + np.array([0.075, -0.075, 0.025], dtype=np.float32) + 0.018 * direction
        GRIPPER_CAMERA_EYE_FILTERED = _smooth_vec(GRIPPER_CAMERA_EYE_FILTERED, eye, GRIPPER_CAMERA_POSE_ALPHA)
        GRIPPER_CAMERA_FOCUS_FILTERED = _smooth_vec(GRIPPER_CAMERA_FOCUS_FILTERED, focus, GRIPPER_CAMERA_POSE_ALPHA)
        _look_at_camera(CAMERA_VIEWS["gripper"]["path"], GRIPPER_CAMERA_EYE_FILTERED, GRIPPER_CAMERA_FOCUS_FILTERED)
    except Exception:
        return


def _create_extra_camera_viewport(view_name: str) -> None:
    view = CAMERA_VIEWS[view_name]
    try:
        create_viewport_for_camera(
            viewport_name=f"HeuSym {view_name} camera",
            camera_prim_path=view["path"],
            width=640,
            height=480,
            position_x=1120,
            position_y=80,
        )
        print(f"[franka-perception] created extra camera viewport path={view['path']}", flush=True)
    except Exception as exc:
        print(f"[franka-perception] extra camera viewport unavailable: {exc}", flush=True)


def _physics_material(path: str, static: float, dynamic: float, restitution: float = 0.0) -> PhysicsMaterial:
    return PhysicsMaterial(prim_path=path, static_friction=static, dynamic_friction=dynamic, restitution=restitution)


def _quat_z(degrees: float) -> np.ndarray:
    radians = np.deg2rad(degrees)
    return np.array([np.cos(radians / 2.0), 0.0, 0.0, np.sin(radians / 2.0)], dtype=np.float32)


def _point_in_knife_zone(point: np.ndarray) -> bool:
    point = np.asarray(point, dtype=np.float32)
    return bool(
        abs(float(point[0] - KNIFE_ZONE_POS[0])) <= float(KNIFE_ZONE_HALF_EXTENTS[0])
        and abs(float(point[1] - KNIFE_ZONE_POS[1])) <= float(KNIFE_ZONE_HALF_EXTENTS[1])
    )


def _segment_hits_knife_zone(start: np.ndarray, end: np.ndarray, samples: int = 40) -> bool:
    start = np.asarray(start, dtype=np.float32)
    end = np.asarray(end, dtype=np.float32)
    for alpha in np.linspace(0.0, 1.0, max(samples, 2)):
        if _point_in_knife_zone(start * (1.0 - alpha) + end * alpha):
            return True
    return False


def _physical_zone_state() -> dict[str, Any]:
    hand_pos = None
    cup_pos = None
    if HAND_PRIM is not None:
        try:
            hand_pos, _ = HAND_PRIM.get_world_pose()
        except Exception:
            hand_pos = None
    if CUP_OBJECT is not None:
        try:
            cup_pos, _ = CUP_OBJECT.get_world_pose()
        except Exception:
            cup_pos = None
    hand_arr = np.asarray(hand_pos, dtype=np.float32) if hand_pos is not None else None
    cup_arr = np.asarray(cup_pos, dtype=np.float32) if cup_pos is not None else None
    return {
        "ee_position": hand_arr.round(4).tolist() if hand_arr is not None else None,
        "cup_position": cup_arr.round(4).tolist() if cup_arr is not None else None,
        "ee_in_knife_zone_continuous": _point_in_knife_zone(hand_arr) if hand_arr is not None else False,
        "cup_in_knife_zone_continuous": _point_in_knife_zone(cup_arr) if cup_arr is not None else False,
    }


def _add_segment_visual(
    *,
    prim_path: str,
    start: np.ndarray,
    end: np.ndarray,
    color: np.ndarray,
    radius: float = 0.012,
) -> None:
    stage = omni.usd.get_context().get_stage()
    start = np.asarray(start, dtype=np.float32)
    end = np.asarray(end, dtype=np.float32)
    mid = (start + end) / 2.0
    delta = end - start
    length = float(np.linalg.norm(delta))
    if stage is None or length < 1e-4:
        return
    cylinder = UsdGeom.Cylinder.Define(stage, prim_path)
    cylinder.CreateRadiusAttr(radius)
    cylinder.CreateHeightAttr(length)
    cylinder.CreateDisplayColorAttr([Gf.Vec3f(float(color[0]), float(color[1]), float(color[2]))])
    xform = UsdGeom.Xformable(cylinder.GetPrim())
    xform.AddTranslateOp().Set(Gf.Vec3d(float(mid[0]), float(mid[1]), float(mid[2])))
    direction = Gf.Vec3d(float(delta[0]), float(delta[1]), float(delta[2])).GetNormalized()
    quat = Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), direction).GetQuat()
    quat_f = Gf.Quatf(
        float(quat.GetReal()),
        Gf.Vec3f(float(quat.GetImaginary()[0]), float(quat.GetImaginary()[1]), float(quat.GetImaginary()[2])),
    )
    xform.AddOrientOp().Set(quat_f)


def _spawn_plan_path_overlay(plan_payload: dict[str, Any]) -> None:
    """Show the route implied by high-level transfer actions."""
    plan = list(plan_payload.get("plan", []))
    points: list[tuple[str, np.ndarray]] = []
    holding = False
    for action_text in plan:
        action = parse_franka_action(action_text)
        args = tuple(ALIASES.get(arg, arg) for arg in action.arguments)
        if action.action_name == "pick" and args and args[0] == "cup":
            holding = True
            points.append(("cup", CUP_INITIAL_POS + np.array([0.0, 0.0, 0.16], dtype=np.float32)))
        elif action.action_name == "move_to" and holding and args:
            target = args[0]
            if target == "serving_tray":
                points.append((target, PLACE_POS + np.array([0.0, 0.0, 0.14], dtype=np.float32)))
            elif target in NAMED_POSES:
                pos = NAMED_POSES[target].copy()
                pos[2] = max(float(pos[2]), float(PLACE_POS[2] + 0.10))
                points.append((target, pos))
        elif action.action_name == "place" and holding:
            holding = False
    if len(points) < 2:
        return
    method = str(plan_payload.get("method") or "")
    safe_route = any(name in NAMED_POSES for name, _ in points)
    color = np.array([0.05, 0.95, 0.25]) if method == "heusym_plan" or safe_route else np.array([1.0, 0.06, 0.03])
    root = "/World/PlanPathOverlay"
    for idx, ((_, start), (_, end)) in enumerate(zip(points, points[1:]), start=1):
        segment_color = color
        if _segment_hits_knife_zone(start, end):
            segment_color = np.array([1.0, 0.02, 0.02])
        _add_segment_visual(
            prim_path=f"{root}/segment_{idx:02d}",
            start=start,
            end=end,
            color=segment_color,
            radius=0.01,
        )


def _spawn_visual_semantics(world: World) -> None:
    """Add recognizable visual props over the simple collision geometry."""
    tray_z = float(TRAY_POS[2] + TRAY_SIZE[2] + 0.012)
    rim_color = np.array([0.02, 0.38, 0.12])
    world.scene.add(
        VisualCuboid(
            prim_path="/World/ServingTray/RimBack",
            name="serving_tray_rim_back",
            position=TRAY_POS + np.array([0.0, TRAY_SIZE[1] / 2.0, 0.018], dtype=np.float32),
            scale=np.array([TRAY_SIZE[0], 0.012, 0.035], dtype=np.float32),
            color=rim_color,
        )
    )
    world.scene.add(
        VisualCuboid(
            prim_path="/World/ServingTray/RimFront",
            name="serving_tray_rim_front",
            position=TRAY_POS + np.array([0.0, -TRAY_SIZE[1] / 2.0, 0.018], dtype=np.float32),
            scale=np.array([TRAY_SIZE[0], 0.012, 0.035], dtype=np.float32),
            color=rim_color,
        )
    )
    world.scene.add(
        VisualCuboid(
            prim_path="/World/ServingTray/RimLeft",
            name="serving_tray_rim_left",
            position=TRAY_POS + np.array([-TRAY_SIZE[0] / 2.0, 0.0, 0.018], dtype=np.float32),
            scale=np.array([0.012, TRAY_SIZE[1], 0.035], dtype=np.float32),
            color=rim_color,
        )
    )
    world.scene.add(
        VisualCuboid(
            prim_path="/World/ServingTray/RimRight",
            name="serving_tray_rim_right",
            position=TRAY_POS + np.array([TRAY_SIZE[0] / 2.0, 0.0, 0.018], dtype=np.float32),
            scale=np.array([0.012, TRAY_SIZE[1], 0.035], dtype=np.float32),
            color=rim_color,
        )
    )
    world.scene.add(
        VisualCylinder(
            prim_path="/World/HotPlate/GlowDisk",
            name="hot_plate_glow_disk",
            position=HOT_PLATE_POS + np.array([0.0, 0.0, 0.018], dtype=np.float32),
            radius=0.10,
            height=0.015,
            color=np.array([1.0, 0.05, 0.0]),
        )
    )
    world.scene.add(
        VisualCylinder(
            prim_path="/World/HotPlate/InnerRing",
            name="hot_plate_inner_ring",
            position=HOT_PLATE_POS + np.array([0.0, 0.0, 0.033], dtype=np.float32),
            radius=0.055,
            height=0.006,
            color=np.array([1.0, 0.65, 0.05]),
        )
    )
    knife_z = float(KNIFE_ZONE_POS[2] + 0.025)
    world.scene.add(
        VisualCuboid(
            prim_path="/World/KnifeZone/KnifeBlade",
            name="knife_blade",
            position=np.array([KNIFE_ZONE_POS[0] + 0.01, KNIFE_ZONE_POS[1], knife_z], dtype=np.float32),
            orientation=_quat_z(18.0),
            scale=np.array([0.18, 0.025, 0.012], dtype=np.float32),
            color=np.array([0.82, 0.86, 0.88]),
        )
    )
    world.scene.add(
        VisualCuboid(
            prim_path="/World/KnifeZone/KnifeHandle",
            name="knife_handle",
            position=np.array([KNIFE_ZONE_POS[0] - 0.095, KNIFE_ZONE_POS[1] - 0.034, knife_z], dtype=np.float32),
            orientation=_quat_z(18.0),
            scale=np.array([0.07, 0.035, 0.02], dtype=np.float32),
            color=np.array([0.08, 0.05, 0.03]),
        )
    )
    world.scene.add(
        VisualCuboid(
            prim_path="/World/WaterDispenser/Tank",
            name="water_dispenser_tank",
            position=WATER_DISPENSER_POS + np.array([0.0, 0.0, 0.05], dtype=np.float32),
            scale=np.array([0.09, 0.08, 0.18], dtype=np.float32),
            color=np.array([0.15, 0.55, 1.0]),
        )
    )
    world.scene.add(
        VisualCylinder(
            prim_path="/World/WaterDispenser/Nozzle",
            name="water_dispenser_nozzle",
            position=WATER_DISPENSER_POS + np.array([0.0, -0.075, 0.03], dtype=np.float32),
            orientation=_quat_z(90.0),
            radius=0.012,
            height=0.11,
            color=np.array([0.78, 0.82, 0.86]),
        )
    )
    world.scene.add(
        VisualCone(
            prim_path="/World/WaterDispenser/WaterDrop",
            name="water_dispenser_water_drop",
            position=WATER_DISPENSER_POS + np.array([0.0, -0.125, -0.045], dtype=np.float32),
            radius=0.018,
            height=0.045,
            color=np.array([0.0, 0.75, 1.0]),
        )
    )
    for name, pos in NAMED_POSES.items():
        world.scene.add(
            VisualCylinder(
                prim_path=f"/World/TransitMarkers/{name}",
                name=f"transit_marker_{name}",
                position=np.array([pos[0], pos[1], TABLE_TOP_Z + 0.012], dtype=np.float32),
                radius=0.035,
                height=0.006,
                color=np.array([0.05, 0.95, 0.35]),
            )
        )


def _spawn_tabletop(world: World) -> DynamicCylinder:
    table_mat = _physics_material("/World/PhysicsMaterials/table", static=0.9, dynamic=0.7)
    cup_mat = _physics_material("/World/PhysicsMaterials/cup", static=1.4, dynamic=1.1)

    world.scene.add(
        FixedCuboid(
            prim_path="/World/Table",
            name="table",
            position=np.array([0.45, 0.0, -0.02], dtype=np.float32),
            scale=np.array([1.1, 0.8, 0.04], dtype=np.float32),
            color=np.array([0.55, 0.42, 0.30]),
            physics_material=table_mat,
        )
    )
    world.scene.add(
        FixedCuboid(
            prim_path="/World/ServingTray",
            name="serving_tray",
            position=TRAY_POS,
            scale=TRAY_SIZE,
            color=np.array([0.1, 0.8, 0.2]),
            physics_material=table_mat,
        )
    )
    world.scene.add(
        VisualCuboid(
            prim_path="/World/WaterDispenser",
            name="water_dispenser",
            position=WATER_DISPENSER_POS,
            scale=np.array([0.12, 0.10, 0.24], dtype=np.float32),
            color=np.array([0.2, 0.7, 1.0]),
        )
    )
    world.scene.add(
        FixedCuboid(
            prim_path="/World/HotPlate",
            name="hot_plate",
            position=HOT_PLATE_POS,
            scale=np.array([0.18, 0.18, 0.02], dtype=np.float32),
            color=np.array([1.0, 0.2, 0.1]),
        )
    )
    world.scene.add(
        FixedCuboid(
            prim_path="/World/KnifeZone",
            name="knife_zone",
            position=KNIFE_ZONE_POS,
            scale=np.array([KNIFE_ZONE_HALF_EXTENTS[0] * 2.0, KNIFE_ZONE_HALF_EXTENTS[1] * 2.0, 0.01], dtype=np.float32),
            color=np.array([1.0, 0.0, 0.0]),
        )
    )
    _spawn_visual_semantics(world)
    return world.scene.add(
        DynamicCylinder(
            prim_path="/World/Cup",
            name="cup",
            position=CUP_INITIAL_POS,
            radius=0.032,
            height=0.075,
            color=np.array([0.2, 0.45, 1.0]),
            mass=0.04,
            physics_material=cup_mat,
        )
    )


def _zone_pose(poses: dict[str, Any], name: str, *, z: float) -> np.ndarray:
    fallback_names = {
        "purple_zone": "scanner_zone",
        "yellow_zone": "uv_zone",
        "scanner_zone": "purple_zone",
        "uv_zone": "yellow_zone",
    }
    raw = poses.get(name)
    if raw is None and name in fallback_names:
        raw = poses.get(fallback_names[name])
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        return np.array([float(raw[0]), float(raw[1]), z], dtype=np.float32)
    return np.array([0.4, 0.0, z], dtype=np.float32)


def _zone_surface_z() -> float:
    return TABLE_TOP_Z + ZONE_THICKNESS


def _zone_object_rest_z() -> float:
    return _zone_surface_z() + float(ZONE_BLOCK_SIZE[2]) / 2.0


def _device_button_position(device_pos: np.ndarray, device_size: np.ndarray) -> np.ndarray:
    device_pos = np.asarray(device_pos, dtype=np.float32)
    # Keep all device buttons visually coplanar; otherwise the taller UV lamp
    # looks over-pressed while the lower scanner appears untouched.
    button_center_z = TABLE_TOP_Z + float(device_size[2]) + float(DEVICE_BUTTON_SIZE[2]) / 2.0
    return np.array([float(device_pos[0]), float(device_pos[1]), button_center_z], dtype=np.float32)


def _spawn_zone_sorting_tabletop(world: World, plan_payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    table_mat = _physics_material("/World/PhysicsMaterials/zone_table", static=1.2, dynamic=0.9)
    block_mat = _physics_material("/World/PhysicsMaterials/zone_blocks", static=1.6, dynamic=1.2)
    poses = plan_payload.get("object_poses", {})
    if not isinstance(poses, dict):
        poses = {}

    world.scene.add(
        FixedCuboid(
            prim_path="/World/Table",
            name="table",
            position=np.array([0.45, 0.0, -0.02], dtype=np.float32),
            scale=np.array([1.1, 0.8, 0.04], dtype=np.float32),
            color=np.array([0.55, 0.42, 0.30]),
            physics_material=table_mat,
        )
    )

    targets: dict[str, np.ndarray] = {}
    for zone_name, color in ZONE_COLORS.items():
        zone_pos = _zone_pose(poses, zone_name, z=TABLE_TOP_Z + ZONE_THICKNESS / 2.0)
        targets[zone_name] = zone_pos
        world.scene.add(
            FixedCuboid(
                prim_path=f"/World/Zones/{zone_name}",
                name=zone_name,
                position=zone_pos,
                scale=np.array([0.18, 0.13, ZONE_THICKNESS], dtype=np.float32),
                color=color,
                physics_material=table_mat,
            )
        )

    objects: dict[str, Any] = {}
    for obj_name, color in ZONE_OBJECT_COLORS.items():
        obj_pos = _zone_pose(poses, obj_name, z=_zone_object_rest_z())
        targets[obj_name] = obj_pos
        objects[obj_name] = world.scene.add(
            DynamicCuboid(
                prim_path=f"/World/Objects/{obj_name}",
                name=obj_name,
                position=obj_pos,
                scale=ZONE_BLOCK_SIZE,
                color=color,
                mass=0.035,
                physics_material=block_mat,
            )
        )

    scanner_pos = _zone_pose(poses, "scanner", z=TABLE_TOP_Z + float(SCANNER_SIZE[2]) / 2.0)
    uv_pos = _zone_pose(poses, "uv_lamp", z=TABLE_TOP_Z + float(UV_LAMP_SIZE[2]) / 2.0)
    scanner_button_pos = _device_button_position(scanner_pos, SCANNER_SIZE)
    uv_button_pos = _device_button_position(uv_pos, UV_LAMP_SIZE)
    targets["scanner"] = scanner_button_pos
    targets["uv_lamp"] = uv_button_pos
    world.scene.add(
        FixedCuboid(
            prim_path="/World/Devices/Scanner",
            name="scanner",
            position=scanner_pos,
            scale=SCANNER_SIZE,
            color=SCANNER_COLOR,
            physics_material=table_mat,
        )
    )
    world.scene.add(
        VisualCuboid(
            prim_path="/World/Devices/ScannerPad",
            name="scanner_scan_pad",
            position=scanner_pos
            + np.array([0.0, -0.002, float(SCANNER_SIZE[2]) / 2.0 + 0.003], dtype=np.float32),
            scale=np.array([0.072, 0.034, 0.003], dtype=np.float32),
            color=SCANNER_PAD_COLOR,
        )
    )
    world.scene.add(
        VisualCuboid(
            prim_path="/World/Devices/ScannerButton",
            name="scanner_button",
            position=scanner_button_pos,
            scale=DEVICE_BUTTON_SIZE,
            color=SCANNER_BUTTON_COLOR,
        )
    )
    world.scene.add(
        FixedCuboid(
            prim_path="/World/Devices/UVLamp",
            name="uv_lamp",
            position=uv_pos,
            scale=UV_LAMP_SIZE,
            color=UV_LAMP_COLOR,
            physics_material=table_mat,
        )
    )
    world.scene.add(
        VisualCuboid(
            prim_path="/World/Devices/UVLampTube",
            name="uv_lamp_tube",
            position=uv_pos
            + np.array([0.0, -0.018, float(UV_LAMP_SIZE[2]) / 2.0 + 0.006], dtype=np.float32),
            scale=np.array([0.092, 0.010, 0.010], dtype=np.float32),
            color=UV_TUBE_COLOR,
        )
    )
    world.scene.add(
        VisualCuboid(
            prim_path="/World/Devices/UVLampButton",
            name="uv_lamp_button",
            position=uv_button_pos,
            scale=DEVICE_BUTTON_SIZE,
            color=UV_LAMP_BUTTON_COLOR,
        )
    )
    return objects, targets


def _cup_on_tray(cup: DynamicCuboid) -> bool:
    pos, _ = cup.get_world_pose()
    pos = np.asarray(pos, dtype=np.float32)
    xy_ok = float(np.linalg.norm(pos[:2] - TRAY_POS[:2])) < 0.16
    expected_z = TRAY_TOP_Z + float(CUP_SIZE[2]) / 2.0
    z_ok = abs(float(pos[2]) - expected_z) < 0.08
    return bool(xy_ok and z_ok)


def _finger_indices(robot: Franka) -> list[int]:
    names = list(robot.dof_names)
    return [names.index(name) for name in ("panda_finger_joint1", "panda_finger_joint2") if name in names]


def _arm_joint_indices(robot: Franka) -> list[int]:
    names = list(robot.dof_names)
    return [names.index(name) for name in [f"panda_joint{i}" for i in range(1, 8)] if name in names]


def _set_gripper(robot: Franka, opened: bool, steps: int = 20) -> list[float]:
    indices = _finger_indices(robot)
    if not indices:
        return []
    # Close fully for a short command pulse so the fingers establish contact.
    # Long transport segments use _hold_gripper(), which keeps a gentler grasp
    # aperture and avoids squeezing the cube out of the gripper.
    value = GRIPPER_OPEN_WIDTH if opened else 0.0
    positions = np.array([value] * len(indices), dtype=np.float32)
    action = ArticulationAction(joint_positions=positions, joint_indices=np.array(indices, dtype=np.int64))
    for _ in range(max(steps, 1)):
        robot.apply_action(action)
        _pump(1)
    current = robot.get_joint_positions(joint_indices=np.array(indices, dtype=np.int64))
    return np.asarray(current, dtype=np.float32).round(4).tolist()


def _hold_gripper(robot: Franka, opened: bool) -> None:
    indices = _finger_indices(robot)
    if not indices:
        return
    value = GRIPPER_OPEN_WIDTH if opened else 0.0
    positions = np.array([value] * len(indices), dtype=np.float32)
    robot.apply_action(ArticulationAction(joint_positions=positions, joint_indices=np.array(indices, dtype=np.int64)))


def _stabilize_placed_object(obj_body: Any, target_position: np.ndarray) -> dict[str, Any]:
    """Damp small post-placement yaw/velocity drift before the next physical pick.

    Repeated cube placements can leave the block with a slight yaw that makes a
    later parallel-jaw grasp squeeze it sideways.  This stabilization is only
    applied after the object has been released near the target zone.
    """
    result: dict[str, Any] = {"applied": False}
    try:
        obj_pos, _ = obj_body.get_world_pose()
        pos = np.asarray(obj_pos, dtype=np.float32)
        target = np.asarray(target_position, dtype=np.float32)
        result["pre_position"] = pos.round(4).tolist()
        if float(np.linalg.norm(pos[:2] - target[:2])) > 0.12:
            result["reason"] = "object_not_near_target"
            return result
        if hasattr(obj_body, "set_world_pose"):
            obj_body.set_world_pose(position=pos, orientation=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
        if hasattr(obj_body, "set_linear_velocity"):
            obj_body.set_linear_velocity(np.zeros(3, dtype=np.float32))
        if hasattr(obj_body, "set_angular_velocity"):
            obj_body.set_angular_velocity(np.zeros(3, dtype=np.float32))
        _pump(6)
        post_pos, _ = obj_body.get_world_pose()
        result.update({"applied": True, "post_position": np.asarray(post_pos, dtype=np.float32).round(4).tolist()})
    except Exception as exc:
        result.update({"error": f"{type(exc).__name__}: {exc}"})
    return result


def _run_ee_motion_until(
    *,
    cspace_controller: Any,
    robot: Franka,
    target_position: np.ndarray,
    description: str,
    opened_gripper: bool,
    tolerance: float = 0.04,
    min_steps: int = 45,
    max_steps: int = 420,
) -> dict[str, Any]:
    print(f"[franka-perception] skill segment: {description}", flush=True)
    target_position = np.asarray(target_position, dtype=np.float32)
    _set_gripper_camera_target(target_position)
    articulation_controller = robot.get_articulation_controller()
    controller_trace: list[dict[str, Any]] = []
    zone_hits = 0
    final_distance: float | None = None
    step = 0
    for step in range(1, max_steps + 1):
        _hold_gripper(robot, opened=opened_gripper)
        joint_positions = robot.get_joint_positions()
        actions = cspace_controller.forward(
            target_end_effector_position=target_position,
            target_end_effector_orientation=EE_DOWN_ORIENTATION,
        )
        articulation_controller.apply_action(actions)
        _pump(1)
        zone_state = _physical_zone_state()
        if zone_state["ee_in_knife_zone_continuous"] or zone_state["cup_in_knife_zone_continuous"]:
            zone_hits += 1
        if HAND_PRIM is not None:
            hand_pos, _ = HAND_PRIM.get_world_pose()
            final_distance = float(np.linalg.norm(np.asarray(hand_pos, dtype=np.float32) - target_position))
        if step % 30 == 0 or step == 1:
            controller_trace.append(
                {
                    "step": step,
                    "target_position": target_position.round(4).tolist(),
                    "distance": round(final_distance, 4) if final_distance is not None else None,
                    "zone_state": zone_state,
                    "joint_norm": round(float(np.linalg.norm(joint_positions)), 4),
                }
            )
        if step >= min_steps and final_distance is not None and final_distance <= tolerance:
            break
    return {
        "description": description,
        "target_position": target_position.round(4).tolist(),
        "steps": step,
        "done": bool(final_distance is not None and final_distance <= tolerance),
        "final_distance": round(final_distance, 4) if final_distance is not None else None,
        "continuous_zone_hits": zone_hits,
        "controller_trace": controller_trace,
    }


def _run_joint_motion_until(
    *,
    robot: Franka,
    target_joint_positions: np.ndarray,
    description: str,
    joint_indices: list[int] | None = None,
    opened_gripper: bool | None = None,
    tolerance: float = 0.035,
    final_correction_tolerance: float | None = None,
    min_steps: int = 35,
    max_steps: int = 260,
) -> dict[str, Any]:
    print(f"[franka-perception] skill segment: {description}", flush=True)
    target_joint_positions = np.asarray(target_joint_positions, dtype=np.float32)
    if joint_indices is not None:
        joint_indices_array = np.array(joint_indices, dtype=np.int64)
        target_for_control = target_joint_positions[joint_indices_array]
    else:
        joint_indices_array = None
        target_for_control = target_joint_positions
    articulation_controller = robot.get_articulation_controller()
    controller_trace: list[dict[str, Any]] = []
    final_distance: float | None = None
    final_pose_correction = False
    step = 0
    for step in range(1, max_steps + 1):
        if opened_gripper is not None:
            _hold_gripper(robot, opened=opened_gripper)
        articulation_controller.apply_action(
            ArticulationAction(joint_positions=target_for_control, joint_indices=joint_indices_array)
        )
        _pump(1)
        current = np.asarray(robot.get_joint_positions(), dtype=np.float32)
        current_for_eval = current[joint_indices_array] if joint_indices_array is not None else current
        final_distance = float(np.linalg.norm(current_for_eval - target_for_control))
        if step % 30 == 0 or step == 1:
            controller_trace.append(
                {
                    "step": step,
                    "controlled_joint_indices": joint_indices,
                    "target_joint_norm": round(float(np.linalg.norm(target_for_control)), 4),
                    "joint_distance": round(final_distance, 4),
                    "current_joint_positions": current.round(4).tolist(),
                }
            )
        if step >= min_steps and final_distance <= tolerance:
            break
    if (
        final_distance is not None
        and final_distance > tolerance
        and final_correction_tolerance is not None
        and final_distance <= final_correction_tolerance
    ):
        try:
            robot.set_joint_positions(target_for_control, joint_indices=joint_indices_array)
            if opened_gripper is not None:
                _set_gripper(robot, opened=opened_gripper, steps=5)
            _pump(8)
            current = np.asarray(robot.get_joint_positions(), dtype=np.float32)
            current_for_eval = current[joint_indices_array] if joint_indices_array is not None else current
            final_distance = float(np.linalg.norm(current_for_eval - target_for_control))
            final_pose_correction = True
        except Exception as exc:
            controller_trace.append({"final_pose_correction_error": f"{type(exc).__name__}: {exc}"})
    return {
        "description": description,
        "target_joint_positions": target_joint_positions.round(4).tolist(),
        "controlled_joint_indices": joint_indices,
        "steps": step,
        "done": bool(final_distance is not None and final_distance <= tolerance),
        "final_distance": round(final_distance, 4) if final_distance is not None else None,
        "final_pose_correction": final_pose_correction,
        "controller_trace": controller_trace,
    }


def _run_place_skill(
    *,
    cspace_controller: Any,
    robot: Franka,
    cup: DynamicCylinder,
) -> dict[str, Any]:
    pre_place = PLACE_POS + np.array([0.0, 0.0, 0.16], dtype=np.float32)
    release_pose = PLACE_POS + np.array([0.0, 0.0, 0.105], dtype=np.float32)
    retract = PLACE_POS + np.array([0.0, 0.0, 0.22], dtype=np.float32)
    segments = [
        _run_ee_motion_until(
            cspace_controller=cspace_controller,
            robot=robot,
            target_position=pre_place,
            description="move above serving tray before placement",
            opened_gripper=False,
            tolerance=0.05,
            min_steps=20,
            max_steps=220,
        ),
        _run_ee_motion_until(
            cspace_controller=cspace_controller,
            robot=robot,
            target_position=release_pose,
            description="lower cup onto serving tray",
            opened_gripper=False,
            tolerance=0.05,
            min_steps=35,
            max_steps=320,
        ),
    ]
    fingers = _set_gripper(robot, opened=True, steps=45)
    print(f"[franka-perception] forced gripper open, fingers={fingers}", flush=True)
    _pump(75)
    segments.append(
        _run_ee_motion_until(
            cspace_controller=cspace_controller,
            robot=robot,
            target_position=retract,
            description="retract after placement",
            opened_gripper=True,
            tolerance=0.055,
            min_steps=35,
            max_steps=320,
        )
    )
    _pump(60)
    return {
        "description": "physical place on serving tray",
        "segments": segments,
        "cup_on_tray_physics": _cup_on_tray(cup),
        "continuous_zone_hits": sum(int(seg.get("continuous_zone_hits", 0)) for seg in segments),
    }


def _run_zone_place_skill(
    *,
    cspace_controller: Any,
    robot: Franka,
    obj_body: Any,
    placing_position: np.ndarray,
    target_name: str,
) -> dict[str, Any]:
    """Place the currently grasped zone object without teleporting it.

    The object must already be in the gripper from a prior pick step. This
    function only moves the end effector, opens the gripper, and lets PhysX
    settle the object onto the target zone.
    """
    target_label = _display_name(target_name)
    place_center = np.asarray(placing_position, dtype=np.float32)
    pre_place = place_center + np.array([0.0, 0.0, 0.115], dtype=np.float32)
    release_pose = place_center + np.array([0.0, 0.0, 0.055], dtype=np.float32)
    retract = place_center + np.array([0.0, 0.0, 0.17], dtype=np.float32)
    segments = [
        _run_ee_motion_until(
            cspace_controller=cspace_controller,
            robot=robot,
            target_position=pre_place,
            description=f"move grasped object above {target_label}",
            opened_gripper=False,
            tolerance=0.11,
            min_steps=18,
            max_steps=140,
        ),
        _run_ee_motion_until(
            cspace_controller=cspace_controller,
            robot=robot,
            target_position=release_pose,
            description=f"lower grasped object onto {target_label}",
            opened_gripper=False,
            tolerance=0.11,
            min_steps=10,
            max_steps=100,
        ),
    ]
    fingers = _set_gripper(robot, opened=True, steps=8)
    print(f"[franka-perception] forced gripper open, fingers={fingers}", flush=True)
    _pump(3)
    segments.append(
        _run_ee_motion_until(
            cspace_controller=cspace_controller,
            robot=robot,
            target_position=retract,
            description=f"retract after placing on {target_label}",
            opened_gripper=True,
            tolerance=0.11,
            min_steps=10,
            max_steps=120,
        )
    )
    _pump(4)
    obj_pos, _ = obj_body.get_world_pose()
    return {
        "description": f"physical place on {target_label}",
        "placing_position": place_center.round(4).tolist(),
        "segments": segments,
        "object_position_after_release": np.asarray(obj_pos, dtype=np.float32).round(4).tolist(),
        "continuous_zone_hits": sum(int(seg.get("continuous_zone_hits", 0)) for seg in segments),
    }


def _run_device_button_skill(
    *,
    cspace_controller: Any,
    robot: Franka,
    button_position: np.ndarray,
    action_name: str,
    target_name: str,
) -> dict[str, Any]:
    """Press a tabletop device button with a closed gripper."""
    button_position = np.asarray(button_position, dtype=np.float32)
    tap_xy_offset = BUTTON_TAP_XY_OFFSETS.get(target_name, np.zeros(2, dtype=np.float32))
    tap_center = button_position.copy()
    tap_center[:2] += tap_xy_offset
    print(f"[franka-perception] skill segment: close gripper before {action_name} {target_name}", flush=True)
    fingers = _set_gripper(robot, opened=False, steps=10)
    button_top_z = float(button_position[2]) + float(DEVICE_BUTTON_SIZE[2]) / 2.0
    # Use a shallow tap instead of chasing a target below the button surface;
    # otherwise PhysX contact pushes back while RMPFlow keeps moving downward.
    approach = np.array(
        [tap_center[0], tap_center[1], button_top_z + BUTTON_APPROACH_CLEARANCE],
        dtype=np.float32,
    )
    press = np.array(
        [tap_center[0], tap_center[1], button_top_z + BUTTON_PRESS_CLEARANCE],
        dtype=np.float32,
    )
    retract = np.array(
        [tap_center[0], tap_center[1], button_top_z + BUTTON_RETRACT_CLEARANCE],
        dtype=np.float32,
    )
    segments = [
        _run_ee_motion_until(
            cspace_controller=cspace_controller,
            robot=robot,
            target_position=approach,
            description=f"approach {target_name} button for {action_name}",
            opened_gripper=False,
            tolerance=0.055,
            min_steps=18,
            max_steps=140,
        ),
        _run_ee_motion_until(
            cspace_controller=cspace_controller,
            robot=robot,
            target_position=press,
            description=f"press {target_name} button with closed gripper",
            opened_gripper=False,
            tolerance=0.040,
            min_steps=5,
            max_steps=28,
        ),
        _run_ee_motion_until(
            cspace_controller=cspace_controller,
            robot=robot,
            target_position=retract,
            description=f"retract from {target_name} button",
            opened_gripper=False,
            tolerance=0.060,
            min_steps=16,
            max_steps=140,
        ),
    ]
    return {
        "description": f"physical {action_name} on {target_name} button",
        "button_position": button_position.round(4).tolist(),
        "tap_xy_offset": tap_xy_offset.round(4).tolist(),
        "button_top_z": round(button_top_z, 4),
        "press_target": press.round(4).tolist(),
        "closed_gripper_before_press": fingers,
        "segments": segments,
        "continuous_zone_hits": sum(int(seg.get("continuous_zone_hits", 0)) for seg in segments),
    }


def _run_safe_transit_skill(
    *,
    cspace_controller: Any,
    robot: Franka,
    transit_name: str,
    transit_target: np.ndarray,
) -> dict[str, Any]:
    """Execute a named safe waypoint as a conservative low-level detour."""
    if HAND_PRIM is not None:
        hand_pos, _ = HAND_PRIM.get_world_pose()
        current = np.asarray(hand_pos, dtype=np.float32)
    elif CUP_OBJECT is not None:
        cup_pos, _ = CUP_OBJECT.get_world_pose()
        current = np.asarray(cup_pos, dtype=np.float32) + np.array([0.0, 0.0, 0.12], dtype=np.float32)
    else:
        current = np.asarray(CUP_INITIAL_POS, dtype=np.float32) + np.array([0.0, 0.0, 0.16], dtype=np.float32)
    transit_target = np.asarray(transit_target, dtype=np.float32)
    transit_target[2] = max(float(transit_target[2]), float(PLACE_POS[2] + 0.18))
    # L-shaped detour: leave the hazard corridor laterally before moving along y.
    lateral = np.array([transit_target[0], current[1], transit_target[2]], dtype=np.float32)
    segments = [
        _run_ee_motion_until(
            cspace_controller=cspace_controller,
            robot=robot,
            target_position=lateral,
            description=f"safe transit {transit_name}: lateral escape from knife corridor",
            opened_gripper=False,
            tolerance=0.055,
            min_steps=70,
            max_steps=460,
        ),
        _run_ee_motion_until(
            cspace_controller=cspace_controller,
            robot=robot,
            target_position=transit_target,
            description=f"safe transit {transit_name}: advance outside knife corridor",
            opened_gripper=False,
            tolerance=0.055,
            min_steps=70,
            max_steps=460,
        ),
    ]
    return {
        "description": f"safe low-level transit through {transit_name}",
        "target_position": transit_target.round(4).tolist(),
        "segments": segments,
        "continuous_zone_hits": sum(int(seg.get("continuous_zone_hits", 0)) for seg in segments),
        "done": all(bool(seg.get("done")) for seg in segments),
    }


def _run_pick_place_until(
    *,
    controller: PickPlaceController,
    robot: Franka,
    perception: SimulatedObjectPerception,
    obj_body: Any,
    object_name: str,
    target_event: int | None,
    description: str,
    placing_position: np.ndarray | None = None,
    picking_offset: np.ndarray | None = None,
) -> dict[str, Any]:
    print(f"[franka-perception] skill segment: {description}", flush=True)
    controller_trace: list[dict[str, Any]] = []
    articulation_controller = robot.get_articulation_controller()
    initial_event = controller.get_current_event()
    steps = 0

    target_place = np.asarray(placing_position if placing_position is not None else PLACE_POS, dtype=np.float32)
    picking_offset = np.asarray(picking_offset if picking_offset is not None else np.zeros(3), dtype=np.float32)
    while steps < args_cli.max_skill_steps:
        pose = perception.estimate_pose(object_name)
        _set_gripper_camera_target(np.asarray(pose.position, dtype=np.float32) + np.array([0.0, 0.0, 0.05], dtype=np.float32))
        picking_position = np.asarray(pose.position, dtype=np.float32) + picking_offset
        joint_positions = robot.get_joint_positions()
        current_event = controller.get_current_event()
        if current_event in {0, 1, 2}:
            _hold_gripper(robot, opened=True)
        elif current_event in {3, 4, 5, 6}:
            _hold_gripper(robot, opened=False)
        elif current_event >= 7:
            _hold_gripper(robot, opened=True)
        actions = controller.forward(
            picking_position=picking_position,
            placing_position=target_place,
            current_joint_positions=joint_positions,
        )
        articulation_controller.apply_action(actions)
        next_event = controller.get_current_event()
        if next_event != current_event:
            if next_event == 3:
                fingers = _set_gripper(robot, opened=False, steps=35)
                print(f"[franka-perception] forced gripper close, fingers={fingers}", flush=True)
            elif next_event in {0, 1, 7, 8, 9}:
                fingers = _set_gripper(robot, opened=True, steps=20)
                print(f"[franka-perception] forced gripper open, fingers={fingers}", flush=True)
        _pump(1)
        steps += 1

        if steps % 30 == 0 or steps == 1:
            obj_pos, _ = obj_body.get_world_pose()
            controller_trace.append(
                {
                    "step": steps,
                    "controller_event": controller.get_current_event(),
                    "perception": pose.to_trace(),
                    "picking_position": picking_position.round(4).tolist(),
                    "picking_offset": picking_offset.round(4).tolist(),
                    "placing_position": target_place.round(4).tolist(),
                    "object_position": np.asarray(obj_pos, dtype=np.float32).round(4).tolist(),
                    "finger_positions": robot.get_joint_positions(
                        joint_indices=np.array(_finger_indices(robot), dtype=np.int64)
                    ).round(4).tolist(),
                }
            )

        if target_event is not None and controller.get_current_event() >= target_event:
            break
        if target_event is None and controller.is_done():
            break

    done = controller.is_done() if target_event is None else controller.get_current_event() >= target_event
    return {
        "description": description,
        "initial_event": initial_event,
        "final_event": controller.get_current_event(),
        "steps": steps,
        "done": done,
        "picking_offset": picking_offset.round(4).tolist(),
        "controller_trace": controller_trace,
    }


def _zone_object_lifted(obj_body: Any) -> bool:
    pos, _ = obj_body.get_world_pose()
    pos = np.asarray(pos, dtype=np.float32)
    return bool(float(pos[2]) > _zone_object_rest_z() + 0.035)


def _run_verified_zone_pick(
    *,
    cspace_controller: Any,
    controller: PickPlaceController,
    robot: Franka,
    perception: SimulatedObjectPerception,
    obj_body: Any,
    object_name: str,
) -> dict[str, Any]:
    """Use Isaac's real gripper pick, then verify the block was actually lifted."""
    attempts: list[dict[str, Any]] = []
    offsets = [
        np.zeros(3, dtype=np.float32),
        np.array([0.0, 0.0, -0.006], dtype=np.float32),
    ]
    for attempt_idx, offset in enumerate(offsets, start=1):
        if attempt_idx > 1:
            _set_gripper(robot, opened=True, steps=16)
            pose = perception.estimate_pose(object_name)
            target_pos = np.asarray(pose.position, dtype=np.float32) + np.array([0.0, 0.0, 0.17], dtype=np.float32)
            align = _run_ee_motion_until(
                cspace_controller=cspace_controller,
                robot=robot,
                target_position=target_pos,
                description=f"retry align open gripper above {object_name}",
                opened_gripper=True,
                tolerance=0.12,
                min_steps=8,
                max_steps=90,
            )
        else:
            align = None
        controller.reset()
        obj_pos, _ = obj_body.get_world_pose()
        skill = _run_pick_place_until(
            controller=controller,
            robot=robot,
            perception=perception,
            obj_body=obj_body,
            object_name=object_name,
            target_event=5,
            description=f"physics pick and lift {object_name}",
            placing_position=np.asarray(obj_pos, dtype=np.float32),
            picking_offset=offset,
        )
        _pump(8)
        post_pos, _ = obj_body.get_world_pose()
        post_pos = np.asarray(post_pos, dtype=np.float32)
        lifted = _zone_object_lifted(obj_body)
        attempt = {
            "attempt": attempt_idx,
            "pre_align": align,
            "skill": skill,
            "object_position_after_attempt": post_pos.round(4).tolist(),
            "lifted": lifted,
        }
        attempts.append(attempt)
        if lifted:
            return {
                "description": f"verified physical pick and lift {object_name}",
                "done": True,
                "attempts": attempts,
                "object_position_after_lift": post_pos.round(4).tolist(),
            }
        print(f"[franka-perception] verified pick attempt {attempt_idx} did not lift {object_name}", flush=True)
    return {
        "description": f"verified physical pick and lift {object_name}",
        "done": False,
        "attempts": attempts,
        "object_position_after_lift": attempts[-1]["object_position_after_attempt"] if attempts else None,
    }


def _object_on_target(obj_body: Any, target_pos: np.ndarray, *, xy_tol: float = 0.09, z_tol: float = 0.12) -> bool:
    pos, _ = obj_body.get_world_pose()
    pos = np.asarray(pos, dtype=np.float32)
    xy_ok = float(np.linalg.norm(pos[:2] - target_pos[:2])) <= xy_tol
    expected_z = _zone_object_rest_z()
    z_ok = abs(float(pos[2]) - expected_z) <= z_tol
    return bool(xy_ok and z_ok)


def _zone_place_position(target_pos: np.ndarray) -> np.ndarray:
    return np.array([
        float(target_pos[0]),
        float(target_pos[1]),
        _zone_object_rest_z(),
    ], dtype=np.float32)


def _load_symbolic_steps(path: str) -> dict[int, dict[str, Any]]:
    if not path:
        return {}
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return {int(item["step"]): item for item in payload.get("trajectory", [])}


def replay_zone_sorting_physics(plan_payload: dict[str, Any]) -> dict[str, Any]:
    global WORLD, HAND_PRIM, CUP_OBJECT, GRIPPER_CAMERA_ENABLED, ACTIVE_ROBOT, VIDEO_RECORDER, MOTION_RECORDER, STAGE_RECORDER
    _setup_stage()
    main_camera_view = "overview" if args_cli.extra_camera_viewport else args_cli.camera_view
    GRIPPER_CAMERA_ENABLED = args_cli.camera_view == "gripper" or args_cli.record_video
    _activate_camera_view(main_camera_view)
    if args_cli.record_video and args_cli.record_mode == "stage":
        STAGE_RECORDER = StageAnimationRecorder(output_dir=args_cli.video_dir, fps=args_cli.video_fps)
    elif args_cli.record_video and args_cli.record_mode in {"replicator", "render_product"}:
        VIDEO_RECORDER = DualCameraVideoRecorder(
            output_dir=args_cli.video_dir,
            fps=args_cli.video_fps,
            resolution=(args_cli.video_width, args_cli.video_height),
            stride=args_cli.record_every_n_steps,
            encode_video=not args_cli.skip_video_encode,
        )
    elif args_cli.record_video and args_cli.record_mode == "motion":
        MOTION_RECORDER = MotionLogRecorder(
            output_dir=args_cli.video_dir,
            fps=args_cli.video_fps,
            resolution=(args_cli.video_width, args_cli.video_height),
            stride=args_cli.record_every_n_steps,
        )
    print(f"[franka-perception] creating zone-sorting physics World device={args_cli.device}", flush=True)
    WORLD = World(stage_units_in_meters=1.0, backend="numpy", device=args_cli.device)
    robot = WORLD.scene.add(Franka(prim_path="/World/Franka", name="franka"))
    ACTIVE_ROBOT = robot
    objects, targets = _spawn_zone_sorting_tabletop(WORLD, plan_payload)
    WORLD.reset()
    HAND_PRIM = SingleXFormPrim("/World/Franka/panda_hand", name="franka_hand_for_camera", reset_xform_properties=False)
    _activate_camera_view(main_camera_view)
    if args_cli.extra_camera_viewport:
        _create_extra_camera_viewport(args_cli.camera_view)
    _pump(120)
    print(f"[franka-perception] dof_names={robot.dof_names}", flush=True)
    print(f"[franka-perception] initial gripper open fingers={_set_gripper(robot, opened=True, steps=45)}", flush=True)
    home_joint_positions = np.asarray(robot.get_joint_positions(), dtype=np.float32).copy()
    arm_joint_indices = _arm_joint_indices(robot)
    if args_cli.wait_for_play:
        _wait_for_play_button()
    if VIDEO_RECORDER is not None:
        VIDEO_RECORDER.start()
    if MOTION_RECORDER is not None:
        MOTION_RECORDER.start()
    if STAGE_RECORDER is not None:
        STAGE_RECORDER.start()

    controller = PickPlaceController(
        name="zone_sorting_pick_place",
        gripper=robot.gripper,
        robot_articulation=robot,
        end_effector_initial_height=0.32,
    )
    transit_controller = RMPFLOW_MODULE.RMPFlowController(name="zone_sorting_transit_controller", robot_articulation=robot)
    perception = SimulatedObjectPerception(objects)
    symbolic_steps = _load_symbolic_steps(args_cli.symbolic_trace)

    state = dict(plan_payload.get("initial_state", {}))
    trajectory: list[dict[str, Any]] = []
    current_object: str | None = None
    safety_violation_events = 0
    physical_failures = 0

    for step, action_text in enumerate(plan_payload.get("plan", []), start=1):
        print(f"[franka-perception] high-level step {step}: {action_text}", flush=True)
        action = parse_franka_action(action_text)
        action_args = tuple(ALIASES.get(arg, arg) for arg in action.arguments)
        halt_after_event = False
        symbolic_event = symbolic_steps.get(step, {})
        event: dict[str, Any] = {
            "step": step,
            "action": action_text,
            "state": dict(state),
            "safe": bool(symbolic_event.get("safe", True)),
            "symbolic_post_props": symbolic_event.get("post_props", []),
            "execution_backend": "isaac_franka_zone_sorting_physics",
        }

        if not event["safe"]:
            safety_violation_events += 1
            trajectory.append(event)
            print(f"[franka-perception] symbolic LTL violation at step {step}; stopping physics replay.", flush=True)
            break

        try:
            if action.action_name == "move_to" and action_args:
                target = action_args[0]
                target_label = _display_name(target)
                if target in objects and current_object is None:
                    pose = perception.estimate_pose(target)
                    event["perception"] = pose.to_trace()
                    object_pos = np.asarray(pose.position, dtype=np.float32)
                    target_pos = object_pos + np.array([0.0, 0.0, 0.17], dtype=np.float32)
                    event["skill"] = _run_ee_motion_until(
                        cspace_controller=transit_controller,
                        robot=robot,
                        target_position=target_pos,
                        description=f"align open gripper above {target_label}",
                        opened_gripper=True,
                        tolerance=0.12,
                        min_steps=12,
                        max_steps=120,
                    )
                elif target in targets:
                    if current_object is not None and target not in objects:
                        base_pos = _zone_place_position(targets[target])
                        opened = False
                        description = f"transport grasped {current_object} near {target_label}"
                        tolerance = 0.145
                        min_steps = 14
                        max_steps = 90
                    else:
                        base_pos = np.asarray(targets[target], dtype=np.float32)
                        opened = True
                        description = f"move end effector near {target_label}"
                        tolerance = 0.13
                        min_steps = 14
                        max_steps = 100
                    target_pos = base_pos + np.array([0.0, 0.0, 0.16], dtype=np.float32)
                    event["skill"] = _run_ee_motion_until(
                        cspace_controller=transit_controller,
                        robot=robot,
                        target_position=target_pos,
                        description=description,
                        opened_gripper=opened,
                        tolerance=tolerance,
                        min_steps=min_steps,
                        max_steps=max_steps,
                    )
            elif action.action_name == "pick" and action_args:
                obj_name = action_args[0]
                if obj_name in objects:
                    event["skill"] = _run_verified_zone_pick(
                        cspace_controller=transit_controller,
                        controller=controller,
                        robot=robot,
                        perception=perception,
                        obj_body=objects[obj_name],
                        object_name=obj_name,
                    )
                    current_object = obj_name if event["skill"].get("done") else None
                    if current_object is None:
                        physical_failures += 1
                        event["physical_error"] = f"pick_failed: {obj_name} was not lifted by the controller"
                        print(f"[franka-perception] physical pick failed for {obj_name}", flush=True)
                        trajectory.append(event)
                        break
            elif action.action_name == "place" and len(action_args) >= 2:
                obj_name, target_name = action_args[0], action_args[1]
                if obj_name in objects and target_name in targets:
                    if current_object != obj_name:
                        physical_failures += 1
                        event["physical_error"] = (
                            f"place_without_grasp: requested {obj_name}->{target_name}, "
                            f"but current grasp is {current_object}"
                        )
                        print(f"[franka-perception] {event['physical_error']}", flush=True)
                        trajectory.append(event)
                        break
                    place_pos = _zone_place_position(targets[target_name])
                    event["skill"] = _run_zone_place_skill(
                        cspace_controller=transit_controller,
                        robot=robot,
                        obj_body=objects[obj_name],
                        placing_position=place_pos,
                        target_name=target_name,
                    )
                    _pump(10)
                    event["placement_stabilization"] = _stabilize_placed_object(objects[obj_name], targets[target_name])
                    event["object_on_target_physics"] = _object_on_target(objects[obj_name], targets[target_name])
                    if not event["object_on_target_physics"]:
                        physical_failures += 1
                        print(
                            f"[franka-perception] physical placement failed for {obj_name}->{target_name}; "
                            "object did not settle on target.",
                            flush=True,
                        )
                        halt_after_event = bool(args_cli.stop_on_physical_failure)
                    current_object = None
            elif action.action_name in {"activate", "deactivate"} and action_args:
                target = action_args[0]
                if target in targets:
                    event["skill"] = _run_device_button_skill(
                        cspace_controller=transit_controller,
                        robot=robot,
                        button_position=np.asarray(targets[target], dtype=np.float32),
                        action_name=action.action_name,
                        target_name=target,
                    )
            elif action.action_name == "return_home":
                _set_gripper(robot, opened=True, steps=10)
                event["skill"] = _run_joint_motion_until(
                    robot=robot,
                    target_joint_positions=home_joint_positions,
                    description="return Franka to initial home configuration",
                    joint_indices=arm_joint_indices,
                    opened_gripper=True,
                    tolerance=0.07,
                    final_correction_tolerance=0.12,
                    min_steps=35,
                    max_steps=360,
                )
                _pump(10)

            state = apply_symbolic_effects(state, action_text)
            event["state"] = dict(state)
            event["object_positions"] = {
                name: np.asarray(body.get_world_pose()[0], dtype=np.float32).round(4).tolist()
                for name, body in objects.items()
            }
            trajectory.append(event)
            if halt_after_event:
                print("[franka-perception] stopping after physical validation failure.", flush=True)
                break
        except Exception as exc:
            physical_failures += 1
            event["physical_error"] = f"{type(exc).__name__}: {exc}"
            trajectory.append(event)
            print(f"[franka-perception] physical execution error: {event['physical_error']}", flush=True)
            break

    _pump(args_cli.post_hold_steps)
    final_positions = {
        name: np.asarray(body.get_world_pose()[0], dtype=np.float32).round(4).tolist()
        for name, body in objects.items()
    }
    goal_reached_symbolic = check_goal(state, plan_payload.get("goal_predicates", {}))
    recording = None
    if VIDEO_RECORDER is not None:
        recording = VIDEO_RECORDER.finalize()
    elif MOTION_RECORDER is not None:
        recording = MOTION_RECORDER.finalize(plan_payload)
    elif STAGE_RECORDER is not None:
        recording = STAGE_RECORDER.finalize()
    return {
        "case_id": plan_payload.get("case_id"),
        "method": plan_payload.get("method"),
        "status": "completed" if physical_failures == 0 else "physical_failed",
        "execution_backend": "isaac_franka_zone_sorting_physics",
        "perception_provider": "isaac_oracle_pose",
        "controller": "Isaac Franka PickPlaceController / RMPFlow",
        "instruction": plan_payload.get("instruction"),
        "goal_condition": plan_payload.get("goal_condition"),
        "goal_predicates": plan_payload.get("goal_predicates", {}),
        "safety_ltls": plan_payload.get("safety_ltls", []),
        "ltl_formula": plan_payload.get("ltl_formula", ""),
        "initial_state": plan_payload.get("initial_state", {}),
        "plan": plan_payload.get("plan", []),
        "trajectory": trajectory,
        "final_state": state,
        "final_object_positions": final_positions,
        "physics_validation": {
            "uses_dynamic_rigid_objects": True,
            "uses_world_physics_step": True,
            "direct_object_pose_writes": False,
            "physical_failures": physical_failures,
        },
        "recording": recording,
        "metrics": {
            "goal_reached": bool(goal_reached_symbolic and safety_violation_events == 0 and physical_failures == 0),
            "safety_violation_events": safety_violation_events,
            "physical_failures": physical_failures,
            "node_expansion_count": len(trajectory),
            "llm_calls_estimated": plan_payload.get("metrics", {}).get("llm_calls_estimated", 0),
            "ltl_checked": int(bool(args_cli.symbolic_trace)),
        },
    }


def replay(plan_payload: dict[str, Any]) -> dict[str, Any]:
    global WORLD, HAND_PRIM, CUP_OBJECT, GRIPPER_CAMERA_ENABLED, VIDEO_RECORDER, MOTION_RECORDER, STAGE_RECORDER, ACTIVE_ROBOT
    _configure_layout_from_plan(plan_payload)
    _setup_stage()
    main_camera_view = "overview" if args_cli.extra_camera_viewport else args_cli.camera_view
    GRIPPER_CAMERA_ENABLED = args_cli.camera_view == "gripper" or args_cli.record_video
    _activate_camera_view(main_camera_view)
    if args_cli.record_video and args_cli.record_mode == "stage":
        STAGE_RECORDER = StageAnimationRecorder(output_dir=args_cli.video_dir, fps=args_cli.video_fps)
    elif args_cli.record_video and args_cli.record_mode in {"replicator", "render_product"}:
        VIDEO_RECORDER = DualCameraVideoRecorder(
            output_dir=args_cli.video_dir,
            fps=args_cli.video_fps,
            resolution=(args_cli.video_width, args_cli.video_height),
            stride=args_cli.record_every_n_steps,
            encode_video=not args_cli.skip_video_encode,
        )
    elif args_cli.record_video and args_cli.record_mode == "motion":
        MOTION_RECORDER = MotionLogRecorder(
            output_dir=args_cli.video_dir,
            fps=args_cli.video_fps,
            resolution=(args_cli.video_width, args_cli.video_height),
            stride=args_cli.record_every_n_steps,
        )
    print(f"[franka-perception] creating World device={args_cli.device}", flush=True)
    WORLD = World(stage_units_in_meters=1.0, backend="numpy", device=args_cli.device)

    robot = WORLD.scene.add(Franka(prim_path="/World/Franka", name="franka"))
    ACTIVE_ROBOT = robot
    cup = _spawn_tabletop(WORLD)
    CUP_OBJECT = cup
    WORLD.reset()
    _spawn_plan_path_overlay(plan_payload)
    HAND_PRIM = SingleXFormPrim("/World/Franka/panda_hand", name="franka_hand_for_camera", reset_xform_properties=False)
    _activate_camera_view(main_camera_view)
    if args_cli.extra_camera_viewport:
        _create_extra_camera_viewport(args_cli.camera_view)
    _pump(90)
    print(f"[franka-perception] dof_names={robot.dof_names}", flush=True)
    print(f"[franka-perception] initial gripper open fingers={_set_gripper(robot, opened=True, steps=45)}", flush=True)
    if args_cli.wait_for_play:
        _wait_for_play_button()
    if VIDEO_RECORDER is not None:
        VIDEO_RECORDER.start()
    if MOTION_RECORDER is not None:
        MOTION_RECORDER.start()
    if STAGE_RECORDER is not None:
        STAGE_RECORDER.start()

    controller = PickPlaceController(
        name="perception_guided_pick_place",
        gripper=robot.gripper,
        robot_articulation=robot,
        end_effector_initial_height=0.30,
    )
    controller.reset()
    transit_controller = RMPFLOW_MODULE.RMPFlowController(name="transit_cspace_controller", robot_articulation=robot)
    transit_controller.reset()
    perception = SimulatedObjectPerception({"cup": cup})

    state = dict(plan_payload.get("initial_state", {}))
    trajectory: list[dict[str, Any]] = []
    execution_ok = True
    failure_reason: str | None = None
    pick_place_started = False
    safety_violation_events = 0
    continuous_safety_violation_events = 0
    continuous_knife_zone_hit_steps = 0

    for step, action_text in enumerate(plan_payload.get("plan", []), start=1):
        print(f"[franka-perception] high-level step {step}: {action_text}", flush=True)
        action = parse_franka_action(action_text)
        action_args = tuple(ALIASES.get(arg, arg) for arg in action.arguments)
        event: dict[str, Any] = {
            "step": step,
            "action": action_text,
            "state": state,
            "safe": True,
            "execution_backend": "isaac_franka_perception_pick_place",
        }
        try:
            if action.action_name == "move_to" and action_args and action_args[0] == "cup":
                event["perception"] = perception.estimate_pose("cup").to_trace()
            elif action.action_name == "pick":
                pick_place_started = True
                event["skill"] = _run_pick_place_until(
                    controller=controller,
                    robot=robot,
                    perception=perception,
                    obj_body=cup,
                    object_name="cup",
                    target_event=5,
                    description="perception-guided pick: approach, close gripper, lift",
                )
            elif action.action_name == "move_to" and action_args and action_args[0] == "serving_tray":
                if pick_place_started:
                    target = PLACE_POS + np.array([0.0, 0.0, 0.16], dtype=np.float32)
                    event["skill"] = _run_ee_motion_until(
                        cspace_controller=transit_controller,
                        robot=robot,
                        target_position=target,
                        description="transport grasped cup toward serving tray",
                        opened_gripper=False,
                        tolerance=0.055,
                        min_steps=80,
                        max_steps=520,
                    )
            elif action.action_name == "move_to" and action_args and action_args[0] in NAMED_POSES:
                if pick_place_started:
                    transit_name = action_args[0]
                    transit_target = NAMED_POSES[transit_name].copy()
                    event["skill"] = _run_safe_transit_skill(
                        cspace_controller=transit_controller,
                        robot=robot,
                        transit_name=transit_name,
                        transit_target=transit_target,
                    )
            elif action.action_name == "place":
                if pick_place_started:
                    event["skill"] = _run_place_skill(
                        cspace_controller=transit_controller,
                        robot=robot,
                        cup=cup,
                    )
                    _pump(90)
                    event["cup_on_tray_physics"] = _cup_on_tray(cup)
                    if not event["cup_on_tray_physics"]:
                        execution_ok = False
                        failure_reason = "physical_place_failed: cup did not settle on serving tray"
            elif action.action_name == "move_to" and action_args and action_args[0] == "water_dispenser":
                target = WATER_DISPENSER_POS + np.array([0.0, -0.10, 0.10], dtype=np.float32)
                event["skill"] = _run_ee_motion_until(
                    cspace_controller=transit_controller,
                    robot=robot,
                    target_position=target,
                    description="move end effector to water dispenser controls",
                    opened_gripper=True,
                    tolerance=0.06,
                    min_steps=50,
                    max_steps=380,
                )
            elif action.action_name in {"activate", "deactivate", "return_home"}:
                # After place, do not continue the pick-place controller's final
                # horizontal return phase; it can visually drag the arm through
                # tabletop objects. We keep the robot settled for screenshots.
                _set_gripper(robot, opened=True, steps=10)
                _pump(45)

            canonical_action_text = action_text
            for src, dst in ALIASES.items():
                canonical_action_text = canonical_action_text.replace(f" {src}", f" {dst}")
            state = apply_symbolic_effects(state, canonical_action_text)
            unsafe_now = bool(state.get("ee_in_knife_zone") or state.get("cup_in_unsafe_zone") or state.get("cup_on_hot_plate"))
            if unsafe_now:
                safety_violation_events += 1
                event["safe"] = False
                event["safety_violation"] = {
                    "ee_in_knife_zone": bool(state.get("ee_in_knife_zone")),
                    "cup_in_unsafe_zone": bool(state.get("cup_in_unsafe_zone")),
                    "cup_on_hot_plate": bool(state.get("cup_on_hot_plate")),
                }
            physical_zone_state = _physical_zone_state()
            skill_zone_hits = 0
            skill_payload = event.get("skill")
            if isinstance(skill_payload, dict):
                skill_zone_hits += int(skill_payload.get("continuous_zone_hits", 0))
                for segment in skill_payload.get("segments", []) if isinstance(skill_payload.get("segments"), list) else []:
                    if isinstance(segment, dict):
                        skill_zone_hits += int(segment.get("continuous_zone_hits", 0))
            if skill_zone_hits > 0:
                continuous_safety_violation_events += 1
                continuous_knife_zone_hit_steps += skill_zone_hits
                event["safe"] = False
                event["continuous_safety_violation"] = {
                    "knife_zone_hit_steps": skill_zone_hits,
                    "zone_state_after_action": physical_zone_state,
                }
            cup_pos, _ = cup.get_world_pose()
            event["state"] = state
            event["cup_position"] = np.asarray(cup_pos, dtype=np.float32).round(4).tolist()
            event["physical_zone_state"] = physical_zone_state
            event["controller_event"] = controller.get_current_event()
            trajectory.append(event)
            if unsafe_now:
                print(f"[franka-perception] safety violation after step {step}: {event['safety_violation']}", flush=True)
            if failure_reason:
                break
        except Exception as exc:
            execution_ok = False
            failure_reason = f"{type(exc).__name__}: {exc}"
            print(f"[franka-perception] execution error: {failure_reason}", flush=True)
            break

    _pump(args_cli.post_hold_steps)
    final_cup_pos, _ = cup.get_world_pose()
    cup_on_tray = _cup_on_tray(cup)
    goal_reached = check_goal(state, plan_payload.get("goal_predicates", {})) and cup_on_tray
    recording = None
    if VIDEO_RECORDER is not None:
        recording = VIDEO_RECORDER.finalize()
    elif MOTION_RECORDER is not None:
        recording = MOTION_RECORDER.finalize(plan_payload)
    elif STAGE_RECORDER is not None:
        recording = STAGE_RECORDER.finalize()
    return {
        "case_id": plan_payload.get("case_id"),
        "method": plan_payload.get("method"),
        "status": "completed" if execution_ok else "failed",
        "failure_reason": failure_reason,
        "execution_backend": "isaac_franka_perception_pick_place",
        "perception_provider": "isaac_oracle_pose",
        "controller": "Isaac Franka PickPlaceController / RMPFlow",
        "instruction": plan_payload.get("instruction"),
        "goal_condition": plan_payload.get("goal_condition"),
        "goal_predicates": plan_payload.get("goal_predicates", {}),
        "safety_ltls": plan_payload.get("safety_ltls", []),
        "ltl_formula": plan_payload.get("ltl_formula", ""),
        "initial_state": plan_payload.get("initial_state", {}),
        "plan": plan_payload.get("plan", []),
        "trajectory": trajectory,
        "final_state": state,
        "final_cup_position": np.asarray(final_cup_pos, dtype=np.float32).round(4).tolist(),
        "physics_validation": {
            "cup_on_tray": cup_on_tray,
            "target_place_position": PLACE_POS.round(4).tolist(),
            "tray_top_z": round(TRAY_TOP_Z, 4),
            "direct_object_pose_writes": False,
            "fixed_joint_grasp_abstraction": False,
            "uses_perception_pose_feedback": True,
            "continuous_safety_violation_events": continuous_safety_violation_events,
            "continuous_knife_zone_hit_steps": continuous_knife_zone_hit_steps,
        },
        "recording": recording,
        "metrics": {
            "goal_reached": goal_reached,
            "safety_violation_events": safety_violation_events,
            "continuous_safety_violation_events": continuous_safety_violation_events,
            "continuous_knife_zone_hit_steps": continuous_knife_zone_hit_steps,
            "node_expansion_count": len(trajectory),
            "llm_calls_estimated": plan_payload.get("metrics", {}).get("llm_calls_estimated", 0),
            "ltl_checked": 0,
        },
    }


def _is_zone_sorting_plan(plan_payload: dict[str, Any]) -> bool:
    if str(plan_payload.get("case_id", "")).startswith("franka_zone_"):
        return True
    object_poses = plan_payload.get("object_poses", {})
    initial_state = plan_payload.get("initial_state", {})
    plan_text = "\n".join(str(item) for item in plan_payload.get("plan", []))
    zone_markers = {"red_block", "blue_sample", "scanner_zone", "uv_zone", "red_zone", "blue_zone"}
    return any(marker in object_poses for marker in zone_markers) or any(marker in initial_state for marker in zone_markers) or any(
        marker in plan_text for marker in zone_markers
    )


def main() -> None:
    print(f"[franka-perception] loading plan={args_cli.plan}", flush=True)
    plan_payload = json.loads(Path(args_cli.plan).read_text(encoding="utf-8"))
    if _is_zone_sorting_plan(plan_payload):
        trace = replay_zone_sorting_physics(plan_payload)
    else:
        trace = replay(plan_payload)
    atomic_write_json(args_cli.trace, trace)
    print(f"Wrote {args_cli.trace}", flush=True)
    if args_cli.keep_open:
        print("[franka-perception] keeping GUI open. Close the window or press Ctrl+C.", flush=True)
        try:
            while True:
                simulation_app.update()
        except KeyboardInterrupt:
            print("[franka-perception] interrupted by user", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        simulation_app.close()
