#!/usr/bin/env python3
"""Capture static initial-layout images for a Franka tabletop case."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import shutil
import sys
import types
import site
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--case-id", default="franka_lab_chain_ltl_04")
parser.add_argument("--plan", default="")
parser.add_argument(
    "--output-dir",
    default="sim/franka_tabletop/videos/render_product/franka_lab_chain_ltl_04/initial_layout",
)
parser.add_argument("--width", type=int, default=1600)
parser.add_argument("--height", type=int, default=1000)
parser.add_argument("--settle-steps", type=int, default=120)
parser.add_argument("--overwrite", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np
import omni.replicator.core as rep
import omni.usd
from isaacsim.core.api import World
from isaacsim.core.api.materials import PhysicsMaterial
from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid, VisualCuboid
from isaacsim.core.prims import SingleXFormPrim
from isaacsim.core.utils.viewports import set_camera_view
from PIL import Image, ImageDraw, ImageEnhance
from pxr import Gf, UsdGeom, UsdLux


TABLE_TOP_Z = 0.0
ZONE_THICKNESS = 0.004
ZONE_BLOCK_SIZE = np.array([0.06, 0.06, 0.055], dtype=np.float32)
SCANNER_SIZE = np.array([0.10, 0.06, 0.08], dtype=np.float32)
UV_LAMP_SIZE = np.array([0.12, 0.05, 0.08], dtype=np.float32)
DEVICE_BUTTON_SIZE = np.array([0.038, 0.038, 0.005], dtype=np.float32)
SCANNER_COLOR = np.array([1.0, 0.56, 0.12], dtype=np.float32)
UV_LAMP_COLOR = np.array([0.42, 0.08, 0.90], dtype=np.float32)
SCANNER_BUTTON_COLOR = SCANNER_COLOR.copy()
UV_LAMP_BUTTON_COLOR = UV_LAMP_COLOR.copy()
SCANNER_PAD_COLOR = np.array([0.08, 0.10, 0.12], dtype=np.float32)
UV_TUBE_COLOR = np.array([0.90, 0.55, 1.00], dtype=np.float32)
ZONE_COLORS = {
    "red_zone": np.array([1.0, 0.04, 0.03], dtype=np.float32),
    "green_zone": np.array([0.05, 0.75, 0.18], dtype=np.float32),
    "purple_zone": SCANNER_COLOR,
    "yellow_zone": UV_LAMP_COLOR,
    "blue_zone": np.array([0.07, 0.32, 1.0], dtype=np.float32),
}
ZONE_OBJECT_COLORS = {
    "red_block": np.array([0.85, 0.03, 0.02], dtype=np.float32),
    "blue_sample": np.array([0.05, 0.25, 1.0], dtype=np.float32),
}
STUDIO_FLOOR_COLOR = np.array([0.86, 0.84, 0.78], dtype=np.float32)
STUDIO_WALL_COLOR = np.array([0.90, 0.89, 0.84], dtype=np.float32)


def _add_isaac_extension_paths(extension_names: list[str]) -> dict[str, Path]:
    """Expose Isaac extension packages without importing the full replay script."""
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
            if not extension_dir.exists():
                continue
            extension_dirs[extension_name] = extension_dir
            if str(extension_dir) not in sys.path:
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


def _load_franka_class():
    extension_dirs = _add_isaac_extension_paths(
        [
            "isaacsim.robot.manipulators",
            "isaacsim.robot.manipulators.examples",
        ]
    )
    examples_dir = extension_dirs["isaacsim.robot.manipulators.examples"]
    franka_pkg = examples_dir / "isaacsim" / "robot" / "manipulators" / "examples" / "franka"
    _ensure_package_module("isaacsim.robot.manipulators.examples.franka", franka_pkg)
    return _load_module_from_file("heusym_static_capture_franka_class", franka_pkg / "franka.py").Franka


def _load_plan() -> dict[str, Any]:
    plan_path = Path(args_cli.plan) if args_cli.plan else (
        REPO_ROOT / "sim" / "franka_tabletop" / "plans_llm_eval" / args_cli.case_id / f"heusym_plan_{args_cli.case_id}.json"
    )
    print(f"[capture-layout] plan={plan_path}", flush=True)
    return json.loads(plan_path.read_text(encoding="utf-8"))


def _setup_stage() -> None:
    ctx = omni.usd.get_context()
    ctx.new_stage()
    stage = ctx.get_stage()
    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    dome = UsdLux.DomeLight.Define(stage, "/World/Light")
    dome.CreateIntensityAttr(900.0)
    dome.CreateColorAttr(Gf.Vec3f(0.94, 0.93, 0.88))

    key = UsdLux.DistantLight.Define(stage, "/World/KeyLight")
    key.CreateIntensityAttr(450.0)
    key.CreateAngleAttr(0.55)

    overhead = UsdLux.RectLight.Define(stage, "/World/StudioOverheadSoftbox")
    overhead.CreateIntensityAttr(4200.0)
    overhead.CreateWidthAttr(1.8)
    overhead.CreateHeightAttr(1.2)
    overhead.AddTranslateOp().Set(Gf.Vec3d(0.35, -0.25, 1.45))

    front_fill = UsdLux.SphereLight.Define(stage, "/World/StudioFrontFill")
    front_fill.CreateIntensityAttr(360.0)
    front_fill.CreateRadiusAttr(0.55)
    front_fill.AddTranslateOp().Set(Gf.Vec3d(0.15, -1.0, 0.7))

    rim = UsdLux.SphereLight.Define(stage, "/World/StudioRimLight")
    rim.CreateIntensityAttr(280.0)
    rim.CreateRadiusAttr(0.45)
    rim.AddTranslateOp().Set(Gf.Vec3d(1.25, 0.95, 0.85))


def _spawn_studio_environment(world: World) -> None:
    """Replace the default gray viewport background with a paper-friendly studio set."""
    world.scene.add(
        FixedCuboid(
            prim_path="/World/Studio/Floor",
            name="studio_floor",
            position=np.array([0.45, 0.0, -0.055], dtype=np.float32),
            scale=np.array([5.0, 5.0, 0.01], dtype=np.float32),
            color=STUDIO_FLOOR_COLOR,
        )
    )
    world.scene.add(
        FixedCuboid(
            prim_path="/World/Studio/BackWall",
            name="studio_back_wall",
            position=np.array([0.45, 1.25, 0.45], dtype=np.float32),
            scale=np.array([5.0, 0.02, 1.05], dtype=np.float32),
            color=STUDIO_WALL_COLOR,
        )
    )
    world.scene.add(
        FixedCuboid(
            prim_path="/World/Studio/LeftWall",
            name="studio_left_wall",
            position=np.array([-1.15, 0.0, 0.45], dtype=np.float32),
            scale=np.array([0.02, 5.0, 1.05], dtype=np.float32),
            color=STUDIO_WALL_COLOR,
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


def _zone_object_rest_z() -> float:
    return TABLE_TOP_Z + ZONE_THICKNESS + float(ZONE_BLOCK_SIZE[2]) / 2.0


def _device_button_position(device_pos: np.ndarray, device_size: np.ndarray) -> np.ndarray:
    return np.array(
        [
            float(device_pos[0]),
            float(device_pos[1]),
            TABLE_TOP_Z + float(device_size[2]) + float(DEVICE_BUTTON_SIZE[2]) / 2.0,
        ],
        dtype=np.float32,
    )


def _physics_material(path: str, static: float, dynamic: float, restitution: float = 0.0) -> PhysicsMaterial:
    return PhysicsMaterial(prim_path=path, static_friction=static, dynamic_friction=dynamic, restitution=restitution)


def _spawn_scene(world: World, plan_payload: dict[str, Any], *, include_franka: bool) -> None:
    table_mat = _physics_material("/World/PhysicsMaterials/zone_table", static=1.2, dynamic=0.9)
    block_mat = _physics_material("/World/PhysicsMaterials/zone_blocks", static=1.6, dynamic=1.2)
    poses = plan_payload.get("object_poses", {})
    if not isinstance(poses, dict):
        poses = {}

    _spawn_studio_environment(world)

    world.scene.add(
        FixedCuboid(
            prim_path="/World/Table",
            name="table",
            position=np.array([0.45, 0.0, -0.02], dtype=np.float32),
            scale=np.array([1.1, 0.8, 0.04], dtype=np.float32),
            color=np.array([0.55, 0.42, 0.30], dtype=np.float32),
            physics_material=table_mat,
        )
    )

    for zone_name, color in ZONE_COLORS.items():
        zone_pos = _zone_pose(poses, zone_name, z=TABLE_TOP_Z + ZONE_THICKNESS / 2.0)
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

    for obj_name, color in ZONE_OBJECT_COLORS.items():
        obj_pos = _zone_pose(poses, obj_name, z=_zone_object_rest_z())
        world.scene.add(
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
            position=scanner_pos + np.array([0.0, -0.002, float(SCANNER_SIZE[2]) / 2.0 + 0.003], dtype=np.float32),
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
            position=uv_pos + np.array([0.0, -0.018, float(UV_LAMP_SIZE[2]) / 2.0 + 0.006], dtype=np.float32),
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

    if include_franka:
        Franka = _load_franka_class()
        world.scene.add(Franka(prim_path="/World/Franka", name="franka"))


CAMERA_VIEWS = {
    "top_overview": {
        "eye": np.array([0.30, 0.0, 2.65], dtype=np.float32),
        "target": np.array([0.34, 0.0, 0.02], dtype=np.float32),
        "focal_length": 19.0,
    },
    "front_side": {
        "eye": np.array([0.23, -1.72, 0.78], dtype=np.float32),
        "target": np.array([0.38, 0.02, 0.08], dtype=np.float32),
        "focal_length": 23.0,
    },
    "robot_oblique": {
        "eye": np.array([1.55, -1.45, 0.96], dtype=np.float32),
        "target": np.array([0.34, 0.00, 0.10], dtype=np.float32),
        "focal_length": 24.0,
    },
    "device_oblique": {
        "eye": np.array([1.25, 0.82, 0.72], dtype=np.float32),
        "target": np.array([0.51, 0.06, 0.08], dtype=np.float32),
        "focal_length": 42.0,
    },
    "protocol_closeup": {
        "eye": np.array([0.84, -0.74, 0.62], dtype=np.float32),
        "target": np.array([0.53, 0.08, 0.06], dtype=np.float32),
        "focal_length": 52.0,
    },
}


def _define_camera(name: str, view: dict[str, Any]) -> str:
    stage = omni.usd.get_context().get_stage()
    camera_path = f"/World/Cameras/{name}"
    camera = UsdGeom.Camera.Define(stage, camera_path)
    camera.CreateFocalLengthAttr(float(view["focal_length"]))
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
    set_camera_view(
        eye=view["eye"].tolist(),
        target=view["target"].tolist(),
        camera_prim_path=camera_path,
    )
    return camera_path


def _capture(camera_path: str, out_path: Path, resolution: tuple[int, int]) -> None:
    render_product = rep.create.render_product(camera_path, resolution, name=out_path.stem, force_new=True)
    annotator = rep.AnnotatorRegistry.get_annotator("rgb")
    annotator.attach(render_product)
    for _ in range(12):
        simulation_app.update()
    data = annotator.get_data()
    if isinstance(data, dict):
        data = data.get("data")
    arr = np.asarray(data)
    if arr.ndim == 1:
        channels = 4 if arr.size == resolution[0] * resolution[1] * 4 else 3
        arr = arr.reshape((resolution[1], resolution[0], channels))
    arr = arr[..., :3]
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and float(np.nanmax(arr)) <= 1.0:
            arr = arr * 255.0
        arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(np.ascontiguousarray(arr)).convert("RGB")
    image = ImageEnhance.Brightness(image).enhance(1.03)
    image = ImageEnhance.Contrast(image).enhance(1.10)
    image = ImageEnhance.Color(image).enhance(1.08)
    image.save(out_path)
    annotator.detach()
    render_product.destroy()


def _write_contact_sheet(image_paths: list[Path], output_dir: Path) -> Path:
    tile_w = 520
    tile_h = 325
    label_h = 34
    cols = 2
    rows = int(np.ceil(len(image_paths) / cols))
    sheet = Image.new("RGB", (cols * tile_w, rows * (tile_h + label_h)), (245, 244, 240))
    draw = ImageDraw.Draw(sheet)

    for idx, image_path in enumerate(image_paths):
        col = idx % cols
        row = idx // cols
        x = col * tile_w
        y = row * (tile_h + label_h)
        image = Image.open(image_path).convert("RGB")
        image.thumbnail((tile_w, tile_h), Image.Resampling.LANCZOS)
        paste_x = x + (tile_w - image.width) // 2
        paste_y = y + (tile_h - image.height) // 2
        sheet.paste(image, (paste_x, paste_y))
        label = f"{image_path.parent.name}/{image_path.stem}"
        draw.rectangle((x, y + tile_h, x + tile_w, y + tile_h + label_h), fill=(255, 255, 255))
        draw.text((x + 10, y + tile_h + 9), label, fill=(24, 24, 24))

    contact_sheet = output_dir / "initial_layout_contact_sheet.png"
    sheet.save(contact_sheet)
    return contact_sheet


def _capture_set(plan_payload: dict[str, Any], output_dir: Path, *, include_franka: bool) -> list[Path]:
    label = "with_franka" if include_franka else "without_franka"
    _setup_stage()
    world = World(stage_units_in_meters=1.0, backend="numpy", device=args_cli.device)
    _spawn_scene(world, plan_payload, include_franka=include_franka)
    world.reset()
    if include_franka:
        try:
            hand = SingleXFormPrim("/World/Franka/panda_hand", name="franka_hand_for_static_capture", reset_xform_properties=False)
            _ = hand.get_world_pose()
        except Exception:
            pass
    for _ in range(max(args_cli.settle_steps, 1)):
        world.step(render=True)

    written: list[Path] = []
    for view_name, view in CAMERA_VIEWS.items():
        camera_path = _define_camera(f"{label}_{view_name}", view)
        for _ in range(8):
            world.step(render=True)
        out_path = output_dir / label / f"{view_name}.png"
        _capture(camera_path, out_path, (args_cli.width, args_cli.height))
        written.append(out_path)
        print(f"[capture-layout] wrote {out_path}", flush=True)
    return written


def main() -> None:
    output_dir = Path(args_cli.output_dir).resolve()
    if output_dir.exists() and args_cli.overwrite:
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plan_payload = _load_plan()
    print(f"[capture-layout] case={plan_payload.get('case_id', args_cli.case_id)}", flush=True)
    with_franka = _capture_set(plan_payload, output_dir, include_franka=True)
    without_franka = _capture_set(plan_payload, output_dir, include_franka=False)

    manifest = {
        "case_id": plan_payload.get("case_id", args_cli.case_id),
        "output_dir": str(output_dir),
        "resolution": [args_cli.width, args_cli.height],
        "views": {
            name: {
                "eye": view["eye"].round(4).tolist(),
                "target": view["target"].round(4).tolist(),
                "focal_length": view["focal_length"],
            }
            for name, view in CAMERA_VIEWS.items()
        },
        "with_franka": [str(path) for path in with_franka],
        "without_franka": [str(path) for path in without_franka],
    }
    (output_dir / "initial_layout_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    contact_sheet = _write_contact_sheet(with_franka + without_franka, output_dir)
    print(f"[capture-layout] manifest={output_dir / 'initial_layout_manifest.json'}", flush=True)
    print(f"[capture-layout] contact_sheet={contact_sheet}", flush=True)
    simulation_app.close()


if __name__ == "__main__":
    main()
