#!/usr/bin/env python3
"""Extract paper-friendly keyframes from Franka render-product recordings."""

from __future__ import annotations

import argparse
import math
import re
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageStat


FRAME_RE = re.compile(r"^(?P<view>overview|gripper)_rgb_(?P<idx>\d+)\.png$")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "recording_dir",
        help="Directory produced by RECORD_MODE=render_product. It may contain frames/ or flat *_rgb_*.png files.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory for selected frames and contact sheets. Defaults to <recording_dir>/keyframes.",
    )
    parser.add_argument(
        "--views",
        nargs="+",
        choices=["overview", "gripper"],
        default=["overview", "gripper"],
        help="Camera views to process.",
    )
    parser.add_argument(
        "--fractions",
        default="0,0.12,0.25,0.38,0.50,0.62,0.75,0.88,1.0",
        help="Comma-separated fractions over the available frame sequence.",
    )
    parser.add_argument(
        "--frame-indices",
        default="",
        help="Optional comma-separated exact/near frame indices to add, e.g. 0,120,240.",
    )
    parser.add_argument("--thumb-width", type=int, default=360, help="Contact-sheet thumbnail width.")
    parser.add_argument("--columns", type=int, default=3, help="Contact-sheet columns per view.")
    return parser.parse_args()


def _frame_root(recording_dir: Path) -> Path:
    frames_dir = recording_dir / "frames"
    return frames_dir if frames_dir.exists() else recording_dir


def _collect_frames(frame_root: Path, view: str) -> list[tuple[int, Path]]:
    frames: list[tuple[int, Path]] = []
    for path in frame_root.glob(f"{view}_rgb_*.png"):
        match = FRAME_RE.match(path.name)
        if match is None:
            continue
        try:
            gray = Image.open(path).convert("L")
            stat = ImageStat.Stat(gray)
            hist = gray.histogram()
            dark_fraction = sum(hist[:10]) / float(gray.width * gray.height)
            if float(stat.mean[0]) < 8.0 or dark_fraction > 0.55:
                continue
        except Exception:
            pass
        frames.append((int(match.group("idx")), path))
    frames.sort(key=lambda item: item[0])
    return frames


def _nearest_frame(frames: list[tuple[int, Path]], requested_idx: int) -> tuple[int, Path]:
    return min(frames, key=lambda item: abs(item[0] - requested_idx))


def _selected_frames(
    frames: list[tuple[int, Path]],
    fractions: list[float],
    explicit_indices: list[int],
) -> list[tuple[int, Path, str]]:
    if not frames:
        return []
    selected: dict[int, tuple[int, Path, str]] = {}
    max_pos = len(frames) - 1
    for fraction in fractions:
        clamped = min(max(fraction, 0.0), 1.0)
        pos = int(round(clamped * max_pos))
        frame_idx, path = frames[pos]
        selected[frame_idx] = (frame_idx, path, f"{clamped:.2f}")
    for requested_idx in explicit_indices:
        frame_idx, path = _nearest_frame(frames, requested_idx)
        selected[frame_idx] = (frame_idx, path, f"idx{requested_idx}")
    return [selected[key] for key in sorted(selected)]


def _copy_keyframes(view: str, selected: list[tuple[int, Path, str]], output_dir: Path) -> list[Path]:
    view_dir = output_dir / view
    view_dir.mkdir(parents=True, exist_ok=True)
    copied: list[Path] = []
    for order, (frame_idx, path, label) in enumerate(selected):
        dst = view_dir / f"{order:02d}_{view}_frame_{frame_idx:06d}_{label}.png"
        shutil.copy2(path, dst)
        copied.append(dst)
    return copied


def _make_contact_sheet(view: str, image_paths: list[Path], output_dir: Path, thumb_width: int, columns: int) -> Path | None:
    if not image_paths:
        return None
    thumbs: list[tuple[Path, Image.Image]] = []
    for path in image_paths:
        img = Image.open(path).convert("RGB")
        scale = thumb_width / float(img.width)
        thumb = img.resize((thumb_width, max(1, int(round(img.height * scale)))))
        thumbs.append((path, thumb))

    label_h = 34
    cell_w = thumb_width
    cell_h = max(thumb.height for _, thumb in thumbs) + label_h
    rows = int(math.ceil(len(thumbs) / float(columns)))
    sheet = Image.new("RGB", (columns * cell_w, rows * cell_h), "white")
    draw = ImageDraw.Draw(sheet)
    for idx, (path, thumb) in enumerate(thumbs):
        row, col = divmod(idx, columns)
        x = col * cell_w
        y = row * cell_h
        sheet.paste(thumb, (x, y))
        draw.text((x + 8, y + thumb.height + 8), path.stem, fill=(20, 20, 20))

    out_path = output_dir / f"{view}_contact_sheet.png"
    sheet.save(out_path)
    return out_path


def _parse_float_list(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def _parse_int_list(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def main() -> None:
    args = _parse_args()
    recording_dir = Path(args.recording_dir)
    output_dir = Path(args.output_dir) if args.output_dir else recording_dir / "keyframes"
    frame_root = _frame_root(recording_dir)
    fractions = _parse_float_list(args.fractions)
    explicit_indices = _parse_int_list(args.frame_indices)

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[extract-keyframes] recording_dir={recording_dir}")
    print(f"[extract-keyframes] frame_root={frame_root}")
    print(f"[extract-keyframes] output_dir={output_dir}")

    for view in args.views:
        frames = _collect_frames(frame_root, view)
        if not frames:
            print(f"[extract-keyframes] warning: no {view} frames found")
            continue
        selected = _selected_frames(frames, fractions, explicit_indices)
        copied = _copy_keyframes(view, selected, output_dir)
        sheet = _make_contact_sheet(view, copied, output_dir, args.thumb_width, args.columns)
        print(f"[extract-keyframes] {view}: total={len(frames)} selected={len(copied)}")
        if sheet is not None:
            print(f"[extract-keyframes] {view}: contact_sheet={sheet}")


if __name__ == "__main__":
    main()
