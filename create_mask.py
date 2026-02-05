#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def load_plane_only_image(plane_only_image: Path) -> np.ndarray:
    """
    Plane のみ画像を読み込み（ピクセル単位比較に使用）
    
    Parameters
    ----------
    plane_only_image : Path
        plane_only_XX.png ファイルパス
    
    Returns
    -------
    np.ndarray
        背景RGB画像 (H, W, 3)
    """
    img = Image.open(plane_only_image).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def create_mask(
    rgb_path: Path,
    out_path: Path,
    method: str = "black_bg",
    bg_color: tuple = None,
    color_threshold: int = 30,
    bg_image: np.ndarray = None,
):
    """
    Create a binary foreground mask.
    
    Parameters
    ----------
    rgb_path : Path
        RGB image path
    out_path : Path
        Output mask path
    method : str
        "black_bg": background is pure black (0,0,0) -> foreground = 255
        "white_bg": background is pure white (255,255,255) -> foreground = 255
        "gray_threshold": use brightness threshold
        "color_distance": use RGB distance from bg_color -> foreground = 255
        "plane_only_distance": use per-pixel RGB distance from plane_only image
    bg_color : tuple
        Background color (R, G, B) for "color_distance" method
    color_threshold : int
        RGB distance threshold for "color_distance" method (default: 30)
    bg_image : np.ndarray
        Background RGB image (H, W, 3) for "plane_only_distance" method
    """

    img = Image.open(rgb_path).convert("RGB")
    rgb = np.asarray(img, dtype=np.uint8)

    if method == "black_bg":
        # background: exactly black
        is_bg = np.all(rgb == 0, axis=-1)
    elif method == "white_bg":
        # background: exactly white
        is_bg = np.all(rgb == 255, axis=-1)
    elif method == "gray_threshold":
        # background: low brightness (threshold=50)
        gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        is_bg = gray < 50
    elif method == "color_distance":
        # background: RGB distance from bg_color < threshold
        if bg_color is None:
            raise ValueError("bg_color must be specified for color_distance method")
        bg_color_arr = np.array(bg_color, dtype=np.int16)
        distance = np.linalg.norm(rgb.astype(np.int16) - bg_color_arr, axis=-1)
        is_bg = distance < color_threshold
    elif method == "plane_only_distance":
        # background: per-pixel RGB distance from plane_only image < threshold
        if bg_image is None:
            raise ValueError("bg_image must be specified for plane_only_distance method")
        if bg_image.shape != rgb.shape:
            raise ValueError("bg_image shape must match input rgb image shape")
        distance = np.linalg.norm(rgb.astype(np.int16) - bg_image.astype(np.int16), axis=-1)
        is_bg = distance < color_threshold
    else:
        raise ValueError(f"Unknown method: {method}")

    # foreground mask (uint8, {0,255})
    mask = np.zeros(is_bg.shape, dtype=np.uint8)
    mask[~is_bg] = 255

    out = Image.fromarray(mask, mode="L")
    out.save(out_path)


def main(parent_dir: Path, method: str = "black_bg", bg_color: tuple = None, color_threshold: int = 30):
    cam_dirs = sorted(parent_dir.glob("cam_*"))

    if not cam_dirs:
        raise RuntimeError(f"No cam_* directories found in {parent_dir}")

    print(f"[INFO] Using method: {method}")
    if method == "color_distance":
        print(f"  Background color: {bg_color}, Threshold: {color_threshold}")
    if method == "plane_only_distance":
        print(f"  Threshold: {color_threshold}")

    plane_only_dir = parent_dir / "plane_only"
    if method == "plane_only_distance":
        if not plane_only_dir.exists():
            raise RuntimeError("plane_only directory not found. Please run blender_dataset.py first.")

    for cam_dir in cam_dirs:
        print(f"[INFO] Processing {cam_dir.name}")

        rgb_files = sorted(cam_dir.glob("rgb_*.png"))
        if not rgb_files:
            print(f"  [WARN] No rgb_*.png found, skipping")
            continue

        # plane_only を使う場合はカメラごとの背景画像を読み込み
        bg_image = None
        if method == "plane_only_distance":
            cam_idx = cam_dir.name.split("_")[-1]
            plane_only_path = plane_only_dir / f"plane_only_{cam_idx}.png"
            if not plane_only_path.exists():
                raise RuntimeError(f"{plane_only_path} not found. Please render plane_only images.")
            bg_image = load_plane_only_image(plane_only_path)

        for rgb_path in rgb_files:
            idx = rgb_path.stem.split("_")[-1]
            mask_path = cam_dir / f"mask_{idx}.png"

            create_mask(
                rgb_path,
                mask_path,
                method=method,
                bg_color=bg_color,
                color_threshold=color_threshold,
                bg_image=bg_image,
            )

        print(f"  -> {len(rgb_files)} masks generated")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "parent_dir",
        type=Path,
        help="Parent directory containing cam_00 ~ cam_07"
    )
    parser.add_argument(
        "--method",
        type=str,
        default="black_bg",
        choices=["black_bg", "white_bg", "gray_threshold", "color_distance", "plane_only_distance"],
        help="Mask generation method"
    )
    parser.add_argument(
        "--bg-color",
        type=int,
        nargs=3,
        default=None,
        metavar=("R", "G", "B"),
        help="Background color (R G B) for color_distance method"
    )
    parser.add_argument(
        "--color-threshold",
        type=int,
        default=30,
        help="RGB distance threshold for color_distance method (default: 30)"
    )
    args = parser.parse_args()

    bg_color = None
    if args.bg_color:
        bg_color = tuple(args.bg_color)

    main(args.parent_dir, method=args.method, bg_color=bg_color, color_threshold=args.color_threshold)