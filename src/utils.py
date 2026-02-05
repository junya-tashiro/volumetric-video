"""
ユーティリティ関数
"""

import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
import cv2


def load_camera_params(camera_params_path: Path) -> Dict:
    """
    camera_params.json を読み込み
    
    Parameters
    ----------
    camera_params_path : Path
        camera_params.json ファイルパス
    
    Returns
    -------
    params : Dict
        カメラパラメータ辞書
    """
    with open(camera_params_path, 'r') as f:
        return json.load(f)


def load_scene_bbox(scene_bbox_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    scene_bbox.json を読み込み
    
    Parameters
    ----------
    scene_bbox_path : Path
        scene_bbox.json ファイルパス
    
    Returns
    -------
    bbox_min, bbox_max : Tuple[np.ndarray, np.ndarray]
        バウンディングボックス最小・最大座標
    """
    with open(scene_bbox_path, 'r') as f:
        data = json.load(f)
    
    bbox_min = np.array(data['bbox_min'], dtype=np.float64)
    bbox_max = np.array(data['bbox_max'], dtype=np.float64)
    
    return bbox_min, bbox_max


def load_image(image_path: Path) -> np.ndarray:
    """
    画像を読み込み
    
    Parameters
    ----------
    image_path : Path
        画像ファイルパス
    
    Returns
    -------
    image : np.ndarray
        画像配列 (H, W, C)
    """
    return cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)


def load_mask(mask_path: Path) -> np.ndarray:
    """
    マスク画像を読み込み（グレースケール）
    
    Parameters
    ----------
    mask_path : Path
        マスク画像ファイルパス
    
    Returns
    -------
    mask : np.ndarray
        マスク画像配列 (H, W)
    """
    return cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)


def get_frame_files(data_dir: Path, frame_num: int) -> Dict[int, Tuple[Path, Path, Path, Path]]:
    """
    フレームの RGB・マスクファイルを取得
    
    Parameters
    ----------
    data_dir : Path
        データディレクトリ
    frame_num : int
        フレーム番号
    
    Returns
    -------
    files : Dict[int, Tuple[Path, Path, Path, Path]]
        {camera_idx: (rgb_path, mask_path)}
    """
    files = {}
    frame_str = f"{frame_num:04d}"
    
    for cam_dir in sorted(data_dir.glob("cam_*")):
        try:
            cam_idx = int(cam_dir.name.split("_")[1])
        except (ValueError, IndexError):
            continue
        
        rgb_path = cam_dir / f"rgb_{frame_str}.png"
        mask_path = cam_dir / f"mask_{frame_str}.png"
        
        if rgb_path.exists() and mask_path.exists():
            files[cam_idx] = (rgb_path, mask_path)
    
    return files
