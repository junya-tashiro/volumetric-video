"""
Color Voting 実装
color_voting.md の仕様に従う
"""

import numpy as np
from typing import List, Tuple
from src.camera_model import CameraModel


class ColorVoter:
    """Multi-view Color Voting"""
    
    def __init__(self, cameras: List[CameraModel], min_valid_cameras: int = 2):
        """
        Parameters
        ----------
        cameras : List[CameraModel]
            カメラリスト
        min_valid_cameras : int
            色決定に必要な最小カメラ数（デフォルト: 2）
        """
        self.cameras = cameras
        self.min_valid_cameras = min_valid_cameras
    
    def vote_colors(self, voxel_centers: np.ndarray, 
                    rgb_images: List[np.ndarray], 
                    masks: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """
        占有ボクセルに対してColor Votingを実行
        
        Parameters
        ----------
        voxel_centers : np.ndarray
            占有ボクセル中心座標 (M, 3)
        rgb_images : List[np.ndarray]
            各カメラのRGB画像リスト (H, W, 3) で値は 0-255
        masks : List[np.ndarray]
            各カメラのマスク画像リスト (H, W) で値は 0 または 255
        
        Returns
        -------
        colors : np.ndarray
            ボクセルの色 (M, 3) で値は 0-255
            discard されたボクセルは含まない
        valid_indices : np.ndarray
            有効なボクセルのインデックス
        """
        num_voxels = len(voxel_centers)
        colors = np.zeros((num_voxels, 3), dtype=np.float64)  # 浮動小数点で計算
        valid_counts = np.zeros(num_voxels, dtype=np.int32)
        
        # 各カメラから一括でRGBサンプルを収集
        for cam_idx, camera in enumerate(self.cameras):
            # 全ボクセルを投影（ベクトル化）
            uv, is_valid = camera.project(voxel_centers)  # (M, 2), (M,)
            
            # 画像座標に変換
            u_i = np.floor(uv[:, 0]).astype(int)
            v_i = np.floor(uv[:, 1]).astype(int)
            
            # 投影が有効かつマスクが前景のボクセルを特定
            mask = masks[cam_idx]
            mask_values = mask[v_i, u_i]
            valid_mask = is_valid & (mask_values == 255)
            
            # 有効なボクセルについてRGBを取得
            if np.any(valid_mask):
                rgb_image = rgb_images[cam_idx]
                valid_indices = np.where(valid_mask)[0]
                
                rgb_values = rgb_image[v_i[valid_indices], u_i[valid_indices]]  # (K, 3)
                
                # 色を加算（後で平均化）
                colors[valid_indices] += rgb_values
                valid_counts[valid_indices] += 1
        
        # 有効なボクセル（最小2カメラ以上）を特定
        valid_voxels = valid_counts >= self.min_valid_cameras
        valid_indices = np.where(valid_voxels)[0]
        
        # 平均色を計算
        if len(valid_indices) > 0:
            colors[valid_indices] = (
                colors[valid_indices] / valid_counts[valid_indices, np.newaxis]
            )
        
        return colors[valid_indices].astype(np.uint8), valid_indices
