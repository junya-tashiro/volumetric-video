"""
カメラモデル実装
camera_model.md の仕様に従う
"""

import numpy as np
from typing import Tuple


class CameraModel:
    """ピンホールカメラモデル（OpenCV互換）"""
    
    def __init__(self, K: np.ndarray, R: np.ndarray, t: np.ndarray, 
                 image_width: int, image_height: int):
        """
        Parameters
        ----------
        K : np.ndarray
            内部パラメータ行列 (3, 3)
        R : np.ndarray
            回転行列 (3, 3)
        t : np.ndarray
            並進ベクトル (3,)
        image_width : int
            画像幅（ピクセル）
        image_height : int
            画像高さ（ピクセル）
        """
        self.K = np.array(K, dtype=np.float64)
        self.R = np.array(R, dtype=np.float64)
        self.t = np.array(t, dtype=np.float64).reshape(3, 1)
        self.image_width = image_width
        self.image_height = image_height
        
        # キャッシュ: 投影行列 P = K[R|t]
        self._projection_matrix = None
        self._Rt = None
    
    @property
    def projection_matrix(self) -> np.ndarray:
        """投影行列 P = K[R|t] をキャッシュして返す"""
        if self._projection_matrix is None:
            Rt = np.hstack([self.R, self.t])  # (3, 4)
            self._projection_matrix = self.K @ Rt  # (3, 4)
            self._Rt = Rt
        return self._projection_matrix
        
    def world_to_camera(self, X_world: np.ndarray) -> np.ndarray:
        """
        ワールド座標をカメラ座標に変換
        X_cam = R * X_world + t
        
        Parameters
        ----------
        X_world : np.ndarray
            ワールド座標系の3D点 (3,) または (N, 3)
        
        Returns
        -------
        X_cam : np.ndarray
            カメラ座標系の3D点 (3,) または (N, 3)
        """
        if X_world.ndim == 1:
            X_world = X_world.reshape(1, -1)
            squeeze = True
        else:
            squeeze = False
        
        # 行列計算: X_cam = (R @ X_world.T + t).T
        X_cam = (self.R @ X_world.T + self.t).T
        
        if squeeze:
            X_cam = X_cam.squeeze(0)
        
        return X_cam
    
    def project(self, X_world: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        ワールド座標を画像座標に投影（最適化版）
        
        Parameters
        ----------
        X_world : np.ndarray
            ワールド座標系の3D点 (3,) または (N, 3)
        
        Returns
        -------
        uv : np.ndarray
            画像座標 (2,) または (N, 2)
        is_valid : np.ndarray
            有効性フラグ (bool) または (N,)
        """
        if X_world.ndim == 1:
            X_world = X_world.reshape(1, -1)
            squeeze = True
        else:
            squeeze = False
        
        # 同次座標に変換
        X_homo = np.hstack([X_world, np.ones((len(X_world), 1))])  # (N, 4)
        
        # 投影: p = P @ X_homo.T  → (3, N)
        p = self.projection_matrix @ X_homo.T  # (3, N)
        
        # Z値（深度）
        Z = p[2, :]
        
        # 可視性判定
        is_valid = Z > 1e-6
        
        # 正規化（ゼロ除算回避）
        u = np.divide(p[0, :], Z, where=is_valid, out=np.zeros_like(Z))
        v = np.divide(p[1, :], Z, where=is_valid, out=np.zeros_like(Z))
        
        # 画像境界判定
        in_image = (u >= 0) & (u < self.image_width) & \
                   (v >= 0) & (v < self.image_height)
        is_valid = is_valid & in_image
        
        uv = np.stack([u, v], axis=1)
        
        if squeeze:
            uv = uv.squeeze(0)
            is_valid = is_valid.item() if is_valid.size == 1 else is_valid.squeeze(0)
        
        return uv, is_valid
    
    def is_valid_projection(self, X_world: np.ndarray) -> np.ndarray:
        """
        投影の有効性を判定（Z > 0 かつ 画像内）
        
        Parameters
        ----------
        X_world : np.ndarray
            ワールド座標系の3D点 (3,) または (N, 3)
        
        Returns
        -------
        is_valid : np.ndarray
            有効性フラグ (bool) または (N,)
        """
        _, is_valid = self.project(X_world)
        return is_valid
