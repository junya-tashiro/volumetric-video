"""
Voxel Carving (Visual Hull) 実装
voxel_carving.md の仕様に従う
"""

import numpy as np
from typing import List, Tuple, Optional
from src.camera_model import CameraModel

try:
    from numba import jit
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    # Numba が使えない場合はダミーデコレータ
    def jit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator


class VoxelGrid:
    """256³ ボクセルグリッド"""
    
    def __init__(self, bbox_min: np.ndarray, bbox_max: np.ndarray, 
                 resolution: int = 256):
        """
        Parameters
        ----------
        bbox_min : np.ndarray
            バウンディングボックス最小座標 (3,)
        bbox_max : np.ndarray
            バウンディングボックス最大座標 (3,)
        resolution : int
            ボクセル解像度（デフォルト: 256）
        """
        self.bbox_min = np.array(bbox_min, dtype=np.float64)
        self.bbox_max = np.array(bbox_max, dtype=np.float64)
        self.resolution = resolution
        
        # ボクセルサイズ計算
        self.voxel_size = (self.bbox_max - self.bbox_min) / resolution
        
    def get_voxel_centers(self) -> np.ndarray:
        """
        全ボクセル中心座標を取得
        
        Returns
        -------
        centers : np.ndarray
            ボクセル中心座標 (256*256*256, 3)
        """
        # グリッドインデックス生成
        i = np.arange(self.resolution)
        j = np.arange(self.resolution)
        k = np.arange(self.resolution)
        ii, jj, kk = np.meshgrid(i, j, k, indexing='ij')
        
        # ボクセル中心座標計算
        x = self.bbox_min[0] + (ii + 0.5) * self.voxel_size[0]
        y = self.bbox_min[1] + (jj + 0.5) * self.voxel_size[1]
        z = self.bbox_min[2] + (kk + 0.5) * self.voxel_size[2]
        
        # フラット化
        centers = np.stack([x.flatten(), y.flatten(), z.flatten()], axis=1)
        
        return centers
    
    def get_voxel_center(self, i: int, j: int, k: int) -> np.ndarray:
        """
        指定インデックスのボクセル中心座標を取得
        
        Parameters
        ----------
        i, j, k : int
            ボクセルインデックス
        
        Returns
        -------
        center : np.ndarray
            ボクセル中心座標 (3,)
        """
        x = self.bbox_min[0] + (i + 0.5) * self.voxel_size[0]
        y = self.bbox_min[1] + (j + 0.5) * self.voxel_size[1]
        z = self.bbox_min[2] + (k + 0.5) * self.voxel_size[2]
        return np.array([x, y, z], dtype=np.float64)


class VoxelCarver:
    """Voxel Carving (Visual Hull) による占有判定"""
    
    def __init__(self, cameras: List[CameraModel], voxel_grid: VoxelGrid):
        """
        Parameters
        ----------
        cameras : List[CameraModel]
            カメラリスト
        voxel_grid : VoxelGrid
            ボクセルグリッド
        """
        self.cameras = cameras
        self.voxel_grid = voxel_grid
    
    def carve_frame(self, masks: List[np.ndarray]) -> np.ndarray:
        """
        フレームに対してVoxel Carvingを実行
        
        Parameters
        ----------
        masks : List[np.ndarray]
            各カメラのマスク画像リスト (H, W) で値は 0 または 255
        
        Returns
        -------
        occupied_centers : np.ndarray
            占有と判定されたボクセル中心座標 (M, 3)
        """
        voxel_centers = self.voxel_grid.get_voxel_centers()  # (256³, 3)
        occupied = np.ones(len(voxel_centers), dtype=bool)
        
        # 各カメラで判定
        for cam_idx, camera in enumerate(self.cameras):
            mask = masks[cam_idx]  # (H, W)
            
            # ボクセルを投影
            uv, is_valid = camera.project(voxel_centers)  # (N, 2), (N,)
            
            # 投影が無効なボクセルはcarve
            occupied = occupied & is_valid
            
            # 投影が有効なボクセルについてマスク判定（ベクトル化）
            valid_indices = np.where(is_valid)[0]
            if len(valid_indices) > 0:
                u_indices = np.floor(uv[valid_indices, 0]).astype(int)
                v_indices = np.floor(uv[valid_indices, 1]).astype(int)
                
                # マスク値を一括取得
                mask_values = mask[v_indices, u_indices]
                
                # マスク値が 255 (前景) でないボクセルをcarve
                occupied[valid_indices] = occupied[valid_indices] & (mask_values == 255)
        
        occupied_centers = voxel_centers[occupied]
        
        return occupied_centers
    
    def carve_frame_incremental(self, masks: List[np.ndarray], 
                                previous_occupied: np.ndarray,
                                expand_radius: int = 2) -> np.ndarray:
        """
        インクリメンタルVoxel Carving（前フレームの結果を利用）
        
        Parameters
        ----------
        masks : List[np.ndarray]
            各カメラのマスク画像リスト
        previous_occupied : np.ndarray
            前フレームの占有ボクセル座標 (M, 3)
        expand_radius : int
            前フレームのボクセル周辺を何ボクセル分探索するか
        
        Returns
        -------
        occupied_centers : np.ndarray
            占有と判定されたボクセル中心座標
        """
        # 前フレームの占有ボクセルの周辺領域を生成
        candidate_centers = self._expand_voxel_region(
            previous_occupied, expand_radius
        )
        
        # 候補ボクセルに対してCarving実行
        occupied = np.ones(len(candidate_centers), dtype=bool)
        
        for cam_idx, camera in enumerate(self.cameras):
            mask = masks[cam_idx]
            uv, is_valid = camera.project(candidate_centers)
            occupied = occupied & is_valid
            
            valid_indices = np.where(is_valid)[0]
            if len(valid_indices) > 0:
                u_indices = np.floor(uv[valid_indices, 0]).astype(int)
                v_indices = np.floor(uv[valid_indices, 1]).astype(int)
                mask_values = mask[v_indices, u_indices]
                occupied[valid_indices] = occupied[valid_indices] & (mask_values == 255)
        
        return candidate_centers[occupied]
    
    def _expand_voxel_region(self, centers: np.ndarray, 
                            radius: int) -> np.ndarray:
        """
        ボクセル座標の周辺領域を生成
        
        Parameters
        ----------
        centers : np.ndarray
            中心ボクセル座標 (M, 3)
        radius : int
            拡張半径（ボクセル単位）
        
        Returns
        -------
        expanded_centers : np.ndarray
            拡張されたボクセル座標
        """
        # ボクセルインデックスに変換
        indices = np.floor(
            (centers - self.voxel_grid.bbox_min) / self.voxel_grid.voxel_size
        ).astype(int)
        
        # 周辺オフセット生成
        offsets = []
        for di in range(-radius, radius + 1):
            for dj in range(-radius, radius + 1):
                for dk in range(-radius, radius + 1):
                    offsets.append([di, dj, dk])
        offsets = np.array(offsets)
        
        # 全ボクセルに対してオフセットを適用
        expanded_indices = []
        for idx in indices:
            new_indices = idx + offsets
            # 境界チェック
            valid = np.all(
                (new_indices >= 0) & 
                (new_indices < self.voxel_grid.resolution), 
                axis=1
            )
            expanded_indices.append(new_indices[valid])
        
        # 重複削除
        expanded_indices = np.vstack(expanded_indices)
        expanded_indices = np.unique(expanded_indices, axis=0)
        
        # 座標に変換
        expanded_centers = (
            self.voxel_grid.bbox_min + 
            (expanded_indices + 0.5) * self.voxel_grid.voxel_size
        )
        
        return expanded_centers


class HierarchicalVoxelCarver:
    """階層的Voxel Carving（Octree方式）"""
    
    def __init__(self, cameras: List[CameraModel], voxel_grid: VoxelGrid,
                 hierarchical_levels: List[int] = [64, 128, 256]):
        """
        Parameters
        ----------
        cameras : List[CameraModel]
            カメラリスト
        voxel_grid : VoxelGrid
            最終解像度のボクセルグリッド
        hierarchical_levels : List[int]
            階層的解像度（粗→細の順）
        """
        self.cameras = cameras
        self.voxel_grid = voxel_grid
        self.hierarchical_levels = hierarchical_levels
    
    def carve_frame(self, masks: List[np.ndarray]) -> np.ndarray:
        """
        階層的にVoxel Carvingを実行
        
        Parameters
        ----------
        masks : List[np.ndarray]
            各カメラのマスク画像リスト
        
        Returns
        -------
        occupied_centers : np.ndarray
            最終解像度での占有ボクセル座標
        """
        occupied_set = None
        
        for level_resolution in self.hierarchical_levels:
            # 現在の解像度のグリッドを作成
            level_grid = VoxelGrid(
                self.voxel_grid.bbox_min,
                self.voxel_grid.bbox_max,
                resolution=level_resolution
            )
            
            # ボクセル中心座標を取得
            if occupied_set is None:
                # 最初のレベル：全ボクセルをチェック
                voxel_centers = level_grid.get_voxel_centers()
            else:
                # 次のレベル：前レベルの占有ボクセルを細分化
                voxel_centers = self._subdivide_voxels(
                    occupied_set, level_grid
                )
            
            # Carving実行
            occupied = np.ones(len(voxel_centers), dtype=bool)
            
            for cam_idx, camera in enumerate(self.cameras):
                mask = masks[cam_idx]
                uv, is_valid = camera.project(voxel_centers)
                occupied = occupied & is_valid
                
                valid_indices = np.where(is_valid)[0]
                if len(valid_indices) > 0:
                    u_indices = np.floor(uv[valid_indices, 0]).astype(int)
                    v_indices = np.floor(uv[valid_indices, 1]).astype(int)
                    mask_values = mask[v_indices, u_indices]
                    occupied[valid_indices] = occupied[valid_indices] & (mask_values == 255)
            
            occupied_set = voxel_centers[occupied]
            
            if len(occupied_set) == 0:
                break
        
        return occupied_set
    
    def _subdivide_voxels(self, parent_centers: np.ndarray, 
                         child_grid: VoxelGrid) -> np.ndarray:
        """
        親ボクセルを子解像度で細分化
        
        Parameters
        ----------
        parent_centers : np.ndarray
            親解像度の占有ボクセル座標 (M, 3)
        child_grid : VoxelGrid
            子解像度のグリッド
        
        Returns
        -------
        child_centers : np.ndarray
            子解像度のボクセル座標
        """
        # 各親ボクセルに対応する子ボクセルを生成
        subdivision_factor = 2  # 通常は2倍の解像度
        child_centers_list = []
        
        for parent_center in parent_centers:
            # 親ボクセルのサイズ
            parent_size = self.voxel_grid.voxel_size * \
                         (self.voxel_grid.resolution / child_grid.resolution)
            
            # 子ボクセルのオフセット生成
            for i in range(subdivision_factor):
                for j in range(subdivision_factor):
                    for k in range(subdivision_factor):
                        offset = (np.array([i, j, k]) - 0.5 * (subdivision_factor - 1)) * \
                                child_grid.voxel_size
                        child_center = parent_center + offset
                        
                        # 境界チェック
                        if np.all(child_center >= child_grid.bbox_min) and \
                           np.all(child_center <= child_grid.bbox_max):
                            child_centers_list.append(child_center)
        
        if len(child_centers_list) == 0:
            return np.array([]).reshape(0, 3)
        
        return np.array(child_centers_list)
