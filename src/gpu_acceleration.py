"""
GPU加速モジュール（PyTorch/Metal対応）
"""

import numpy as np
from typing import List, Tuple, Optional

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class GPUVoxelCarver:
    """GPU加速されたVoxel Carver（PyTorch使用）"""
    
    def __init__(self, cameras, voxel_grid, device: Optional[str] = None):
        """
        Parameters
        ----------
        cameras : List[CameraModel]
            カメラリスト
        voxel_grid : VoxelGrid
            ボクセルグリッド
        device : Optional[str]
            'cuda', 'mps'(Metal), 'cpu' など。None の場合は自動選択
        """
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is not installed. Install with: pip install torch")
        
        self.cameras = cameras
        self.voxel_grid = voxel_grid
        
        # デバイス選択
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device('cuda')
            elif torch.backends.mps.is_available():
                self.device = torch.device('mps')  # Apple Silicon
            else:
                self.device = torch.device('cpu')
        else:
            self.device = torch.device(device)
        
        print(f"GPU Carver using device: {self.device}")
        
        # カメラパラメータをGPUに転送
        self._prepare_camera_matrices()
        
        # ボクセル座標をGPUに転送（キャッシュ）
        voxel_centers_np = voxel_grid.get_voxel_centers()
        self.voxel_centers_gpu = torch.from_numpy(voxel_centers_np).float().to(self.device)
    
    def _prepare_camera_matrices(self):
        """カメラ投影行列をGPUに転送"""
        self.projection_matrices = []
        self.image_sizes = []
        
        for cam in self.cameras:
            P = torch.from_numpy(cam.projection_matrix).float().to(self.device)
            self.projection_matrices.append(P)
            self.image_sizes.append((cam.image_width, cam.image_height))
    
    def carve_frame(self, masks: List[np.ndarray]) -> np.ndarray:
        """
        GPU上でVoxel Carvingを実行
        
        Parameters
        ----------
        masks : List[np.ndarray]
            各カメラのマスク画像リスト
        
        Returns
        -------
        occupied_centers : np.ndarray
            占有ボクセルの座標（CPU上）
        """
        # 占有フラグの初期化
        occupied = torch.ones(len(self.voxel_centers_gpu), dtype=torch.bool, device=self.device)
        
        # 同次座標に変換
        N = len(self.voxel_centers_gpu)
        ones = torch.ones(N, 1, device=self.device)
        voxel_homo = torch.cat([self.voxel_centers_gpu, ones], dim=1)  # (N, 4)
        
        # 各カメラで判定
        for cam_idx, (P, (img_w, img_h)) in enumerate(zip(self.projection_matrices, self.image_sizes)):
            # マスクをGPUに転送（負のストライドを回避）
            mask_np = np.ascontiguousarray(masks[cam_idx])
            mask_torch = torch.from_numpy(mask_np).to(self.device)
            
            # 投影: p = P @ voxel_homo.T  → (3, N)
            p = P @ voxel_homo.T
            
            # 正規化
            Z = p[2, :]
            is_valid = Z > 1e-6
            
            u = torch.where(is_valid, p[0, :] / Z, torch.zeros_like(Z))
            v = torch.where(is_valid, p[1, :] / Z, torch.zeros_like(Z))
            
            # 画像境界チェック
            in_image = (u >= 0) & (u < img_w) & (v >= 0) & (v < img_h)
            is_valid = is_valid & in_image
            
            # マスク値を取得（有効な投影のみ）
            valid_indices = torch.where(is_valid)[0]
            if len(valid_indices) > 0:
                u_idx = u[valid_indices].long()
                v_idx = v[valid_indices].long()
                
                # インデックスを境界内にクリップ（安全のため）
                u_idx = torch.clamp(u_idx, 0, img_w - 1)
                v_idx = torch.clamp(v_idx, 0, img_h - 1)
                
                mask_values = mask_torch[v_idx, u_idx]
                
                # マスク判定
                foreground = mask_values == 255
                occupied[valid_indices] = occupied[valid_indices] & foreground
            
            # 投影が無効なボクセルはcarve
            occupied = occupied & is_valid
        
        # 占有ボクセルをCPUに戻す
        occupied_centers = self.voxel_centers_gpu[occupied].cpu().numpy()
        
        return occupied_centers


class GPUColorVoter:
    """GPU加速されたColor Voter（PyTorch使用）"""
    
    def __init__(self, cameras, device: Optional[str] = None, min_valid_cameras: int = 2):
        """
        Parameters
        ----------
        cameras : List[CameraModel]
            カメラリスト
        device : Optional[str]
            デバイス指定
        min_valid_cameras : int
            最小カメラ数
        """
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is not installed")
        
        self.cameras = cameras
        self.min_valid_cameras = min_valid_cameras
        
        # デバイス選択
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device('cuda')
            elif torch.backends.mps.is_available():
                self.device = torch.device('mps')
            else:
                self.device = torch.device('cpu')
        else:
            self.device = torch.device(device)
        
        print(f"GPU Color Voter using device: {self.device}")
        
        # カメラパラメータをGPUに転送
        self.projection_matrices = []
        self.image_sizes = []
        
        for cam in self.cameras:
            P = torch.from_numpy(cam.projection_matrix).float().to(self.device)
            self.projection_matrices.append(P)
            self.image_sizes.append((cam.image_width, cam.image_height))
    
    def vote_colors(self, voxel_centers: np.ndarray,
                   rgb_images: List[np.ndarray],
                   masks: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """
        GPU上でColor Votingを実行
        
        Parameters
        ----------
        voxel_centers : np.ndarray
            ボクセル座標 (M, 3)
        rgb_images : List[np.ndarray]
            RGB画像リスト
        masks : List[np.ndarray]
            マスク画像リスト
        
        Returns
        -------
        colors : np.ndarray
            色 (K, 3)
        valid_indices : np.ndarray
            有効インデックス
        """
        M = len(voxel_centers)
        
        # ボクセルをGPUに転送
        voxel_torch = torch.from_numpy(voxel_centers).float().to(self.device)
        ones = torch.ones(M, 1, device=self.device)
        voxel_homo = torch.cat([voxel_torch, ones], dim=1)
        
        # 色の累積
        colors_sum = torch.zeros(M, 3, device=self.device)
        valid_counts = torch.zeros(M, dtype=torch.long, device=self.device)
        
        for cam_idx, (P, (img_w, img_h)) in enumerate(zip(self.projection_matrices, self.image_sizes)):
            # 画像とマスクをGPUに転送（負のストライドを回避するためコピー）
            rgb_np = np.ascontiguousarray(rgb_images[cam_idx])
            mask_np = np.ascontiguousarray(masks[cam_idx])
            
            rgb_torch = torch.from_numpy(rgb_np).float().to(self.device)
            mask_torch = torch.from_numpy(mask_np).to(self.device)
            
            # 投影
            p = P @ voxel_homo.T
            Z = p[2, :]
            is_valid = Z > 1e-6
            
            u = torch.where(is_valid, p[0, :] / Z, torch.zeros_like(Z))
            v = torch.where(is_valid, p[1, :] / Z, torch.zeros_like(Z))
            
            in_image = (u >= 0) & (u < img_w) & (v >= 0) & (v < img_h)
            is_valid = is_valid & in_image
            
            valid_indices = torch.where(is_valid)[0]
            if len(valid_indices) > 0:
                u_idx = u[valid_indices].long()
                v_idx = v[valid_indices].long()
                
                u_idx = torch.clamp(u_idx, 0, img_w - 1)
                v_idx = torch.clamp(v_idx, 0, img_h - 1)
                
                mask_values = mask_torch[v_idx, u_idx]
                foreground = mask_values == 255
                
                valid_fg = valid_indices[foreground]
                if len(valid_fg) > 0:
                    u_fg = u_idx[foreground]
                    v_fg = v_idx[foreground]
                    
                    rgb_values = rgb_torch[v_fg, u_fg]
                    colors_sum[valid_fg] += rgb_values
                    valid_counts[valid_fg] += 1
        
        # 有効ボクセルのフィルタリング
        valid_mask = valid_counts >= self.min_valid_cameras
        valid_indices_np = torch.where(valid_mask)[0].cpu().numpy()
        
        # 平均色を計算
        colors = colors_sum[valid_mask] / valid_counts[valid_mask].unsqueeze(1)
        colors_np = colors.cpu().numpy().astype(np.uint8)
        
        return colors_np, valid_indices_np
