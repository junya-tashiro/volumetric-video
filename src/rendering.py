"""
Open3D レンダリング・可視化
rendering_open3d.md の仕様に従う
"""

import numpy as np
import open3d as o3d
from pathlib import Path
from typing import Optional, Tuple


class PointCloudRenderer:
    """Open3Dを用いた点群レンダリング"""
    
    def __init__(self, voxel_size: float, 
                 window_width: int = 1280, 
                 window_height: int = 720,
                 point_size_factor: float = 1.0,
                 bg_color: Tuple[float, float, float] = (0.1, 0.1, 0.1)):
        """
        Parameters
        ----------
        voxel_size : float
            ボクセルサイズ（点サイズ計算用）
        window_width : int
            ウィンドウ幅（ピクセル）
        window_height : int
            ウィンドウ高さ（ピクセル）
        point_size_factor : float
            点サイズ係数 (デフォルト: 1.0)
            実際の点サイズ = voxel_size * point_size_factor
        bg_color : Tuple[float, float, float]
            背景色（RGB, 0-1）
        """
        self.voxel_size = voxel_size
        self.window_width = window_width
        self.window_height = window_height
        self.point_size_factor = point_size_factor
        self.bg_color = bg_color
        self.point_size = max(1.0, voxel_size * point_size_factor * 100)
    
    def create_point_cloud(self, centers: np.ndarray, 
                           colors: np.ndarray) -> o3d.geometry.PointCloud:
        """
        点群を作成
        
        Parameters
        ----------
        centers : np.ndarray
            ボクセル中心座標 (N, 3)
        colors : np.ndarray
            RGB色 (N, 3) で値は 0-255 または 0.0-1.0
        
        Returns
        -------
        pcd : o3d.geometry.PointCloud
            Open3D点群
        """
        pcd = o3d.geometry.PointCloud()
        
        # 座標設定
        pcd.points = o3d.utility.Vector3dVector(centers.astype(np.float64))
        
        # 色の正規化（0.0-1.0に統一）
        if colors.max() > 1.0:
            colors_normalized = colors.astype(np.float64) / 255.0
        else:
            colors_normalized = colors.astype(np.float64)
        
        pcd.colors = o3d.utility.Vector3dVector(colors_normalized)
        
        return pcd
    
    def render_and_capture(self, pcd: o3d.geometry.PointCloud, 
                           output_path: Path, 
                           auto_rotate_angle: float = 0.0) -> None:
        """
        点群をレンダリングして画像を保存
        
        Parameters
        ----------
        pcd : o3d.geometry.PointCloud
            点群
        output_path : Path
            出力画像パス
        auto_rotate_angle : float
            自動回転角度（度）。0の場合は固定視点
        """
        vis = o3d.visualization.Visualizer()
        vis.create_window(width=self.window_width, height=self.window_height)
        
        # 点群を追加
        vis.add_geometry(pcd)
        
        # 描画オプション設定
        opt = vis.get_render_option()
        opt.background_color = np.array(self.bg_color)
        opt.point_size = self.point_size
        
        # ビューコントロール取得
        view_ctrl = vis.get_view_control()
        
        # 初期視点設定（オブジェクト中心を自動設定）
        view_ctrl.reset_bounding_box()
        
        # 自動回転がある場合は回転を適用
        if auto_rotate_angle != 0.0:
            view_ctrl.rotate(auto_rotate_angle, 0)
        
        # レンダリング
        vis.poll_events()
        vis.update_renderer()
        
        # スクリーンショット保存
        vis.capture_screen_image(str(output_path), do_render=True)
        
        vis.destroy_window()
    
    def save_point_cloud_ply(self, pcd: o3d.geometry.PointCloud, 
                              output_path: Path) -> None:
        """
        点群をPLYファイルに保存
        
        Parameters
        ----------
        pcd : o3d.geometry.PointCloud
            点群
        output_path : Path
            出力ファイルパス
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        o3d.io.write_point_cloud(str(output_path), pcd)
