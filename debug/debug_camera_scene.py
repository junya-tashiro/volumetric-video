#!/usr/bin/env python3
"""
カメラとシーンの位置関係を診断
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from src.camera_model import CameraModel
from src.utils import load_camera_params, load_scene_bbox

def main():
    data_dir = Path(__file__).parent / "data"
    
    print("=" * 60)
    print("カメラ・シーン位置関係診断")
    print("=" * 60)
    
    # データ読み込み
    cam_params = load_camera_params(data_dir / "camera_params.json")
    bbox_min, bbox_max = load_scene_bbox(data_dir / "scene_bbox.json")
    
    print(f"\nシーン範囲 (World座標系):")
    print(f"  bbox_min: {bbox_min}")
    print(f"  bbox_max: {bbox_max}")
    print(f"  中心: {(bbox_min + bbox_max) / 2}")
    
    # 各カメラについて
    for cam_name, params in cam_params.items():
        print(f"\n{'='*60}")
        print(f"{cam_name}:")
        
        K = np.array(params['K'])
        R = np.array(params['R'])
        t = np.array(params['t'])
        
        print(f"\n  内部パラメータ K:")
        print(f"    fx, fy = {K[0,0]:.1f}, {K[1,1]:.1f}")
        print(f"    cx, cy = {K[0,2]:.1f}, {K[1,2]:.1f}")
        
        print(f"\n  外部パラメータ:")
        print(f"    R =")
        for row in R:
            print(f"      [{row[0]:8.5f}, {row[1]:8.5f}, {row[2]:8.5f}]")
        print(f"    t = [{t[0]:8.5f}, {t[1]:8.5f}, {t[2]:8.5f}]")
        
        # カメラ位置を復元 (World座標系)
        # X_cam = R @ X_world + t
        # X_world = R.T @ (X_cam - t) = R.T @ X_cam - R.T @ t
        # カメラ位置: X_world = -R.T @ t
        cam_pos_world = -R.T @ t
        print(f"\n  カメラ位置 (World座標系): {cam_pos_world}")
        
        # シーン中心をカメラ座標系に変換
        scene_center = (bbox_min + bbox_max) / 2
        X_cam = R @ scene_center + t
        print(f"\n  シーン中心 (Camera座標系): {X_cam}")
        print(f"    Z_cam = {X_cam[2]:.3f} {'(カメラの前)' if X_cam[2] > 0 else '(カメラの後ろ)'}")
        
        # シーンの8頂点をカメラ座標系に変換
        corners = []
        for i in range(8):
            corner = np.array([
                bbox_min[0] if i & 1 == 0 else bbox_max[0],
                bbox_min[1] if i & 2 == 0 else bbox_max[1],
                bbox_min[2] if i & 4 == 0 else bbox_max[2],
            ])
            corners.append(corner)
        
        corners = np.array(corners)
        corners_cam = (R @ corners.T).T + t
        
        z_min = corners_cam[:, 2].min()
        z_max = corners_cam[:, 2].max()
        
        print(f"\n  シーンのZ範囲 (Camera座標系):")
        print(f"    Z_min = {z_min:.3f}")
        print(f"    Z_max = {z_max:.3f}")
        print(f"    カメラの前にある頂点数: {np.sum(corners_cam[:, 2] > 0)} / 8")

if __name__ == "__main__":
    main()
