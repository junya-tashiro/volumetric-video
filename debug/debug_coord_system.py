#!/usr/bin/env python3
"""
camera_params.jsonの問題を診断
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import json

def main():
    with open('data/camera_params.json') as f:
        params = json.load(f)
    
    cam = params['cam_00']
    R = np.array(cam['R'])
    t = np.array(cam['t'])
    
    print("=" * 60)
    print("cam_00 分析")
    print("=" * 60)
    
    print(f"\nR =")
    print(R)
    print(f"\nt = {t}")
    
    # カメラ位置 (World座標系)
    cam_pos = -R.T @ t
    print(f"\nカメラ位置 (World): {cam_pos}")
    
    # Rの各列は、World座標系の基底をCamera座標系で表したもの
    print(f"\nR の各列 (Camera座標系での World軸):")
    print(f"  X_world in Camera: {R[:, 0]} (右)")
    print(f"  Y_world in Camera: {R[:, 1]} (前)")
    print(f"  Z_world in Camera: {R[:, 2]} (上)")
    
    # Rの各行は、Camera座標系の基底をWorld座標系で表したもの
    print(f"\nR の各行 (World座標系での Camera軸):")
    print(f"  X_camera in World: {R[0, :]} (Camera右)")
    print(f"  Y_camera in World: {R[1, :]} (Camera下)")
    print(f"  Z_camera in World: {R[2, :]} (Camera前)")
    
    # Camera前方向の確認
    camera_forward_in_world = R[2, :]
    print(f"\nカメラの視線方向 (World座標系): {camera_forward_in_world}")
    
    # シーン中心
    scene_center = np.array([0.038, -0.017, 0.955])
    print(f"シーン中心 (World): {scene_center}")
    
    # カメラからシーンへのベクトル
    vec_to_scene = scene_center - cam_pos
    vec_to_scene_norm = vec_to_scene / np.linalg.norm(vec_to_scene)
    print(f"\nカメラ→シーンのベクトル (World): {vec_to_scene}")
    print(f"正規化: {vec_to_scene_norm}")
    
    # 視線方向との内積
    dot = np.dot(camera_forward_in_world, vec_to_scene_norm)
    print(f"\n視線方向とシーン方向の内積: {dot:.3f}")
    print(f"  → カメラは{'シーンを向いている' if dot > 0.5 else 'シーンを向いていない'}")
    
    # シーン中心をCamera座標系へ
    X_cam = R @ scene_center + t
    print(f"\nシーン中心 (Camera座標系): {X_cam}")
    print(f"  X_cam (右) = {X_cam[0]:.3f}")
    print(f"  Y_cam (下) = {X_cam[1]:.3f}")
    print(f"  Z_cam (前) = {X_cam[2]:.3f}")

if __name__ == "__main__":
    main()
