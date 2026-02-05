#!/usr/bin/env python3
"""
複数カメラの投影差異を検証
複数視点で本当に異なる投影されているか確認
"""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.camera_model import CameraModel
from src.utils import load_camera_params, load_scene_bbox


def test_multi_camera_projection():
    """複数カメラの投影差異をテスト"""
    
    project_dir = Path(__file__).parent
    data_dir = project_dir / "data"
    
    print("=" * 70)
    print("複数カメラ投影差異テスト")
    print("=" * 70)
    
    # パラメータ読み込み
    camera_params = load_camera_params(data_dir / "camera_params.json")
    bbox_min, bbox_max = load_scene_bbox(data_dir / "scene_bbox.json")
    
    # scene_bbox の中心
    center = (bbox_min + bbox_max) / 2
    
    print(f"\n【テスト点】")
    print(f"  scene_bbox center: {center}")
    
    # 各カメラの t を確認
    print(f"\n【各カメラの並進ベクトル t】")
    cameras_data = {}
    for cam_name in sorted(camera_params.keys()):
        cam_data = camera_params[cam_name]
        t = np.array(cam_data['t'])
        R = np.array(cam_data['R'])
        
        cameras_data[cam_name] = (R, t)
        
        print(f"  {cam_name}: t = {t}")
        
        # カメラ位置（world）を逆算: cam_pos = -R.T @ t
        cam_pos = -R.T @ t
        print(f"            cam_pos_world = {cam_pos}")
    
    # すべての t が同じか確認
    ts = [cameras_data[name][1] for name in sorted(cameras_data.keys())]
    ts = np.array(ts)
    
    print(f"\n【t の多様性】")
    t_distances = []
    for i in range(len(ts) - 1):
        dist = np.linalg.norm(ts[i] - ts[i+1])
        t_distances.append(dist)
        print(f"  ||t_{i} - t_{i+1}|| = {dist:.6f}")
    
    if np.all(np.array(t_distances) < 1e-6):
        print(f"  ❌ すべての t がほぼ同じ（カメラが同じ位置）")
    else:
        print(f"  ✓ t が異なる（カメラが異なる位置）")
    
    # 複数カメラで投影テスト
    print(f"\n【scene_bbox center の投影】")
    for cam_name in sorted(cameras_data.keys())[:3]:  # 最初の3カメラ
        R, t = cameras_data[cam_name]
        camera = CameraModel(
            K=camera_params[cam_name]['K'],
            R=R,
            t=t,
            image_width=camera_params[cam_name]['image_width'],
            image_height=camera_params[cam_name]['image_height']
        )
        
        uv, is_valid = camera.project(center.reshape(1, -1))
        print(f"  {cam_name}:")
        print(f"    投影先: {uv[0]}")
        print(f"    有効: {is_valid[0]}")
    
    # ボクセルグリッド内の複数点をテスト
    print(f"\n【ボクセルグリッド内の複数点を複数カメラで投影】")
    
    from src.voxel_carving import VoxelGrid
    voxel_grid = VoxelGrid(bbox_min, bbox_max)
    
    # テスト用に複数のボクセルを選択
    test_indices = [(50, 50, 50), (100, 100, 100), (150, 150, 150), (200, 200, 200)]
    
    for idx_tuple in test_indices:
        i, j, k = idx_tuple
        voxel_center = voxel_grid.get_voxel_center(i, j, k)
        
        print(f"\n  Voxel ({i}, {j}, {k}): {voxel_center}")
        
        valid_count = 0
        projection_diversity = []
        
        for cam_name in sorted(camera_params.keys())[:2]:  # 最初の2カメラのみ表示
            R, t = cameras_data[cam_name]
            camera = CameraModel(
                K=camera_params[cam_name]['K'],
                R=R,
                t=t,
                image_width=camera_params[cam_name]['image_width'],
                image_height=camera_params[cam_name]['image_height']
            )
            
            uv, is_valid = camera.project(voxel_center.reshape(1, -1))
            
            if is_valid[0]:
                valid_count += 1
                projection_diversity.append(tuple(uv[0]))
                print(f"    {cam_name}: {uv[0]} ✓")
            else:
                print(f"    {cam_name}: (invalid) ✗")
        
        # 投影の多様性をチェック
        if len(projection_diversity) > 1:
            dist = np.linalg.norm(
                np.array(projection_diversity[0]) - np.array(projection_diversity[1])
            )
            print(f"    投影座標の差: {dist:.2f} pixels")
            if dist < 1.0:
                print(f"    ⚠️  投影位置がほぼ同じ")
    
    print("\n" + "=" * 70)
    print("【結論】")
    print("  - t が全て同じ → カメラが同じ位置 → 複数視点の利点がない")
    print("  - 投影が全カメラで同じ → R が固定値 → 複数視点の利点がない")
    print("  - これが線状の点しか得られない理由かもしれません")
    print("=" * 70)


if __name__ == "__main__":
    test_multi_camera_projection()
