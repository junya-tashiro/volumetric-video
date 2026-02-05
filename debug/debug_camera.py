#!/usr/bin/env python3
"""
カメラパラメータ・座標系変換の詳細検証
"""

import sys
from pathlib import Path
import numpy as np
import json

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.camera_model import CameraModel
from src.voxel_carving import VoxelGrid
from src.utils import load_camera_params, load_scene_bbox, load_mask


def test_camera_projection():
    """カメラパラメータと投影をテスト"""
    
    project_dir = Path(__file__).parent
    data_dir = project_dir / "data"
    
    print("=" * 70)
    print("カメラパラメータ・投影テスト")
    print("=" * 70)
    
    # パラメータ読み込み
    camera_params = load_camera_params(data_dir / "camera_params.json")
    bbox_min, bbox_max = load_scene_bbox(data_dir / "scene_bbox.json")
    
    # cam_00 を確認
    cam_00_data = camera_params["cam_00"]
    
    print(f"\n【cam_00 パラメータ】")
    print(f"  image_width: {cam_00_data['image_width']}")
    print(f"  image_height: {cam_00_data['image_height']}")
    print(f"  K (焦点距離): {cam_00_data['K'][0][0]:.2f}")
    
    print(f"\n【外部パラメータ】")
    R = np.array(cam_00_data['R'])
    t = np.array(cam_00_data['t'])
    
    print(f"  R (回転):\n{R}")
    print(f"  t (並進): {t}")
    
    # R が回転行列か確認
    det_R = np.linalg.det(R)
    print(f"\n  det(R) = {det_R:.6f} (1.0 が正常)")
    
    RTR = R.T @ R
    print(f"  R.T @ R = \n{RTR}")
    print(f"    (単位行列が正常)")
    
    # カメラモデル作成
    camera = CameraModel(
        K=cam_00_data['K'],
        R=R,
        t=t,
        image_width=cam_00_data['image_width'],
        image_height=cam_00_data['image_height']
    )
    
    # テスト投影: scene_bbox の中心
    center = (bbox_min + bbox_max) / 2
    print(f"\n【scene_bbox 中心点】")
    print(f"  World: {center}")
    
    uv, is_valid = camera.project(center.reshape(1, -1))
    print(f"  投影先: {uv[0]}")
    print(f"  有効: {is_valid[0]}")
    
    if not is_valid[0]:
        print(f"  ⚠️  投影が無効（Z <= 0 または 画像外）")
    
    # テスト投影: scene_bbox の各頂点
    print(f"\n【scene_bbox の8頂点テスト】")
    vertices = np.array([
        bbox_min,
        [bbox_max[0], bbox_min[1], bbox_min[2]],
        [bbox_min[0], bbox_max[1], bbox_min[2]],
        [bbox_min[0], bbox_min[1], bbox_max[2]],
        [bbox_max[0], bbox_max[1], bbox_min[2]],
        [bbox_max[0], bbox_min[1], bbox_max[2]],
        [bbox_min[0], bbox_max[1], bbox_max[2]],
        bbox_max,
    ])
    
    uv_all, is_valid_all = camera.project(vertices)
    
    for i, (v, (u, vv), valid) in enumerate(zip(vertices, uv_all, is_valid_all)):
        status = "✓" if valid else "✗"
        print(f"  [{status}] v{i}: {v} → ({u:.1f}, {vv:.1f})")
    
    valid_count = np.sum(is_valid_all)
    print(f"\n  有効な頂点: {valid_count}/8")
    
    if valid_count == 0:
        print(f"  ❌ どの頂点も投影不可 → 座標系変換が誤っている可能性")
    
    # ボクセルグリッドの確認
    print(f"\n【ボクセルグリッド情報】")
    voxel_grid = VoxelGrid(bbox_min, bbox_max, resolution=256)
    
    print(f"  voxel_size: {voxel_grid.voxel_size}")
    
    # グリッドの中心点を投影
    center_voxel = voxel_grid.get_voxel_center(128, 128, 128)
    print(f"\n  中心ボクセル (128, 128, 128):")
    print(f"    世界座標: {center_voxel}")
    
    uv_center, is_valid_center = camera.project(center_voxel.reshape(1, -1))
    print(f"    投影先: {uv_center[0]}")
    print(f"    有効: {is_valid_center[0]}")
    
    # マスク確認
    mask = load_mask(data_dir / "cam_00" / "mask_0000.png")
    
    if is_valid_center[0]:
        u_c, v_c = uv_center[0]
        u_i = int(np.floor(u_c))
        v_i = int(np.floor(v_c))
        
        if 0 <= u_i < mask.shape[1] and 0 <= v_i < mask.shape[0]:
            mask_val = mask[v_i, u_i]
            print(f"    マスク値: {mask_val} (255=前景, 0=背景)")
        else:
            print(f"    ⚠️  投影座標がマスク範囲外")
    
    print("\n" + "=" * 70)


if __name__ == "__main__":
    test_camera_projection()
