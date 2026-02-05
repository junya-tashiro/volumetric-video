#!/usr/bin/env python3
"""
ボクセルがどのカメラに投影されるかを診断
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import json
from src.camera_model import CameraModel
from src.voxel_carving import VoxelGrid
from src.utils import load_camera_params, load_scene_bbox, load_mask

def main():
    data_dir = Path(__file__).parent / "data"
    
    print("=" * 60)
    print("ボクセル投影診断")
    print("=" * 60)
    
    # データ読み込み
    cam_params = load_camera_params(data_dir / "camera_params.json")
    bbox_min, bbox_max = load_scene_bbox(data_dir / "scene_bbox.json")
    
    print(f"\nシーン範囲:")
    print(f"  bbox_min: {bbox_min}")
    print(f"  bbox_max: {bbox_max}")
    
    # カメラモデル作成
    cameras = {}
    for cam_name, params in cam_params.items():
        cameras[cam_name] = CameraModel(
            K=np.array(params['K']),
            R=np.array(params['R']),
            t=np.array(params['t']),
            image_width=params['image_width'],
            image_height=params['image_height']
        )
    
    # ボクセルグリッド作成
    voxel_grid = VoxelGrid(
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        resolution=256
    )
    
    print(f"\nボクセルグリッド:")
    print(f"  解像度: {voxel_grid.resolution}³")
    print(f"  ボクセルサイズ: {voxel_grid.voxel_size}")
    print(f"  総ボクセル数: {voxel_grid.resolution**3:,}")
    
    # サンプルボクセルをテスト（中心付近）
    centers = voxel_grid.get_voxel_centers()
    center_idx = len(centers) // 2
    
    print(f"\n中心ボクセルのテスト:")
    print(f"  座標: {centers[center_idx]}")
    
    for cam_name, cam in cameras.items():
        uv, is_valid = cam.project(centers[center_idx:center_idx+1])
        print(f"  {cam_name}: uv={uv[0]}, valid={is_valid[0]}")
    
    # 全ボクセルの投影統計
    print(f"\n全ボクセルの投影統計:")
    
    frame_id = 0
    masks = []
    for cam_idx in range(len(cameras)):
        mask_path = data_dir / f"cam_{cam_idx:02d}" / f"mask_{frame_id:04d}.png"
        masks.append(load_mask(mask_path))
    
    for cam_idx, (cam_name, cam) in enumerate(cameras.items()):
        # 全ボクセルを投影
        uv, is_valid = cam.project(centers)
        
        num_valid = np.sum(is_valid)
        
        # 有効な投影のうち、マスクが255のもの
        mask = masks[cam_idx]
        
        num_foreground = 0
        if num_valid > 0:
            valid_uv = uv[is_valid]
            u = valid_uv[:, 0].astype(int)
            v = valid_uv[:, 1].astype(int)
            
            # マスク値を取得
            mask_values = mask[v, u]
            num_foreground = np.sum(mask_values == 255)
        
        print(f"  {cam_name}:")
        print(f"    画像内に投影: {num_valid:,} / {len(centers):,} ({100*num_valid/len(centers):.1f}%)")
        print(f"    前景に投影:   {num_foreground:,} / {num_valid:,} ({100*num_foreground/num_valid if num_valid > 0 else 0:.1f}%)")
    
    print("\n" + "=" * 60)

if __name__ == "__main__":
    main()
