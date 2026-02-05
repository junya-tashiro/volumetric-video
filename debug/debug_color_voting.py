#!/usr/bin/env python3
"""
色投票の正確性を診断
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import cv2
from src.camera_model import CameraModel
from src.voxel_carving import VoxelGrid, VoxelCarver
from src.color_voting import ColorVoter
from src.utils import load_camera_params, load_scene_bbox, load_image, load_mask

def main():
    data_dir = Path(__file__).parent / "data"
    
    print("=" * 60)
    print("色投票診断")
    print("=" * 60)
    
    # データ読み込み
    cam_params = load_camera_params(data_dir / "camera_params.json")
    bbox_min, bbox_max = load_scene_bbox(data_dir / "scene_bbox.json")
    
    # カメラ初期化
    cameras = []
    for cam_name in sorted(cam_params.keys()):
        cam_data = cam_params[cam_name]
        cam = CameraModel(
            K=np.array(cam_data['K']),
            R=np.array(cam_data['R']),
            t=np.array(cam_data['t']),
            image_width=cam_data['image_width'],
            image_height=cam_data['image_height']
        )
        cameras.append(cam)
    
    # ボクセルグリッド初期化
    voxel_grid = VoxelGrid(bbox_min, bbox_max, resolution=256)
    
    # フレーム0のデータ読み込み
    frame_id = 0
    rgb_images = []
    masks = []
    
    for cam_idx in range(len(cameras)):
        rgb_path = data_dir / f"cam_{cam_idx:02d}" / f"rgb_{frame_id:04d}.png"
        mask_path = data_dir / f"cam_{cam_idx:02d}" / f"mask_{frame_id:04d}.png"
        
        rgb = load_image(rgb_path)
        mask = load_mask(mask_path)
        
        # BGRをRGBに変換
        rgb = rgb[:, :, :3][:, :, ::-1]
        
        rgb_images.append(rgb)
        masks.append(mask)
    
    # Carving実行
    carver = VoxelCarver(cameras, voxel_grid)
    occupied_centers = carver.carve_frame(masks)
    
    print(f"\nVoxel Carving結果:")
    print(f"  占有ボクセル数: {len(occupied_centers):,}")
    
    if len(occupied_centers) == 0:
        print("  エラー: カービング後のボクセルが0")
        return
    
    # サンプルボクセルの色投票を詳細に確認
    print(f"\n特定ボクセルの色投票を詳細確認:")
    
    # 最初の10個のボクセルを確認
    for sample_idx in range(min(5, len(occupied_centers))):
        voxel_center = occupied_centers[sample_idx]
        print(f"\n  ボクセル {sample_idx}: {voxel_center}")
        
        rgb_samples_per_cam = []
        valid_cam_count = 0
        
        for cam_idx, camera in enumerate(cameras):
            uv, is_valid = camera.project(voxel_center.reshape(1, -1))
            
            if not is_valid[0]:
                print(f"    cam_{cam_idx:02d}: 投影無効")
                continue
            
            u, v = uv[0]
            u_i = int(np.floor(u))
            v_i = int(np.floor(v))
            
            # 画像境界チェック
            if u_i < 0 or u_i >= 800 or v_i < 0 or v_i >= 800:
                print(f"    cam_{cam_idx:02d}: 画像外 (u={u:.1f}, v={v:.1f})")
                continue
            
            mask = masks[cam_idx]
            mask_val = mask[v_i, u_i]
            
            if mask_val != 255:
                print(f"    cam_{cam_idx:02d}: 背景 (u={u:.1f}, v={v:.1f}, mask={mask_val})")
                continue
            
            rgb = rgb_images[cam_idx][v_i, u_i]
            rgb_samples_per_cam.append(rgb)
            valid_cam_count += 1
            print(f"    cam_{cam_idx:02d}: RGB={rgb} (u={u:.1f}, v={v:.1f})")
        
        if valid_cam_count >= 2:
            rgb_array = np.array(rgb_samples_per_cam)
            mean_color = np.mean(rgb_array, axis=0).astype(np.uint8)
            print(f"    → 平均色: {mean_color} (サンプル数: {valid_cam_count})")
        else:
            print(f"    → 無効 (サンプル数: {valid_cam_count} < 2)")
    
    # Color Voter実行
    print(f"\n全体の色投票を実行:")
    color_voter = ColorVoter(cameras, min_valid_cameras=2)
    colors, valid_indices = color_voter.vote_colors(occupied_centers, rgb_images, masks)
    
    print(f"  有効ボクセル数: {len(valid_indices):,} / {len(occupied_centers):,}")
    
    # 色の統計
    if len(colors) > 0:
        print(f"\n色の統計:")
        print(f"  R: {colors[:, 0].min()}-{colors[:, 0].max()} (平均: {colors[:, 0].mean():.1f})")
        print(f"  G: {colors[:, 1].min()}-{colors[:, 1].max()} (平均: {colors[:, 1].mean():.1f})")
        print(f"  B: {colors[:, 2].min()}-{colors[:, 2].max()} (平均: {colors[:, 2].mean():.1f})")
        
        # 色の分布
        print(f"\n色の分布:")
        print(f"  グレースケール (R≈G≈B): {np.sum(np.std(colors, axis=1) < 10)} ボクセル")
        print(f"  暗い (平均<64): {np.sum(np.mean(colors, axis=1) < 64)} ボクセル")
        print(f"  明るい (平均>192): {np.sum(np.mean(colors, axis=1) > 192)} ボクセル")
        
        # サンプル色を表示
        print(f"\n最初の20ボクセルの色:")
        for i in range(min(20, len(colors))):
            print(f"  {i:3d}: RGB{tuple(colors[i])}")

if __name__ == "__main__":
    main()
