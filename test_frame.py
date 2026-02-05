#!/usr/bin/env python3
"""
データセット検証・カメラ追加による PLY 変化確認テスト
各視点を追加するごとに PLY がどう変化するかを観察
"""

import sys
from pathlib import Path
import numpy as np

# srcモジュールをインポート可能にする
sys.path.insert(0, str(Path(__file__).parent))

from src.camera_model import CameraModel
from src.voxel_carving import VoxelGrid, VoxelCarver
from src.color_voting import ColorVoter
from src.rendering import PointCloudRenderer
from src.utils import (
    load_camera_params, load_scene_bbox, load_image, load_mask, 
    get_frame_files
)


def test_incremental_cameras():
    """カメラを1個ずつ追加して PLY の変化を確認"""
    
    project_dir = Path(__file__).parent
    data_dir = project_dir / "data"
    output_dir = project_dir / "output_test"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print("カメラ追加による PLY 変化確認テスト")
    print("=" * 70)
    
    # パラメータ読み込み
    print("\n[準備] パラメータ読み込み...")
    camera_params = load_camera_params(data_dir / "camera_params.json")
    bbox_min, bbox_max = load_scene_bbox(data_dir / "scene_bbox.json")
    
    # 全カメラを初期化（順序が重要）
    all_cameras = []
    for cam_name in sorted(camera_params.keys()):
        cam_data = camera_params[cam_name]
        cam = CameraModel(
            K=cam_data["K"],
            R=cam_data["R"],
            t=cam_data["t"],
            image_width=cam_data["image_width"],
            image_height=cam_data["image_height"]
        )
        all_cameras.append((cam_name, cam))
    
    num_cameras = len(all_cameras)
    print(f"  ✓ 全カメラ数: {num_cameras}")
    print(f"  ✓ カメラ: {[name for name, _ in all_cameras]}")
    
    # フレームファイル取得
    frame_files = get_frame_files(data_dir, 0)
    if not frame_files:
        print("  ✗ フレーム0のファイルが見つかりません")
        return False
    
    # ボクセルグリッド・レンダラー（共通）
    voxel_grid = VoxelGrid(bbox_min, bbox_max, resolution=256)
    voxel_size = float(np.min(voxel_grid.voxel_size))
    renderer = PointCloudRenderer(voxel_size, point_size_factor=1.0)
    
    print(f"  ✓ ボクセル解像度: 256³")
    print(f"  ✓ ボクセルサイズ: {voxel_grid.voxel_size}")
    
    # 全フレームデータ先読み
    print("\n[準備] 全カメラのRGB・マスク読み込み...")
    all_rgb = {}
    all_masks = {}
    for cam_idx, (cam_name, _) in enumerate(all_cameras):
        if cam_idx not in frame_files:
            print(f"  ✗ カメラ {cam_name} (idx={cam_idx}) のファイルが見つかりません")
            return False
        rgb_path, mask_path = frame_files[cam_idx]
        all_rgb[cam_idx] = load_image(rgb_path)
        all_masks[cam_idx] = load_mask(mask_path)
    print("  ✓ 全カメラのデータ読み込み完了")
    
    # カメラを1個ずつ追加
    print("\n" + "=" * 70)
    print("カメラ追加シミュレーション")
    print("=" * 70)
    
    accumulated_cameras = []
    accumulated_carver = None
    accumulated_color_voter = None
    
    for add_idx, (cam_name, cam) in enumerate(all_cameras):
        print(f"\n[ステップ {add_idx + 1}/{num_cameras}] カメラ {cam_name} を追加")
        print("-" * 70)
        
        accumulated_cameras.append(cam)
        
        # Carver と Color Voter を再作成
        accumulated_carver = VoxelCarver(accumulated_cameras, voxel_grid)
        accumulated_color_voter = ColorVoter(accumulated_cameras, min_valid_cameras=1)
        
        # Carving (現在のカメラセットで)
        print(f"  [Carving] {len(accumulated_cameras)} 視点でボクセルをカービング...")
        
        # 使用中のカメラインデックスのみでマスクを準備
        current_masks = [all_masks[i] for i in range(len(accumulated_cameras))]
        current_rgb = [all_rgb[i] for i in range(len(accumulated_cameras))]
        
        occupied_centers = accumulated_carver.carve_frame(current_masks)
        num_occupied = len(occupied_centers)
        
        print(f"    → 占有ボクセル数: {num_occupied:,}")
        
        if num_occupied == 0:
            print(f"    ⚠ 占有ボクセルがありません。スキップ")
            continue
        
        # Color Voting
        print(f"  [Color Voting] {len(accumulated_cameras)} 視点で色を投票...")
        colors, valid_indices = accumulated_color_voter.vote_colors(
            occupied_centers, current_rgb, current_masks
        )
        
        # 有効なボクセルのみに絞る
        final_centers = occupied_centers[valid_indices]
        final_colors = colors
        
        # PLY 生成・保存
        step_output_dir = output_dir / f"step_{add_idx:02d}_{cam_name}"
        step_output_dir.mkdir(parents=True, exist_ok=True)
        
        ply_path = step_output_dir / "point_cloud.ply"
        
        # 点群を作成して保存
        pcd = renderer.create_point_cloud(final_centers, final_colors)
        renderer.save_point_cloud_ply(pcd, ply_path)
        
        if ply_path.exists():
            file_size_kb = ply_path.stat().st_size / 1024
            print(f"    ✓ PLY 保存: {ply_path.name} ({file_size_kb:.2f} KB)")
            print(f"    ✓ ポイント数: {len(final_centers):,}")
            
            # 統計情報
            print(f"    ✓ 色情報: R={final_colors[:, 0].mean():.1f} G={final_colors[:, 1].mean():.1f} B={final_colors[:, 2].mean():.1f}")
        else:
            print(f"    ✗ PLY 保存失敗")
    
    print("\n" + "=" * 70)
    print("テスト完了")
    print("=" * 70)
    print(f"\n出力ディレクトリ: {output_dir}")
    print("各ステップの PLY ファイルが生成されました")
    print("Open3D や Meshlab などで可視化して変化を確認できます")
    
    return True


if __name__ == "__main__":
    test_incremental_cameras()
