#!/usr/bin/env python3
"""
PLY点群のデバッグ・検証スクリプト
"""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import load_camera_params, load_scene_bbox, load_image, load_mask
import open3d as o3d


def debug_ply():
    """生成されたPLYファイルを分析"""
    
    project_dir = Path(__file__).parent
    ply_file = project_dir / "output_test" / "frame_0000.ply"
    
    print("=" * 70)
    print("PLY点群デバッグ分析")
    print("=" * 70)
    
    # PLYファイル読み込み
    if not ply_file.exists():
        print(f"❌ PLYファイルが見つかりません: {ply_file}")
        return
    
    print(f"\n✓ ファイル読み込み: {ply_file}")
    pcd = o3d.io.read_point_cloud(str(ply_file))
    
    points = np.asarray(pcd.points)
    colors = np.asarray(pcd.colors)
    
    print(f"\n📊 点数: {len(points)}")
    print(f"📊 色数: {len(colors)}")
    
    # 座標統計
    print(f"\n【座標範囲】")
    print(f"  X: [{points[:, 0].min():.4f}, {points[:, 0].max():.4f}]")
    print(f"  Y: [{points[:, 1].min():.4f}, {points[:, 1].max():.4f}]")
    print(f"  Z: [{points[:, 2].min():.4f}, {points[:, 2].max():.4f}]")
    
    # 期待される範囲
    data_dir = project_dir / "data"
    bbox_min, bbox_max = load_scene_bbox(data_dir / "scene_bbox.json")
    
    print(f"\n【期待される座標範囲（scene_bbox）】")
    print(f"  X: [{bbox_min[0]:.4f}, {bbox_max[0]:.4f}]")
    print(f"  Y: [{bbox_min[1]:.4f}, {bbox_max[1]:.4f}]")
    print(f"  Z: [{bbox_min[2]:.4f}, {bbox_max[2]:.4f}]")
    
    # 座標が範囲内か確認
    in_bbox = np.all((points >= bbox_min) & (points <= bbox_max), axis=1)
    in_bbox_ratio = np.sum(in_bbox) / len(points) * 100
    
    print(f"\n【座標の有効性】")
    print(f"  範囲内の点: {np.sum(in_bbox)}/{len(points)} ({in_bbox_ratio:.1f}%)")
    if in_bbox_ratio < 100:
        out_of_bbox = ~in_bbox
        print(f"  ⚠️  範囲外の点が {np.sum(out_of_bbox)} 個")
    
    # 色統計
    print(f"\n【色値統計】")
    print(f"  R: [{colors[:, 0].min():.3f}, {colors[:, 0].max():.3f}]")
    print(f"  G: [{colors[:, 1].min():.3f}, {colors[:, 1].max():.3f}]")
    print(f"  B: [{colors[:, 2].min():.3f}, {colors[:, 2].max():.3f}]")
    
    # マスク画像の確認
    print(f"\n【マスク画像確認（frame 0, cam 0）】")
    data_dir = project_dir / "data"
    mask = load_mask(data_dir / "cam_00" / "mask_0000.png")
    
    foreground_pixels = np.sum(mask == 255)
    total_pixels = mask.shape[0] * mask.shape[1]
    fg_ratio = foreground_pixels / total_pixels * 100
    
    print(f"  解像度: {mask.shape}")
    print(f"  前景ピクセル: {foreground_pixels}/{total_pixels} ({fg_ratio:.1f}%)")
    print(f"  背景ピクセル: {total_pixels - foreground_pixels}")
    
    if fg_ratio < 1:
        print(f"  ⚠️  前景率が非常に低い（{fg_ratio:.1f}%）")
    
    # カメラパラメータ確認
    print(f"\n【カメラパラメータ（cam_00）】")
    camera_params = load_camera_params(data_dir / "camera_params.json")
    cam_00 = camera_params["cam_00"]
    
    print(f"  解像度: {cam_00['image_width']}x{cam_00['image_height']}")
    print(f"  K: {np.array(cam_00['K'])[0, 0]:.2f} (焦点距離)")
    
    # デバッグ結論
    print(f"\n【診断】")
    
    issues = []
    
    if in_bbox_ratio < 100:
        issues.append("座標が scene_bbox の範囲外")
    
    if len(points) < 100:
        issues.append("点数が少ない（< 100） → Carving判定が厳しい可能性")
    
    if fg_ratio < 5:
        issues.append("マスク画像の前景率が低い → マスク生成に問題")
    
    if len(issues) == 0:
        print("  ✅ 基本的な指標は問題なさそう")
        print("  💡 Cloud Compareの表示設定を確認してください")
        print("     - 背景色を白に設定")
        print("     - 点サイズを調整")
    else:
        print("  ⚠️  以下の問題が検出されました:")
        for issue in issues:
            print(f"     - {issue}")
    
    print("\n" + "=" * 70)


if __name__ == "__main__":
    debug_ply()
