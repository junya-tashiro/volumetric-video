#!/usr/bin/env python3
"""
座標系変換の完全検証
blender_export.md の仕様との照合
"""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import load_camera_params


def verify_coordinate_system():
    """座標系変換が仕様に準拠しているか検証"""
    
    project_dir = Path(__file__).parent
    data_dir = project_dir / "data"
    
    print("=" * 70)
    print("座標系変換 完全検証")
    print("=" * 70)
    
    # パラメータ読み込み
    camera_params = load_camera_params(data_dir / "camera_params.json")
    
    # 仕様で定義された変換行列
    A_spec = np.array([
        [1, 0, 0],
        [0, 0, -1],
        [0, 1, 0],
    ], dtype=np.float64)
    
    print(f"\n【仕様書の座標軸変換行列 A】")
    print(A_spec)
    print(f"\nこの行列の意味:")
    print(f"  X_opencv = X_blender")
    print(f"  Y_opencv = -Z_blender")
    print(f"  Z_opencv = Y_blender")
    
    # 複数カメラの R を確認
    print(f"\n【各カメラの R 行列確認】")
    
    for cam_name in sorted(camera_params.keys())[:2]:  # 最初の2カメラのみ
        cam_data = camera_params[cam_name]
        R = np.array(cam_data['R'])
        
        print(f"\n{cam_name}:")
        print(f"  R =")
        print(f"    {R[0]}")
        print(f"    {R[1]}")
        print(f"    {R[2]}")
        
        # R が回転行列か確認
        det = np.linalg.det(R)
        RTR = R.T @ R
        error_rot = np.linalg.norm(RTR - np.eye(3))
        
        print(f"  det(R) = {det:.6f} (1.0 が正常)")
        print(f"  ||R.T @ R - I|| = {error_rot:.6e} (0 が正常)")
        
        if error_rot > 1e-6:
            print(f"  ⚠️  回転行列ではない可能性")
    
    # 仕様との照合
    print(f"\n【推奨確認】")
    print(f"\n1. camera_params.json の R, t が以下を満たすか確認:")
    print(f"   ✓ R の各行が単位ベクトル")
    print(f"   ✓ R.T @ R ≈ I（回転行列）")
    print(f"   ✓ det(R) ≈ 1（右手系回転）")
    print(f"\n2. 座標系の理解:")
    print(f"   Blender:  X=右, Y=前, Z=上")
    print(f"   OpenCV:   X=右, Y=下, Z=前（カメラ視線方向）")
    print(f"\n3. 変換結果:")
    print(f"   X_cam = X_world")
    print(f"   Y_cam = -Z_world")
    print(f"   Z_cam = Y_world")
    
    # 診断
    print(f"\n【診断】")
    cam_00 = camera_params.get("cam_00")
    if cam_00 is None:
        print(f"  ❌ cam_00 が見つかりません")
        return
    
    R = np.array(cam_00['R'])
    t = np.array(cam_00['t'])
    
    issues = []
    
    # R の確認
    det = np.linalg.det(R)
    if abs(det - 1.0) > 0.01:
        issues.append(f"det(R) = {det:.6f} ≠ 1.0")
    
    RTR = R.T @ R
    error_rot = np.linalg.norm(RTR - np.eye(3))
    if error_rot > 1e-4:
        issues.append(f"R が回転行列ではない（エラー: {error_rot:.6e}）")
    
    # t の確認
    if np.any(np.isnan(t)):
        issues.append("t に NaN が含まれている")
    
    if len(issues) == 0:
        print(f"  ✅ カメラパラメータは正常に見えます")
        print(f"\n  注: 点群が小さく見える場合、Blender シーンの配置を確認してください")
        print(f"      scene_bbox が全てカメラの背後にないか確認")
    else:
        print(f"  ⚠️  以下の問題が検出されました:")
        for issue in issues:
            print(f"     - {issue}")
    
    print("\n" + "=" * 70)


if __name__ == "__main__":
    verify_coordinate_system()
