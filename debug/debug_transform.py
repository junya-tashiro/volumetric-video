#!/usr/bin/env python3
"""
座標系変換の詳細デバッグ
"""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils import load_camera_params, load_scene_bbox
from src.camera_model import CameraModel


def debug_coordinate_transform():
    """座標系変換を詳細に検証"""
    
    project_dir = Path(__file__).parent
    data_dir = project_dir / "data"
    
    print("=" * 70)
    print("座標系変換デバッグ")
    print("=" * 70)
    
    # パラメータ読み込み
    camera_params = load_camera_params(data_dir / "camera_params.json")
    bbox_min, bbox_max = load_scene_bbox(data_dir / "scene_bbox.json")
    
    cam_00_data = camera_params["cam_00"]
    R = np.array(cam_00_data['R'])
    t = np.array(cam_00_data['t']).reshape(3, 1)
    
    # テスト点: scene_bbox の中心
    test_point_world = ((bbox_min + bbox_max) / 2).reshape(3, 1)
    
    print(f"\n【テスト点（world座標）】")
    print(f"  {test_point_world.flatten()}")
    
    # 手動で座標変換
    print(f"\n【手動計算（X_cam = R @ X_world + t）】")
    test_point_cam_manual = R @ test_point_world + t
    print(f"  R @ X_world + t = {test_point_cam_manual.flatten()}")
    print(f"  Z_cam = {test_point_cam_manual[2, 0]:.6f}")
    
    if test_point_cam_manual[2, 0] <= 0:
        print(f"  ❌ Z_cam <= 0 → カメラの背後！")
    else:
        print(f"  ✓ Z_cam > 0 → カメラの前方")
    
    # CameraModel クラスで計算
    print(f"\n【CameraModel.world_to_camera()】")
    camera = CameraModel(
        K=cam_00_data['K'],
        R=R,
        t=t.flatten(),
        image_width=cam_00_data['image_width'],
        image_height=cam_00_data['image_height']
    )
    
    test_point_cam_api = camera.world_to_camera(test_point_world.flatten())
    print(f"  {test_point_cam_api}")
    print(f"  Z_cam = {test_point_cam_api[2]:.6f}")
    
    # 一致性チェック
    if np.allclose(test_point_cam_manual.flatten(), test_point_cam_api):
        print(f"  ✓ 手動計算と一致")
    else:
        print(f"  ❌ 手動計算と不一致！")
    
    # 複数のテスト点をテスト
    print(f"\n【複数テスト点の Z値】")
    test_points = [
        ("scene_bbox min", bbox_min),
        ("scene_bbox max", bbox_max),
        ("scene_bbox center", (bbox_min + bbox_max) / 2),
        ("origin", np.array([0, 0, 0])),
        ("X軸正", np.array([1, 0, 0])),
        ("Y軸正", np.array([0, 1, 0])),
        ("Z軸正", np.array([0, 0, 1])),
    ]
    
    for name, point in test_points:
        cam_coord = camera.world_to_camera(point)
        z_val = cam_coord[2]
        status = "✓" if z_val > 0 else "❌"
        print(f"  [{status}] {name:20s}: Z = {z_val:8.4f}")
    
    # Blender座標系の解釈を確認
    print(f"\n【座標系の解釈】")
    print(f"  Blender座標系:")
    print(f"    X: 右  (+X は右方向)")
    print(f"    Y: 前  (+Y は前方)")
    print(f"    Z: 上  (+Z は上方向)")
    print(f"")
    print(f"  OpenCV座標系（カメラから見て）:")
    print(f"    X: 右  (+X は右方向)")
    print(f"    Y: 下  (+Y は下方向）")
    print(f"    Z: 前  (+Z はカメラ前方)")
    print(f"")
    print(f"  scene_bbox:")
    print(f"    X: [{bbox_min[0]:6.3f}, {bbox_max[0]:6.3f}]  (右に広がる)")
    print(f"    Y: [{bbox_min[1]:6.3f}, {bbox_max[1]:6.3f}]  (Blender座標系)")
    print(f"    Z: [{bbox_min[2]:6.3f}, {bbox_max[2]:6.3f}]  (Blender座標系)")
    
    # カメラ位置をテスト
    print(f"\n【カメラ位置推定】")
    print(f"  t (並進) = {t.flatten()}")
    print(f"  これは World → Camera 変換なので、")
    print(f"  カメラ位置（world） = -R.T @ t")
    
    camera_pos_world = -R.T @ t
    print(f"  カメラ位置（world座標）= {camera_pos_world.flatten()}")
    
    print("\n" + "=" * 70)


if __name__ == "__main__":
    debug_coordinate_transform()
