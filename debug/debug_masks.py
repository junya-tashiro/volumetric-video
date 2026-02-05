#!/usr/bin/env python3
"""
マスク画像の状態を診断
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from src.utils import load_mask, load_camera_params
import cv2

def main():
    data_dir = Path(__file__).parent / "data"
    
    print("=" * 60)
    print("マスク画像診断")
    print("=" * 60)
    
    # カメラ数を取得
    cam_params = load_camera_params(data_dir / "camera_params.json")
    num_cams = len(cam_params)
    
    frame_id = 0
    
    for cam_idx in range(num_cams):
        mask_path = data_dir / f"cam_{cam_idx:02d}" / f"mask_{frame_id:04d}.png"
        
        print(f"\n[cam_{cam_idx:02d}]")
        print(f"  パス: {mask_path}")
        print(f"  存在: {mask_path.exists()}")
        
        if mask_path.exists():
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                print(f"  サイズ: {mask.shape}")
                print(f"  値の範囲: [{mask.min()}, {mask.max()}]")
                
                # 統計
                num_255 = np.sum(mask == 255)
                num_0 = np.sum(mask == 0)
                total = mask.size
                
                print(f"  前景(255): {num_255} ピクセル ({100*num_255/total:.1f}%)")
                print(f"  背景(0):   {num_0} ピクセル ({100*num_0/total:.1f}%)")
                print(f"  その他:    {total - num_255 - num_0} ピクセル")
                
                if num_255 == 0:
                    print("  ⚠️  警告: 前景ピクセルが0個！")
            else:
                print("  ✗ 画像読み込み失敗")
        else:
            print("  ✗ ファイルが存在しません")
    
    print("\n" + "=" * 60)
    print("診断完了")
    print("=" * 60)

if __name__ == "__main__":
    main()
