#!/usr/bin/env python3
"""
ボリュメトリックビデオ処理パイプライン メインスクリプト
高速化版：マルチプロセス並列化、階層的Carving、GPU加速対応
"""

import sys
import argparse
from pathlib import Path

# srcモジュールをインポート可能にする
sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline import VolumetricVideoPipeline


def main():
    # コマンドライン引数のパース
    parser = argparse.ArgumentParser(description='Volumetric Video Processing')
    parser.add_argument('--data-dir', type=str, default='data',
                       help='Input data directory (default: data)')
    parser.add_argument('--output-dir', type=str, default='output',
                       help='Output directory (default: output)')
    parser.add_argument('--resolution', type=int, default=256,
                       help='Voxel resolution (default: 256)')
    parser.add_argument('--parallel', action='store_true',
                       help='Enable multiprocessing parallelization (6-7x speedup)')
    parser.add_argument('--num-workers', type=int, default=None,
                       help='Number of parallel workers (default: auto)')
    parser.add_argument('--gpu', action='store_true',
                       help='Enable GPU acceleration (10-50x speedup, requires PyTorch)')
    parser.add_argument('--gpu-device', type=str, default=None,
                       help='GPU device: cuda, mps, or cpu (default: auto)')
    parser.add_argument('--no-hierarchical', action='store_true',
                       help='Disable hierarchical carving (3-5x slower)')
    parser.add_argument('--incremental', action='store_true',
                       help='Enable incremental carving (2-4x speedup for video)')
    parser.add_argument('--save-images', action='store_true',
                       help='Save rendered images (slower)')
    
    args = parser.parse_args()
    
    # ディレクトリ設定
    project_dir = Path(__file__).parent
    data_dir = project_dir / args.data_dir
    output_dir = project_dir / args.output_dir
    
    print("=" * 60)
    print("Volumetric Video Processing - Optimized Version")
    print("=" * 60)
    print(f"Data directory: {data_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Resolution: {args.resolution}³ voxels")
    print(f"Parallel processing: {args.parallel}")
    print(f"GPU acceleration: {args.gpu}")
    print(f"Hierarchical carving: {not args.no_hierarchical}")
    print(f"Incremental carving: {args.incremental}")
    print("=" * 60)
    
    # パイプライン初期化
    pipeline = VolumetricVideoPipeline(
        data_dir, 
        output_dir,
        resolution=args.resolution,
        use_hierarchical=not args.no_hierarchical,
        use_incremental=args.incremental,
        use_gpu=args.gpu,
        gpu_device=args.gpu_device
    )
    
    # フレーム処理
    if args.parallel and not args.incremental and not args.gpu:
        # 並列処理（GPUとインクリメンタルとは併用不可）
        pipeline.process_all_frames_parallel(
            save_images=args.save_images,
            num_workers=args.num_workers
        )
    else:
        # GPUまたはインクリメンタルモードでは逐次処理
        if args.parallel and args.gpu:
            print("\nNote: GPU mode does not support parallel processing.")
            print("Processing sequentially with GPU acceleration...\n")
        elif args.parallel and args.incremental:
            print("\nWarning: Parallel processing disabled when using incremental mode\n")
        
        pipeline.process_all_frames(save_images=args.save_images)
    
    print(f"\n{'=' * 60}")
    print(f"Processing complete. Output saved to: {output_dir}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
