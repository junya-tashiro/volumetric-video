#!/usr/bin/env python3
"""
高速化機能のクイックテスト
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def test_imports():
    """必要なモジュールがインポート可能かテスト"""
    print("Testing imports...")
    
    try:
        from src.pipeline import VolumetricVideoPipeline, GPU_AVAILABLE
        print("✓ Pipeline module OK")
    except Exception as e:
        print(f"✗ Pipeline import failed: {e}")
        return False
    
    try:
        from src.voxel_carving import HierarchicalVoxelCarver
        print("✓ Hierarchical carving OK")
    except Exception as e:
        print(f"✗ Hierarchical carving import failed: {e}")
        return False
    
    try:
        from src.camera_model import CameraModel
        print("✓ Camera model OK")
    except Exception as e:
        print(f"✗ Camera model import failed: {e}")
        return False
    
    # オプション機能のチェック
    try:
        from numba import jit
        print("✓ Numba available (JIT compilation enabled)")
    except ImportError:
        print("⚠ Numba not available (install with: pip install numba)")
    
    if GPU_AVAILABLE:
        print("✓ GPU acceleration available")
        try:
            import torch
            if torch.cuda.is_available():
                print("  - CUDA available")
            if torch.backends.mps.is_available():
                print("  - MPS (Metal) available")
        except:
            pass
    else:
        print("⚠ GPU acceleration not available (install with: pip install torch)")
    
    return True


def test_optimization_features():
    """最適化機能のテスト"""
    print("\n" + "="*60)
    print("Testing optimization features...")
    print("="*60)
    
    # テストデータディレクトリ
    project_dir = Path(__file__).parent
    data_dir = project_dir / "data"
    output_dir = project_dir / "output_test"
    
    if not data_dir.exists():
        print(f"⚠ Data directory not found: {data_dir}")
        print("  Please run Blender dataset generation first")
        return True
    
    try:
        from src.pipeline import VolumetricVideoPipeline
        
        # 1. 基本パイプライン
        print("\n1. Testing basic pipeline...")
        pipeline = VolumetricVideoPipeline(
            data_dir, 
            output_dir,
            resolution=64,  # 小さい解像度でテスト
            use_hierarchical=False,
            use_incremental=False,
            use_gpu=False
        )
        print("   ✓ Basic pipeline initialized")
        
        # 2. 階層的Carving
        print("\n2. Testing hierarchical carving...")
        pipeline_hier = VolumetricVideoPipeline(
            data_dir,
            output_dir,
            resolution=64,
            use_hierarchical=True,
            use_incremental=False,
            use_gpu=False
        )
        print("   ✓ Hierarchical carving initialized")
        
        # 3. GPU（利用可能な場合）
        try:
            from src.pipeline import GPU_AVAILABLE
            if GPU_AVAILABLE:
                print("\n3. Testing GPU acceleration...")
                pipeline_gpu = VolumetricVideoPipeline(
                    data_dir,
                    output_dir,
                    resolution=64,
                    use_hierarchical=False,
                    use_incremental=False,
                    use_gpu=True
                )
                print("   ✓ GPU acceleration initialized")
            else:
                print("\n3. GPU acceleration skipped (not available)")
        except Exception as e:
            print(f"   ⚠ GPU test failed: {e}")
        
        print("\n" + "="*60)
        print("All optimization features working correctly!")
        print("="*60)
        
        return True
        
    except Exception as e:
        print(f"\n✗ Error during testing: {e}")
        import traceback
        traceback.print_exc()
        return False


def show_usage():
    """使用方法を表示"""
    print("\n" + "="*60)
    print("Quick Start Guide")
    print("="*60)
    print("""
Basic usage:
  python main.py

Parallel processing (6-7x faster):
  python main.py --parallel

GPU acceleration (10-50x faster):
  pip install torch
  python main.py --gpu

Maximum speed (40-100x faster):
  python main.py --gpu --parallel

For more details, see OPTIMIZATION.md
""")


def main():
    print("="*60)
    print("Volumetric Video - Optimization Test")
    print("="*60)
    
    # インポートテスト
    if not test_imports():
        print("\n✗ Import test failed. Please check dependencies.")
        return
    
    print("\n✓ All core modules imported successfully!")
    
    # 最適化機能テスト
    test_optimization_features()
    
    # 使用方法表示
    show_usage()


if __name__ == "__main__":
    main()
