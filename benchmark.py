#!/usr/bin/env python3
"""
高速化オプションのベンチマークスクリプト
各オプションの組み合わせで実行時間を計測
"""

import sys
import time
import subprocess
from pathlib import Path

# カラー出力用
class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    END = '\033[0m'
    BOLD = '\033[1m'

def run_benchmark(name, command, resolution=64):
    """
    ベンチマーク実行
    
    Parameters
    ----------
    name : str
        テスト名
    command : str
        実行コマンド
    resolution : int
        ボクセル解像度
    
    Returns
    -------
    elapsed_time : float
        実行時間（秒）
    """
    print(f"\n{Colors.CYAN}{'='*60}{Colors.END}")
    print(f"{Colors.BOLD}{name}{Colors.END}")
    print(f"{Colors.CYAN}{'='*60}{Colors.END}")
    print(f"Command: {command}")
    print(f"Resolution: {resolution}³ voxels")
    print()
    
    start_time = time.time()
    
    try:
        # コマンド実行
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True
        )
        
        elapsed_time = time.time() - start_time
        
        if result.returncode == 0:
            print(f"{Colors.GREEN}✓ Success{Colors.END}")
            print(f"{Colors.BOLD}Time: {elapsed_time:.2f} seconds{Colors.END}")
            return elapsed_time
        else:
            print(f"{Colors.RED}✗ Failed{Colors.END}")
            print(f"Error: {result.stderr[:200]}")
            return None
            
    except Exception as e:
        elapsed_time = time.time() - start_time
        print(f"{Colors.RED}✗ Error: {e}{Colors.END}")
        return None


def main():
    print(f"\n{Colors.HEADER}{Colors.BOLD}")
    print("="*60)
    print("   Volumetric Video - Performance Benchmark")
    print("="*60)
    print(f"{Colors.END}\n")
    
    # データディレクトリの確認
    data_dir = Path("data")
    if not data_dir.exists():
        print(f"{Colors.RED}Error: data/ directory not found{Colors.END}")
        print("Please run Blender dataset generation first")
        return
    
    # テスト解像度（小さめで高速に）
    resolution = 256
    
    # ベンチマーク設定
    benchmarks = [
        {
            "name": "1. ベースライン（階層なし・並列なし・GPUなし）",
            "command": f"python main.py --resolution {resolution} --no-hierarchical",
        },
        {
            "name": "2. 階層的Carving（Octree）",
            "command": f"python main.py --resolution {resolution}",
        },
        {
            "name": "3. 並列処理（4ワーカー）",
            "command": f"python main.py --resolution {resolution} --parallel --num-workers 4 --no-hierarchical",
        },
        {
            "name": "4. 並列 + 階層的Carving",
            "command": f"python main.py --resolution {resolution} --parallel --num-workers 4",
        },
    ]
    
    # GPU利用可能性チェック
    try:
        import torch
        if torch.backends.mps.is_available() or torch.cuda.is_available():
            benchmarks.extend([
                {
                    "name": "5. GPU加速",
                    "command": f"python main.py --resolution {resolution} --gpu --no-hierarchical",
                },
                {
                    "name": "6. GPU + 階層的Carving",
                    "command": f"python main.py --resolution {resolution} --gpu",
                },
            ])
            gpu_available = True
        else:
            gpu_available = False
            print(f"{Colors.YELLOW}Note: GPU not available, skipping GPU tests{Colors.END}")
    except ImportError:
        gpu_available = False
        print(f"{Colors.YELLOW}Note: PyTorch not installed, skipping GPU tests{Colors.END}")
    
    # ベンチマーク実行
    results = {}
    
    for i, bench in enumerate(benchmarks, 1):
        elapsed = run_benchmark(
            bench["name"],
            bench["command"],
            resolution
        )
        results[bench["name"]] = elapsed
        
        # 次のテストまで少し待機
        if i < len(benchmarks):
            time.sleep(1)
    
    # 結果サマリー
    print(f"\n\n{Colors.HEADER}{Colors.BOLD}")
    print("="*60)
    print("   Benchmark Results Summary")
    print("="*60)
    print(f"{Colors.END}\n")
    
    # ベースラインを基準に計算
    baseline_time = results.get("1. ベースライン（階層なし・並列なし・GPUなし）")
    
    print(f"Resolution: {resolution}³ voxels\n")
    print(f"{'Test':<45} {'Time (s)':<12} {'Speedup':<10}")
    print("-" * 70)
    
    for name, elapsed in results.items():
        if elapsed is not None:
            if baseline_time and baseline_time > 0:
                speedup = baseline_time / elapsed
                speedup_str = f"{speedup:.2f}x"
            else:
                speedup_str = "-"
            
            # 色付け
            if speedup_str != "-":
                speedup_val = float(speedup_str.replace('x', ''))
                if speedup_val >= 10:
                    color = Colors.GREEN
                elif speedup_val >= 5:
                    color = Colors.CYAN
                elif speedup_val >= 2:
                    color = Colors.BLUE
                else:
                    color = ""
            else:
                color = ""
            
            print(f"{name:<45} {color}{elapsed:>10.2f}s{Colors.END}  {color}{speedup_str:>8}{Colors.END}")
        else:
            print(f"{name:<45} {Colors.RED}{'Failed':>10}{Colors.END}  {'-':>8}")
    
    print()
    
    # 推奨設定
    print(f"\n{Colors.HEADER}{Colors.BOLD}推奨設定:{Colors.END}")
    if gpu_available:
        print(f"  {Colors.GREEN}最速: GPU + 階層的Carving{Colors.END}")
        print(f"  Command: python main.py --gpu")
    else:
        print(f"  {Colors.GREEN}最速: 並列 + 階層的Carving{Colors.END}")
        print(f"  Command: python main.py --parallel")
    print()


if __name__ == "__main__":
    main()
