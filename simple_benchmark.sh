#!/bin/bash
# 簡易ベンチマーク - 各設定で1回ずつ実行して時間計測

echo "=================================================="
echo "  簡易ベンチマーク (解像度別)"
echo "=================================================="
echo ""

# 解像度指定（デフォルト64）
RESOLUTION=${1:-64}
echo "Resolution: ${RESOLUTION}³ voxels"
echo ""

# テスト1: ベースライン
echo "1. ベースライン (階層なし)"
time python main.py --resolution $RESOLUTION --no-hierarchical
echo ""

# テスト2: 階層的
echo "2. 階層的Carving"
time python main.py --resolution $RESOLUTION
echo ""

# テスト3: 並列
echo "3. 並列処理"
time python main.py --resolution $RESOLUTION --parallel --num-workers 4 --no-hierarchical
echo ""

# テスト4: GPU（利用可能な場合）
if python -c "import torch; exit(0 if torch.backends.mps.is_available() or torch.cuda.is_available() else 1)" 2>/dev/null; then
    echo "4. GPU加速"
    time python main.py --resolution $RESOLUTION --gpu --no-hierarchical
    echo ""
    
    echo "5. GPU + 階層的"
    time python main.py --resolution $RESOLUTION --gpu
    echo ""
else
    echo "GPU not available, skipping GPU tests"
fi

echo "=================================================="
echo "  完了"
echo "=================================================="
echo ""
echo "使い方:"
echo "  ./simple_benchmark.sh 64   # 64³で測定"
echo "  ./simple_benchmark.sh 128  # 128³で測定"
echo "  ./simple_benchmark.sh 256  # 256³で測定"
