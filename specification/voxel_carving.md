# Voxel Carving Specification（Phase 1）

## 目的

このドキュメントは、Phase 1 における Voxel Carving（Visual Hull）処理の以下を厳密に定義する：
- 空間定義
- ボクセル生成方法
- carve 判定条件
- 境界条件
- 実装上の注意点

本仕様により、**フレーム独立な Voxel Carving** を決定的かつ再現可能に実装できることを目的とする。

## 前提

- [camera_model.md](camera_model.md) で定義されたカメラモデル・投影規則に完全に従う
- 各フレームは**時間方向に完全独立**に処理される
- 入力は Blender から書き出された：
  - RGB 画像
  - 2 値 foreground mask
  - camera_params.json
  - scene_bbox.json

## Voxel 空間の定義

### ボクセル空間の範囲

Voxel 空間は `scene_bbox.json` により定義されるワールド座標系の **Axis-Aligned Bounding Box（AABB）** 内に限定される。

```
bbox_min = (xmin, ymin, zmin)
bbox_max = (xmax, ymax, zmax)
```

- **単位:** メートル（Blender world unit）

### ボクセル解像度

Phase 1 では以下を固定とする。

| 項目 | 値 |
|------|-----|
| 解像度 | 256 × 256 × 256 |
| 軸順序 | X, Y, Z |

### ボクセルサイズ

各軸のボクセルサイズは以下で定義する：

$$\text{voxel\_size}_x = \frac{x_{\max} - x_{\min}}{256}$$

$$\text{voxel\_size}_y = \frac{y_{\max} - y_{\min}}{256}$$

$$\text{voxel\_size}_z = \frac{z_{\max} - z_{\min}}{256}$$

⚠️ 非等方ボクセルを許容するが、実装上は等方（立方体）として扱ってもよい

### ボクセル中心座標の定義

インデックス $(i, j, k)$ に対応するボクセル中心座標は以下で定義する：

$$i \in [0, 255]$$
$$j \in [0, 255]$$
$$k \in [0, 255]$$

$$x = x_{\min} + (i + 0.5) \cdot \text{voxel\_size}_x$$

$$y = y_{\min} + (j + 0.5) \cdot \text{voxel\_size}_y$$

$$z = z_{\min} + (k + 0.5) \cdot \text{voxel\_size}_z$$

⚠️ この $(x, y, z)$ が**ボクセルの代表点**であり、以降の投影・判定はすべてこの点に対して行う

## Voxel Carving の基本方針

Voxel Carving は Visual Hull の定義に基づき、以下の論理により occupied / empty を判定する。

> **あるボクセル $v$ が occupied であるためには、「すべてのカメラから見て、その投影が前景領域に含まれる」必要がある。**

## Carving 判定アルゴリズム（厳密定義）

各フレームにおいて、各ボクセル $v$ について以下の手順を全カメラに対して実行する。

### 手順

1. **ワールド座標 $v_{\text{world}}$ を取得**

2. **camera_model.md に従い、ワールド → カメラ変換を行う**

3. **以下のいずれかを満たす場合、そのカメラは $v$ を否定する：**
   - $Z \leq 0$（カメラ背後）
   - 投影 $(u, v)$ が画像外
   - `mask[v, u] == 0`（背景）

4. **否定するカメラが 1 台でも存在した場合、$v$ は empty と判定され、以降のカメラ判定を打ち切る**

5. **全カメラで否定されなかった場合のみ、$v$ を occupied と判定する**

### 論理式による定義

$$
\text{occupied}(v) = \bigwedge_{c \in \text{cameras}} \left( Z_c > 0 \right) \land \left( 0 \leq u_c < W_c \right) \land \left( 0 \leq v_c < H_c \right) \land \left( \text{mask}_c[v_c, u_c] == 255 \right)
$$

## 投影失敗時の扱い

以下はすべて**否定（carve）扱い**とする：

- $Z \leq 0$
- 数値不安定（$Z < 10^{-6}$）
- 投影が NaN / Inf
- 画像外投影
- mask 値が 0

## 計算順序と最適化方針

### 基本ループ構造

```python
for each voxel:
    for each camera:
        判定
        if 否定:
            break  # 早期終了
```

### 実装上の注意

- カメラ数は少ない（例：8 台）ため、**早期 break による枝刈りが有効**
- Numpy / Numba による並列化を許容
- ❌ GPU 実装は Phase 1 では考慮しない

## Occupied voxel の出力

### Voxel Carving の結果として保持するもの

occupied と判定されたボクセルのみを保持：

- **world 座標（中心点）**
- voxel index（任意、デバッグ用）

⚠️ **empty voxel は保存しない**

## フレーム間の扱い

| 項目 | 仕様 |
|------|------|
| 独立性 | 各フレームは**完全に独立** |
| 前後フレーム参照 | 一切参照しない |
| 時間方向の平滑化・追跡 | 行わない |

## 数値誤差と安定性に関する注意

⚠️ **境界付近のボクセル** は、シルエットの量子化誤差により不安定になる可能性がある

| Phase | 対応 |
|-------|------|
| Phase 1 | この不安定性を許容 |
| Phase 2 | 時間方向の一貫性で対処 |

## Phase 1 で固定される事項

✅ **以下は変更不可**

1. ボクセル解像度（256³）
2. ボクセル代表点は中心
3. carve 判定は「1 カメラでも否定で削除」
4. フレーム独立処理

## Phase 1 でやらないこと

❌ **以下は実装しない**

- soft carving / 確率的 occupancy
- マルチスケール carving
- temporal fusion
- depth-aware carving
- GPU 最適化