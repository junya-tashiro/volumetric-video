# ボリュメトリックビデオ実装 仕様書（Phase 1）

## 目的

Blenderで生成した数秒の多視点動画を入力として、**Voxel Carving（Visual Hull）**により形状を復元し、Multi-view Color Votingで色付けした点群ベースの任意視点動画を生成する。

- 処理は**時間方向独立**
- **MacBook上で実行可能**

## 全体パイプライン

```
Blender
 ├─ RGB動画（多視点）
 ├─ Foreground Mask（完全2値）
 ├─ カメラ内部・外部パラメータ
 ↓
Python
 ├─ Voxel Carving（時間独立）
 ├─ Multi-view Color Voting
 └─ Point Cloud生成
 ↓
Open3D
 └─ 任意視点レンダリング・動画書き出し
```

## Blender → Python 入力仕様（厳密定義）

### ディレクトリ構成（必須）

```
data/
 ├─ cam_00/
 │   ├─ rgb_0000.png
 │   ├─ mask_0000.png
 │   ├─ rgb_0001.png
 │   ├─ mask_0001.png
 │   └─ ...
 ├─ cam_01/
 │   └─ ...
 ├─ cam_07/
 │   └─ ...
 ├─ camera_params.json
 └─ scene_bbox.json
```

### 1. RGB 画像（必須）

| 項目 | 仕様 |
|------|------|
| ファイル形式 | PNG（推奨） |
| ビット深度 | 8bit sRGB |
| 命名規則 | `rgb_####.png`（####は0始まり・ゼロパディング） |
| 同期 | 全カメラで完全同期 |
| 解像度 | 任意（HD推奨）、全カメラで同一解像度 |

### 2. Mask 画像（必須・超重要）

| 項目 | 仕様 |
|------|------|
| ファイル形式 | PNG（8bit） |
| 値の定義 | 255 = 前景（対象物）、0 = 背景 |
| 厳密性 | **2値厳守（グレー不可）** |

**生成方法（Blender）**
- Object Index Pass
- Cryptomatte
- Material ID
- など、学習不要で完全な前景マスクが得られる方法を使用

### 3. カメラパラメータ（camera_params.json）

**ファイル形式:** JSON（全数値は float）  
**単位系:** Blender world unit（meter想定）

**JSON構造（厳密）**

```json
{
  "cam_00": {
    "image_width": 1920,
    "image_height": 1080,

    "K": [
      [fx,  0, cx],
      [ 0, fy, cy],
      [ 0,  0,  1]
    ],

    "R": [
      [r11, r12, r13],
      [r21, r22, r23],
      [r31, r32, r33]
    ],

    "t": [tx, ty, tz]
  },

  "cam_01": { ... }
}
```

**パラメータ定義**
- **内部パラメータ K:** pinhole camera model、Blenderの lens, sensor_width, 解像度から算出
- **外部パラメータ R, t:** World → Camera 変換（右手系）
- **カメラ座標系:** +Z：前方、+X：右、+Y：下（OpenCV互換）
- ⚠️ **Blenderの座標系から必ず変換して書き出す**

### 4. シーン AABB（scene_bbox.json）

Voxelグリッド定義に使用。

```json
{
  "bbox_min": [xmin, ymin, zmin],
  "bbox_max": [xmax, ymax, zmax]
}
```

- **単位:** Blender world unit
- **対象物を完全に内包**
- **マージンを 5〜10% 持たせることを推奨**

## Python 側 Voxel 定義仕様

### ボクセルグリッド

| 項目 | 値 |
|------|-----|
| 解像度 | 256 × 256 × 256 |
| 範囲 | scene_bbox |
| voxel_size | (bbox_max − bbox_min) / 256 |
| 各ボクセルの代表点 | ボクセル中心 |

## Voxel Carving 仕様（時間独立）

### 占有条件（初期版）

```
occupied(v) = 全カメラについて
              project(v) が画面内
              かつ mask == foreground
```

**1カメラでも条件を満たさなければ carve**

**特性:** 高速・厳しめ設定（Phase 1）

## 色付け仕様（確定）

### 手法
**Multi-view Color Voting（中央値）**

### 手順
1. occupied voxel 中心を全カメラに投影
2. mask == foreground の画素のみ使用
3. RGBを収集
4. **中央値（median）**を採用

### 条件
- **有効カメラ数 ≥ 2**
- 未満の場合は voxel を破棄

## 出力仕様（Point Cloud）

### データ構造
XYZRGB

### ファイル形式
PLY（ASCII or binary）  
1フレーム = 1ファイル

### ディレクトリ構成

```
output/
 ├─ frame_0000.ply
 ├─ frame_0001.ply
 └─ ...
```

## Open3D 表示仕様

### 表示方法
`open3d.geometry.PointCloud`
- points = voxel centers
- colors = RGB / 255

### 点サイズ
`point_size = voxel_size * 0.8 ~ 1.2`

## 明示的にやらないこと（Phase 1）

- ❌ 時間方向の一貫性（EMA等）
- ❌ Mesh化（Marching Cubes）
- ❌ 深度推定（MVS）
- ❌ Neural手法

## 想定フレーム数

- 30 fps × 5 秒 = **150 frames**
- **各フレーム独立処理**
