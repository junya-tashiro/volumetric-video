# Blender Export Specification（Phase 1）

## 目的

このドキュメントは、Phase 1 のボリュメトリックビデオ実装において、Blender 側が書き出すべきデータの内容・形式・座標系・数式を完全に規定する。

Blender から出力されるデータは、この仕様に従えば Python 側で追加の仮定なしに Voxel Carving + Multi-view Color Voting を実行できることを目的とする。

## 前提条件（Blender シーン）

| 項目 | 仕様 |
|------|------|
| Blender バージョン | 3.x 以上 |
| 単位系 | Metric（1 Blender unit = 1 meter） |
| フレームレート | 固定（例：30 fps） |
| カメラ | 時間的に静的（フレーム間で動かない） |
| カメラ同期 | 全カメラで完全同期、同一解像度 |

## 出力ディレクトリ構成

Blender は以下の構造でデータを書き出す。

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

- `cam_XX` は 0 始まりの連番
- **全カメラで同じフレーム番号が存在すること**

## RGB 画像の仕様

| 項目 | 仕様 |
|------|------|
| 形式 | PNG、8bit、sRGB、ロスレス |
| 命名規則 | `rgb_####.png`（####は0始まりの4桁ゼロパディング） |
| フレーム同期 | 全カメラで完全一致 |
| モーションブラー | 無効 |
| ポストプロセス | 無効 |
| 色補正・トーンマッピング | なし |

## Foreground Mask の仕様

### 意味
対象物（人物など）と背景を完全に分離した **2 値マスク**

### 画素値
| 値 | 意味 |
|----|------|
| 255 | 前景 |
| 0 | 背景 |

⚠️ **中間値は許可しない**

### 形式・命名
| 項目 | 仕様 |
|------|------|
| ファイル形式 | PNG（8bit） |
| 命名規則 | `mask_####.png` |
| 解像度 | RGB と完全一致 |

### 生成方法（推奨）
- Object Index Pass
- Cryptomatte
- Material ID Pass
- ⚠️ **学習ベースのセグメンテーションは使用しない**

## カメラパラメータの書き出し

カメラは時間的に静的であるため、**各カメラにつき 1 回だけ書き出す**。

### 使用する Blender API 情報
- `camera.lens`
- `camera.sensor_width`
- `scene.render.resolution_x`
- `scene.render.resolution_y`
- `camera_object.matrix_world`

## 座標系の定義

### Blender ワールド座標系
```
右手系
+X：右
+Y：前
+Z：上
```

### Python 側で使用するカメラ座標系（OpenCV 互換）
```
右手系
+X：右
+Y：下
+Z：前
```

⚠️ **Blender から出力するカメラ外部パラメータは、必ず「Blender ワールド → OpenCV カメラ座標系」への変換を含んだものとする**

## カメラ内部パラメータ（K）

ピンホールモデルを仮定する。

### K の形式
$$
K = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}
$$

### 計算方法

```
f_mm = camera.lens
sensor_w_mm = camera.sensor_width
W = 画像幅（px）
H = 画像高さ（px）

fx = f_mm * W / sensor_w_mm
fy = fx
cx = W / 2
cy = H / 2
```

### Phase 1 でサポートしないもの
- ❌ lens shift
- ❌ skew
- ❌ 非正方ピクセル

## カメラ外部パラメータ（R, t）

### 定義
$R$, $t$ は World → Camera 変換を表す。

$$X_{\text{cam}} = R \cdot X_{\text{world}} + t$$

### Blender からの変換手順

1. **カメラの world 行列を取得**
   ```
   M_wc_blender = camera_object.matrix_world
   ```

2. **Blender の world → camera 行列を計算**
   ```
   M_cw_blender = inverse(M_wc_blender)
   ```

3. **座標軸変換行列を定義**
   $$
   A = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 0 & -1 \\ 0 & 1 & 0 \end{bmatrix}
   $$

4. **最終的な外部パラメータ**
   ```
   R = A * M_cw_blender[0:3, 0:3]
   t = A * M_cw_blender[0:3, 3]
   ```

この $R$, $t$ をそのまま `camera_params.json` に書き込む。

## camera_params.json の形式

```json
{
  "cam_00": {
    "image_width": 1920,
    "image_height": 1080,
    "K": [
      [fx, 0, cx],
      [0, fy, cy],
      [0, 0, 1]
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

**注意:**
- 数値は**すべて float**
- 丸めや整数化は禁止

## Scene Bounding Box（scene_bbox.json）

### 目的
Voxel グリッドの空間範囲を定義する

### 算出方法
1. 対象オブジェクト全体の AABB を計算
2. 全方向に **5〜10% のマージン**を付与
3. ワールド座標系・軸整列

### 形式

```json
{
  "bbox_min": [xmin, ymin, zmin],
  "bbox_max": [xmax, ymax, zmax]
}
```

- **単位:** Blender world unit（メートル）

## フレーム範囲

- **書き出し対象フレーム:** export スクリプトで明示的に指定
- **既定値:**
  - 開始：`scene.frame_start`
  - 終了：`scene.frame_end`
- **フレーム番号:** 出力時は 0000 から振り直す

## Blender Export スクリプトの責務

エクスポート用 Python スクリプトは、以下を**必ず**満たすこと：

1. ✅ カメラを固定順序で列挙する
2. ✅ 各カメラ・各フレームについて RGB を書き出す
3. ✅ 対応する 2 値 mask を書き出す
4. ✅ カメラ内部・外部パラメータを JSON に保存する
5. ✅ scene_bbox.json を保存する
6. ✅ 命名規則・ディレクトリ構成を厳守する

## Phase 1 でやらないこと（明示）

- ❌ 時間方向の処理
- ❌ カメラのフレーム間変化
- ❌ 深度・法線の書き出し
- ❌ Mesh・Point Cloud の生成
- ❌ Neural / 学習ベース処理
