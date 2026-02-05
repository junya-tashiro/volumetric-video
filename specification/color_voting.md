# Color Voting Specification（Phase 1）

## 目的

このドキュメントは、Phase 1 における Multi-view Color Voting の以下を厳密に定義する：
- 色サンプリング方法
- 統合規則
- discard 条件
- 数値処理
- 実装上の注意点

本仕様は、Voxel Carving によって得られた occupied voxel に対し、**時間独立・視点非依存で破綻しにくい色付け**を実現することを目的とする。

## 前提

- [camera_model.md](camera_model.md) に定義されたカメラモデル・投影規則に従う
- [voxel_carving.md](voxel_carving.md) により occupied と判定されたボクセルのみを対象とする
- 各フレームは時間方向に独立
- 入力として以下が利用可能である：
  - 各カメラの RGB 画像
  - 各カメラの 2 値 foreground mask
  - camera_params.json

## Color Voting の基本方針

各 occupied voxel に対して：
1. 複数カメラから RGB サンプルを取得し
2. **中央値（median）** により 1 色を決定する

### 本方式が重視すること

| 特性 | 説明 |
|------|------|
| 外れ値耐性 | シルエット境界の外れ値に強い |
| 視点非依存 | 視点依存性が低い |
| 時間独立安定性 | 時間独立でも色の破綻が起きにくい |

## 色サンプリング対象

Color Voting は、以下を**すべて満たすカメラのみ**を有効サンプル提供カメラとして扱う。

### 有効条件

あるカメラ $c$ に対して：

1. $Z_c > 0$（カメラ前方）
2. 投影座標 $(u_c, v_c)$ が画像内
3. `mask_c[v_c, u_c] == 255`（前景）

⚠️ これらを満たさない場合、そのカメラからは色を取得しない

## 投影とサンプリング方法

### 投影

[camera_model.md](camera_model.md) に従い行う。

### 画素サンプリング規則（固定）

| 項目 | 仕様 |
|------|------|
| サンプリング方法 | **Nearest Neighbor** |
| 整数化 | $u_i = \lfloor u \rfloor$, $v_i = \lfloor v \rfloor$ |
| 補間 | ❌ bilinear や bicubic 補間は使用しない |
| RGB 値 | そのまま 8bit sRGB 値として取得 |

## RGB サンプルの収集

各 occupied voxel $v$ について：

1. 全カメラに対して上記の有効条件を評価
2. 有効なカメラの RGB 値をリストとして収集する

$$\text{samples}(v) = \{ \text{RGB}_c \mid \text{camera } c \text{ is valid} \}$$

## 最小有効サンプル数

### Discard 条件

**有効サンプル数が 2 未満の場合、その voxel は discard する**

- discard された voxel は最終点群に含めない

### 理由

| 理由 | 説明 |
|------|------|
| 視点依存性 | 単一視点由来の色は視点依存が強く不安定 |
| 背景色混入リスク | 背景色混入のリスクが高い |

## 色の統合方法

有効サンプル数が **2 以上**の場合、各色チャンネルについて中央値を計算する。

$$R = \text{median}(\{R_1, R_2, \ldots, R_n\})$$

$$G = \text{median}(\{G_1, G_2, \ldots, G_n\})$$

$$B = \text{median}(\{B_1, B_2, \ldots, B_n\})$$

得られた $(R, G, B)$ を voxel の色とする。

## 出力色の表現

| 項目 | 仕様 |
|------|------|
| 色空間 | sRGB |
| ビット深度 | 8bit |
| Python 側の表現 | uint8（0–255）または float（0.0–1.0） |
| Open3D 渡し | 0.0–1.0 に正規化 |

## Color Voting と Voxel Carving の関係

| 項目 | 説明 |
|------|------|
| 処理順序 | Color Voting は Voxel Carving 後段処理 |
| Color Voting の役割 | 色のみが決まる |
| 再判定 | ❌ occupied / empty の再判定は行わない |
| 依存関係 | Voxel の存在判定ロジックは [voxel_carving.md](voxel_carving.md) のみに依存 |

## 計算順序

### 推奨される処理順序

1. フレーム $f$ を選択
2. Voxel Carving により occupied voxel を取得
3. 各 occupied voxel に対して Color Voting を実行
4. discard されなかった voxel を点群として出力

## 数値安定性と注意点

⚠️ **シルエット境界付近では色のばらつきが生じやすい**

| 対策 | Phase |
|------|-------|
| median を使用することで外れ値の影響を最小化 | Phase 1 |
| 時間方向の色平滑化 | ❌ Phase 1 では行わない |

## Phase 1 で固定される事項

✅ **以下は変更不可**

1. median による色統合
2. 最小有効サンプル数 = 2
3. nearest neighbor サンプリング
4. mask による厳密な前景制約
5. 時間独立処理

## Phase 1 でやらないこと

❌ **以下は実装しない**

- view-dependent color weighting
- 法線推定を用いた重み付け
- 時間方向の色平滑化
- テクスチャマッピング
- HDR / linear color space 変換
