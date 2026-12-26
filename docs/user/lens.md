# レンズの歪みと魚眼

歪みのあるカメラで使うときの手順です。`import saddletag as st` を前提にしています。全体の案内は [使い方](usage.md)、引数の型や例外は [API リファレンス](api.md) にあります。

## 入力は歪みを補正した画像

`detect` は、レンズの歪みを補正した画像（直線がまっすぐに写る画像）を前提にしています。タグ 1 枚の中を 1 つのホモグラフィで表すので、歪みが残っていると、サドル点と姿勢の精度が下がり、画像の端では見落としが増えます。歪みの小さいカメラ以外では、次の順に処理します。

1. 校正: チェッカーボードを 10〜20 枚撮り、`cv2.calibrateCamera`（魚眼は `cv2.fisheye.calibrate`）で `K` と歪み係数を求める。1 回だけ。
2. 補正: 各フレームを `cv2.remap` で補正する（対応表は 1 回だけ作る）。
3. 検出: 補正した画像で `st.detect`。
4. 姿勢: 補正後のカメラ行列 `K_new` と `dist = 0` で `d.pose`。

```python
import cv2, numpy as np, saddletag as st

# 1. 校正（imgs: チェッカーボードのグレースケール画像のリスト、内側の交点 8×8、1 マス 26.7 mm）
pattern, square = (8, 8), 0.0267
obj = np.zeros((pattern[0] * pattern[1], 3), np.float32)
obj[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * square
objs, pts = [], []
for g in imgs:
    ok, c = cv2.findChessboardCorners(g, pattern)
    if ok:
        c = cv2.cornerSubPix(g, c, (5, 5), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 30, 1e-3))
        objs.append(obj)
        pts.append(c)
h, w = imgs[0].shape
rms, K, dist, _, _ = cv2.calibrateCamera(objs, pts, (w, h), None, None)

# 2. 補正の対応表（alpha=1: 元の画像を全部残す。端のタグを落とさない）
K_new, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 1)
maps = cv2.initUndistortRectifyMap(K, dist, None, K_new, (w, h), cv2.CV_16SC2)

# 3, 4. フレームごと
gray = cv2.remap(frame_gray, *maps, cv2.INTER_LINEAR)   # 1 枚だけなら cv2.undistort(frame_gray, K, dist, None, K_new)
for d in st.detect(gray):
    rvec, tvec = d.pose(K_new, np.zeros(5), size=0.10)
```

魚眼レンズでは、校正と補正を `cv2.fisheye` の関数に替えます。チェッカーボードの点（`objs`、`pts`）と画像の大きさ（`w`、`h`）は上の 1. と同じものを使い、`cv2.calibrateCamera` は呼びません。

```python
objs4 = [o.reshape(-1, 1, 3).astype(np.float64) for o in objs]
pts4 = [c.reshape(-1, 1, 2).astype(np.float64) for c in pts]
rms, K, D, _, _ = cv2.fisheye.calibrate(objs4, pts4, (w, h), np.zeros((3, 3)), np.zeros((4, 1)),
                                        flags=cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW)
K_new = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K, D, (w, h), np.eye(3), balance=0.0)
maps = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), K_new, (w, h), cv2.CV_16SC2)
gray = cv2.remap(frame_gray, *maps, cv2.INTER_LINEAR)
# 1 枚だけなら gray = cv2.fisheye.undistortImage(frame_gray, K, D, Knew=K_new)（Knew を省くと使えない画像になる）
for d in st.detect(gray):
    rvec, tvec = d.pose(K_new, np.zeros(5), size=0.10)
```

- このコードは、合成の歪んだ画像（Brown の歪み k1 = −0.30、k2 = 0.10 と、画角 120° の等距離射影の魚眼）で、チェッカーボードの校正から姿勢まで通して確かめました（確かめたスクリプトはリポジトリに含めていません）。
- `alpha` を 1 にすると、元の画像が全部残り、端のタグを落としません（出力に黒い縁が出て、中央が少し縮みます）。0 にすると黒い縁は出ませんが、端が切れて端のタグを落とします（広角の測定で 1200 枚中 1191 枚と 900 枚、[比較](#全体の補正と-lens-の比較)）。魚眼の `balance` も同じ向きですが、画角が広いと 1 では中央が縮みすぎるので、比較の「出力を大きくする」補正か `lens=` を使います。
- 画角の広い魚眼（目安 120° 以上）では、画像全体を 1 枚のピンホール画像へ補正すると、端が大きく引き伸ばされたり、出力から外れたりします。上の確かめでも、120° の魚眼の端に置いたタグは、補正前の画像では見つかるのに、補正後（`balance=0`）の画像では見つかりませんでした。このときは、補正せずにレンズモデルを渡す [lens=](#上級-魚眼広角レンズを補正せずに使う-lens) を試してください。補正の仕方ごとの検出数と時間は [全体の補正と lens= の比較](#全体の補正と-lens-の比較) にあります。

## 上級: 魚眼・広角レンズを補正せずに使う lens=

画角の広い魚眼（目安 120° 以上）で、[画像全体の補正](#入力は歪みを補正した画像) では端のタグが大きく引き伸ばされたり切れたりする場合の選択肢です。1 枚のピンホール画像には 180° 近い視野は入らず、入る範囲でも端ほど引き伸ばされるため、`lens=` は画像全体ではなく、タグの候補ごとにその方向を向いた小さな切り出しを作って読みます。

![lens= の仮想ピンホールカメラ: 魚眼画像、全体を 1 枚に補正した場合、候補ごとの切り出し、元の画素へ戻した点](../img/lens_view.png)

合成の魚眼 150°（等距離射影）の画像です。(b) は画像全体を 1 つのピンホールカメラへ補正したもので、端のタグ（緑）は大きく引き伸ばされ、元と同じ大きさの出力（オレンジの破線）には入りません。(c) は `lens=` が作る、候補の方向を向いた切り出しで、(d) はそこで見つけた点を元の魚眼の画素へ戻したものです。

- 魚眼や強い広角では、校正したレンズモデルを `detect(gray, lens=...)` に渡す（既定は `None` で、結果は変わらない）。`st.lens.Fisheye(K)`（等距離射影、r = f·θ）か `st.lens.Brown(K, dist)`（OpenCV の歪み係数）。検出した各タグと、凸で中に模様のある塊（大きい順に最大 8 個）を、その方向を向いた仮想ピンホールカメラの切り出しで読み直し、点を元の画素へ戻します。読み直しで採るのは、訂正 1 ビット以下の検出だけです。戻した `d.saddles` は歪んだ画素座標なので、姿勢はレンズモデルで歪みを取ってから求めます。

```python
L = st.lens.Fisheye(K)  # K: 校正したカメラ行列(焦点距離と主点だけを使う)
for d in st.detect(gray, lens=L):
    obj = np.c_[(d.obj_modules - st.M / 2) * (0.10 / st.M), np.zeros(len(d.obj_modules))]
    ok, rvec, tvec = cv2.solvePnP(obj, L.undistort(d.saddles), K, None, flags=cv2.SOLVEPNP_IPPE)
```

- `Fisheye(K)` は `K[0, 0]`（焦点距離）と主点だけを使います。`Brown(K, dist)` の `dist` は `cv2.projectPoints` と同じ形式（4、5、8、12、14 個）で、`None` なら歪みなしです。
- 魚眼の端で、実際の見込み角（視線とタグの法線の角度）が 80° 前後になるタグは、`detect(gray, lens=L, tilted="steep")` で、`lens=` だけより多く読めます。魚眼 180°・端では、一辺 60 px が 56% から 82% に、一辺 120 px が 74% から 90% に上がります（合成画像）。時間は `lens=` だけから 1 フレームあたり中央値 6〜13 ms（95% 点 12〜18 ms、1280×720 の合成画像）増えます（[tilted](detect-options.md#tilted)）。
- `lens=` を渡さないときの `saddles` は、1 つの射影変換に乗せ直した点なので、魚眼の端では回転の誤差が 0.3〜0.4° 残ります。レンズの校正があるなら、`lens=` を渡すのが正しい直し方です（`lens=` ありは 0.01〜0.05°）。
- どちらのモデルも `project(P)`（カメラ座標の点 → 画素）、`unproject(uv)`（画素 → 正規化座標 x/z, y/z）、`undistort(uv)`（画素 → 歪みのないカメラ `K` の画素）を持ちます。`undistort` の結果は `cv2.solvePnP(..., K, None)` にそのまま渡せます。
- 光軸から 85° を超える方向（`st.lens.MAX_THETA`）は使いません（`NaN` になります）。
- 合成の魚眼画像での検出例（既定と `lens` ありの比較）の図は [評価](evaluation.md#魚眼カメラでの検出例) にあります。
- 処理時間は大きく増えます（魚眼 150° の中間で既定の 9〜15 倍）。歪みの小さいレンズでは、小さいタグの回転誤差がかえって悪くなることがあるので、`lens` を渡さないほうがよい。数値は [評価](evaluation.md) と [既知の弱点](limitations.md) を見てください。

### 全体の補正と lens= の比較

合成画像（1280×720、タグの一辺 60 px と 120 px、位置は中央・中間・端、各条件 200 枚）で、補正せずに `detect` に渡す場合（既定）、画像全体を補正してから渡す 3 通り、`lens=` を比べました。

- **解像度を保つ**: 補正後も元の焦点距離と 1280×720 のまま（`alpha=0`、`balance=0` に近い）。端が出力から外れる。
- **同じ大きさに全体を入れる**: 1280×720 のまま、元の画像が全部入るように焦点距離を縮める（`alpha=1` に近い）。中央が縮む。
- **出力を大きくする**: 元の焦点距離のまま、元の画像が全部入る大きさに出力を広げる（魚眼 150° で 3841×2161）。`work_size` も出力に合わせて大きくした（最大 1920）。

レンズごとの検出数（6 条件 × 200 枚 = 1200 枚あたり）と、括弧内は別 ID の件数です。

| レンズ | 既定（補正なし） | 補正: 解像度を保つ | 補正: 同じ大きさに全体 | 補正: 出力を大きく | lens= |
|---|---|---|---|---|---|
| 広角（Brown） | 1189（0） | 900（0） | 1191（0） | 1192（0） | 1192（0） |
| 魚眼 120° | 1100（0） | 754（0） | 1150（2） | 1158（2） | 1146（0） |
| 魚眼 150° | 952（1） | 668（0） | 887（6） | 1085（7） | 1070（1） |
| 魚眼 180° | 790（4） | 546（0） | 727（3） | 856（8） | 951（4） |

1 枚あたりの時間（中央値、補正の `remap` を含む）は、既定と、1280×720 のままの補正 2 通りが 3〜5 ms、出力を大きくする補正が広角で約 9 ms、魚眼 150° と 180° で約 40 ms、`lens=` が魚眼で 46〜62 ms、広角で約 100〜120 ms でした（精度の測定と同時に測った参考値）。乱数 36 と 37 の 2 回で、測定のスクリプトはリポジトリに含めていません。

- **広角**: 全体を補正すれば十分です。ただし「解像度を保つ」補正（`alpha=0`）では端のタグを落とします（1189 → 900）。`alpha=1` にするか、出力を大きくしてください。`lens=` は時間がかかるだけで得はありません。
- **魚眼 120°〜150°**: 出力を大きくする補正（`work_size` も大きくする）が、`lens=` と同じくらい見つかり、少し速いです。ただし別 ID が増えます（150° で 7 件、`lens=` は 1 件）。端のタグの回転誤差（中央値）も `lens=` のほうが小さめです（150° の端・120 px で 0.009° と 0.024°）。
- **魚眼 180°**: 1 枚のピンホール画像には入りきらないので、`lens=` がいちばん多く見つかります。差は端で大きく、端・120 px では 200 枚中 115 枚と、補正したどの方法（50 枚以下）よりも多いです。
- 補正の対応表（`initUndistortRectifyMap`）を作る時間は、1 回だけで 3〜60 ms です。
