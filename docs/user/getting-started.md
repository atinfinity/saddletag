# はじめに

インストールから、タグの印刷、1 枚の画像での検出、姿勢推定、動画での追跡までを順に動かします。この文書のコードは、上から順に実行すると、そのまま動きます（カメラがなくても、付属の合成画像レンダラでテスト用の画像と動画を作ります）。

`detect` の入力は、レンズの歪みを補正した画像が前提です。ここで作る合成画像には歪みがないので、そのまま使えます。カメラの画像を使うときは、先に [カメラの画像を使うとき](#カメラの画像を使うとき校正と補正) の校正と補正をしてください。

![はじめにの流れ: 作るタグ画像、1 枚の画像での検出と姿勢、動画での追跡](../img/getting_started.png)

この文書で作るものを、同じコードで描いたものです（すべて合成画像）。左から 2 章のタグ画像、3〜4 章の検出（緑の枠、マゼンタのサドル点、姿勢の軸）、5 章の追跡で、右の水色の点はタグの中心の軌跡、オレンジの点は全画面の検出を走らせたフレームです。

## 1. インストール

Python 3.12 以上が要ります。依存は numpy と OpenCV（`opencv-python`）だけです。

pip で PyPI から入れます（PyPI からは最初のリリースのあとで入れられます）。

```sh
pip install saddletag
saddletag                     # 辞書の概要を表示して、入ったことを確かめる
```

開発するとき（と、最初のリリースの前）は、リポジトリを clone して [uv](https://docs.astral.sh/uv/) で同期します。

```sh
git clone https://github.com/atinfinity/saddletag.git
cd saddletag
uv sync
uv run saddletag
```

uv を使わない場合は、clone したディレクトリで `pip install .` とします。

どちらも、次の 1 行が出れば入っています。

```
SaddleTag: 4x4 blocks, 10x10 modules, 32 ids, min Hamming distance 5
```

以下の `python` は、uv なら `uv run python`、pip なら仮想環境の `python` で実行します。

> [!NOTE]
> **ほかの OpenCV がすでに入っているとき：** `opencv-python`、`opencv-python-headless`、`opencv-contrib-python` などは、どれも同じ `cv2` を入れるので、同じ環境に 2 つ入ると互いのファイルを上書きして壊れることがあります。SaddleTag は `opencv-python` に依存しているので、ほかの OpenCV を使っている環境では、依存を入れずに SaddleTag だけを入れ、numpy を足してください（`pip install --no-deps saddletag` のあと `pip install numpy`）。SaddleTag 自体は画面表示（`cv2.imshow` など）を使わないので、headless 版でも動きます。

## 2. タグを作って印刷する

ID は 0〜31 の 32 個です。`st.draw()` は画面表示用の画像、`st.svg()` は印刷用の SVG を返します。

```python
import cv2
import saddletag as st

print(len(st.CODES), st.M)                      # 32 10
cv2.imwrite("tag0.png", st.draw(0))             # 0〜31 の ID
with open("tag0.svg", "w") as f:
    f.write(st.svg(0, size_mm=100))             # 黒枠の外側が 100 mm
```

コマンドラインでも作れます。複数の ID を 1 枚の PDF に並べるときはこちらが手軽です。

```sh
uv run saddletag gen 0 --size-mm 100 -o tag0.svg      # 上の tag0.svg と同じ
uv run saddletag gen 0-9 --size-mm 80 -o sheet.pdf    # A4 に黒枠 80 mm を 4 枚ずつ、3 ページ
```

- `tag0.png` は 480×480 px です（10×10 モジュールに、白い余白 1 モジュールずつ、1 モジュール 40 px）。
- `tag0.svg` は、黒枠の外側の一辺が `size_mm` になるように mm 単位で書いてあります。余白を含めた全体は 120 mm です。
- 印刷は拡大縮小をしない（等倍）設定にし、印刷した黒枠の一辺を定規で測って、姿勢推定の `size` に使います。
- 周囲に 1 モジュール以上の白い余白を残してください。検出器は黒枠の外側の白い余白も確かめます。
- タブレットやモニターに表示するときは `tag0.png` を等倍以上で表示し、表示された黒枠の一辺を測ります。指が画面にかかると暗く写るため、遮蔽に対しては印刷物より不利になる見込みです（[既知の弱点](limitations.md)、実機では未確認）。

大きさの選び方、紙と貼り方、画面表示の注意、タブレット用の表示ページは [マーカーの作り方](markers.md) にあります。同じ方法で作った SVG が [docs/saddletag_id0_100mm.svg](../saddletag_id0_100mm.svg)（ID 0、黒枠 100 mm）にあります。

## 3. 1 枚の画像で検出する

カメラで撮った写真があれば、それを `frame.png` として使えます。ここでは、付属のレンダラ（`saddletag.render`）で、距離 0.75 m、30° 傾けた ID 5 のタグの合成画像を作ります。

```python
import cv2
import numpy as np
import saddletag as st
from saddletag import render as rd

W, H, F = 1280, 720, 920.0
K = np.array([[F, 0, W / 2 - 0.5], [0, F, H / 2 - 0.5], [0, 0, 1]])
rng = np.random.default_rng(1)
bg = rd.background(W, H, rng)
R, t = rd.pose_from(0.75, 30, 45, 10)           # 距離 0.75 m、傾き 30°
img, _ = rd.render(st.module_matrix(5), 0.10, K, R, t, bg, rng)
cv2.imwrite("frame.png", img)
```

コマンドラインで検出すると、ID と四隅の画素座標が出ます。

```sh
uv run saddletag frame.png        # pip なら saddletag frame.png
```

```
SaddleTag: 4x4 blocks, 10x10 modules, 32 ids, min Hamming distance 5
5 [[587.87, 289.26], [705.55, 315.82], [690.25, 428.57], [579.32, 399.32]]
```

## 4. 姿勢を求める

Python からは `st.detect()` を呼びます。入力は 8 ビットのグレースケール画像です。姿勢には、校正したカメラ行列 `K` と歪み係数 `dist`、黒枠の外側の一辺 `size`（m）が要ります。ここでは合成画像と同じ `K` を使い、歪みはありません。

```python
import cv2
import numpy as np
import saddletag as st

W, H, F = 1280, 720, 920.0
K = np.array([[F, 0, W / 2 - 0.5], [0, F, H / 2 - 0.5], [0, 0, 1]])
dist = np.zeros(5)

gray = cv2.imread("frame.png", cv2.IMREAD_GRAYSCALE)
for d in st.detect(gray):
    print(d.id, d.hamming, round(d.score, 3), d.corners.round(1).tolist())
    rvec, tvec = d.pose(K, dist, size=0.10)     # size = 黒枠外側の一辺 [m]
    print(tvec.ravel().round(4))
```

```
5 0 0.995 [[587.9, 289.3], [705.5, 315.8], [690.3, 428.6], [579.3, 399.3]]
[-0.      0.      0.7498]
```

`tvec` はカメラ座標でのタグ中心（m）です。真値は (0, 0, 0.75) です。タグの座標系は、原点が中心、x が右、y が下、z がタグの奥向きです。戻り値のほかのフィールドは [使い方](usage.md#戻り値-detection) を見てください。

![座標系: モジュール座標とタグの座標系、カメラ座標系での rvec と tvec、合成画像に描いた軸](../img/coords.png)

(a) はタグのモジュール座標とタグの座標系、(b) はカメラ座標系での `tvec`（タグの中心）と `rvec`（タグの軸の向き）、(c) はこの章と同じ作り方の合成画像に描いた `pose()` の軸です（青は、見やすいようにカメラ側を向いた −z）。

カメラで撮った画像では、次の点に気をつけてください。

- 歪みを補正した画像を `detect` に渡し、`pose` には補正後のカメラ行列と `dist = 0` を渡します（[カメラの画像を使うとき](#カメラの画像を使うとき校正と補正)）。
- sRGB などガンマのかかった画像では `st.set_gamma("srgb")` を先に呼びます（ぼけたタグの合わせ込みが線形の光で行われます）。
- 画角の広い魚眼（目安 120° 以上）で、画像全体の補正では端のタグが引き伸ばされたり切れたりするときは、補正せずにレンズモデルを渡す `detect(gray, lens=...)` も使えます（上級。[使い方](usage.md#上級-魚眼広角レンズを補正せずに使う-lens)）。

## 5. 動画で追跡する

動画では `st.Tracker` を使います。前のフレームの位置のまわりだけを探すので、全画面の検出より速くなります。まず、タグが右へ動きながら傾いていく 30 フレームの動画を作ります。

```python
import cv2
import numpy as np
import saddletag as st
from saddletag import render as rd

W, H, F = 1280, 720, 920.0
K = np.array([[F, 0, W / 2 - 0.5], [0, F, H / 2 - 0.5], [0, 0, 1]])
rng = np.random.default_rng(2)
bg = rd.background(W, H, rng)
out = cv2.VideoWriter("clip.avi", cv2.VideoWriter_fourcc(*"MJPG"), 20, (W, H), isColor=False)
for i in range(30):
    R, t = rd.pose_from(0.75, 20 + i, 45, 10, offset=(-0.2 + 0.01 * i, 0.0))
    frame, _ = rd.render(st.module_matrix(5), 0.10, K, R, t, bg, rng)
    out.write(frame)
out.release()
```

これを読み込んで追跡します。カメラから読むときは `cv2.VideoCapture(0)` にします。

```python
import cv2
import numpy as np
import saddletag as st

W, H, F = 1280, 720, 920.0
K = np.array([[F, 0, W / 2 - 0.5], [0, F, H / 2 - 0.5], [0, 0, 1]])
dist = np.zeros(5)

cap = cv2.VideoCapture("clip.avi")              # カメラなら cv2.VideoCapture(0)
trk = st.Tracker(K=K, dist=dist, size=0.10)
n, last = 0, None
while True:
    ok, frame = cap.read()
    if not ok:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    for d in trk.update(gray):
        rvec, tvec = trk.pose(d)                # 2 つの解を前後のフレームで選んだ姿勢
        last = (d.id, tvec)
    n += 1
print(n, "frames,", trk.full_frames, "full-frame detections")
if last is not None:
    print(last[0], last[1].ravel().round(3))   # 最後に見えたタグ
```

```
30 frames, 2 full-frame detections
5 [ 0.09 -0.    0.75]
```

全画面の検出は、最初のフレームと、30 フレームごと（`redetect_every=30`、新しいタグを拾うため）の 2 回だけで、残りは予測した位置の周辺だけを探しています。`Tracker` に `K`、`dist`、`size` を渡すと、`trk.pose(d)` は、小さいタグで起きやすい姿勢の 2 解の取り違えを、直近のフレームの投票で減らした姿勢を返します（[使い方](usage.md#動画-tracker)）。

## カメラの画像を使うとき（校正と補正）

この節は、上の 1〜5 章の続きではありません（チェッカーボードの画像とカメラが要ります）。カメラの画像は、次の順で処理します。

1. 校正: チェッカーボードを 10〜20 枚撮り、`cv2.calibrateCamera`（魚眼は `cv2.fisheye.calibrate`）でカメラ行列 `K` と歪み係数 `dist` を求める。1 回だけ。
2. 補正: 補正の対応表を 1 回だけ作り、各フレームを `cv2.remap` で補正する。
3. 検出と姿勢: 補正した画像で `st.detect`、`d.pose` には補正後のカメラ行列 `K_new` と `dist = 0` を渡す。

```python
# K, dist: 1. の校正の結果。w, h: 画像の大きさ
K_new, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 1)   # 1: 端まで残す
maps = cv2.initUndistortRectifyMap(K, dist, None, K_new, (w, h), cv2.CV_16SC2)

cap = cv2.VideoCapture(0)
while True:
    ok, frame = cap.read()
    if not ok:
        break
    gray = cv2.remap(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), *maps, cv2.INTER_LINEAR)
    for d in st.detect(gray):
        rvec, tvec = d.pose(K_new, np.zeros(5), size=0.10)
```

校正のコードと、魚眼レンズ（`cv2.fisheye`）の場合は [使い方](usage.md#入力は歪みを補正した画像) にあります。

## 次に読むもの

- [使い方](usage.md): 校正と補正、`detect` と `Tracker` の引数、戻り値、レンズモデル、調整用の定数。
- [評価](evaluation.md): 合成画像での精度と速度。
- [既知の弱点](limitations.md): 苦手な条件。
