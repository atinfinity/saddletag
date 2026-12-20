# 使い方

`import saddletag as st` で使える関数・クラス・定数をまとめます。手順を追って動かしたいときは [はじめに](getting-started.md) を見てください。

```python
import cv2, numpy as np, saddletag as st

cv2.imwrite("tag0.png", st.draw(0))                 # マーカー画像
open("tag0.svg", "w").write(st.svg(0, size_mm=100)) # 印刷用 SVG

K = np.array([[920.0, 0, 639.5], [0, 920.0, 359.5], [0, 0, 1]])
dist = np.zeros(5)                                  # 歪みを補正した画像なので 0
gray = cv2.imread("frame.png", cv2.IMREAD_GRAYSCALE)
for d in st.detect(gray):
    rvec, tvec = d.pose(K, dist, size=0.10)         # size = 黒枠外側の一辺 [m]

trk = st.Tracker()                                  # 動画：前フレームの周辺だけを探す
dets = trk.update(gray)
```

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

## ID とマーカーの生成

- ID は `0` から `len(st.CODES) - 1`（= 31）までの 32 個です。`st.CODES[i]` が ID `i` の 16 ビットの語です。
- 印刷時は周囲に 1 モジュール以上の白い余白を残す。
- 印刷用のシート（PDF）はコマンドラインの `saddletag gen` か `saddletag.gen` で作れます。マーカーの各部分、大きさの選び方、印刷と画面表示の注意は [マーカーの作り方](markers.md) にあります。

| 関数 | 戻り値 |
|---|---|
| `st.draw(tag_id, px_per_module=40, quiet=1)` | 画像（`uint8`、白 255 / 黒 0）。一辺は `(st.M + 2 * quiet) * px_per_module` px |
| `st.svg(tag_id, size_mm=100.0, quiet=1)` | SVG の文字列。黒枠の外側の一辺が `size_mm`、余白 `quiet` モジュールを含めた全体は `size_mm * (st.M + 2 * quiet) / st.M` |
| `st.module_matrix(tag_id)` | 10×10 の配列（1 = 白、0 = 黒、黒枠を含む） |
| `st.saddle_points(tag_id)` | サドル点のモジュール座標（x 右、y 下、原点は黒枠の外側の左上）。ID によって 24〜36 点 |
| `st.object_points(tag_id, size)` | サドル点の 3 次元座標（z = 0、原点はタグ中心、単位は `size` と同じ） |

`st.M`（= 10）は 1 辺のモジュール数、`st.N`（= 4）は 1 辺のブロック数、`st.NBITS`（= 16）はビット数です。

## 検出 detect

```python
st.detect(gray, work_size=None, refine=True, small_tags=None, occluded=False, lens=None)
```

`gray` は 8 ビットのグレースケール画像（2 次元の `uint8` 配列）です。戻り値は `Detection` のリストです。

| 引数 | 既定 | 意味 |
|---|---|---|
| `work_size` | `None`（= 自動） | 四角形を探す作業画像の長辺（px）。画像がこれより大きければ縮小し、小さければ最大 2 倍まで拡大する。大きくすると小さいタグを拾いやすくなるが遅くなる。`None` なら `st.auto_work_size(h, w)` が画像の大きさから決める（下の [work_size の自動](#work_size-の自動)） |
| `refine` | `True` | フル解像度でのサドル点の精緻化、模様全体の相関の検査、合わせ込みを行う。`False` では四角形から求めた位置をそのまま返し、相関の検査もしない（`score` などは `None`） |
| `small_tags` | `None`（= `st.SMALL_TAGS`、既定 `"auto"`） | 作業画像で復号できなかった小さな四角形らしい領域を、2 倍細かい倍率の切り出しで見直すか。`"off"`、`"auto"`、`"thorough"` のどれか |
| `occluded` | `False` | 指や物が黒枠の一部にかかって輪郭が欠けたタグも探す |
| `lens` | `None` | 補正していない魚眼・広角画像を読むためのレンズモデル（上級。[lens=](#上級-魚眼広角レンズを補正せずに使う-lens) を参照） |

### work_size の自動

`work_size=None`（既定）のとき、作業画像の長辺は `st.auto_work_size(h, w)` が決めます。画像の長辺 L を、整数 k で割って 960 px 以下にした大きさです。ただし 640 px 未満にはしません（`max(640, L / ceil(L / 960))`、上限と下限は `st.WORK_MAX` と `st.WORK_MIN`）。

| 画像 | 作業画像の長辺 | 縮小の倍率 |
|---|---|---|
| 1280×720 | 640 | 1/2（以前の既定と同じ。結果も同じ） |
| 1920×1080 | 960 | 1/2 |
| 3840×2160 | 960 | 1/4 |
| 2560×1440 | 853 | 1/3 |
| 長辺 1280 px 未満（640×480 など） | 640 | 1 倍以上（以前と同じ） |

- 以前は 640 px 固定だったので、1920×1080 では 1/3 に縮んで、小さいタグや大きく傾いたタグを取りこぼしました。自動にすると 1920×1080 は 960 px になり、1.5 m・傾き 40° などで検出率が上がります。そのぶん 1 枚あたり約 0.6 ms 遅くなります（[評価](evaluation.md#作業画像の大きさwork_size)）。
- 数値を指定すれば、そのまま使います（`work_size=640` なら以前と同じ）。1920×1080 でさらに小さいタグや大きな傾きを拾いたいときは `work_size=1920`（縮小しない）です。検出率は上がりますが、1 枚あたり 14〜16 ms と約 3.5 倍遅くなります。
- 数値を指定するときは、長辺を整数で割った値にします（1920 なら 640・960・1920、2560 なら 640・853.33・1280）。整数で割れない値（1920 に 800 など）は縮小が数倍遅くなります（[既知の弱点](limitations.md#非整数倍の縮小が遅い)）。

### small_tags

- `detect(gray, small_tags="off" | "auto" | "thorough")` で小さいタグの見直しを切り替え。
  - `"off"`: 見直さない。いちばん速い。タグがいつも大きく写る（作業画像でおよそ 40 px 以上）ときに使う。
  - `"auto"`: 1 フレームあたり最大 `st.SMALL_MAX`（= 4）個の領域だけ見直す（既定）。
  - `"thorough"`: 該当する領域をすべて見直す。小さいタグが多い場面向け。込み入った背景では遅くなる。
- 背景の模様が多いと、既定の `"auto"` では小さいタグを取りこぼします。`small_tags="thorough"` か `work_size=1280` で改善しますが遅くなります（[既知の弱点](limitations.md)）。

### occluded

- `detect(gray, occluded=True)` で、指や物が黒枠の一部にかかって輪郭が欠けたタグも探す（既定は `False`）。輪郭に残った長い直線 4 本から枠を組み直し、読めるビットが全部一致し、読めないビットが 1 個以下で、枠と全体の相関の検査にも通ったものだけを採用します。1 フレームあたり約 +2 ms（1280×720 の鮮明な画像で 2.35 ms から 4.41 ms、1920×1080 で +67%、ぼけ・ブレで +29〜43%）。ふつうの画像では既定と同じ結果です。`refine=False` と一緒に指定すると効きません（無視されます）。

## 戻り値 Detection

| フィールド | 内容 |
|---|---|
| `id` | ID（0〜31） |
| `corners` | 黒枠の外側の四隅の画素座標（4×2）。タグ自身の向きで左上、右上、右下、左下の順 |
| `saddles` | 精緻化したサドル点の画素座標（n×2） |
| `obj_modules` | `saddles` に対応するモジュール座標（n×2、x 右、y 下、原点は黒枠の外側の左上）。精緻化で外れ値として除いた点は含まない |
| `H` | モジュール座標 → 画素座標のホモグラフィ（3×3） |
| `hamming` | 16 ビットのうち辞書の語と違ったビット数。ふだんは 0〜2、読めないブロック（消失）を補ったときは 3〜4 |
| `score` | 模様全体と画像の相関（`refine=False` のときなどは `None`） |
| `blur` | 推定したぼけ `(sigma, length, theta)`（画素単位。`length` と `theta` は直線ブレの長さと向き）。`refine=False` などでは `None` のことがある。合わせ込みの結果を使わなかったときも値は残る |
| `iso` | 等方的なぼけのモデルでの相関（ぼけを推定したときだけ。ほかは `None`） |
| `fit` | 合わせ込みの相関。合わせ込みまで進まなかったときは `None`（合わせ込みの結果が元の位置から動きすぎて使わなかったときも、値は残る） |

![Detection の主なフィールド: corners、saddles、H で写したモジュールの格子](../img/detection_fields.png)

合成画像（ID 5）の検出 1 件を描いたものです。黄色が `corners`（番号は格納順）、マゼンタが `saddles`、薄い緑が `H` でモジュール座標の格子を画素へ写した線です。水色の丸は `saddles[0]` で、対応する `obj_modules[0]` は (2, 2) です。赤と緑の矢印はモジュール座標の x と y の向きです。右の欄は、同じ検出の各フィールドの値です。

- 画素座標は、整数が画素の中心です。
- 灰色の物で隠れて差分値がほぼ 0 になったブロックは「読めない」ブロック（消失）として数え、読めない数 e と読めるのに違う数 t が 2t + e < 5 のときだけ採用します（読めない 3〜4 個を辞書で補うと、`Detection.hamming` は 3〜4 になる）。
- 強くブレたタグを型紙との相関で読み直した検出は、`hamming` が 0 になります（辞書の語との差ではなく、型紙との相関で ID を決めたため）。この検出は精度が低めです（[既知の弱点](limitations.md)）。
- `lens=...` の切り出しで読み直した検出では、`saddles` と `corners` は元の画素へ戻した座標、`H` は `obj_modules` から戻したサドル点への最小二乗のホモグラフィ（歪むレンズでは近似）、`blur`、`score`、`iso`、`fit` は切り出しでの値です。

### 姿勢 pose と poses

```python
rvec, tvec = d.pose(K, dist, size)          # size = 黒枠外側の一辺（単位は tvec と同じ）
sols = d.poses(K, dist, size)               # [(rvec, tvec, rms_px), (rvec, tvec, rms_px)]
```

- `pose()` はサドル点から IPPE で姿勢を求め、LM で精密化します。タグの座標系は、原点が中心、x が右、y が下、z がタグの奥向きです。

![座標系: モジュール座標とタグの座標系、カメラ座標系での rvec と tvec、合成画像に描いた軸](../img/coords.png)

(a) は `obj_modules` のモジュール座標（原点は黒枠の外側の左上）と、`pose()` のタグの座標系（原点は中心）です。(b) はカメラ座標系（z が光軸）で、`tvec` がタグの中心、`rvec` がタグの軸の向きです。(c) は合成画像に `pose()` の x（赤）、y（緑）と、カメラ側を向いた −z（青）を描いたものです。
- `poses()` は、平面の 2 つの解（傾きの向きが逆の組）を、それぞれ LM で精密化して IPPE の順で返します。`rms_px` は再投影誤差の RMS（px）です。1 番目は `pose()` と同じです。2 つの RMS が近いときは、その画像だけでは傾きの向きが決まっていません（前後のフレームなど別の情報で選べます。[既知の弱点](limitations.md)）。

## 動画 Tracker

```python
st.Tracker(work_size=None, margin=0.6, redetect_every=30, small_tags=None, occluded=False, K=None, dist=None, size=None)
```

`trk.update(gray)` が、そのフレームの `Detection` のリストを返します。一度見つけたタグは、前フレームの位置から等速で予測した位置のまわりだけを探すので、1 フレームの費用が画像の解像度によらなくなります。全画面の検出は、追跡中のタグを見失ったとき、何も追跡していないとき、`redetect_every` フレームごと（新しいタグを拾うため）に走ります。`trk.full_frames` は全画面の検出を走らせた回数です。

| 引数 | 既定 | 意味 |
|---|---|---|
| `work_size` | `None` | 全画面の検出の作業画像の長辺。`None` は `detect()` と同じ自動（フレームの大きさで決まる） |
| `margin` | `0.6` | 予測位置のまわりを探す範囲（タグの一辺に対する比。さらに 8 px 足す） |
| `redetect_every` | `30` | 周期的な全画面検出の間隔（フレーム）。`0` で止める |
| `small_tags` | `None` | 全画面の検出だけに使う（切り出しの検出は `"off"`） |
| `occluded` | `False` | 切り出しで見つからないとき、`occluded=True` でもう 1 回試す |
| `K`, `dist`, `size` | `None` | 渡すと `trk.pose(d)` が使える |

- `st.Tracker(redetect_every=0)` は周期的な全画面検出を止める。新しいタグを探すことはしない（見失ったタグを探す全画面検出のときに、たまたま写っている新しいタグは拾うが、保証はない）。追跡中に見失ったタグは、間隔を 1, 2, 4, … 32 フレームと空けながら全画面で探し直す（戻らない間も、32 フレームに 1 回は全画面検出が走る）。
- `st.Tracker(occluded=True)` は、追跡中のタグが予測位置の周辺で見つからないとき、同じ切り出しにもう 1 回 `detect(occluded=True)` を試す（既定は `False`）。救済できれば、指が枠にかかっても全画面の検出に戻らず ID が続く（救済に失敗すれば従来どおり見失い、全画面の検出に戻る）。全画面の検出には使わない。追跡が続いている間は費用が増えない。
- `Tracker(K=K, dist=dist, size=size)` と `Tracker.pose(d)` で、姿勢の 2 解の取り違えを減らせます。`Tracker` が ID ごとに前のフレームの 2 解を 2 本の枝としてつなぎ、直近 5 フレームの再投影 RMS の対数の和が小さい枝を返します。記憶のない最初のフレームは IPPE の 1 番目で `pose()` と同じ、見失うと記憶を消します。同じ ID のタグが 1 フレームに 2 枚以上写るときは、記憶を使わず各タグに `pose()` と同じ値を返します。`update()` の戻り値は `K` の有無で変わりません。`K` と `size` なしで呼ぶか、`d` が直前の `update()` の戻り値でないと `ValueError` です。効果と、正しかった姿勢を外すことがある点は [既知の弱点](limitations.md) にあります。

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


## 画像の階調 set_gamma

- sRGB などガンマのかかった画像では `st.set_gamma("srgb")`。
- 引数は `None`（線形、既定）、`"srgb"`、`"rec709"`、または数値 g（0〜1 に正規化した画素値 v を v^g で線形の光に戻す）です。ぼけは線形の光でしか対称にならないため、合わせ込みの前に画素値を線形に戻します。設定はモジュール全体に効きます（`st.LINEARIZE`）。

## 調整用の定数

モジュールの定数を書き換えると、以後の `detect` に効きます。主なものを挙げます（すべての定数と置き場所は [アーキテクチャ](../dev/architecture.md#主要な定数) にあります）。

- `st.DENSE_FROM = 0.09` で精度優先（遅くなる）。既定は `0.13` で、ぼけの標準偏差がモジュールのこの比を超えるときだけ、模様全体の合わせ込みを使います。`0` で合わせ込みを使いません。
- `st.SMALL_TAGS`（既定 `"auto"`）、`st.SMALL_MAX`（既定 `4`）: `small_tags` の既定値と、`"auto"` で見直す領域の数。
- `st.MIN_SCORE`（既定 `(0.77, 0.83)`）: 模様全体の相関の下限（訂正 0 ビット、訂正 1 ビット以上）。
- `st.lens.MAX_CANDIDATES`（既定 `8`）: `lens=` で読み直す塊の数の上限。

## コマンドライン

```sh
uv run saddletag frame.png    # 画像中のタグを検出して ID と四隅を表示
python -m saddletag frame.png # 同じ
uv run saddletag gen 0-9 --size-mm 80 -o sheet.pdf   # マーカーを作る（印刷用のシート）
```

引数なしでは辞書の概要だけを表示します。検出は既定の設定（`detect(img)`）です。最初の引数が `gen` のときだけマーカーを作ります（オプションは [マーカーの作り方](markers.md#コマンドライン)、`uv run saddletag gen -h`）。
