# 使い方

`import saddletag as st` で使える関数・クラス・定数をまとめます。手順を追って動かしたいときは [はじめに](getting-started.md) を見てください。

```python
import cv2, numpy as np, saddletag as st

cv2.imwrite("tag0.png", st.draw(0))                 # マーカー画像
open("tag0.svg", "w").write(st.svg(0, size_mm=100)) # 印刷用 SVG

K = np.array([[920.0, 0, 639.5], [0, 920.0, 359.5], [0, 0, 1]])
dist = np.zeros(5)
gray = cv2.imread("frame.png", cv2.IMREAD_GRAYSCALE)
for d in st.detect(gray):
    rvec, tvec = d.pose(K, dist, size=0.10)         # size = 黒枠外側の一辺 [m]

trk = st.Tracker()                                  # 動画：前フレームの周辺だけを探す
dets = trk.update(gray)
```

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
st.detect(gray, work_size=640, refine=True, small_tags=None, occluded=False, lens=None)
```

`gray` は 8 ビットのグレースケール画像（2 次元の `uint8` 配列）です。戻り値は `Detection` のリストです。

| 引数 | 既定 | 意味 |
|---|---|---|
| `work_size` | `640` | 四角形を探す作業画像の長辺（px）。画像がこれより大きければ縮小し、小さければ最大 2 倍まで拡大する。大きくすると小さいタグを拾いやすくなるが遅くなる |
| `refine` | `True` | フル解像度でのサドル点の精緻化、模様全体の相関の検査、合わせ込みを行う。`False` では四角形から求めた位置をそのまま返し、相関の検査もしない（`score` などは `None`） |
| `small_tags` | `None`（= `st.SMALL_TAGS`、既定 `"auto"`） | 作業画像で復号できなかった小さな四角形らしい領域を、2 倍細かい倍率の切り出しで見直すか。`"off"`、`"auto"`、`"thorough"` のどれか |
| `occluded` | `False` | 指や物が黒枠の一部にかかって輪郭が欠けたタグも探す |
| `lens` | `None` | 魚眼・広角のレンズモデル。`st.lens.Fisheye(K)` か `st.lens.Brown(K, dist)` |

### small_tags

- `detect(gray, small_tags="off" | "auto" | "thorough")` で小さいタグの見直しを切り替え。
  - `"off"`: 見直さない。いちばん速い。タグがいつも大きく写る（作業画像でおよそ 40 px 以上）ときに使う。
  - `"auto"`: 1 フレームあたり最大 `st.SMALL_MAX`（= 4）個の領域だけ見直す（既定）。
  - `"thorough"`: 該当する領域をすべて見直す。小さいタグが多い場面向け。込み入った背景では遅くなる。
- 背景の模様が多いと、既定の `"auto"` では小さいタグを取りこぼします。`small_tags="thorough"` か `work_size=1280` で改善しますが遅くなります（[既知の弱点](limitations.md)）。

### occluded

- `detect(gray, occluded=True)` で、指や物が黒枠の一部にかかって輪郭が欠けたタグも探す（既定は `False`）。輪郭に残った長い直線 4 本から枠を組み直し、読めるビットが全部一致し、読めないビットが 1 個以下で、枠と全体の相関の検査にも通ったものだけを採用します。1 フレームあたり約 +2 ms（1280×720 の鮮明な画像で 2.35 ms から 4.41 ms、1920×1080 で +67%、ぼけ・ブレで +29〜43%）。ふつうの画像では既定と同じ結果です。`refine=False` と一緒に指定すると効きません（無視されます）。

### 魚眼・広角レンズ lens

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
- `poses()` は、平面の 2 つの解（傾きの向きが逆の組）を、それぞれ LM で精密化して IPPE の順で返します。`rms_px` は再投影誤差の RMS（px）です。1 番目は `pose()` と同じです。2 つの RMS が近いときは、その画像だけでは傾きの向きが決まっていません（前後のフレームなど別の情報で選べます。[既知の弱点](limitations.md)）。

## 動画 Tracker

```python
st.Tracker(work_size=640, margin=0.6, redetect_every=30, small_tags=None, occluded=False, K=None, dist=None, size=None)
```

`trk.update(gray)` が、そのフレームの `Detection` のリストを返します。一度見つけたタグは、前フレームの位置から等速で予測した位置のまわりだけを探すので、1 フレームの費用が画像の解像度によらなくなります。全画面の検出は、追跡中のタグを見失ったとき、何も追跡していないとき、`redetect_every` フレームごと（新しいタグを拾うため）に走ります。`trk.full_frames` は全画面の検出を走らせた回数です。

| 引数 | 既定 | 意味 |
|---|---|---|
| `work_size` | `640` | 全画面の検出の作業画像の長辺 |
| `margin` | `0.6` | 予測位置のまわりを探す範囲（タグの一辺に対する比。さらに 8 px 足す） |
| `redetect_every` | `30` | 周期的な全画面検出の間隔（フレーム）。`0` で止める |
| `small_tags` | `None` | 全画面の検出だけに使う（切り出しの検出は `"off"`） |
| `occluded` | `False` | 切り出しで見つからないとき、`occluded=True` でもう 1 回試す |
| `K`, `dist`, `size` | `None` | 渡すと `trk.pose(d)` が使える |

- `st.Tracker(redetect_every=0)` は周期的な全画面検出を止める。新しいタグを探すことはしない（見失ったタグを探す全画面検出のときに、たまたま写っている新しいタグは拾うが、保証はない）。追跡中に見失ったタグは、間隔を 1, 2, 4, … 32 フレームと空けながら全画面で探し直す（戻らない間も、32 フレームに 1 回は全画面検出が走る）。
- `st.Tracker(occluded=True)` は、追跡中のタグが予測位置の周辺で見つからないとき、同じ切り出しにもう 1 回 `detect(occluded=True)` を試す（既定は `False`）。救済できれば、指が枠にかかっても全画面の検出に戻らず ID が続く（救済に失敗すれば従来どおり見失い、全画面の検出に戻る）。全画面の検出には使わない。追跡が続いている間は費用が増えない。
- `Tracker(K=K, dist=dist, size=size)` と `Tracker.pose(d)` で、姿勢の 2 解の取り違えを減らせます。`Tracker` が ID ごとに前のフレームの 2 解を 2 本の枝としてつなぎ、直近 5 フレームの再投影 RMS の対数の和が小さい枝を返します。記憶のない最初のフレームは IPPE の 1 番目で `pose()` と同じ、見失うと記憶を消します。同じ ID のタグが 1 フレームに 2 枚以上写るときは、記憶を使わず各タグに `pose()` と同じ値を返します。`update()` の戻り値は `K` の有無で変わりません。`K` と `size` なしで呼ぶか、`d` が直前の `update()` の戻り値でないと `ValueError` です。効果と、正しかった姿勢を外すことがある点は [既知の弱点](limitations.md) にあります。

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
