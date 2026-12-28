# API リファレンス

`import saddletag as st` で使う関数・クラス・定数の、書式、引数、戻り値、例外を引くためのページです。使い方の流れは [はじめに](getting-started.md)、引数ごとの詳しい説明と動作の条件は [使い方](usage.md) と、そこから分けたテーマごとのページ、苦手な条件は [既知の弱点](limitations.md) にあります。

| 名前 | 説明 |
|---|---|
| [`st.module_matrix`](#stmodule_matrix) | タグの 10×10 の白黒の配列 |
| [`st.draw`](#stdraw) | タグの画像（`uint8`） |
| [`st.svg`](#stsvg) | 印刷用の SVG の文字列 |
| [`st.saddle_points`](#stsaddle_points) | サドル点のモジュール座標 |
| [`st.object_points`](#stobject_points) | サドル点の 3 次元座標（z = 0） |
| [`st.detect`](#stdetect) | 画像からタグを検出する |
| [`st.auto_work_size`](#stauto_work_size) | `detect` が自動で選ぶ作業画像の長辺 |
| [`st.Detection`](#stdetection) | 検出 1 件（`pose`、`poses`、`pose_cov` を含む） |
| [`st.Tracker`](#sttracker) | 動画で、前のフレームの周辺だけを探す |
| [`st.Layout`](#stlayout) | 板や箱に並べたタグの配置から、1 つの姿勢を求める（`LayoutPose` を含む） |
| [`st.set_gamma`](#stset_gamma) | 画像の階調（ガンマ）の指定 |
| [定数](#定数) | `CODES`、`M`、`N`、`NBITS`、調整用の定数 |
| [`st.lens`](#stlens) | `detect(lens=...)` に渡すレンズモデル |
| [`saddletag.gen`](#saddletaggen) | 印刷用シートの配置と PDF |
| [コマンドライン](#コマンドライン) | `saddletag` コマンド |

## 座標と単位の約束

- 画素座標は、整数が画素の中心です。x は右、y は下に増えます。`corners`、`saddles` などの画素座標はこの約束です。
- モジュール座標は、黒枠の外側の左上が原点、x が右、y が下で、1 モジュールが 1 です。タグは 10×10 モジュールで、`st.M` が 10 です。
- タグの座標系（`pose`、`object_points`）は、原点がタグの中心、x が右、y が下、z がタグの奥向きです。
- `size` は黒枠の外側の一辺の長さです。単位は自由で、`pose` が返す `tvec` と `object_points` の単位は `size` と同じです。メートルで姿勢を得るなら `size=0.10` のように渡します。`svg` の `size_mm` だけは mm です。
- `rvec` は回転ベクトル（`cv2.Rodrigues` の形式、ラジアン）、`tvec` はカメラ座標系（z が光軸）でのタグ中心の位置です。どちらも形は (3, 1) です。
- `detect` と `Tracker.update` が受け取る画像は、レンズの歪みを補正した 8 ビットのグレースケール（形は (高さ, 幅) の `uint8`）です（[レンズの歪みと魚眼](lens.md#入力は歪みを補正した画像)）。

以下の例は、この準備のあとに上から順に実行できます（合成画像で完結します）。

```python
import cv2, numpy as np, saddletag as st

gray = st.draw(3, px_per_module=8, quiet=2)      # ID 3 のタグ 1 枚の合成画像
h, w = gray.shape
K = np.array([[500.0, 0, (w - 1) / 2], [0, 500.0, (h - 1) / 2], [0, 0, 1]])
```

## ID とマーカーの生成

ID は `0` から `len(st.CODES) - 1`（31）までです。範囲外の ID は `IndexError` になります。負の ID は検査されず、後ろから数えた ID として扱われるので、渡さないでください。マーカーの作り方と印刷の注意は [マーカーの作り方](markers.md)、一覧は [使い方](usage.md#id-とマーカーの生成) にあります。

### st.module_matrix

```python
st.module_matrix(tag_id)
```

| 引数 | 型 | 既定 | 意味 |
|---|---|---|---|
| `tag_id` | int | 必須 | ID（0〜31） |

戻り値: 形が (10, 10) の `uint8` の配列。1 が白、0 が黒で、黒枠を含みます。

```python
m = st.module_matrix(3)
```

### st.draw

```python
st.draw(tag_id, px_per_module=40, quiet=1)
```

| 引数 | 型 | 既定 | 意味 |
|---|---|---|---|
| `tag_id` | int | 必須 | ID（0〜31） |
| `px_per_module` | int | `40` | 1 モジュールの画素数 |
| `quiet` | int | `1` | 周りの白い余白のモジュール数（0 以上） |

戻り値: 正方形の `uint8` の画像（白 255、黒 0）。一辺は `(st.M + 2 * quiet) * px_per_module` 画素です。

例外: `quiet` が負だと `ValueError`。

```python
img = st.draw(3, px_per_module=40, quiet=1)       # 480×480
cv2.imwrite("tag3.png", img)
```

### st.svg

```python
st.svg(tag_id, size_mm=100.0, quiet=1)
```

| 引数 | 型 | 既定 | 意味 |
|---|---|---|---|
| `tag_id` | int | 必須 | ID（0〜31） |
| `size_mm` | float | `100.0` | 黒枠の外側の一辺 [mm]。余白はこの外側に付く |
| `quiet` | int | `1` | 周りの白い余白のモジュール数（0 以上） |

戻り値: SVG の文字列。全体の一辺は `size_mm * (st.M + 2 * quiet) / st.M` mm です。

例外: `quiet` が負だと `ValueError`。

```python
text = st.svg(3, size_mm=80)                      # 全体は 96 mm
```

### st.saddle_points

```python
st.saddle_points(tag_id)
```

| 引数 | 型 | 既定 | 意味 |
|---|---|---|---|
| `tag_id` | int | 必須 | ID（0〜31） |

戻り値: 形が (n, 2) の `float64` の配列。サドル点のモジュール座標です。n は ID によって 24〜36 です。`Detection.obj_modules` はこの一部（精緻化で外れ値として除いた点を除く）です。

```python
pts = st.saddle_points(3)
```

### st.object_points

```python
st.object_points(tag_id, size)
```

| 引数 | 型 | 既定 | 意味 |
|---|---|---|---|
| `tag_id` | int | 必須 | ID（0〜31） |
| `size` | float | 必須 | 黒枠の外側の一辺。戻り値の単位になる |

戻り値: 形が (n, 3) の `float64` の配列。サドル点の 3 次元座標で、z は 0、原点はタグの中心です。

```python
obj = st.object_points(3, 0.10)                   # 単位は m
```

## 検出

### st.detect

```python
st.detect(gray, work_size=None, refine=True, small_tags=None, occluded=None, lens=None, tilted=None, strong_blur=None, backlight=None, far_tags=None, curved=None)
```

| 引数 | 型 | 既定 | 意味 |
|---|---|---|---|
| `gray` | `uint8` の配列 | 必須 | 形が (高さ, 幅) の 8 ビットのグレースケール画像 |
| `work_size` | int, float または None | `None` | 四角形を探す作業画像の長辺 [px]。`None` は `st.auto_work_size(h, w)`。大きくすると小さいタグを拾いやすいが遅い（[work_size の自動](detect-options.md#work_size-の自動)） |
| `refine` | bool | `True` | フル解像度でのサドル点の精緻化と、模様全体の相関の検査を行う。`False` では四角形から求めた位置をそのまま返し、`score` などは `None` |
| `small_tags` | str または None | `None` | 小さい四角形らしい領域の見直し。`"off"`、`"auto"`、`"thorough"`。`None` は `st.SMALL_TAGS`（[small_tags](detect-options.md#small_tags)） |
| `occluded` | bool または None | `None` | 指や物で黒枠が欠けたタグの探し直し。`None` は検出が 1 つもないフレームだけ、`True` は毎フレーム、`False` は行わない（[occluded](detect-options.md#occluded)） |
| `lens` | レンズモデルまたは None | `None` | 補正していない魚眼・広角画像用の `st.lens.Fisheye` か `st.lens.Brown`（[st.lens](#stlens)） |
| `tilted` | bool、`"steep"` または None | `None` | 大きく傾いた細長いタグの探し直し。`None` は検出が 1 つもないフレームだけ軽く、`True` は毎フレーム広く、`False` は行わない。`"steep"` は `True` に加えて 80° 前後の細いタグを引き伸ばして読む（[tilted](detect-options.md#tilted)） |
| `strong_blur` | bool または None | `None` | 強い直線ブレのタグの探し直し。`None` は検出が 1 つもないフレームだけ、`False` は行わない（[strong_blur](detect-options.md#strong_blur)） |
| `backlight` | bool または None | `None` | 逆光で暗く写ったタグの探し直し。`None` は検出が 1 つもないフレームだけ、`False` は行わない（[backlight](detect-options.md#backlight)） |
| `far_tags` | bool または None | `None` | 遠くの小さいタグの探し直し。`True` は大きいタグが読めたフレームでも探し、`False` は探さない（[far_tags](detect-options.md#far_tags)） |
| `curved` | bool または None | `None` | 曲がった紙の読み直しと、四隅の縁からの測定。`None` は `st.CURVED`。`refine=False` では働かない（[curved](detect-options.md#curved)） |

`small_tags` より後の引数は、名前をつけて渡してください（`occluded=True` のように）。間に内部用の引数があり、位置では正しく渡りません。

戻り値: `Detection` のリスト。見つからなければ空のリストです。

例外:

- `small_tags` が上の 3 つ以外だと `ValueError`。
- `lens` がレンズモデルでないと `TypeError`、その `K` や `dist` が使えないと `ValueError`。
- `gray` が 2 次元でないと `ValueError`。`float32` の画像は `cv2.error` になります。

```python
dets = st.detect(gray)
print([d.id for d in dets])                       # [3]
dets_far = st.detect(gray, far_tags=True, small_tags="thorough")
```

詳しい説明: [使い方](usage.md#検出-detect)、[自動の見直し](detect-options.md#自動の見直し)。

### st.auto_work_size

```python
st.auto_work_size(h, w)
```

| 引数 | 型 | 既定 | 意味 |
|---|---|---|---|
| `h` | int | 必須 | 画像の高さ [px] |
| `w` | int | 必須 | 画像の幅 [px] |

戻り値: `float`。`work_size=None` のときに `detect` が使う作業画像の長辺 [px] で、`max(640, L / ceil(L / 960))`（L は長辺）です。1280×720 は 640、1920×1080 は 960 になります。

例外: `h` と `w` が 0 だと `ZeroDivisionError`。

```python
n = st.auto_work_size(1080, 1920)                 # 960.0
```

詳しい説明: [work_size の自動](detect-options.md#work_size-の自動)。

## st.Detection

`detect` と `Tracker.update` が返す検出 1 件です。自分では作りません。フィールドは次のとおりです。

| フィールド | 型 | 意味 |
|---|---|---|
| `id` | int | ID（0〜31） |
| `corners` | (4, 2) の配列 | 黒枠の外側の四隅の画素座標。タグ自身の向きで左上、右上、右下、左下の順。紙の曲がりを測れたときは縁から測った位置で、`H` の写像とは一致しない |
| `saddles` | (n, 2) の配列 | 精緻化したサドル点の画素座標 |
| `obj_modules` | (n, 2) の配列 | `saddles` に対応するモジュール座標 |
| `H` | (3, 3) の配列 | モジュール座標から画素座標へのホモグラフィ |
| `hamming` | int | 16 ビットのうち辞書の語と違ったビット数。ふだんは 0〜2 |
| `blur` | タプルまたは None | 推定したぼけ `(sigma, length, theta)`。`sigma` はガウスぼけの標準偏差 [px]、`length` と `theta` は直線ブレの長さ [px] と向き [rad]。推定しなかったときは `None` |
| `score` | float または None | 模様全体と画像の相関。`refine=False` のときなどは `None` |
| `iso` | float または None | 等方的なぼけのモデルでの相関。ぼけた画像として模様全体を合わせ込んだときだけ入り、ほかは `None` |
| `fit` | float または None | 合わせ込みの相関（相関が低い読みの救済、#256 で採ったときは 0.5〜0.85 の値もある）。合わせ込みの結果を使わなかったときは `None` |

詳しい説明: [戻り値 Detection](usage.md#戻り値-detection)。

### Detection.pose

```python
Detection.pose(K, dist, size)
```

| 引数 | 型 | 既定 | 意味 |
|---|---|---|---|
| `K` | (3, 3) の配列 | 必須 | カメラ行列（画素単位） |
| `dist` | 配列または None | 必須 | 歪み係数（`cv2.solvePnP` と同じ形式）。歪みを補正した画像なら `None` かゼロ |
| `size` | float | 必須 | 黒枠の外側の一辺。`tvec` の単位になる |

戻り値: `(rvec, tvec)`。タグの座標系からカメラ座標系への変換です。ふつうは平面の 2 つの解（`poses`）の 1 番目です。順番は IPPE が返した順で、紙の曲がりの測定が 2 番目を支持したときだけ入れ替えます。紙が曲がっていると確認できて（`corners` が平面の四隅と違う）、測ったサドル点に円筒を合わせた残差が平面の 1/2 未満で、0.025 モジュール未満のときは、その円筒の姿勢を返します（ゆるい波のように曲がりが場所で変わる紙では、円筒を使わず平面の姿勢を返します。#245）。回転は面に最も合う平面の向き、`tvec` は紙の上のタグの中心です。このとき値は `poses()` のどちらの解でもありません。平面の解が必要なら `poses()[0]` を使ってください。

例外: `K` や `dist` の形が不正だと `cv2.error`。

```python
d = st.detect(gray)[0]
rvec, tvec = d.pose(K, None, 0.10)                # tvec は m
```

### Detection.poses

```python
Detection.poses(K, dist, size)
```

引数は `Detection.pose` と同じです。

戻り値: `[(rvec, tvec, rms_px), (rvec, tvec, rms_px)]`。平面の 2 つの解を LM で精密化したもので、`rms_px` は再投影誤差の RMS [px] です。1 番目は、`pose` が円筒の姿勢を返したとき（上を見てください）は、それに回転が近いほうの平面解で、それ以外は `pose` の戻り値と同じです。2 つの解の値は、円筒を使ったかどうかで変わりません。2 つの RMS が近いとき、その画像だけでは傾きの向きが決まりません。

例外: `Detection.pose` と同じ。

```python
sols = d.poses(K, None, 0.10)
```

詳しい説明: [姿勢 pose と poses](pose.md#姿勢-pose-と-poses)、[既知の弱点](limitations.md#小さいタグの姿勢の外れ2-解の取り違え)。

### Detection.pose_cov

```python
Detection.pose_cov(K, dist, size)
```

引数は `Detection.pose` と同じです。

戻り値: `(cov, ambiguous)`。`cov` は姿勢の誤差の共分散で、形は (6, 6) の `float64`、対称で正定値です。並びは `[回転 3 成分, 並進 3 成分]` で、回転はカメラの軸まわりの小さな回転 [rad]（`R = exp([δθ]×)·R̂`）、並進はカメラ座標系での `tvec` のずれ（`size` と同じ単位）です。`ambiguous` は、再投影誤差では平面のもう 1 つの解（傾きの向きが逆）を退けられず、その解が `cov` の 95% の範囲の外にあるか、範囲の中でも回転が 3° より大きく違うときの `True` です。そのとき `cov` は返した解のまわりの誤差だけで、もう 1 つの解は覆っていません。`fit` が 0.85 未満で採った検出（#256）では、サドル点の読みの第 1 解が、返した解よりもう 1 つの解に回転で近いときも `True` です。`poses()` が解を返さないとき（`pose()` が NaN を返す場合）は、`cov` は NaN の (6, 6) で `ambiguous` は `False` です。`pose` と `poses` の値は変えません。`cov` は `poses()[0]` の平面解のまわりの見積もりで、`pose` が円筒の姿勢を返したときも、その円筒の姿勢のまわりではありません（曲がった紙の誤差には合わせていません）。`ambiguous` も同じ解で決めるので、#231 の前と値が違うタグがあります。

例外: `Detection.pose` と同じ。

```python
cov, ambiguous = d.pose_cov(K, None, 0.10)
sd_deg = np.degrees(np.sqrt(np.trace(cov[:3, :3])))   # 回転の誤差の大きさ [度]
```

詳しい説明: [姿勢の誤差 pose_cov](pose.md#姿勢の誤差-pose_cov)、[既知の弱点](limitations.md#誤差の見積もりが合わない条件)。

## st.Tracker

```python
st.Tracker(work_size=None, margin=0.6, redetect_every=30, small_tags=None, occluded=None, K=None, dist=None, size=None, strong_blur=None, backlight=None, predicted=None, far_tags=None, curved=None, rolling_shutter=None)
```

動画用です。一度見つけたタグは、前のフレームの位置から予測した位置のまわりだけを探します。

| 引数 | 型 | 既定 | 意味 |
|---|---|---|---|
| `work_size` | int, float または None | `None` | 全画面の検出の作業画像の長辺 [px]。`None` は `st.auto_work_size` |
| `margin` | float | `0.6` | 予測位置のまわりを探す範囲。タグの一辺に対する比で、さらに 8 px 足す |
| `redetect_every` | int | `30` | 周期的な全画面検出の間隔 [フレーム]。`0` で止める |
| `small_tags` | str または None | `None` | `detect` の `small_tags`。全画面の検出だけに使う |
| `occluded` | bool または None | `None` | 切り出しで見つからないとき、枠の立て直しでもう 1 回探す。`False` で止める |
| `K` | (3, 3) の配列または None | `None` | カメラ行列。`size` と一緒に渡すと `Tracker.pose` が使える |
| `dist` | 配列または None | `None` | 歪み係数 |
| `size` | float または None | `None` | 黒枠の外側の一辺。`tvec` の単位になる |
| `strong_blur` | bool または None | `None` | `detect` の `strong_blur`。全画面の検出に渡す |
| `backlight` | bool または None | `None` | `detect` の `backlight`。全画面の検出に渡す |
| `predicted` | bool または None | `None` | それでも見つからないとき、予測した四隅の位置をそのまま読む。`False` で止める |
| `far_tags` | bool または None | `None` | 全画面の検出で遠くの小さいタグも探す。`False` で止める |
| `curved` | bool または None | `None` | `detect` の `curved`。`None` は `Tracker` を作った時点の `st.CURVED` |
| `rolling_shutter` | float または None | `None` | 読み出し時間をフレーム間隔で割った値（-1〜1）。`Tracker.pose` を補正する。`None` と `0` は補正なし。0 でない値には `K` と `size` が要る |

例外: `rolling_shutter` が -1〜1 の実数でない（`bool`、`nan` を含む）と、0 でない値なのに `K` か `size` がないと、`ValueError`。

属性: `full_frames`（int）は、全画面の検出を走らせた回数です。

```python
trk = st.Tracker(K=K, size=0.10)
for frame in [gray, gray]:
    dets = trk.update(frame)
    rvec, tvec = trk.pose(dets[0])
print(trk.full_frames)                            # 1
```

詳しい説明: [動画 Tracker](tracker.md#動画-tracker)。

### Tracker.update

```python
Tracker.update(gray, dt=1.0)
```

| 引数 | 型 | 既定 | 意味 |
|---|---|---|---|
| `gray` | `uint8` の配列 | 必須 | そのフレームの 8 ビットのグレースケール画像 |
| `dt` | float | `1.0` | 前の `update` からのフレーム間隔の数（1 枚落ちたら 2.0）。`rolling_shutter` の補正だけが使う |

戻り値: そのフレームの `Detection` のリスト（`K` の有無で変わりません）。

例外: `dt` が 0 以下か有限でない数だと `ValueError`。

### Tracker.pose

```python
Tracker.pose(d)
```

| 引数 | 型 | 既定 | 意味 |
|---|---|---|---|
| `d` | Detection | 必須 | 直前の `update` が返した検出 |

戻り値: `(rvec, tvec)`。直近 5 フレームの投票で、平面の 2 解のうち選ばれたほうです。記憶のない最初のフレームは `Detection.pose` と同じです。`Detection.pose` が円筒の姿勢を返す検出では、どのフレームでもその姿勢を返します（投票は平面の 2 解の間で続けます）。使うかどうかが切り替わるフレームで値が跳ぶことがあります。

例外: `K` と `size` なしで作った `Tracker` や、`d` が直前の `update` の戻り値でないときは `ValueError`。

### Tracker.pose_cov

```python
Tracker.pose_cov(d)
```

| 引数 | 型 | 既定 | 意味 |
|---|---|---|---|
| `d` | Detection | 必須 | 直前の `update` が返した検出 |

戻り値: `(cov, ambiguous)`。`Detection.pose_cov` と同じ約束で、`Tracker.pose(d)` が返す姿勢に対する誤差です（投票で選ばれた解、`rolling_shutter` の補正後）。`pose(d)` が円筒の姿勢を返したフレームでは、投票の結果によらず、`Detection.poses()[0]`（その姿勢に近いほうの平面解）のまわりです。`ambiguous` は、そのフレームの 2 解の検定（`Detection.pose_cov` と同じ）に加えて、直近 5 フレームの投票の窓に、2 つの枝のそれぞれを支持するフレームが混じっているときも `True` です（傾きが定まっていない印）。そのフレームの 2 解が回転で 3° より離れているときだけ、2 解が 3° より離れていたフレームの値だけで見ます（正面に近いタグの 2 解はほぼ同じで、どちらが先かは雑音で決まるため、そのフレームの値は数えません）。

例外: `Tracker.pose` と同じ。

## st.Layout

```python
st.Layout(tags)
```

タグの配置（ID ごとの位置・向き・大きさ）です。`pose` で、見えているタグのサドル点をまとめて 1 つの姿勢にします。

| 引数 | 型 | 既定 | 意味 |
|---|---|---|---|
| `tags` | dict | 必須 | `{id: (rvec, tvec, size)}`。`rvec`（3 個の数。`None` は回転なし）と `tvec`（3 個の数）は、タグの座標系（中心が原点）から配置の座標系への変換。`size` は黒枠の外側の一辺で、`tvec` と同じ単位 |

例外: `tags` が空、ID が 0〜31 の整数でない、`size` が有限の正の数でない、`rvec`・`tvec` が 3 個の有限の数でないと `ValueError`。引数の配列は写して持ちます。

属性: `ids`（タプル）は、配置のタグの ID を昇順に並べたものです。

```python
lay = st.Layout({3: (None, (0.0, 0.0, 0.0), 0.04), 7: (None, (0.05, 0.0, 0.0), 0.04)})
print(lay.ids)                                    # (3, 7)
```

詳しい説明: [複数のタグの配置 Layout](pose.md#複数のタグの配置-layout)。

### Layout.grid

```python
Layout.grid(ids, size, gap)
```

| 引数 | 型 | 既定 | 意味 |
|---|---|---|---|
| `ids` | 行のリスト | 必須 | 各行は ID のリスト。`None` は空き。行の長さは違ってよい |
| `size` | float | 必須 | 黒枠の外側の一辺（0 より大きい） |
| `gap` | float | 必須 | 隣のタグの縁どうしのすき間（0 以上）。`size` と同じ単位 |

戻り値: `Layout`。平らな格子で、全タグが同じ向き・同じ大きさです。原点は格子の中心、軸はタグと同じ向き（x 右、y 下、z 奥）で、タグの中心の間隔は `size + gap` です。

例外: 同じ ID が 2 回ある、ID や `size`、`gap` が不正（`bool` を含む）だと `ValueError`。

```python
lay = st.Layout.grid([[0, 1, 2], [3, None, 5]], size=0.04, gap=0.01)
print(lay.ids)                                    # (0, 1, 2, 3, 5)
```

### Layout.pose

```python
Layout.pose(dets, K, dist=None)
```

| 引数 | 型 | 既定 | 意味 |
|---|---|---|---|
| `dets` | `Detection` の反復可能なもの | 必須 | 1 フレームの検出（`detect` か `Tracker.update` の戻り値）。配置にない ID は使わない。同じ ID が 2 枚以上あるとその ID は使わない |
| `K` | (3, 3) の配列 | 必須 | カメラ行列（画素単位） |
| `dist` | 配列または None | `None` | 歪み係数（`Detection.pose` と同じ） |

戻り値: `LayoutPose`。使えるタグが 0 枚なら `None`。`rvec`、`tvec` は配置の座標系からカメラ座標系への変換で、`Detection.pose` と同じ約束です（どちらも (3, 1)）。使えるタグが 1 枚なら、その `Detection.pose` を配置の座標系へ移した値です。2 枚以上なら全部のタグのサドル点を合わせ込みます。

例外: `K` が有限の 3×3 の行列でない（`fx`、`fy` が 0 以下を含む）と `ValueError`。

```python
lay = st.Layout.grid([[3]], size=0.10, gap=0.0)
p = lay.pose(dets, K)                             # dets: 上の st.detect の結果
print(p.ids, p.rvec.shape)                        # (3,) (3, 1)
```

### LayoutPose

`Layout.pose` が返す結果です。自分では作りません。属性は次のとおりです。

| 属性 | 型 | 意味 |
|---|---|---|
| `rvec` | (3, 1) の配列 | 配置の座標系からカメラ座標系への回転ベクトル（Rodrigues） |
| `tvec` | (3, 1) の配列 | 配置の原点のカメラ座標系での位置。配置と同じ単位 |
| `ids` | タプル | 使ったタグの ID（昇順） |
| `rejected` | タプル | 見えたが使わなかった配置内の ID（昇順）。同じ ID が 2 枚あったタグと、ほかと合わなかったタグ |
| `rms` | float | 使った点の再投影誤差の RMS [px]。`dist` ありでは、補正後の正規化座標に焦点距離を掛けた値で測るので、歪みが強いと画素の値と少し違う |
| `cov` | (6, 6) の配列 | 姿勢の誤差の共分散。並びと単位は `Detection.pose_cov` と同じで、並進は配置の原点の位置（配置と同じ単位）。使ったタグが 1 枚のときは、その `pose_cov` を配置の座標系へ移した値（`pose()` が円筒の姿勢を返したタグでは、`poses()[0]` の平面解のもの） |
| `ambiguous` | bool | 複数枚のときは、別の姿勢の候補（回転が 3° 以上違うもの）が `cov` の 95% の範囲の外にあるのに、再投影誤差では退けられないとき `True`。1 枚に落ちたときは、そのタグの `pose_cov` の印と同じで、再投影誤差でもう 1 つの解を退けられず、その解が範囲の外にあるか、範囲の中でも回転が 3° より大きく違うとき `True`。`cov` はその候補を覆っていない |
| `scale` | float | 合わせたタグの大きさの倍率。1 枚のときは 1.0。1 から 2% 以上離れていたら、`size` や寸法を疑う目安 |

## st.set_gamma

```python
st.set_gamma(kind=None)
```

| 引数 | 型 | 既定 | 意味 |
|---|---|---|---|
| `kind` | None, str または数値 | `None` | `None`（線形）、`"srgb"`、`"rec709"`、または数値 g（0〜1 に正規化した画素値 v を v^g で線形の光に戻す） |

戻り値: なし。設定はモジュール全体に効き、以後の `detect` に使われます。

例外: 上の 3 つ以外の文字列だと `ValueError`。

```python
st.set_gamma("srgb")                              # ガンマのかかった画像のとき
st.set_gamma(None)                                # 元に戻す
```

詳しい説明: [画像の階調 set_gamma](tuning.md#画像の階調-set_gamma)。

## 定数

辞書とタグの形の定数です。読むだけにしてください（書き換えると、読み込み時に作った表と合わなくなります）。

| 名前 | 既定 | 意味 |
|---|---|---|
| `st.CODES` | 32 個の整数のリスト | 辞書。`st.CODES[i]` が ID `i` の 16 ビットの語 |
| `st.M` | `10` | 1 辺のモジュール数（黒枠を含む） |
| `st.N` | `4` | 1 辺のブロック数 |
| `st.NBITS` | `16` | ビット数 |

次の定数は、書き換えると以後の `detect` に効きます。

| 名前 | 既定 | 意味 |
|---|---|---|
| `st.MIN_SCORE` | `(0.77, 0.83)` | 模様全体の相関の下限（訂正 0 ビット、1 ビット以上） |
| `st.DENSE_FROM` | `0.13` | ぼけの標準偏差がモジュールのこの比を超えるとき、模様全体の合わせ込みを使う。`0` で使わない |

`detect` の既定値と見直しの上限、閾値は次のとおりです。意味と使いどころは [調整用の定数](tuning.md#調整用の定数) にあります。

| 名前 | 既定 | 使う引数 |
|---|---|---|
| `st.SMALL_TAGS` | `"auto"` | `small_tags` の既定値 |
| `st.SMALL_MAX` | `4` | `small_tags="auto"` で見直す領域数の上限 |
| `st.SMALL_CROSS` | `10` | 見直す領域の白黒の変わり目の数（暗い塊の外側） |
| `st.SMALL_CROSS_HOLE` | `18` | 同上（穴の輪郭） |
| `st.CURVED` | `True` | `curved` の既定値 |
| `st.TILT_MAX` | `4` | `tilted=True` で見直す塊の数の上限 |
| `st.STEEP_MAX` | `4` | `tilted="steep"` で引き伸ばして読む塊の数の上限 |
| `st.STEEP_LEVELS` | `(0.65,)` | `tilted="steep"` の切り抜きで、しきい値を試す位置（暗い側と明るい側の間の割合） |
| `st.STEEP_MIN_SCORE0` | `0.84` | `tilted="steep"` で足す、訂正ビットのない読みの相関の下限 |
| `st.STEEP_MIN_SCORE2` | `0.92` | `tilted="steep"` で足す、訂正ビットのある読みの相関の下限 |
| `st.STEEP_MIN_ASPECT` | `2.0` | `tilted="steep"` で足す読みの四隅の主軸の比の下限（約 60°） |
| `st.TILT_ASPECT` | `1.8` | 細長いとみなす長辺と短辺の比 |
| `st.TILT_TEX_MAX` | `4` | `tilted=True` の模様からの切り出し位置の上限 |
| `st.TILT_TEX_T` | `9` | その模様の濃さの下限（階調） |
| `st.TILT_TEX_DIM` | `(6, 140)` | 外接の四角の短辺の下限と長辺の上限（作業画像の px） |
| `st.TILT_AUTO_MAX` | `2` | `tilted=None` の模様の見直しの数の上限 |
| `st.TILT_AUTO_LONG` | `80` | その塊の長辺の上限（作業画像の px） |
| `st.DIM_BRIGHT` | `100` | 強い逆光の見直しで、明るい部分とみなす明るさ |
| `st.DIM_BRIGHT_FRAC` | `0.02` | 明るい部分とみなす割合 |
| `st.DIM_DARK` | `(50, 0.5)` | 暗い部分とみなす明るさと割合 |
| `st.DIM_LEVELS` | `(64,)` | 局所平均から除く明るさ（1 つごとに 1 回見直す） |
| `st.DIM_MIN_SCORE` | `0.85` | 返す読みの相関の下限 |
| `st.DIM_MIN_CONTRAST` | `10.0` | 返す読みの白黒の差の下限 |
| `st.FAR_ERASE` | `1.3` | `far_tags=True` で、読めたタグを模様の地図から消す四隅の広げ倍率 |
| `st.FAR_SMALL_MIN` | `20` | 小さい輪郭の点数の下限 |
| `st.FAR_SMALL_MAX` | `2` | 1 フレームで読み直す場所の上限 |
| `st.FAR_SMALL_CROSS` | `6` | 白黒の切り替わりの下限 |
| `st.FAR_FINE_WIN` | `7` | 元の解像度の 2 値化の窓 |
| `st.FAR_FINE_C` | `5` | 2 値化の差 |
| `st.FAR_FINE_SIGMA` | `0.528` | 2 値化の前のぼかしの標準偏差 |
| `st.FAR_FINE_DOTS` | `13` | 残す画素のまわり 7×7 にある暗い画素の数の下限 |
| `st.FAR_FINE_PTS` | `(36, 200)` | 輪郭の点数の範囲（上限は含まない） |
| `st.FAR_FINE_EPS` | `0.05` | 多角形近似の許容差（点数との比） |
| `st.FAR_FINE_MIN` | `(12, 8, 0.8)` | 明暗の下限（余白と枠の差、中の標準偏差、余白のうち枠より明るい割合） |
| `st.FAR_FINE_MAX` | `4` | 1 フレームで読み直す場所の上限 |
| `st.FAR_FINE_THREAD` | `True` | 輪郭の抽出を別スレッドで進めるか（結果は変わらない） |
| `st.FAR_FINE_STRIPS` | `4` | 2 値化を分ける帯の数の上限 |
| `st.FAR_FINE_PAD` | `8` | 帯の上下に足す行数 |
| `st.FAR_FINE_BUSY` | `0.001` | 1 画素あたりの塊の数がこれを超えたら、輪郭をたどる前に塊を消す境目 |
| `st.WORK_MIN` | `640` | `auto_work_size` の下限 |
| `st.WORK_MAX` | `960` | `auto_work_size` の上限 |
| `st.lens.MAX_CANDIDATES` | `8` | `lens=` で読み直す塊の数の上限 |
| `st.lens.STEEP_CROPS` | `3` | `lens=` と `tilted="steep"` で、引き伸ばして読む切り出しの数の上限 |
| `st.lens.STEEP_PLACES` | `1` | その切り出し 1 つの中で、引き伸ばして読む塊の数の上限 |
| `st.lens.MAX_THETA` | `1.4835...`（85°） | レンズモデルが使う、光軸からの角度の上限 [rad] |

## st.lens

`detect(gray, lens=...)` に渡すレンズモデルです。補正していない魚眼や強い広角の画像を、タグの候補ごとの切り出しで読み直します（[lens=](lens.md#上級-魚眼広角レンズを補正せずに使う-lens)）。`st.lens.Fisheye` と `st.lens.Brown` は、どちらも `project`、`unproject`、`undistort` を持ちます。

### st.lens.Fisheye

```python
st.lens.Fisheye(K)
```

等距離射影（r = f·θ）の魚眼です。

| 引数 | 型 | 既定 | 意味 |
|---|---|---|---|
| `K` | (3, 3) の配列 | 必須 | カメラ行列。焦点距離 `K[0, 0]` と主点だけを使う |

例外: `K` が有限な 3×3 で、`K[0, 0]` と `K[1, 1]` が正でないと `ValueError`。

```python
L = st.lens.Fisheye(K)
dets = st.detect(gray, lens=L)
```

### st.lens.Brown

```python
st.lens.Brown(K, dist=None)
```

OpenCV のピンホールと Brown の歪みのモデルです。

| 引数 | 型 | 既定 | 意味 |
|---|---|---|---|
| `K` | (3, 3) の配列 | 必須 | カメラ行列 |
| `dist` | 配列または None | `None` | 歪み係数（`cv2.projectPoints` と同じ形式で 4、5、8、12、14 個）。`None` は歪みなし |

例外: `K` が使えない（`Fisheye` と同じ条件）か、`dist` が 4、5、8、12、14 個の有限な数でないと `ValueError`。

```python
B = st.lens.Brown(K, np.zeros(5))
```

### st.lens.Fisheye.project

```python
st.lens.Fisheye.project(P)
```

```python
st.lens.Brown.project(P)
```

| 引数 | 型 | 既定 | 意味 |
|---|---|---|---|
| `P` | (N, 3) の配列 | 必須 | カメラ座標系の点 |

`Fisheye` と `Brown` で引数は同じです。

戻り値: (N, 2) の画素座標。光軸から `st.lens.MAX_THETA` 以上離れた点は `NaN` です（`Brown` は、カメラの後ろの点も `NaN`）。

```python
uv = L.project(np.array([[0.0, 0.0, 1.0]]))      # 主点
```

### st.lens.Fisheye.unproject

```python
st.lens.Fisheye.unproject(uv)
```

```python
st.lens.Brown.unproject(uv)
```

| 引数 | 型 | 既定 | 意味 |
|---|---|---|---|
| `uv` | (N, 2) の配列 | 必須 | 画素座標 |

`Fisheye` と `Brown` で引数は同じです。

戻り値: (N, 2) の正規化座標 (x/z, y/z)。`Fisheye` は、光軸から `st.lens.MAX_THETA` 以上離れた方向が `NaN` です。

```python
xy = L.unproject(uv)
```

### st.lens.Fisheye.undistort

```python
st.lens.Fisheye.undistort(uv)
```

```python
st.lens.Brown.undistort(uv)
```

| 引数 | 型 | 既定 | 意味 |
|---|---|---|---|
| `uv` | (N, 2) の配列 | 必須 | 画素座標 |

戻り値: (N, 2)。歪みのないカメラ `K` での画素座標で、`cv2.solvePnP(..., K, None)` にそのまま渡せます。`Fisheye` と `Brown` で引数と戻り値は同じです。

```python
d = dets[0]
obj = np.c_[(d.obj_modules - st.M / 2) * (0.10 / st.M), np.zeros(len(d.obj_modules))]
ok, rvec, tvec = cv2.solvePnP(obj, L.undistort(d.saddles), K, None, flags=cv2.SOLVEPNP_IPPE)
```

## saddletag.gen

印刷用のシートの配置と PDF です（`from saddletag import gen`）。マーカーの作り方の [Python](markers.md#python) と、`saddletag gen` コマンドが使います。

### gen.sheet_layout

```python
gen.sheet_layout(ids, size_mm, quiet=1, paper="a4", landscape=False, margin=7.0, gap=2.0)
```

| 引数 | 型 | 既定 | 意味 |
|---|---|---|---|
| `ids` | int のリスト | 必須 | 並べる ID |
| `size_mm` | float | 必須 | 黒枠の外側の一辺 [mm] |
| `quiet` | int | `1` | 白い余白のモジュール数（1 以上） |
| `paper` | str | `"a4"` | 用紙。`"a4"` か `"letter"` |
| `landscape` | bool | `False` | 用紙を横向きにする |
| `margin` | float | `7.0` | 用紙の余白 [mm] |
| `gap` | float | `2.0` | 並べたタグの間の空き [mm] |

戻り値: `Sheet`。単位は mm、原点は用紙の左上です。`s.pages` はページごとの `(ID, x, y)` のリスト（x、y は黒枠の外側の左上）、`s.cols` と `s.rows` は 1 ページの列数と行数です。

例外: `ids` が空、`paper` が不明、`size_mm` が 0 以下、`quiet` が 1 未満、`margin` か `gap` が負、タグが用紙に収まらないとき、`ValueError`。

```python
from saddletag import gen
s = gen.sheet_layout(list(range(10)), size_mm=80)
print(len(s.pages), s.cols, s.rows)               # 3 2 2
```

### gen.sheet_pdf

```python
gen.sheet_pdf(s, cut_lines=False)
```

| 引数 | 型 | 既定 | 意味 |
|---|---|---|---|
| `s` | Sheet | 必須 | `gen.sheet_layout` の戻り値 |
| `cut_lines` | bool | `False` | 切り取り線を描く |

戻り値: ベクターの PDF（`bytes`）。ページごとに 1 ページです。

```python
pdf = gen.sheet_pdf(s, cut_lines=True)
```

### gen.render_sheet

```python
gen.render_sheet(s, px_per_mm=8.0, cut_lines=False)
```

| 引数 | 型 | 既定 | 意味 |
|---|---|---|---|
| `s` | Sheet | 必須 | `gen.sheet_layout` の戻り値 |
| `px_per_mm` | float | `8.0` | 1 mm あたりの画素数 |
| `cut_lines` | bool | `False` | 切り取り線を描く |

戻り値: ページごとの画像（`uint8`、白 255）のリスト。確認用で、文字の字体は PDF と違います。

```python
pages = gen.render_sheet(s, px_per_mm=2.0)
```

## コマンドライン

```sh
saddletag frame.png                                  # 画像中のタグを検出して ID と四隅を表示
saddletag gen 0-9 --size-mm 80 -o sheet.pdf          # 印刷用のシートを作る
```

引数なしでは辞書の概要を表示します。検出は既定の設定（`detect(img)`）です。`uv run saddletag`、`python -m saddletag` でも同じです。`gen` のオプションは [マーカーの作り方](markers.md#コマンドライン) と `saddletag gen -h` にあり、[使い方](usage.md#コマンドライン) にも載せています。

## 対象外

次は公開 API に含めません。`build_dictionary`（辞書を作る内部の関数。`st.CODES` が結果）、`saddletag.gen` の `Sheet`（`gen.sheet_layout` の戻り値で、属性は書式の項に書いたとおり）、`text_width`、`parse_ids`、`label`、`sheet_ops`、`main`（コマンドライン用の内部の関数）、`saddletag.lens` の `check`、`view`、`to_image`、`render_view`、`relook`（`detect(lens=...)` の内部）。名前が `_` で始まるものと、上にない定数も内部用で、予告なく変わります。

`saddletag.render` は、文書の例と評価で合成画像を作るためのレンダラです。[はじめに](getting-started.md) の例のように試すのには使えますが、検出器の API ではなく、引数は変わることがあります。
