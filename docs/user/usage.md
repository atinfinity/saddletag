# 使い方

`import saddletag as st` で使える関数・クラスの基本をまとめます。詳しい説明は [テーマごとのページ](#どこに何があるか) に分けています。手順を追って動かしたいときは [はじめに](getting-started.md) を見てください。引数の型、既定値、戻り値、例外だけを引きたいときは [API リファレンス](api.md) があります。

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

## どこに何があるか

| 知りたいこと | ページ |
|---|---|
| レンズの歪みの補正、魚眼・広角（`lens=`） | [レンズの歪みと魚眼](lens.md) |
| `detect` の引数ごとの働き、費用、使いどころ | [検出の引数](detect-options.md) |
| 姿勢（`pose`、`poses`）、誤差の見積もり（`pose_cov`）、複数のタグの配置（`Layout`） | [姿勢と配置](pose.md) |
| 動画での追跡（`Tracker`） | [動画 Tracker](tracker.md) |
| 画像の階調（`set_gamma`）、調整用の定数 | [階調と調整用の定数](tuning.md) |

`detect` は、レンズの歪みを補正した画像（直線がまっすぐに写る画像）を前提にしています。歪みの小さいカメラ以外では、先に [補正](lens.md#入力は歪みを補正した画像) してください。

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
st.detect(gray, work_size=None, refine=True, small_tags=None, occluded=None, lens=None, tilted=None, strong_blur=None, backlight=None, far_tags=None, curved=None)
```

`gray` は 8 ビットのグレースケール画像（2 次元の `uint8` 配列）です。戻り値は `Detection` のリストです。

| 引数 | 既定 | 意味 |
|---|---|---|
| `work_size` | `None`（= 自動） | 四角形を探す作業画像の長辺（px）。画像がこれより大きければ縮小し、小さければ最大 2 倍まで拡大する。大きくすると小さいタグを拾いやすくなるが遅くなる。`None` なら `st.auto_work_size(h, w)` が画像の大きさから決める（[work_size の自動](detect-options.md#work_size-の自動)） |
| `refine` | `True` | フル解像度でのサドル点の精緻化、模様全体の相関の検査、合わせ込みを行う。`False` では四角形から求めた位置をそのまま返し、相関の検査もしない（`score` などは `None`） |
| `small_tags` | `None`（= `st.SMALL_TAGS`、既定 `"auto"`） | 作業画像で復号できなかった小さな四角形らしい領域を、2 倍細かい倍率の切り出しで見直すか。`"off"`、`"auto"`、`"thorough"` のどれか |
| `occluded` | `None`（= 自動） | 指や物が黒枠の一部にかかって輪郭が欠けたタグも探す。`None` は、検出が 1 つもなかったフレームだけ立て直す。`True` は毎フレーム、`False` は立て直さない（[自動の見直し](detect-options.md#自動の見直し)、[occluded](detect-options.md#occluded)） |
| `tilted` | `None`（= 自動） | 70° 前後以上に大きく傾いた細長いタグを探す。`None` は、検出が 1 つもなかったフレームだけ軽く見直す（`far_tags=True` なら、検出があっても見直す）。`True` は毎フレーム広く探し、`False` は見直さない。`"steep"` は `True` に加えて 80° 前後の細いタグを引き伸ばして読む（[tilted](detect-options.md#tilted)） |
| `strong_blur` | `None`（= 自動） | 強い直線ブレ（24 px 前後）のタグも探す。`None` も `True` も、検出が 1 つもなかったフレームだけ見直す。`False` は見直さない（[自動の見直し](detect-options.md#自動の見直し)、[strong_blur](detect-options.md#strong_blur)） |
| `backlight` | `None`（= 自動） | 窓や照明を背にして暗く写った紙のタグも探す。見直すのは、画面の 2% 以上が飽和した画像と、大半が暗くて明るい窓がある画像だけ（#216）。`None` は、そのうち検出が 1 つもなかったフレームだけ、`True` は検出があっても見直す（約 2.5 倍遅くなる）。`False` は見直さない（[自動の見直し](detect-options.md#自動の見直し)、[backlight](detect-options.md#backlight)） |
| `far_tags` | `None`（= 自動） | 遠くの小さいタグも探す。`None` は、検出が 1 つもなかったフレームだけ、元の解像度で小さい四角形を探す。`True` は、近くの大きいタグが読めたフレームでも探す（タグ 1 枚のフレームの時間が約 1.6 倍になる）。`False` は探さない（[自動の見直し](detect-options.md#自動の見直し)、[far_tags](detect-options.md#far_tags)） |
| `curved` | `None`（= `st.CURVED`、既定 `True`） | 曲がった紙のタグを読み直し、四隅を縁から測る。`False` は両方とも止める。`refine=False` では働かない（[curved](detect-options.md#curved)） |
| `lens` | `None` | 補正していない魚眼・広角画像を読むためのレンズモデル（上級。[lens=](lens.md#上級-魚眼広角レンズを補正せずに使う-lens) を参照） |

## 戻り値 Detection

| フィールド | 内容 |
|---|---|
| `id` | ID（0〜31） |
| `corners` | 黒枠の外側の四隅の画素座標（4×2）。タグ自身の向きで左上、右上、右下、左下の順。紙の曲がりを測れたときは縁から測った位置で、`H` の写像とは一致しない（[curved](detect-options.md#curved)） |
| `saddles` | 精緻化したサドル点の画素座標（n×2） |
| `obj_modules` | `saddles` に対応するモジュール座標（n×2、x 右、y 下、原点は黒枠の外側の左上）。精緻化で外れ値として除いた点は含まない |
| `H` | モジュール座標 → 画素座標のホモグラフィ（3×3） |
| `hamming` | 16 ビットのうち辞書の語と違ったビット数。ふだんは 0〜2、読めないブロック（消失）を補ったときは 3〜4 |
| `score` | 模様全体と画像の相関（`refine=False` のときなどは `None`） |
| `blur` | 推定したぼけ `(sigma, length, theta)`（画素単位。`length` と `theta` は直線ブレの長さと向き）。`refine=False` などでは `None` のことがある。合わせ込みの結果を使わなかったときも値は残る |
| `iso` | 等方的なぼけのモデルでの相関（ぼけを推定したときだけ。ほかは `None`） |
| `fit` | 合わせ込みの相関。合わせ込みの結果を使わなかったとき（合わせ込みまで進まない鮮明な画像や、相関が 0.85 未満で、周りが暗いブレの救済（#256）にも当たらない画像）は `None`。救済で採った検出では 0.5〜0.85 の値 |

![Detection の主なフィールド: corners、saddles、H で写したモジュールの格子](../img/detection_fields.png)

合成画像（ID 5）の検出 1 件を描いたものです。黄色が `corners`（番号は格納順）、マゼンタが `saddles`、薄い緑が `H` でモジュール座標の格子を画素へ写した線です。水色の丸は `saddles[0]` で、対応する `obj_modules[0]` は (2, 2) です。赤と緑の矢印はモジュール座標の x と y の向きです。右の欄は、同じ検出の各フィールドの値です。

- 画素座標は、整数が画素の中心です。
- 灰色の物で隠れて差分値がほぼ 0 になったブロックは「読めない」ブロック（消失）として数え、読めない数 e と読めるのに違う数 t が 2t + e < 5 のときだけ採用します（読めない 3〜4 個を辞書で補うと、`Detection.hamming` は 3〜4 になる）。
- 強くブレたタグを型紙との相関で読み直した検出は、`hamming` が 0 になります（辞書の語との差ではなく、型紙との相関で ID を決めたため）。この検出は精度が低めです（[既知の弱点](limitations.md)）。
- 曲がった紙として読み直した検出（[curved](detect-options.md#curved)）では、`saddles` は曲面の合わせから求めた位置、`H` はそれへの最小二乗のホモグラフィ、`score` は模様との相関、`blur`・`iso`・`fit` は `None`、`hamming` は 0 です。
- `lens=...` の切り出しで読み直した検出では、`saddles` と `corners` は元の画素へ戻した座標、`H` は `obj_modules` から戻したサドル点への最小二乗のホモグラフィ（歪むレンズでは近似）、`blur`、`score`、`iso`、`fit` は切り出しでの値です。

姿勢の求め方は [姿勢と配置](pose.md) にあります。

## コマンドライン

```sh
uv run saddletag frame.png    # 画像中のタグを検出して ID と四隅を表示
python -m saddletag frame.png # 同じ
uv run saddletag gen 0-9 --size-mm 80 -o sheet.pdf   # マーカーを作る（印刷用のシート）
```

引数なしでは辞書の概要だけを表示します。検出は既定の設定（`detect(img)`）です。最初の引数が `gen` のときだけマーカーを作ります（オプションは [マーカーの作り方](markers.md#コマンドライン)、`uv run saddletag gen -h`）。
