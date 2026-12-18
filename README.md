# SaddleTag

ビットそのものをサドル点（チェッカー模様の交点）にした正方形のフィデューシャルマーカーと、その検出器の試作です。Python + OpenCV + numpy だけで動きます。

![合成画像での検出結果](docs/saddletag_detection.png)

合成画像（実機ではありません）に 3 枚のタグを置いた検出結果です。緑が四隅を結ぶ枠、マゼンタがサドル点、ラベルが ID です。矢印は推定した姿勢で、赤がタグの x 軸（右）、緑が y 軸（下）、青がタグの表からカメラ側へ出る法線です（RGB = XYZ の慣例）。`pose()` が返す座標系の z はタグの奥向きなので、法線は -z にあたり、図でも `-z` と書いています。右下は小さくぼけた ID 21 の 4 倍拡大で、全体図ではサドル点が見えないため添えています。再生成は `uv run python scripts/make_readme_figure.py`。

![合成動画での追跡結果](docs/saddletag_tracking.gif)

合成動画（実機ではありません）を `st.Tracker()` で追跡した結果です。60 フレーム、960×540、3 秒でループします。5 枚のタグを置いています。近い 2 枚（0.6〜0.7 m）は面の傾きを 6〜58° の間で往復させ、倒れる向き（手前・奥・左右）も 3 秒で 1 周させています（80° 以上は苦手なので振っていません）。ID 7 は 0.8 m から 2.25 m まで奥行き方向に往復し、遠くなるほど傾きの下限を上げています（最遠で 28〜38°）。ID 3（約 1.65〜1.85 m）と ID 12（約 1.9〜2.1 m）は遠くに置いたままです。最遠のタグは約 30 px まで小さくなります（この動画は画面幅が 960 px で、評価表の画像より焦点距離が短いので、同じ距離でもタグが小さく写ります。2.5 m で約 37 px とする下の記述とは画面の大きさが違います）。推定した回転が真値から 3° を超えてずれるフレームがあれば、生成スクリプトはエラーで止まります。枠・サドル点・ID と、推定した姿勢の矢印（赤が x、緑が y、青がタグの表からカメラ側へ出る法線、RGB = XYZ）は、ノイズ（σ=2）を加えた画像で検出した結果です。背景の表示だけは、容量を抑えるため、ノイズを加える前の画像の階調を粗くしたもの（8 階調刻み）です。全フレームで 5 枚の ID が正しく、全画面の検出は 60 フレーム中 3 回で、残りは前フレームから予測した位置の周辺だけを探しています。再生成は `uv run python scripts/make_readme_video.py`。

> [!IMPORTANT]
> 性能の数値はすべて合成画像での結果です。実機のカメラや印刷物では未検証です。

## 設計

![マーカーの例](docs/saddletag_samples.png)

- 10×10 モジュール。外周 1 モジュールが黒枠、内側が 4×4 ブロック（16 ビット）。
- 各ブロックは 2×2 の小さなチェッカーで、その極性が 1 ビット。全ビットの中心がサブピクセル特徴点（サドル点）になる。
- 辞書は 32 ID、回転を含む最小ハミング距離 5、2 ビットまで訂正。
- サドル点は 2 本の線の交点なので、白飛びやボケで辺が動いても位置がずれにくい。

## 検出の流れ

1. 縮小した作業画像で四角形を検出。復号できなかった小さな四角形らしい領域は、2 倍細かい倍率で見直す。
2. 対角の差分で復号（しきい値不要）、黒枠と余白を確認。
3. フル解像度でサドル点をサブピクセル精緻化。
4. 模様全体と画像の相関で誤復号を除外（ぼけ判定を兼ねる）。
5. ぼけている・小さいタグだけ、既知の模様全体を画像に合わせ込む。ぼけはガウス＋直線ブレとして画像から推定。

## セットアップ

[uv](https://docs.astral.sh/uv/) を使います。

```sh
uv sync                       # 本体 + pytest
uv sync --group bench         # ベンチマーク用の依存（pupil-apriltags, scipy, scikit-image）も入れる
uv run pytest                 # テスト
uv run ruff check .           # リンター（E9, F のみ）
scripts/ci_local.sh           # CI 相当（Python 3.12 / 3.14 のテストと lint・ビルド確認）
uv run saddletag frame.png    # 画像中のタグを検出して ID と四隅を表示
```

## 使い方

```python
import cv2, saddletag as st

cv2.imwrite("tag0.png", st.draw(0))                 # マーカー画像
open("tag0.svg", "w").write(st.svg(0, size_mm=100)) # 印刷用 SVG

gray = cv2.imread("frame.png", cv2.IMREAD_GRAYSCALE)
for d in st.detect(gray):
    rvec, tvec = d.pose(K, dist, size=0.10)         # size = 黒枠外側の一辺 [m]

trk = st.Tracker()                                  # 動画：前フレームの周辺だけを探す
dets = trk.update(gray)
```

- 印刷時は周囲に 1 モジュール以上の白い余白を残す。
- sRGB などガンマのかかった画像では `st.set_gamma("srgb")`。
- `detect(gray, small_tags="off" | "auto" | "thorough")` で小さいタグの見直しを切り替え。
- `st.DENSE_FROM = 0.09` で精度優先（遅くなる）。

## 合成画像での評価（抜粋）

合成画像（1280×720、焦点距離 920 px、タグ 100 mm 角、ガウスノイズ σ=2）での結果です。比較対象は OpenCV 5.0 の ArUco（DICT_6X6_250、サブピクセル補正）と AprilTag 3（tag36h11、pupil-apriltags）。姿勢推定は 3 手法とも同じソルバー（IPPE の後に LM で精密化）ですが、入力の点は ArUco と AprilTag が外枠の 4 隅、SaddleTag が内部のサドル点です。ArUco と AprilTag は、検出した 4 隅の順序を真値に最も近くなるよう選んでから姿勢を求めており、AprilTag は画素中心の取り方のずれ（平均の偏り）も真値から求めて補正しています。どちらも比較対象に有利な条件です。

`benchmarks/eval_survey.py` の「FMAC 方式」の評価は、Laurent と Sandoz の論文 [1] の再現ではありません。カメラパラメータと 6 自由度の走査だけを踏襲しており、レイトレーシング・ピンぼけ・回折は再現していません。

### 並進誤差（単位 mm、小さいほど良い）

- 値: 推定したタグ中心の位置（カメラ座標の 3 次元ベクトル）と真の位置の距離（ユークリッド距離）。検出に成功したフレームだけの中央値。
- 背景: 背景画像は 1 種類（乱数シード 1）。検出率は背景の模様で変わります（下の「既知の弱点」を参照）。
- 試行数: 各条件 60 フレーム（フレームごとにタグの傾き 0〜50° の一様乱数、タグの向き、ID、画面内の位置を変える）。
- 共通の条件: ぼけ σ=0.7 px、ゲイン 1.0（下表で別の値を指定した行を除く）。
- 丸め: 1 未満は小数 2 桁、1 以上は有効数字 2 桁。
- 出典: `benchmarks/bench.py`（乱数シード 1）→ `benchmarks/results/results.json`（`distance`、`blur`、`gain`）、直線ブレだけ `benchmarks/eval_survey.py robust`（乱数シード 21）→ `benchmarks/results/results_robust.json`（`motion_px`）。

| 条件 | SaddleTag | AprilTag 3 | ArUco |
|---|---|---|---|
| 距離 0.75 m | 0.07 | 0.10 | 1.6 |
| 距離 2.5 m | 0.74 | 1.8 | 31 |
| ガウスぼけ σ=3 px（距離 0.75 m） | 0.07 | 0.30 | 8.5 |
| 直線ブレ 12 px（距離 0.75 m） | 0.34 | 0.66 | 17 |
| 白飛び ゲイン 1.7 倍（距離 0.75 m、ぼけ σ=1.0 px） | 0.14 | 6.4 | 8.8 |

- 距離: カメラからタグ中心までの奥行き（カメラ座標の z）。
- ガウスぼけ σ: 画像に掛けたガウスぼけの標準偏差（単位 px）。
- 直線ブレ: ブレの長さ 12 px（向きはフレームごとにランダム）。ぼけ σ=0.7 px の上にさらに掛けています。ここでの試行は 60 フレームで、SaddleTag は 59 フレーム、ArUco は 48 フレーム（検出率 80%）でしか検出できず、中央値はそのフレームだけの値です。AprilTag は全フレームで検出できました。この行だけ別のスクリプトで、乱数シードと画面内の位置の範囲がほかの行と違うため、ほかの行と数値をそのまま比べられません。
- 白飛び: 画素値を 1.7 倍して 255 で飽和させた画像（白 215 は飽和し、背景も明るくなる）。
- 白飛びの注記（合成画像）: 白飛びし、しかもぼけがタグの見かけの大きさに比べて弱いと、全体合わせ込みがタグを少し大きめに合わせ、距離を手前に見積もります。距離 1 m 以内、ゲイン 1.2 倍以上で、このときの並進誤差の中央値は最大 0.45 mm でした（評価表とは乱数列が別の測定です）。回転誤差は変わりません（0.75 m で確認）。`DENSE_FROM = 0` で交点だけを使うと、この条件では 0.02〜0.18 mm に下がります。ただし、ぼけがタグの見かけの大きさに比べて強いときや、1 m より遠いときは逆に悪くなります。両者を切り替える規則も見つからなかったため、既定は変えていません（#12）。`LINEARIZE`（ガンマ補正）を使うときは未測定です。

### 検出率（単位 %、大きいほど良い）

- 値: タグの ID が正しく検出できたフレームの割合（60 フレーム中）。
- 条件: 距離 0.75 m、タグの傾き 0〜50°。タグ内側（黒枠より内側）に灰色の長方形を重ね、タグ面積の 20% を隠した。長方形の縦横比、位置、灰色の濃さ（60〜199）はフレームごとにランダム。
- 出典: `benchmarks/bench_occlusion.py`（乱数シード 11）→ `benchmarks/results/results_occlusion.json`（`interior`、`frac` 0.2）。

| 条件 | SaddleTag | AprilTag 3 | ArUco |
|---|---|---|---|
| 内側を 20% 遮蔽 | 100 | 2 | 8 |

### 処理時間（単位 ms、小さいほど良い、参考値）

- 値: 1 フレームの検出にかかった時間（姿勢推定は含まない）。フレームごとに 7 回測った最小値の、10 フレームの中央値。
- 条件: 単一スレッド、タグ 1 枚（ID 5）、距離 0.5〜0.9 m、傾き 0〜45°。SaddleTag は既定の設定（作業画像 640 px）、AprilTag は `quad_decimate=2.0`。
- 出典: `benchmarks/bench_speed.py`（乱数シード 8）→ `benchmarks/results/results_speed.json`。
- 測定環境: JSON には記録がありません（未確認）。絶対値は環境で変わるため、手法どうしの大小関係の目安として見てください。

| 画像 | SaddleTag | AprilTag 3 | ArUco |
|---|---|---|---|
| 1280×720 鮮明 | 4.0 | 14.1 | 14.5 |
| 1280×720 直線ブレ 12 px | 18.4 | 12.4 | 14.3 |

全結果は `benchmarks/results/` にあります。

### 難しい条件での検出例

![難しい条件での検出例](docs/saddletag_hard_cases.png)

各条件でシードを固定して 20 枚ずつ生成し、その 1 枚目を載せています（検出できた画像を選んではいません）。左下の数字は 20 枚のうち ID と四隅が正しかった枚数です。各タイルはタグのまわりを切り出して拡大したものなので、2.5 m のタグも大きく見えます。合成画像であり、実機では未検証です。他手法との比較は上の表を見てください。再生成は `uv run python scripts/make_hard_cases_figure.py`。

2.5 m（タグ約 37 px）は 20 枚中 13 枚です。背景に四角形に似た模様が多いと、既定の設定（`small_tags="auto"`）では小さいタグを取りこぼします。同じ 20 枚は `small_tags="thorough"` で 20 枚検出できます。評価表の 2.5 m は別の背景 1 枚での結果で、検出率は 100% でした。

ここにない条件は苦手です。枠が欠ける遮蔽（辺を 10% 隠すと 2%）、24 px の直線ブレ（48%）、80° の傾き（50%）。「既知の弱点」を参照してください。

## 既知の弱点

- 枠が欠ける遮蔽に弱い（辺を 10% 隠すとほぼ検出できない）。
- 極端な低コントラスト（明るさ 0.06 倍）は暗い画像（輝度の上位 0.5% が 25 未満、`st.DIM_BELOW`）に限り輝度幅に応じて閾値を縮めて検出できる（60 枚中 60 枚）が、姿勢の回転誤差は AprilTag より大きい（中央値 0.48° 対 0.33°）。
- 小さいタグは、背景の模様が多いと既定の設定で取りこぼす（2.5 m・タグ約 37 px で、背景により 78〜99%。ほかの距離は未測定）。`small_tags="thorough"` か `work_size=1280` で改善するが遅くなる（[#32](https://github.com/atinfinity/saddletag/issues/32)）。
- ブレた画像の処理は遅い。
- ID は 32 個だけ。
- 実機未検証。レンズ歪みは姿勢推定でのみ考慮。
- Python 実装。C++ への移植は未着手。

## ファイル

| パス | 内容 |
|---|---|
| `src/saddletag/__init__.py` | マーカー生成、辞書、検出器、追跡 |
| `src/saddletag/render.py` | 合成画像レンダラ（`from saddletag import render`） |
| `src/saddletag/__main__.py` | コマンドライン（`saddletag` / `python -m saddletag`） |
| `scripts/make_readme_figure.py` | README の検出結果図を生成 |
| `scripts/make_hard_cases_figure.py` | 難しい条件での検出例の図を生成（`docs/saddletag_hard_cases.png`） |
| `scripts/make_readme_video.py` | README の追跡 GIF を生成（`docs/saddletag_tracking.gif`） |
| `tests/` | スモークテスト、図・動画スクリプトのテスト |
| `benchmarks/bench.py` | 距離・ぼけ・白飛び・傾きのベンチマーク |
| `benchmarks/bench_occlusion.py` | 遮蔽 |
| `benchmarks/bench_speed.py`, `benchmarks/bench_track.py` | 速度、追跡モード |
| `benchmarks/eval_survey.py` | 既存の比較研究の手順に合わせた評価（FMAC 方式の 6 自由度精度、誤検出、モーションブラー・影・低照度） |
| `benchmarks/results/` | ベンチマーク結果（JSON） |
| `docs/prior_art.md` | 先行研究の調査（近い設計、見つからなかった点、調べきれていない範囲） |
| `docs/` | サンプル画像、印刷用 SVG |

ベンチマークは `uv sync --group bench` の後、`benchmarks/` から実行します（例：`cd benchmarks && uv run python bench.py`、`uv run python eval_survey.py robust`）。結果は `benchmarks/results/` に書き出されます。

## 参考文献

1. Guillaume J. Laurent, Patrick Sandoz. "FMAC: a Fair Fiducial Marker Accuracy Comparison Software." arXiv:2601.07723 [cs.CV], 2026. https://arxiv.org/abs/2601.07723 （doi:[10.48550/arXiv.2601.07723](https://doi.org/10.48550/arXiv.2601.07723)）

## ライセンス

[Apache License 2.0](LICENSE)
