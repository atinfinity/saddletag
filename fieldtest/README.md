# フィールドテストの道具

実機の撮影（#2・#5）で使う道具です。SaddleTag・AprilTag（tag36h11）・ArUco（DICT_6X6_250）を並べたシートを作り、カメラで撮って保存し、保存したフレームを集計します。辞書と検出器の設定はベンチマーク（`benchmarks/bench.py`）と同じです。

| ファイル | 役割 |
|---|---|
| `sheet.py` | 3 方式を並べたシート（印刷用 PDF、タブレット表示用 PNG、並びを書いた JSON） |
| `capture.py` | カメラの画像に 3 方式の検出を重ねて表示し、静止画・連続保存・動画を記録する |
| `score.py` | 保存したフレームから、方式ごとの検出率、静止時のばらつき、ブレの大きさごとの検出率を出す |
| `common.py` | 上の 3 つが共有する部分（検出器、入力の読み込み、校正ファイル、姿勢） |

コマンドはリポジトリの直下で実行します。AprilTag 3 の検出には `pupil_apriltags` が要るので、`uv sync --group bench` をしてから `uv run --group bench ...` で動かします。入れていないときは AprilTag を飛ばして、残りの 2 方式で動きます（`--no-apriltag` で明示的に外すこともできます）。

カメラの校正は #89 の `fieldtest/calibrate.py` で行い、その校正ファイル（JSON）を `--calib` で渡します。撮影の手順は `docs/dev/field-test.md`（#89）にあります。

## 1. シートを作る

```sh
uv run python fieldtest/sheet.py -o fieldtest/out/sheet
```

`sheet.pdf`、`sheet.png`、`sheet.json` ができます。既定は A4 横、黒枠の外側の一辺 40 mm、各方式 4 枚（ID 0〜3）で、上から SaddleTag、AprilTag、ArUco の行です。

- 3 方式とも、黒枠の外側の一辺を同じ長さにそろえています。モジュール数が違うので、1 モジュールの大きさは SaddleTag が一辺の 1/10、AprilTag と ArUco が 1/8 です。
- 周りの白い余白（quiet zone）は AprilTag・ArUco の 1 モジュール分（既定で 5 mm）です。SaddleTag の 1 モジュールより広いので、どの方式にも足ります。`--quiet 2` で 2 モジュール分に広げられます。
- 各タグの下に、方式・ID・実寸（例: `AprilTag 36h11  ID 2  40 mm`）を書いています。文字は余白の外に置き、余白にはかかりません。
- 下に 50 mm の目盛りと説明の文字があります（説明の文字は、タブレットの縦向きなどでページの幅に収まらないときは短くします）。印刷は「実際のサイズ」（拡大縮小なし）で行い、黒枠を定規で測ってください。

主なオプション:

| オプション | 意味 |
|---|---|
| `--size-mm 40` | 黒枠の外側の一辺 (mm) |
| `--per-system 4` | 方式ごとの枚数 |
| `--paper a4` / `--portrait` | 用紙と向き（既定は横） |
| `--page-mm W H` | 用紙の大きさを mm で指定する（タブレットの画面に合わせるとき） |
| `--px-per-mm 8` | PNG の解像度 |

タブレットに表示するときは、画面の大きさに近い `--page-mm` で作った PNG を全画面で表示し、表示された黒枠の一辺を測ります。測った値は `score.py --measured-mm` に渡します（PDF を印刷して寸法がずれたときも同じです）。

`sheet.json` には、各タグの方式・ID・中心の位置（mm）が入っています。`score.py` はこれを使って、写るはずのタグと、タグ同士の位置関係を知ります。`--layout` を省くと、既定のシート（オプションなしで作ったもの）とみなします。

## 2. 撮る

```sh
uv run --group bench python fieldtest/capture.py --camera 0 --calib calib.json --size-mm 40
```

カメラの画像に、3 方式の検出（緑が SaddleTag、青が AprilTag、オレンジが ArUco）を重ねて表示します。`--calib` と `--size-mm` を渡すと、各タグにカメラからの距離（z、mm）も出ます。カメラは、`--calib` を渡すと校正したときの解像度で、渡さないと 1280×720 で開きます（`--width`・`--height` で変えられます）。

| キー | 動作 |
|---|---|
| `s` | 今のフレームを保存する |
| `r` | 全フレームの連続保存を始める・止める |
| `v` | 動画の記録を始める・止める |
| スペース | 一時停止 |
| `q` / Esc | 終了 |

保存先は `--out`（既定は `fieldtest/captures/<日時>/`）です。既にあるフォルダを指定すると、前回の続きの番号から保存します（前回のファイルは上書きしません）。

- 静止画: `frames/00000.png` と、1 枚につき 1 行の `frames.jsonl`。各行に時刻 `t`（秒）、露光時間 `exposure` と `gain`（カメラが返す値。取れないときは `null`）、検出結果（方式、ID、四隅、中心、`--calib` があれば姿勢）が入ります。
- 動画: `video_000.mp4`（mp4 が書けない環境では `.avi`）と、フレームごとの時刻と露光時間を書いた `video_000.jsonl`。

露光時間の値と単位は OpenCV のバックエンド次第です（macOS の AVFoundation では取れないことが多く、そのときは `null` になります）。

`--tilted` を付けると、SaddleTag を `detect(tilted=True)` で動かします（70° 前後以上に傾いたタグを拾いやすくなり、1 枚あたり約 +1.7 ms）。`score.py` にも同じ `--tilted` があります。

保存するのはカメラの生のフレームです。`--calib` があると、検出の前に画像の歪みを補正します（`saddletag.detect` は歪みを補正した画像を前提にしています）。生のフレームのまま検出したいときは `--raw` を付けます。SaddleTag には `set_gamma("srgb")` をかけています（`--gamma none` で外せます）。

カメラがなくても、画像フォルダや動画ファイルを入力にできます。`--headless` では画面を出さずに全フレームを一度だけ処理し、`--save all` で全フレームを保存します。

```sh
uv run python fieldtest/capture.py --input shots/ --headless --save all --out fieldtest/captures/test
uv run python fieldtest/capture.py --input clip.mp4
```

## 3. 集計する

```sh
# 静止（カメラもシートも動かさずに撮ったもの）
uv run --group bench python fieldtest/score.py fieldtest/captures/static_1m --kind static --calib calib.json
# 手ブレの動画
uv run --group bench python fieldtest/score.py shake.mp4 --kind shake --out results/shake
```

入力は `capture.py` の保存先フォルダ、画像フォルダ、動画ファイルのどれでもよく、複数渡すと 1 つずつ集計します。結果は Markdown の表として画面に出し、`--out PREFIX` を付けると `PREFIX.md` と `PREFIX.json` にも書きます。JSON にはタグごとの値とフレームごとの値も入ります。

どのフレームにもシート全体が写っている前提です。SaddleTag は、同じフレームを `set_gamma("srgb")` ありで 1 回（表の「SaddleTag」）、なしで 1 回（「SaddleTag (linear)」）検出して並べます。

出す値:

- 検出率: 検出したシート上のタグの数 ÷（その方式のタグの数 × フレーム数）。「誤 ID」はシートにない ID の検出の数です。
- 相対位置誤差: あるタグについて、ほかの検出できたタグ（3 方式すべて）の中心から画像とシートの間の射影変換を求め、そのタグの中心をシートに写して、本来の位置との距離（mm）を出します。校正がなくても出せます。ほかのタグが 4 枚以上写っているフレームだけで計算します。方式ごとに中心の取り方が少しずつ違う（ArUco の四隅には半画素ほどの偏りがある）ので、ぶれがなくても 0.1〜0.5 mm ほどの値になります。
- 静止区間のばらつき（`--kind static`）: タグごとに、中心（px）の標準偏差と、`--calib` があれば位置（mm）と角度（度）の標準偏差を出し、表にはタグの中央値を載せます。位置は x・y・z の分散の和の平方根で、JSON には軸ごとの値（`pos_mm_std_xyz`、カメラ座標）もあります。角度は平均の回転からの回転角の二乗平均平方根です。
- ブレの大きさごとの検出率（`--kind shake`）: フレームのブレの大きさを、画像の勾配の強さ（Sobel の二乗の平均）から「ブレ倍率」として出し、1〜1.5、1.5〜2.5、2.5〜4、4 以上に分けて検出率と相対位置誤差の中央値を出します。ブレ倍率は、その入力のなかで最も鋭いフレーム群（勾配の強さの 90 パーセンタイル）と比べて、縁がおよそ何倍の幅にぼけているかを表します（縁の幅が s のとき勾配の強さはおよそ 1/s に比例するため）。同じ入力のなかでの比較にだけ使える値で、画素数の絶対値ではありません。

主なオプション:

| オプション | 意味 |
|---|---|
| `--kind any/static/shake` | 入力の種類（既定 `any` は検出率と相対位置誤差だけ） |
| `--layout sheet.json` | シートの並び（`sheet.py` の出力） |
| `--calib calib.json` | 校正ファイル。歪みの補正と、位置・角度に使う |
| `--measured-mm 39.6` | 測った黒枠の一辺 (mm)。シートの寸法をこの比で直す |
| `--raw` | `--calib` があっても、歪みを補正せずに検出する |
| `--every 2` | N フレームに 1 枚だけ使う |
| `--no-apriltag` | AprilTag を外す |

## テスト

`tests/test_fieldtest_*.py` が、シートを描いて射影変換で写した合成の画像列（静止、既知のずらし、ぼけ、ノイズ、レンズ歪み）で、検出率とばらつきが期待どおりになるかを確かめます。AprilTag を使う部分は `pupil_apriltags` がないときは飛ばします。

```sh
uv run pytest tests/test_fieldtest_sheet.py tests/test_fieldtest_capture.py tests/test_fieldtest_score.py
```
