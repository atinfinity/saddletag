# アーキテクチャ

コードの置き場所、公開 API と内部の境界、データの流れ、主要な定数をまとめます。各段階の中身は [アルゴリズム](algorithm.md) にあります。

## モジュール構成

パッケージは `src/saddletag/` の 5 ファイルで、依存は numpy と OpenCV だけです。

| ファイル | 役割 |
|---|---|
| `src/saddletag/__init__.py` | マーカー生成、辞書、検出器、合わせ込み、追跡。公開 API のほとんどがここにある |
| `src/saddletag/_curved.py` | 曲がった紙（#214）の幾何: 枠を曲面として読み直す `read_sheet` と、四隅を縁から測る `corners`。`numpy` と `cv2` だけを使い、復号（ID と門）は `__init__.py` にある |
| `src/saddletag/lens.py` | `detect(..., lens=)` 用のレンズモデル（`Brown`、`Fisheye`）と、仮想ピンホールカメラでの読み直し（`relook`） |
| `src/saddletag/render.py` | 合成画像レンダラ（`from saddletag import render`）。テスト、図、ベンチマークが使う |
| `src/saddletag/gen.py` | マーカーのファイルの生成（`saddletag gen`）: ID の指定の解釈、印刷用シートの配置と PDF の書き出し、確認用の画像化。検出は使わない |
| `src/saddletag/__main__.py` | コマンドライン（`saddletag` / `python -m saddletag`）。最初の引数が `gen` なら `gen.main` に渡す |

`__init__.py` の中は、次の順に並んでいます。

1. 定数と辞書（`_rot`、`build_dictionary`、`_build_lut`、`_decode`）
2. 生成（`module_matrix`、`draw`、`svg`、`saddle_points`、`object_points`）
3. 検出（`Detection`、`_fit_quad`、`_shift`、`_contrast_scale`、`_blurdec_tables`、`_blurdec`、`_kernel_check`、`_rescue_quad`、`detect`、`_second_pass`）
4. 精緻化と合わせ込み（`_subpix`、`set_gamma`、`_geom`、`_measure`、`_template`、`_line_blur`、`_Model`、`_ic_align`、`_dense`、`_homography`、`_fit`、`_saddle_fit`、`_refine`）
5. 追跡（`_dedupe`、`_vote_step`、`_rs_velocity`、`_rs_corrected`、`Tracker`）

最後に `importlib.import_module(".lens", __name__)` で `lens` を読み込み、`import saddletag as st` だけで `st.lens.Fisheye` が使えるようにしています（`detect` に `lens` という引数があるため、名前 `lens` を `__init__.py` の中では束縛しません）。`lens.py` は `detect` を呼ぶため、関数の中で `import saddletag as st` しています（循環 import を避ける）。

### リポジトリのファイル

| パス | 内容 |
|---|---|
| `src/saddletag/__init__.py` | マーカー生成、辞書、検出器、追跡 |
| `src/saddletag/lens.py` | レンズモデルと、歪みを取った切り出しでの読み直し |
| `src/saddletag/render.py` | 合成画像レンダラ（`from saddletag import render`） |
| `src/saddletag/gen.py` | マーカーのファイル（SVG、PNG、印刷用シートの PDF）の生成 |
| `src/saddletag/__main__.py` | コマンドライン（`saddletag` / `python -m saddletag`） |
| `docs/user/api.md` | 公開 API のリファレンス。`tests/test_api_reference.py` が、名前、引数の順番と既定値、例の実行をコードと突き合わせる |
| `scripts/make_readme_figure.py` | README の検出結果図を生成 |
| `scripts/make_hard_cases_figure.py` | 難しい条件での検出例の図を生成（`docs/saddletag_hard_cases.png`） |
| `scripts/make_fisheye_figure.py` | 魚眼カメラでの検出例の図を生成（`docs/saddletag_fisheye.png`） |
| `scripts/make_marker_figures.py` | マーカーの各部分の図と印刷用シートの見本を生成（`docs/img/marker_*.png`） |
| `scripts/make_readme_video.py` | README の追跡 GIF を生成（`docs/saddletag_tracking.gif`） |
| `scripts/ci.sh`, `scripts/ci_local.sh` | CI の本体と、手元で CI 相当を回すスクリプト |
| `tests/` | スモークテスト、図・動画スクリプトのテスト |
| `benchmarks/bench.py` | 距離・ぼけ・白飛び・傾きのベンチマーク |
| `benchmarks/bench_occlusion.py` | 遮蔽 |
| `benchmarks/bench_distortion.py`, `benchmarks/synth_distort.py` | レンズ歪み（光線追跡で作る合成画像）と、そのレンダラ |
| `benchmarks/bench_shake_fakes.py` | ブレた偽物の誤検出を数えるベンチ（曲線のブレ、`results_shake_fakes.json`） |
| `benchmarks/bench_shake.py`, `benchmarks/synth_shake.py` | 曲線・不均一な手ブレ（PSF の畳み込み）と、PSF の生成 |
| `benchmarks/synth_common.py` | 上の 2 つのベンチが共有する検出と採点 |
| `benchmarks/bench_speed.py`, `benchmarks/bench_track.py` | 速度、追跡モード |
| `benchmarks/eval_survey.py` | 既存の比較研究の手順に合わせた評価（FMAC 方式の 6 自由度精度、誤検出、モーションブラー・影・低照度） |
| `benchmarks/eval_defocus.py` | 円盤状のピンぼけ（絞りの形のぼけ）での検出率と別の ID の測定（#113） |
| `benchmarks/eval_mirror.py` | 鏡に映ったタグ（左右反転した画像）を別の ID として読む数と、反転しない画像の検出数の測定（#207） |
| `benchmarks/eval_backlight.py` | 紙のタグを窓や照明を背にして撮る（逆光）合成画像での検出率・別の ID・誤検出の測定（#162。SaddleTag は見直しなし、既定、`backlight=True` の 3 列、#165、#216） |
| `benchmarks/eval_auto_look.py`, `benchmarks/speed_auto_look.py` | 何も見つからなかったフレームの自動の見直しの検出率・余分な検出と、時間の測定（#212） |
| `benchmarks/eval_uneven.py` | 画面に出したタグの大きな傾き、コントラストの低下、映り込みでの検出率（#109） |
| `benchmarks/fetch_commons_cc0.py`, `benchmarks/eval_indoor_fp.py` | 屋内写真（Wikimedia Commons の CC0）の取得と、その誤検出と候補の分布の測定 |
| `benchmarks/make_results_table.py`, `benchmarks/make_bg_table.py` | 評価の表を結果の JSON から出す |
| `benchmarks/env_info.py` | 結果の JSON に書く実行環境の記録 |
| `benchmarks/results/` | ベンチマーク結果（JSON） |
| `docs/` | サンプル画像、印刷用 SVG、ドキュメント（`docs/user/`、`docs/dev/`） |
| `docs/dev/prior_art.md` | 関連研究の調査（近い設計、見つからなかった点、調べきれていない範囲） |

## 公開 API と内部の境界

名前が `_` で始まらないものが公開 API です。`_` で始まる関数・定数（`_decode`、`_refine`、`_dense`、`_Model`、`_BLURDEC_MARGIN` など）は内部用で、引数や戻り値を予告なく変えることがあります。`detect` の `_k` 引数も内部用です（小さいタグの見直しで、元の画像の暗さの係数を渡す）。

| 種類 | 名前 |
|---|---|
| 生成 | `draw`、`svg`、`module_matrix`、`saddle_points`、`object_points`、`build_dictionary`、`CODES` |
| 検出 | `detect`、`Detection`（`pose`、`poses`） |
| 追跡 | `Tracker`（`update(gray, dt)`、`pose`、`full_frames`。`rolling_shutter` で `pose` を行ごとの読み出し時刻のずれについて補正する。`_rs_velocity`、`_rs_corrected`、#223） |
| 設定 | `set_gamma` と、大文字の調整用の定数（下の表） |
| レンズ | `lens.Fisheye`、`lens.Brown`（`project`、`unproject`、`undistort`）、`lens.check`、`lens.relook`、`lens.view`、`lens.to_image`、`lens.render_view` |
| 合成 | `render.background`、`render.pose_from`、`render.render` |

使い方は [使い方](../user/usage.md) にあります。

## データの流れ

```mermaid
flowchart TD
    A["gray（8 ビット）"] --> B["作業画像に縮小<br/>work_size"]
    B --> C["適応しきい値・輪郭"]
    C --> D["四角形<br/>_fit_quad / _rescue_quad"]
    C --> S["小さい塊"]
    D --> E["H で 12×12 モジュールを標本化"]
    E --> F["差分の復号 _decode<br/>黒枠・余白の検査"]
    F -->|枠の検査に落ちた| BD["型紙での読み直し _blurdec"]
    F --> R["_refine"]
    BD --> R
    R --> SF["サドル点 _saddle_fit"]
    R --> DN["模様全体 _dense<br/>score・ぼけ・合わせ込み"]
    SF --> DN
    DN --> G["score の下限 MIN_SCORE"]
    G --> OUT["Detection のリスト"]
    S --> SP["_second_pass<br/>切り出しで detect"]
    SP --> OUT
    OUT -->|lens あり| LR["lens.relook<br/>仮想ピンホールの切り出しで detect"]
    LR --> DD["_dedupe"]
    OUT -->|lens なし| DD
    DD --> RET["戻り値"]
    RET --> P["Detection.pose / poses"]
    RET --> T["Tracker<br/>予測位置の切り出しで detect"]
```

`detect` は再帰的に使われます。小さいタグの見直し（`_second_pass`）、レンズの読み直し（`lens.relook`）、追跡（`Tracker._roi`）は、どれも画像の一部を切り出して `detect` をもう一度呼び、結果の座標を元の画像へ戻します（`_shift`、`lens.to_image`）。

`Detection` の中身は、検出の段階で次のように埋まります。

| 段階 | 埋まるフィールド |
|---|---|
| 復号 | `id`、`hamming`、`H`（四角形から）、`obj_modules` |
| サドル点の読み | `saddles`、`H`、`obj_modules`（外れ値を除く） |
| 合わせ込み | `score`、`blur`、`iso`、`fit`（合わせ込みの結果を使わなかったときは `None`）、（使ったとき）`saddles`、`H` |
| サドル点の読み（曲がった紙の選び直し用、#190） | 非公開の `_meas`（測ったままのサドル点とそのモジュール座標。dense 合わせで `saddles` を作り直しても残す。`_shift` と `lens.relook` が座標を動かす。モジュールが 3 px 未満などでは `None`） |
| 合わせ込みの後の測り直し（同、#217） | 非公開の `_remeas`（dense 合わせの結果を使ったとき、決まった `H` の位置でもう 1 度測ったサドル点とそのモジュール座標。`_meas` がないタグか、`_meas` が最後の `H` から 0.15 モジュール以上離れたタグで、ぼけが強くなく（それぞれ 0.5、0.35 モジュール未満）、点が 12 個以上測れたときだけ。ほかは `None`。`_shift` と `lens.relook` が座標を動かす） |
| 最後 | `corners`（`H` で黒枠の外側の四隅を写す）。紙の曲がりを測れたとき（#214、`_curved.corners`）は、縁から測った四隅にする。`H` で写した四隅は、測れたかどうかによらず非公開の `_plane` に残す（`curved=False` と `refine=False` では `None`。重複の除去と `Tracker` の予測は `_plane` があればそれを使う） |

曲がった紙として読み直した検出（`_curved.read_sheet`、#214）は、この表と違い、`saddles` と `_meas` は曲面の合わせから、`H` はそれへの最小二乗から埋まります。`blur`、`iso`、`fit` は `None` です。

## 主要な定数

すべてモジュールの大域変数です。ほとんどは `detect` の中で毎回読むので、書き換えると以後の呼び出しに効きます（`_BLURDEC` の型紙だけは初回に作って保存します）。

ただし `N`、`M`、`NBITS`、`MIN_DIST`、`MAX_CORR` は、import 時に辞書（`CODES`）、表（`_LUT_ID`、`_LUT_ROT`）、サドル点（`_SADDLES`）、回転（`_ROTS`、`_ALLROT`）を作るのに使い、それらは作り直しません。import の後に書き換えると不整合になるので、変えないでください（`MAX_CORR` は消失つきの復号だけが実行時に読み、消失のない復号は import 時の表を引きます）。

| 定数 | 既定 | 置き場所 | 意味 |
|---|---|---|---|
| `N`, `M`, `NBITS` | 4, 10, 16 | `__init__.py` | ブロック数、モジュール数、ビット数（import 時に固定。変えない） |
| `MIN_DIST`, `MAX_CORR` | 5, 2 | `__init__.py` | 辞書の最小距離、訂正するビット数（import 時に固定。変えない） |
| `ERASED_BELOW` | 0.1 | `__init__.py` | 読めないブロックとみなす差分の比 |
| `MIN_SCORE` | (0.77, 0.83) | `__init__.py` | 模様全体の相関の下限（訂正 0 ビット、訂正あり） |
| `CURVED`, `CURVED_CROPS` | True, 2 | `__init__.py` | 曲がった紙の読み直しと四隅の測定の既定（#214）、小さい塊の見直しの切り出しのうち、曲がった紙として読む数 |
| `_curved.MAX`, `_curved.MIN_SCORE` | 6, 0.90 | `_curved.py` | 1 回の `detect` で曲面として読み直す枠の上限、その読みに要る模様との相関 |
| `ADAPT_C`, `MIN_CONTRAST` | 7, 12 | `__init__.py` | 適応しきい値のオフセット、白黒の差の下限 |
| `CONTRAST_REF`, `DIM_BELOW`, `ADAPT_C_MIN`, `MIN_CONTRAST_MIN` | 32, 25, 2.0, 4.0 | `__init__.py` | 暗い画像でしきい値を縮める規則 |
| `DIM_LEVELS`, `DIM_BRIGHT`, `DIM_BRIGHT_FRAC`, `DIM_DARK`, `DIM_C`, `DIM_K`, `DIM_BLOCK_DIV`, `DIM_MIN_SCORE`, `DIM_MIN_CONTRAST` | (64,), 100, 0.02, (50, 0.5), 2.0, 0.3, 4, 0.85, 10.0 | `__init__.py` | 強い逆光で暗く写ったタグの見直し（#216）の条件、二値化、返す読みの下限 |
| `MIN_MODULE_PX` | 1.5 | `__init__.py` | 探す最小のモジュール（作業画像の px） |
| `DESPECKLE` | `True` | `__init__.py` | 二値画像の孤立点を消す（`'median'` でメディアン） |
| `SMALL_TAGS`, `SMALL_MAX`, `SMALL_BELOW`, `SMALL_COMPACT` | `"auto"`, 4, 3.5, 0.45 | `__init__.py` | 小さいタグの見直し |
| `WIN_FRAC`, `RECT_BELOW` | 0.55, 8.0 | `__init__.py` | サドル点の窓の半幅（モジュール）、正面化する大きさ |
| `SKIP_SADDLE_MPX`, `SMALL_MPX` | 3.0, 4.0 | `__init__.py` | サドル点を読まない大きさ、サドル点を疑う大きさ |
| `DENSE_FROM` | 0.13 | `__init__.py` | 合わせ込みを使うぼけ（モジュールに対する比、0 で使わない） |
| `GATE_MPX`, `DEC_SIGMA`, `ROUNDS`, `IC_EPS`, `ALIGNER`, `QUIET_USED` | 6.0, 2.0, 2, 4e-3, `'ic'`, 1.0 | `__init__.py` | 合わせ込みの解像度、反復、手法 |
| `DENSE_MIN_FIT`, `MOTION_BELOW`, `MOTION_FROM`, `MOTION_FROM_DARK` | 0.85, 0.995, 1.2, 0.8 | `__init__.py` | 合わせ込みを採る相関、直線ブレを探す条件（`MOTION_FROM_DARK` は、周りによらない探し始めの下限。名前は #253 のまま） |
| `NEAR_FIT`, `NEAR_DIST`, `NEAR_BLUR`, `NEAR_GROW`, `NEAR_WARP` | 0.5, 1.0, 0.25, 0.15, 0.08 | `__init__.py` | 相関が 0.85 未満でも合わせ込みを採る条件（#256）: 最低の相関、サドル点の姿勢からの距離の上限（モジュール、RMS）、ぼけの下限、広がりの下限、アフィンを引いた残りの上限 |
| `BLUR_WIDE`, `BLUR_MIN_FIT` | 0.5, (0.86, 0.90) | `__init__.py` | 広いぼけで score を押し上げる条件 |
| `LINEARIZE` | `None` | `__init__.py` | 画素値 → 線形の光の表（`set_gamma` が設定） |
| `_BLURDEC_MARGIN`, `_BLURDEC_MIN_FIT` | 0.12, 0.95 | `__init__.py` | 型紙での読み直しの採用条件（内部） |
| `_RESCUE_*` | | `__init__.py` | 欠けた枠の組み直しの条件（内部） |
| `_REACQUIRE_MAX_GAP`, `_VOTE_WINDOW`, `_VOTE_CURVED` | 32, 5, 4.0 | `__init__.py` | 追跡の探し直しの最大間隔、2 解の投票の窓、曲面の合わせが支持する解へ足す票（内部） |
| `MAX_THETA` | 85° | `lens.py` | 使う光線の光軸からの最大角 |
| `MAX_CANDIDATES`, `HULL_MIN` | 8, 0.7 | `lens.py` | 読み直す塊の数、凸さの下限 |
| `CROP_SCALE`, `CROP_MIN`, `CROP_MAX` | 2.2, 32, 512 | `lens.py` | 切り出しの大きさ |
| `MAX_HAMMING` | 1 | `lens.py` | 読み直しで採る訂正ビット数の上限 |
| `STEEP_CROPS`, `STEEP_PLACES` | 3, 1 | `lens.py` | `tilted="steep"` で引き伸ばして読む切り出しの数、その中の塊の数 |
| `SS`, `PPM`, `QUIET` | 4, 48, 2 | `render.py` | レンダラの超標本化、1 モジュールの画素、余白 |

`_` で始まる定数の多くは、測る前に決めて固定したものです（コードのコメントにあります）。変えるときは、[開発](development.md#ベンチマーク) の測定をやり直してください。

## 拡張するときの入口

- **しきい値や設定を試す**: 上の定数を書き換えて、ベンチマーク（[開発](development.md#ベンチマーク)）で測ります。既定を変えるときは、評価の表と既知の弱点の数値も更新します。
- **新しいレンズモデル**: `K`、`project(P)`、`unproject(uv)`、`undistort(uv)` を持つクラスを `lens.py` に足し、`lens.check` の `isinstance` に加えます（`check` は `Brown` と `Fisheye` 以外を `TypeError` で拒みます）。`relook` は `project` と `unproject` だけを使います。
- **検出の新しい経路**（新しい候補の作り方、新しい読み方）: `detect` のループの中に入れるのが基本です。候補を `H` と `(id, k)` まで持ってくれば、`_refine` と `MIN_SCORE` の検査はそのまま使えます。`occluded` や `_blurdec` のように、読めたフレームの結果を変えない形（引数で有効にする、または何も見つからなかったフレームだけ、既定の経路で捨てていた候補を拾う）にすると比べやすくなります。何も見つからなかったフレームの自動の見直しは、並べる順（`detect` の最後）と、タグなしのフレームの費用を決めてから入れます。
- **切り出しで読み直す処理**: `_second_pass`、`lens.relook`、`Tracker._roi` と同じく、切り出しで `detect` を呼び、座標を元へ戻します。最後に `_dedupe` を通します。
- **辞書の変更**: `build_dictionary` の引数（`min_dist`、`seed`）を変えると ID と模様がすべて変わり、印刷済みのタグが読めなくなります。`_LUT_*`、`_ALLROT`、`_SADDLES`、`_ROTS` は import 時に `CODES` から作ります。
- **ベンチマークの新しい条件**: 合成画像は `saddletag.render`（平面）、`benchmarks/synth_distort.py`（レンズ歪み）、`benchmarks/synth_shake.py`（PSF）で作ります。結果の JSON には `benchmarks/env_info.py` の `env` を入れます。
