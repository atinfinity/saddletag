# 開発

開発環境、テスト、CI、ベンチマーク、図の再生成の手順です。コードの構成は [アーキテクチャ](architecture.md)、検出の中身は [アルゴリズム](algorithm.md) にあります。

## 開発環境

[uv](https://docs.astral.sh/uv/) を使います。Python は 3.12 以上です（`pyproject.toml` の `requires-python`）。

```sh
uv sync                       # 本体 + pytest
uv sync --group bench         # ベンチマーク用の依存（pupil-apriltags, scipy, scikit-image）も入れる
uv run pytest                 # テスト
uv run ruff check .           # リンター（E9, F のみ）
scripts/ci_local.sh           # CI 相当（Python 3.12 / 3.14 のテストと lint・ビルド確認）
uv run saddletag frame.png    # 画像中のタグを検出して ID と四隅を表示
```

依存のグループは `pyproject.toml` にあります。

| グループ | 中身 | 用途 |
|---|---|---|
| （本体） | numpy、opencv-python | 検出器 |
| `dev`（`uv sync` で入る） | pillow、pytest、ruff | テスト、GIF の読み書き、リンター |
| `bench` | pupil-apriltags、scipy、scikit-image | ベンチマーク（AprilTag 3 との比較など） |
| `docs` | zensical | プロジェクトのサイトの生成（[サイト](#サイト)） |

`uv.lock` に固定した版で入れるときは `uv sync --locked --group bench` とします（CI は `--locked` で、ロックファイルが `pyproject.toml` と合わないと失敗します）。

## テスト

```sh
uv run pytest                              # 全部
uv run pytest tests/test_smoke.py          # 1 ファイル
uv run pytest -k tracker                   # 名前で絞る
```

`tests/` には、スモークテスト（`test_smoke.py`）、個々の問題の再発防止（ブレ、遮蔽、低コントラスト、姿勢の 2 解、追跡など）、レンズ（`test_lens.py`、`test_synth_distort.py`）、図と動画のスクリプトのテスト（`test_readme_figure.py`、`test_hard_cases_figure.py`、`test_fisheye_figure.py`、`test_readme_video.py`、`test_marker_figures.py`、`test_doc_figures.py`）、マーカーの生成とコマンドライン（`test_gen.py`。既知の弱点を `xfail(strict=True)` で残したテストを含む。直ったら失敗するので、そのときは印を外す）、実機の準備の道具（`test_fieldtest_calib.py`。合成のチェッカーボードでの校正）があります。`tests/data/` はテスト用の小さな画像です。

## リンター

`uv run ruff check .` です。`pyproject.toml` の `[tool.ruff.lint]` で `E9`（構文エラー）と `F`（未定義の名前、使っていない import など）だけを選んでいます。

## CI

GitHub Actions（`.github/workflows/ci.yml`）で、`main` への push と pull request のたびに回ります。どのジョブも `scripts/ci.sh` を呼ぶだけで、手順の本体はこのスクリプトにあります。

| ジョブ | 環境 | 中身 |
|---|---|---|
| `test (ubuntu, py3.12)`、`test (ubuntu, py3.14)` | ubuntu-latest | `scripts/ci.sh test`: `uv sync --locked` と `uv run --locked pytest` |
| `test (macos, py3.12)` | macos-latest | 同じ。`main` への push のときだけ（private リポジトリでは macOS の実行分数が 10 倍で数えられるため） |
| `lint-build (ubuntu, py3.12)` | ubuntu-latest | `scripts/ci.sh lint`: `ruff check .`、`src` `tests` `benchmarks` の `compileall`、`uv build` で wheel を作り、その wheel だけを入れた環境で `saddletag` が起動するか確認 |

- Python の版は環境変数 `UV_PYTHON` で渡します。
- 同じ pull request で新しい push があると、古い実行は取り消します（`concurrency`）。
- サイトは別のワークフロー（`.github/workflows/docs.yml`）で作ります（[サイト](#サイト)）。
- 使う Action の版は `.github/workflows/actions.lock`（`gh actions-lock` が生成）で commit まで固定しています。Action の版を上げたら `gh actions-lock` で作り直してください。

### 手元で CI 相当を回す

```sh
bash scripts/ci_local.sh
```

CI の matrix と同じく、Python 3.12 と 3.14 でテスト、3.12 で lint とビルド確認を行い、最後に PASS / FAIL の一覧を出します。版ごとに別の仮想環境（`.venv-ci-3.12`、`.venv-ci-3.14`）を使うので、ふだんの `.venv` は変わりません。1 つの段だけなら `UV_PYTHON=3.12 scripts/ci.sh lint` のように直接呼べます。

## ベンチマーク

ベンチマークは `uv sync --group bench` の後、`benchmarks/` から実行します（例：`cd benchmarks && uv run python bench.py`、`uv run python eval_survey.py robust`）。結果は `benchmarks/results/` に書き出されます。

結果の JSON には、実行日とライブラリの版（`benchmarks/env_info.py` の `env`）を入れます。[評価](../user/evaluation.md) の各節の「出典」に、その表を出したコマンドと JSON の項目があります。

| コマンド（`benchmarks/` で実行） | 出力 | 内容 |
|---|---|---|
| `uv run python bench.py [N]` | `results.json` | 距離・ぼけ・白飛び・傾き・速度（SaddleTag、ArUco、AprilTag 3。乱数シード 1、既定 N=60） |
| `uv run python bench.py --bg-seeds 1,2,...,16 --out results_bg_a.json` | `results_bg_a.json` | 背景を変えた繰り返し（`--bg-seeds 17,...,32 --out results_bg_b.json` と対） |
| `uv run python bench_occlusion.py [N]` | `results_occlusion.json` | 遮蔽（既定 N=60） |
| `uv run python bench_distortion.py [--n 100] [--seed 31] [--lens]` | `results_distortion.json` | レンズ歪み（`--lens` で「レンズを渡したとき」の列も測る） |
| `uv run python bench_shake.py [--n 60] [--seeds 1,2,3,4]` | `results_shake.json` | 曲線・不均一な手ブレ |
| `uv run python bench_shake_fakes.py --seeds 1,2,3,4 --n 1000` | `results_shake_fakes.json` | ブレた偽物の誤検出 |
| `uv run python bench_speed.py` | `results_speed.json` | 速度（1 スレッド、フレームごとに 7 回の最小、10 フレームの中央値） |
| `uv run python bench_track.py` | `results_track.json` | 追跡モードと全画面検出の比較 |
| `uv run python eval_survey.py fmac` | `results_fmac.json` | FMAC 方式の 6 自由度精度 |
| `uv run python eval_survey.py neg` | `results_negatives.json` | タグのない画像での誤検出 |
| `uv run python eval_survey.py robust` | `results_robust.json` | モーションブラー・影・低照度（乱数シード 21） |
| `uv run python fetch_commons_cc0.py OUT_DIR [TARGET]` | `OUT_DIR` の画像と `manifest.csv` | 屋内写真（Wikimedia Commons の CC0）の取得 |
| `uv run python eval_indoor_fp.py IMAGE_DIR [N_IMAGES] [WORKERS]` | `results_indoor_fp.json` | 屋内写真での誤検出と候補の分布 |

`bench_distortion.py`、`bench_shake.py`、`bench_shake_fakes.py` は `--out` で出力先を変えられます。評価の表は JSON から次のスクリプトで出します（リポジトリ直下から実行）。

```sh
uv run python benchmarks/make_results_table.py   # 並進誤差の表（results.json と results_robust.json）
uv run python benchmarks/make_bg_table.py        # 背景を変えた繰り返しの表（results/results_bg_*.json）
```

定数や検出の手順を変えたときは、関係する測定をやり直し、[評価](../user/evaluation.md) と [既知の弱点](../user/limitations.md) の数値を更新します。

## 図と動画の再生成

ドキュメントの図は合成画像から作ります。どれもリポジトリ直下から実行し、`--out` で出力先を変えられます。

| スクリプト | 出力 | 使う場所 |
|---|---|---|
| `scripts/make_readme_figure.py` | `docs/saddletag_detection.png` | README、[評価](../user/evaluation.md#図) の検出結果図 |
| `scripts/make_readme_video.py` | `docs/saddletag_tracking.gif` | [評価](../user/evaluation.md#図) の追跡 GIF（`--check-dir DIR` で、書いた GIF から確認用の PNG を取り出す） |
| `scripts/make_hard_cases_figure.py` | `docs/saddletag_hard_cases.png` | [評価](../user/evaluation.md#難しい条件での検出例) の難しい条件での検出例 |
| `scripts/make_fisheye_figure.py` | `docs/saddletag_fisheye.png` | [評価](../user/evaluation.md#魚眼カメラでの検出例) の魚眼カメラでの検出例 |
| `scripts/make_marker_figures.py` | `docs/img/marker_anatomy.png`、`docs/img/marker_sheet.png` | [マーカーの作り方](../user/markers.md) のマーカーの各部分の図と、印刷用シートの見本（出力先は `--out-dir`） |
| `scripts/make_doc_figures.py` | `docs/img/*.png`（12 枚） | [アルゴリズム](algorithm.md)、[使い方](../user/usage.md)、[はじめに](../user/getting-started.md)、[既知の弱点](../user/limitations.md) の説明図（`--only NAME ...` で一部だけ、`--n N` で失敗例の枚数を変える） |

```sh
uv run python scripts/make_readme_figure.py
uv run python scripts/make_readme_video.py
uv run python scripts/make_hard_cases_figure.py
uv run python scripts/make_fisheye_figure.py
uv run python scripts/make_marker_figures.py
uv run python scripts/make_doc_figures.py
```

各スクリプトには対応するテスト（`tests/test_readme_figure.py` など）があり、スクリプトが動くことと、出力の大きさや検出した ID などを確かめます（図の画像そのものは比べません）。検出器を変えて図の数字が変わったら、図を作り直し、本文の数字も合わせます。

## ドキュメント

- 利用者向けは `docs/user/`、開発者向けは `docs/dev/`、目次は `docs/README.md` です。図と SVG は `docs/` 直下に置きます（`scripts/make_doc_figures.py` で作る説明図とマーカーの作り方の図は `docs/img/`、タブレット用の表示ページは `docs/display/`）。説明図の PNG は 1 枚 200 KB 以下を目安にします。
- Markdown の表のセルには `|` を書かないでください（表が崩れます）。書いた後、列数を次で確かめられます。

```sh
awk -F'|' '/^\|/{if(!t){t=1;h=NF} if(NF!=h)print FILENAME, "BAD",NR} !/^\|/{t=0}' README.md docs/*.md docs/*/*.md
```

### サイト

`docs/` の Markdown から [Zensical](https://zensical.org/) でサイトを作り、GitHub Pages（<https://atinfinity.github.io/saddletag/>）に公開しています。設定はリポジトリ直下の `zensical.toml`（ナビゲーション、日本語の検索、mermaid の図など）で、トップページは `docs/README.md` です。

```sh
uv run --group docs zensical serve             # http://localhost:8000/saddletag/ で見る。書き換えると自動で作り直す
uv run --group docs zensical build --strict    # site/ に作る。壊れたリンクや見出しへのリンクがあると失敗する
```

- `.github/workflows/docs.yml` が、pull request と push のたびに `zensical build --strict` を回し、`main` への push のときだけ Pages に公開します。Pages の Source は「GitHub Actions」です。
- ナビゲーションは `zensical.toml` の `nav` に手で書いています。文書を足したら `nav` にも足してください。
- `docs/` の外（`src/`、`scripts/`、リポジトリ直下の README など）へのリンクは、サイトでは切れます。`https://github.com/atinfinity/saddletag/blob/main/...` の形で書いてください（GitHub 上でもサイトでも動きます）。
- 見出しへのリンク（`#見出し`）は GitHub と同じ形のアンカーになるようにしています（`toc.slugify`）。
- GitHub の注記（`> [!NOTE]` など）と ```` ```mermaid ```` のコードブロックは、サイトでも注記と図になります。数式（`$...$`、`$$...$$`）は MathJax で描きます（`docs/javascripts/mathjax.js`）。
- `docs/display/index.html` は手を加えずにそのまま配信されます（<https://atinfinity.github.io/saddletag/display/>）。
