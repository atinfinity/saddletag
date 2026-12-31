# 開発

開発環境、テスト、CI、ベンチマーク、図の再生成の手順です。コードの構成は [アーキテクチャ](architecture.md)、検出の中身は [アルゴリズム](algorithm.md) にあります。

## 開発環境

[uv](https://docs.astral.sh/uv/) を使います。Python は 3.12 以上です（`pyproject.toml` の `requires-python`）。

```sh
uv sync                       # 本体 + pytest
uv sync --group bench         # ベンチマーク用の依存（pupil-apriltags, scipy, scikit-image）も入れる
uv run pytest                 # テスト
uv run ruff check .           # リンター（E9, F のみ）
scripts/ci_local.sh           # CI 相当（Python 3.12 / 3.13 / 3.14 のテストと lint・ビルド確認）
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

`tests/` には、スモークテスト（`test_smoke.py`）、個々の問題の再発防止（ブレ、遮蔽、低コントラスト、姿勢の 2 解、追跡など）、レンズ（`test_lens.py`、`test_synth_distort.py`）、図と動画のスクリプトのテスト（`test_readme_figure.py`、`test_hard_cases_figure.py`、`test_fisheye_figure.py`、`test_readme_video.py`、`test_marker_figures.py`、`test_doc_figures.py`）、API リファレンスと docstring がコードと合っているかの検査（`test_api_reference.py`。公開の名前を足したら `docs/user/api.md` に書く）、マーカーの生成とコマンドライン（`test_gen.py`。既知の弱点を `xfail(strict=True)` で残したテストを含む。直ったら失敗するので、そのときは印を外す）、実機の準備の道具（`test_fieldtest_calib.py`。合成のチェッカーボードでの校正）があります。`tests/data/` はテスト用の小さな画像です。

## リンター

`uv run ruff check .` です。`pyproject.toml` の `[tool.ruff.lint]` で `E9`（構文エラー）と `F`（未定義の名前、使っていない import など）だけを選んでいます。

## CI

GitHub Actions（`.github/workflows/ci.yml`）で、`main` への push と pull request のたびに回ります。どのジョブも `scripts/ci.sh` を呼ぶだけで、手順の本体はこのスクリプトにあります。

| ジョブ | 環境 | 中身 |
|---|---|---|
| `changes` | ubuntu-latest | `scripts/ci.sh docs-only`: 文書（`docs/` の下と `README.md`）だけの pull request かを調べる |
| `docs-test (ubuntu, py3.12)` | ubuntu-latest | 文書だけの pull request のときだけ、下の `test` の代わりに回る。`scripts/ci.sh docs-test`: 文書の API の一覧・定数・埋め込みデータがコードと合っているかのテスト |
| `test (ubuntu, py3.12)`、`test (ubuntu, py3.13)`、`test (ubuntu, py3.14)` | ubuntu-latest | `scripts/ci.sh test`: `uv sync --locked` と `uv run --locked pytest` |
| `test (ubuntu-arm64, py3.12)` | ubuntu-24.04-arm | 同じ。Linux arm64 での確認 |
| `test (macos, py3.12)` | macos-latest | 同じ。別のワークフロー `.github/workflows/macos.yml` で、毎日 1 回（03:17 JST）と手動実行（Actions の画面の「Run workflow」）のときだけ回ります。push や pull request では回りません |
| `lint-build (ubuntu, py3.12)` | ubuntu-latest | `scripts/ci.sh lint`: `ruff check .`、`src` `tests` `benchmarks` の `compileall`、`uv build` で sdist と wheel を作り、中身が `src/saddletag`・README・LICENSE などだけか、sdist が PyPI の求める pax 形式かを確認し、その wheel だけを入れた環境で `saddletag` が起動するか確認 |

- Python の版は環境変数 `UV_PYTHON` で渡します。
- 文書だけの pull request では、`test` の 4 つを省きます。ほかのファイルが 1 つでも混じるときと、`main` への push では全部回します。
- 同じ pull request で新しい push があると、古い実行は取り消します（`concurrency`）。
- macOS を push のたびに回さないのは、macOS の実行マシンが混み合うと割り当てられないまま取り消され、`main` の CI が失敗の表示になるためです（[#168](https://github.com/atinfinity/saddletag/issues/168)）。macOS だけで起きる問題は、毎日の実行で見つけます。失敗したら Actions の画面で `macOS` のワークフローを開き、「not acquired by Runner」と出ていれば割り当て待ちによる取り消しです。このときは `.github/workflows/macos-retry.yml` が、1 時間ほどおいて最大 2 回まで自動で再実行します（[#275](https://github.com/atinfinity/saddletag/issues/275)）。それでも失敗のままなら、時間をおいて手動で回し直してください。テスト自体の失敗は再実行しません。
- サイトは別のワークフロー（`.github/workflows/docs.yml`）で作ります（[サイト](#サイト)）。
- PR のタイトルの形は `.github/workflows/pr-title.yml`、版の管理と PyPI への公開は `.github/workflows/release-please.yml` が見ます（[リリース](#リリース)）。
- 使う Action の版は `.github/workflows/actions.lock`（`gh actions-lock` が生成）で commit まで固定しています。Action の版を上げたら `gh actions-lock` で作り直してください。

### 手元で CI 相当を回す

```sh
bash scripts/ci_local.sh
```

CI の matrix と同じく、Python 3.12、3.13、3.14 でテスト、3.12 で lint とビルド確認を行い、最後に PASS / FAIL の一覧を出します。版ごとに別の仮想環境（`.venv-ci-3.12`、`.venv-ci-3.13`、`.venv-ci-3.14`）を使うので、ふだんの `.venv` は変わりません。1 つの段だけなら `UV_PYTHON=3.12 scripts/ci.sh lint` のように直接呼べます。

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
| `uv run python bench_worksize.py [N]` | `worksize.json` | 作業画像の大きさ（1920×1080 の小さいタグ、既定 N=100） |
| `uv run python bench_worksize.py speed` | `worksize.json` の `speed` | 作業画像の大きさごとの時間だけを測り直す |
| `uv run python bench_worksize.py cell` | `worksize.json` の `cell_1m60` | 1.0 m・60° だけを 500 枚で測り直す |
| `uv run python bench_track.py` | `results_track.json` | 追跡モードと全画面検出の比較 |
| `uv run python eval_survey.py fmac` | `results_fmac.json` | FMAC 方式の 6 自由度精度 |
| `uv run python eval_survey.py neg` | `results_negatives.json` | タグのない画像での誤検出 |
| `uv run python eval_survey.py robust` | `results_robust.json` | モーションブラー・影・低照度（乱数シード 21） |
| `uv run python fetch_commons_cc0.py OUT_DIR [TARGET]` | `OUT_DIR` の画像と `manifest.csv` | 屋内写真（Wikimedia Commons の CC0）の取得 |
| `uv run python eval_indoor_fp.py IMAGE_DIR [N_IMAGES] [WORKERS]` | `results_indoor_fp.json` | 屋内写真での誤検出と候補の分布 |
| `uv run python eval_defocus.py run --out OUT.jsonl [--baselines] [--margins]` と `table OUT.jsonl [BASE.jsonl] --write` | `defocus.json` | 円盤状のピンぼけでの検出率と別の ID（#113）。`run` は途中から再開でき、`ideal` は理想の正面像で反転するブロックを数える |
| `uv run python eval_mirror.py --seed 40417 --out OUT.json` | `mirror.json` | 鏡に映ったタグの別の ID（#207）。`before` は対策の前（c40a6ef の `src` を `PYTHONPATH` に指定）、`after` は後の版の `OUT.json` をまとめたもの |
| `uv run --group bench python eval_backlight.py run --out OUT.jsonl --baselines` と `table OUT.jsonl --write` | `backlight.json` | 紙のタグの逆光（窓・露出・かぶりを振る合成）での 3 方式（SaddleTag は見直しなし、既定、`backlight=True` の 3 列）の検出率・別の ID・タグなしの誤検出（#162）。`run` は途中から再開できる |
| `uv run --group bench python eval_auto_look.py SEED N [--photos DIR] [--out OUT.json]` | `auto_look.json` | 何も見つからなかったフレームの自動の見直し（#212）の検出率・余分な検出。見直しを止めた `detect` と同じ画像で比べる |
| `uv run --group bench python speed_auto_look.py [--photos DIR] [--out OUT.json]` | `auto_look_speed.json` | 同じ見直しの時間 |
| `uv run python eval_uneven.py [N] [--baselines] [--stages] [--only SUBSTR] [--out NAME]` | `uneven.json` | 画面に出したタグの大きな傾きと映り込み（#109）。`--stages` は見落としがどの段階で落ちたかを数える |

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
| `scripts/make_doc_figures.py` | `docs/img/*.png`（35 枚） | [アルゴリズム](algorithm.md)、[使い方](../user/usage.md)、[姿勢と配置](../user/pose.md)、[レンズの歪みと魚眼](../user/lens.md)、[はじめに](../user/getting-started.md)、[既知の弱点](../user/limitations.md)、[トップページ](../README.md) の説明図（トップページの 2 つのグラフ `error_chart`、`rate_chart` は `benchmarks/results/` の JSON から読むので、JSON を取り直したら作り直す）（`--only NAME ...` で一部だけ、`--n N` で失敗例と評価の図の枚数を変える） |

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

## リリース

版の管理は [release-please](https://github.com/googleapis/release-please)、PyPI（<https://pypi.org/p/saddletag>）への公開は PyPI の Trusted Publishing（GitHub Actions の OIDC。API トークンは使いません）で行います。どちらも `.github/workflows/release-please.yml` です。

### PR のタイトル

PR のタイトルは [Conventional Commits](https://www.conventionalcommits.org/ja/v1.0.0/) の形にします。squash merge ではタイトルがそのまま `main` のコミットの題になり、release-please はそれを読んで次の版とリリースノートを決めます。`.github/workflows/pr-title.yml` が形を確かめます。

```
type: 説明                 例: feat: Tracker に reset() を足す
type(scope): 説明          例: fix(lens): 魚眼の周辺で歪みの戻しが発散する
type!: 説明                例: feat!: detect の戻り値を変える（互換のない変更）
```

| type | 使う場面 | 版（1.0.0 まで） | リリースノート |
|---|---|---|---|
| `feat` | 機能の追加・変更 | MINOR を上げる | Features |
| `fix` | 不具合の修正 | PATCH を上げる | Bug Fixes |
| `perf` | 速度の改善 | PATCH を上げる | Performance Improvements |
| `docs` | 文書だけ | 上げない | 載せない |
| `test`、`refactor`、`build`、`ci`、`chore` | テスト、整理、ビルド、CI、雑務 | 上げない | 載せない |

`docs` は 0.2.0 のあとから載せない設定にしました（`release-please-config.json` の `"hidden": true`）。文書だけの変更でリリース PR を作らないためです。0.2.0 までの `CHANGELOG.md` には、`docs` の行が残っています。

- 説明は日本語でかまいません。scope は任意です。
- `!` を付けた変更（互換のない変更）は、1.0.0 までは MINOR を上げます（`bump-minor-pre-major`）。1.0.0 からは MAJOR を上げます。
- 版を上げない type だけが積まれているあいだは、リリース PR はできません。

### 版の付け方とリリースノート

- 版は `MAJOR.MINOR.PATCH` で、最初は `0.1.0` です。タグは `v0.1.0` の形です。
- 版の番号は `pyproject.toml` の `version`、`saddletag.__version__`、`uv.lock` の 3 か所にあり、release-please がリリース PR でまとめて書き換えます（`pyproject.toml` と `__init__.py` は python の既定、`uv.lock` は `release-please-config.json` の `extra-files`。最後に出した版は `.release-please-manifest.json`）。手では変えないでください。3 か所が揃っていることは `tests/test_version.py` が確かめます。
- リリースノートは GitHub Releases と、release-please が書く `CHANGELOG.md` です。
- 最初のリリースは `0.1.0` です。`.release-please-manifest.json` の版を `0.0.0`（まだリリースがない印）にしてあり、このとき release-please は python の既定の最初の版 `0.1.0` を使います。リリースのあとは release-please がこのファイルを書き換えます。
- 最初のリリース PR は、過去の履歴を全部さかのぼって読みます（`bootstrap-sha` は使っていません）。そのため、release-please を入れた PR をマージした直後にリリース PR ができ、0.1.0 の `CHANGELOG.md` には、それまでに Conventional Commits の形で書かれていたコミット（昔の `docs:` など）も載ります。形の違う昔のコミットは載りません。
- PyPI と TestPyPI では、同じ版を出し直せません（消しても同じ版番号は使えません）。間違えたら版を上げて出し直します。

### リリースの流れ

1. `main` に `feat` や `fix` の PR がマージされると、release-please がリリース PR（`chore: release X.Y.Z`）を作ります。そのあとのマージでも、同じリリース PR の版と `CHANGELOG.md` が更新されます。
2. 出したくなったら、リリース PR の中身（版と `CHANGELOG.md`）を確かめてマージします。
3. release-please がタグ `vX.Y.Z` と GitHub Release を作り、同じワークフローの続きで sdist と wheel を作って、wheel だけを入れた環境で `saddletag` の起動と `st.draw(0)` の検出を確かめてから、PyPI に公開します（environment `pypi`。承認者を設定していれば、ここで承認します）。

- release-please が `GITHUB_TOKEN` で作るリリース PR では、ほかのワークフロー（CI、Docs、PR title）が自動では動きません。中身は版の番号と `CHANGELOG.md` だけですが、CI を回したいときは PR をいったん閉じて開き直してください。
- 同じ理由で、release-please が作ったタグでは別のワークフローが起動しません。PyPI への公開を `release-please.yml` の中のジョブにしているのはこのためです。

### TestPyPI で試す

Actions の画面で「Release」を選んで Run workflow を押すか、次で起動します。このときは release-please は動かず、選んだブランチの中身を TestPyPI にだけ出します（environment `testpypi`）。

```sh
gh workflow run release-please.yml --ref main
pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ saddletag
```

- TestPyPI にすでにある版は飛ばします（`skip-existing`）。同じ版のまま中身を変えて試したいときは、`pyproject.toml` の版を `0.1.0.dev1` のように一時的に変えたブランチで起動します（`--ref <ブランチ>`）。
- TestPyPI には numpy や opencv-python がないことがあるので、上のように `--extra-index-url` で依存を PyPI から取ります。

### 最初に 1 度だけ行う設定

リポジトリの持ち主が行います。

1. PyPI（<https://pypi.org/>）と TestPyPI（<https://test.pypi.org/>）にアカウントを作り、それぞれ 2 要素認証を有効にする（2 つは別のサービスで、アカウントも別です）。
2. PyPI で、Account settings の Publishing →「Add a new pending publisher」の GitHub の欄に次を入れる（まだ PyPI にないプロジェクトを、最初の公開で作れるようにする設定）。
    - PyPI Project Name: `saddletag`
    - Owner: `atinfinity`
    - Repository name: `saddletag`
    - Workflow name: `release-please.yml`
    - Environment name: `pypi`
3. TestPyPI でも同じものを登録する。Environment name だけ `testpypi` にする。
4. GitHub のリポジトリの Settings → Environments で `pypi` と `testpypi` を作る。`pypi` には Deployment protection rules の「Required reviewers」に自分を入れておくと、リリース PR をマージしたあと、承認するまで PyPI に出ません。
5. GitHub のリポジトリの Settings → Actions → General の Workflow permissions で、「Allow GitHub Actions to create and approve pull requests」を有効にする（release-please がリリース PR を作るため）。
6. Settings → General の Pull Requests で、squash merge の既定のコミットの題を「Pull request title」にしておく（「Default to pull request title」。PR のタイトルがそのまま `main` のコミットの題になるように）。

### PyPI のページ

PyPI のページの説明はリポジトリ直下の `README.md` です。PyPI では相対リンクと相対パスの画像が切れるので、README のリンクと画像はサイトの URL（`https://atinfinity.github.io/saddletag/...`）で書いてください。
