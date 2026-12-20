# SaddleTag

**ビットそのものをサドル点にした、ぼけとブレに強いフィデューシャルマーカー**

SaddleTag は、ビットそのものをサドル点（チェッカー模様の交点）にした正方形のフィデューシャルマーカーと、その検出器です。Python + OpenCV + numpy だけで動き、`pip install saddletag` で入ります。ソースコードは [GitHub のリポジトリ](https://github.com/atinfinity/saddletag) にあります。

![合成画像での検出結果](saddletag_detection.png)

合成画像（実機ではありません）に 3 枚のタグを置いた検出結果です。緑が四隅を結ぶ枠、マゼンタがサドル点、ラベルが ID、矢印が推定した姿勢です。図の読み方は [評価](user/evaluation.md#図) にあります。

![合成動画での追跡結果](saddletag_tracking.gif)

合成動画（実機ではありません）を `st.Tracker()` で追跡した結果です。5 枚のタグが傾き・距離を変えながら動き、全フレームで ID が正しく読めています（60 フレーム、960×540）。

> [!IMPORTANT]
> 性能の数値はすべて合成画像での結果です。実機のカメラや印刷物では未検証です。

## 既存のマーカーとの違い

AprilTag や ArUco は、外枠の 4 隅から姿勢を求め、白黒のしきい値でビットを読みます。SaddleTag はビットそのものをサドル点にしたので、次の点が違います。

- **姿勢の点が多い**: 外枠の 4 隅ではなく、タグ内部の 24〜36 個のサドル点から姿勢を求めます。サドル点はぼけてもずれにくい特徴点です。
- **ビットの読み取りにしきい値を使わない**: 各ビットは 2×2 のチェッカーで、対角どうしの明るさの差の符号で読みます。白飛びやむらで明るさがずれても、ビットの値が変わりにくくなります（タグの候補を探す段では二値化を使います）。
- **ぼけたまま合わせ込む**: ぼけたタグは、既知の模様全体をガウスぼけと直線ブレのモデルで画像に合わせ込み、四隅とブレを一緒に求めます。
- **Python だけで入る**: Python + OpenCV + numpy だけで動き、`pip install saddletag` で入ります。

合成画像での比較（[評価](user/evaluation.md) より抜粋。AprilTag 3 は tag36h11、ArUco は OpenCV の DICT_6X6_250）:

| 条件 | 指標 | SaddleTag | AprilTag 3 | ArUco |
|---|---|---|---|---|
| 距離 2.5 m | 並進誤差 mm | 0.73 | 1.9 | 31 |
| ガウスぼけ σ=3 px | 並進誤差 mm | 0.06 | 0.42 | 8.5 |
| 直線ブレ 12 px | 並進誤差 mm | 0.34 | 0.66 | 17 |
| 白飛び ゲイン 1.7 倍 | 並進誤差 mm | 0.14 | 6.4 | 8.8 |
| タグの内側を 20% 遮蔽 | 検出率 % | 100 | 2 | 8 |
| 辺を 10% 遮蔽（`occluded=True`） | 検出率 % | 87 | 12 | 10 |
| 魚眼 180°・画面の端（`lens=...`） | 検出率 % | 68 | 20 | 0 |
| 1280×720 鮮明 | 処理時間 ms | 2.1 | 8.5 | 5.0 |

- 並進誤差はタグ 100 mm 角での中央値で、ぼけ・ブレ・白飛びは距離 0.75 m です。条件の詳細と乱数シードによる幅は [評価](user/evaluation.md) にあります。
- `occluded=True` と `lens=...` の行は、SaddleTag だけ読み直しを有効にした結果です。AprilTag 3 と ArUco には同じ読み直しを掛けていません。
- 処理時間は Apple M3、単一スレッドでの参考値です。

一方で、苦手なこともあります。

- ID は 32 個です（AprilTag の tag36h11 は 587 個、DICT_6X6_250 は 250 個）。同時に使うタグが数十枚を超える用途には向きません。
- 画面に出したタグを映り込みのある状態で 70° 以上傾けると、ArUco より大きく落ちます。
- 円盤状の強いピンぼけ（半径がモジュールの 1 倍）では、検出率が ArUco より低くなります。
- 直線ブレのある画像では、処理時間が ArUco より長くなります（1280×720 で 5.7 ms と 4.4 ms）。

詳しくは [既知の弱点](user/limitations.md) にあります。

以下は文書の目次です。概要は [リポジトリの README](https://github.com/atinfinity/saddletag#readme) にもあります。

## 利用者向け

| 文書 | 内容 |
|---|---|
| [はじめに](user/getting-started.md) | インストール、タグの印刷、1 枚の画像での検出、姿勢推定、動画での追跡 |
| [マーカーの作り方](user/markers.md) | マーカーの各部分、作り方（コマンドラインの `saddletag gen`、Python）、大きさの選び方、印刷と画面表示の注意、タブレット用の表示ページ |
| [使い方](user/usage.md) | 入力の前提（歪みの補正）、API（`detect` の引数、戻り値、`Tracker`、レンズモデル、調整用の定数）、コマンドライン |
| [評価](user/evaluation.md) | 合成画像での評価（AprilTag 3、ArUco との比較）、難しい条件と魚眼カメラでの検出例、自然画像での誤検出 |
| [既知の弱点](user/limitations.md) | 苦手な条件と、その測定 |

## 開発者向け

| 文書 | 内容 |
|---|---|
| [アルゴリズム](dev/algorithm.md) | マーカーの設計（ビット、辞書、回転）と、検出の各段階を実装の関数に沿って |
| [アーキテクチャ](dev/architecture.md) | モジュール構成、公開 API と内部の境界、データの流れ、主要な定数の置き場所、拡張の入口 |
| [検出が落ちる段の集計](dev/stage-funnel.md) | 既知の弱点で、落ちたタグが検出のどの段で落ちるかの集計と、次に直す段の候補 |
| [開発](dev/development.md) | 開発環境、テスト、リンター、CI、ベンチマークの再現、図の再生成 |
| [実機での撮影](dev/field-test.md) | カメラの校正（チェッカーボードの用意、`fieldtest/calibrate.py`）、撮影の条件と手順、タブレット表示の注意 |
| [関連研究](dev/prior_art.md) | 近い設計の調査（見つからなかった点、調べきれていない範囲） |

## 図と印刷用ファイル

次の表のファイルは `docs/` 直下に、文書の説明図は `docs/img/` に置いています。

| ファイル | 内容 |
|---|---|
| [saddletag_detection.png](saddletag_detection.png) | 合成画像での検出結果（README、評価） |
| [saddletag_tracking.gif](saddletag_tracking.gif) | 合成動画での追跡（評価） |
| [saddletag_hard_cases.png](saddletag_hard_cases.png) | 難しい条件での検出例（評価。7 条件） |
| [saddletag_fisheye.png](saddletag_fisheye.png) | 魚眼カメラでの検出例（評価） |
| [saddletag_samples.png](saddletag_samples.png) | マーカーの例（アルゴリズム） |
| [saddletag_id0_100mm.svg](saddletag_id0_100mm.svg) | 印刷用 SVG（ID 0、黒枠の外側 100 mm） |
| [img/](img/) | 文書の説明図 15 枚（アルゴリズム、使い方、はじめに、既知の弱点）。すべて合成画像で、`scripts/make_doc_figures.py` で作り直せる |
