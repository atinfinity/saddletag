# SaddleTag

**ビットそのものをサドル点にした、ぼけとブレに強いフィデューシャルマーカー**

SaddleTag は、ビットそのものをサドル点（チェッカー模様の交点）にした正方形のフィデューシャルマーカーと、その検出器です。Python + OpenCV + numpy だけで動き、`pip install saddletag` で入ります。ソースコードは [GitHub のリポジトリ](https://github.com/atinfinity/saddletag) にあります。

![合成画像での検出結果](saddletag_detection.png)

合成画像（実機ではありません）に 3 枚のタグを置いた検出結果です。緑が四隅を結ぶ枠、マゼンタがサドル点、ラベルが ID、矢印が推定した姿勢です。図の読み方は [評価](user/evaluation.md#図) にあります。

![合成動画での追跡結果](saddletag_tracking.gif)

合成動画（実機ではありません）を `st.Tracker()` で追跡した結果です。5 枚のタグが傾き・距離を変えながら動き、全フレームで ID が正しく読めています（60 フレーム、960×540）。

> [!IMPORTANT]
> 性能の数値はすべて合成画像での結果です。実機のカメラや印刷物では未検証です。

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
