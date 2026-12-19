# SaddleTag

ビットそのものをサドル点（チェッカー模様の交点）にした正方形のフィデューシャルマーカーと、その検出器の試作です。Python + OpenCV + numpy だけで動きます。

![合成画像での検出結果](docs/saddletag_detection.png)

合成画像（実機ではありません）に 3 枚のタグを置いた検出結果です。緑が四隅を結ぶ枠、マゼンタがサドル点、ラベルが ID、矢印が推定した姿勢です。図の読み方は [評価](docs/user/evaluation.md#図) にあります。

![合成動画での追跡結果](docs/saddletag_tracking.gif)

合成動画（実機ではありません）を `st.Tracker()` で追跡した結果です。5 枚のタグが傾き・距離を変えながら動き、全フレームで ID が正しく読めています（60 フレーム、960×540）。条件の詳細は [評価](docs/user/evaluation.md#図) にあります。

> [!IMPORTANT]
> 性能の数値はすべて合成画像での結果です。実機のカメラや印刷物では未検証です。

## 特長

- 4×4 = 16 ビットの各ビットが 2×2 の小さなチェッカーで、全ビットの中心がサブピクセル特徴点（サドル点）になる。姿勢は外枠の 4 隅ではなく、内部のサドル点（ID によって 24〜36 点）から求める。
- 復号は対角の差分で、しきい値が要らない。辞書は 32 ID、回転を含む最小ハミング距離 5、2 ビットまで訂正。
- ぼけ・ブレ・白飛びに強い。ぼけたタグは、既知の模様全体をガウス＋直線ブレのモデルで画像に合わせ込む（合成画像で、ガウスぼけ σ=3 px の並進誤差 0.06 mm、AprilTag 3 は 0.42 mm）。
- 動画では `st.Tracker()` が前フレームの周辺だけを探す。指が枠にかかったタグ（`occluded=True`）や魚眼・広角レンズ（`lens=...`）の読み直しもある。
- 1280×720 の鮮明な画像で 1 フレーム約 2.3 ms（Apple M3、単一スレッド）。

## インストール

PyPI には未公開なので、リポジトリを clone してから入れます。

```sh
uv sync                       # uv を使う場合
pip install .                 # pip を使う場合
```

## 使い方

```python
import cv2, numpy as np, saddletag as st

cv2.imwrite("tag0.png", st.draw(0))                 # マーカー画像（ID は 0〜31）
open("tag0.svg", "w").write(st.svg(0, size_mm=100)) # 印刷用 SVG（黒枠の外側が 100 mm）
# 印刷用のシートはコマンドラインで: saddletag gen 0-9 --size-mm 80 -o sheet.pdf

K = np.array([[920.0, 0, 639.5], [0, 920.0, 359.5], [0, 0, 1]])   # 補正後のカメラ行列
dist = np.zeros(5)                                 # 歪みを補正した画像なので 0
gray = cv2.imread("frame.png", cv2.IMREAD_GRAYSCALE)
for d in st.detect(gray):
    rvec, tvec = d.pose(K, dist, size=0.10)         # size = 黒枠外側の一辺 [m]
```

手元で動かす手順は [はじめに](docs/user/getting-started.md) にあります。

## ドキュメント

サイト: <https://atinfinity.github.io/saddletag/>（`docs/` と同じ内容を検索つきで読めます）

| 文書 | 内容 |
|---|---|
| [はじめに](docs/user/getting-started.md) | インストール、タグの印刷、1 枚の画像での検出、姿勢推定、動画での追跡 |
| [マーカーの作り方](docs/user/markers.md) | マーカーの各部分、作り方（`saddletag gen`）、大きさの選び方、印刷と画面表示の注意 |
| [使い方](docs/user/usage.md) | API（`detect` の引数、戻り値、`Tracker`、レンズモデル、調整用の定数） |
| [評価](docs/user/evaluation.md) | 合成画像での評価（AprilTag 3、ArUco との比較）、自然画像での誤検出 |
| [既知の弱点](docs/user/limitations.md) | 苦手な条件と、その測定 |
| [アルゴリズム](docs/dev/algorithm.md) | マーカーの設計と、検出の各段階 |
| [アーキテクチャ](docs/dev/architecture.md) | モジュール構成、データの流れ、定数の置き場所 |
| [開発](docs/dev/development.md) | 開発環境、テスト、CI、ベンチマークの再現 |
| [実機での撮影](docs/dev/field-test.md) | カメラの校正と撮影の手順 |
| [関連研究](docs/dev/prior_art.md) | 近い設計の調査 |

一覧は [docs/README.md](docs/README.md) にもあります。

## 主な制限

枠が欠ける遮蔽、強い直線ブレ（24 px）、小さいタグと込み入った背景、魚眼の周辺、ID が 32 個だけ、実機は未検証、などがあります。詳しくは [既知の弱点](docs/user/limitations.md) を参照してください。

## 関連研究

チェッカーの交点（サドル点）を特徴点にするマーカー・校正板には CALTag、ChArUco、PuzzleBoard などがあり、交点の白黒や向きに符号を載せる方式は符号化構造光に先例があります。SaddleTag との違い、調べた範囲、読めなかった資料は [`docs/dev/prior_art.md`](docs/dev/prior_art.md) にまとめています。

> [!NOTE]
> この調査は、新規性や特許について何かを主張するものではありません。調べた範囲で見つからなかったことは、存在しないことを意味しません。

評価の一部（`benchmarks/eval_survey.py fmac`）は、次の論文のカメラパラメータと 6 自由度の走査を踏襲しています（論文の再現ではありません。[評価](docs/user/evaluation.md) を参照）。

## 参考文献

1. Guillaume J. Laurent, Patrick Sandoz. "FMAC: a Fair Fiducial Marker Accuracy Comparison Software." arXiv:2601.07723 [cs.CV], 2026. https://arxiv.org/abs/2601.07723 （doi:[10.48550/arXiv.2601.07723](https://doi.org/10.48550/arXiv.2601.07723)）

## ライセンス

[Apache License 2.0](LICENSE)
