# SaddleTag

*A square fiducial marker whose 16 data bits are saddle points (checker crossings), with a detector in Python + OpenCV + numpy. The pose is estimated from the 24 to 36 sub-pixel saddle points inside the tag, not only from its 4 corners. All numbers so far come from synthetic images. Documentation is in Japanese: <https://atinfinity.github.io/saddletag/>*

ビットそのものをサドル点（チェッカー模様の交点）にした正方形のフィデューシャルマーカーと、その検出器の試作です。Python + OpenCV + numpy だけで動きます。

![合成画像での検出結果](https://atinfinity.github.io/saddletag/saddletag_detection.png)

合成画像（実機ではありません）に 3 枚のタグを置いた検出結果です。緑が四隅を結ぶ枠、マゼンタがサドル点、ラベルが ID、矢印が推定した姿勢です。図の読み方は [評価](https://atinfinity.github.io/saddletag/user/evaluation/#図) にあります。

![合成動画での追跡結果](https://atinfinity.github.io/saddletag/saddletag_tracking.gif)

合成動画（実機ではありません）を `st.Tracker()` で追跡した結果です。5 枚のタグが傾き・距離を変えながら動き、全フレームで ID が正しく読めています（60 フレーム、960×540）。条件の詳細は [評価](https://atinfinity.github.io/saddletag/user/evaluation/#図) にあります。

> [!IMPORTANT]
> 性能の数値はすべて合成画像での結果です。実機のカメラや印刷物では未検証です。

## 特長

- 4×4 = 16 ビットの各ビットが 2×2 の小さなチェッカーで、全ビットの中心がサブピクセル特徴点（サドル点）になる。姿勢は外枠の 4 隅ではなく、内部のサドル点（ID によって 24〜36 点）から求める。
- 復号は対角の差分で、しきい値が要らない。辞書は 32 ID、回転を含む最小ハミング距離 5、2 ビットまで訂正。
- ぼけ・ブレ・白飛びに強い。ぼけたタグは、既知の模様全体をガウス＋直線ブレのモデルで画像に合わせ込む（合成画像で、ガウスぼけ σ=3 px の並進誤差 0.06 mm、AprilTag 3 は 0.42 mm）。
- 動画では `st.Tracker()` が前フレームの周辺だけを探す。指が枠にかかったタグ（`occluded=True`）や魚眼・広角レンズ（`lens=...`）の読み直しもある。
- 1280×720 の鮮明な画像で 1 フレーム約 2.1 ms（Apple M3、単一スレッド）。

## インストール

```sh
pip install saddletag
```

開発するときは、リポジトリを clone して `uv sync`（または `pip install .`）で入れます。依存の OpenCV は `opencv-python` です。`opencv-python-headless` などほかの OpenCV を使っている場合は [はじめに](https://atinfinity.github.io/saddletag/user/getting-started/#1-インストール) を参照してください。

### 対応プラットフォーム

Python 3.12 以上が要ります。CI では 3.12、3.13、3.14 で確かめています。SaddleTag 本体は Python だけで書かれているので CPU や OS を問いません。実際に入るかどうかは、依存の numpy と `opencv-python` の wheel があるかで決まります。

| OS | arm64 | x86_64 | 確認状況 |
|---|---|---|---|
| Linux（glibc） | ○ | ○ | x86_64 と arm64 を CI で確認（arm64 は Jetson、Raspberry Pi 64bit などが該当） |
| macOS | ○（Apple Silicon） | ○（Intel） | arm64 は CI と手元で確認。x86_64 は未確認 |
| Windows | ○ | ○ | 未確認 |

- `opencv-python` の最新版の wheel は macOS 15 以降向けです。それより古い macOS では、pip が古い版の OpenCV を選んで入れます。
- Alpine などの musl 系 Linux には `opencv-python` の wheel がありません。Debian や Ubuntu 系を使ってください。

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

手元で動かす手順は [はじめに](https://atinfinity.github.io/saddletag/user/getting-started/) にあります。

## ドキュメント

サイト: <https://atinfinity.github.io/saddletag/>（`docs/` と同じ内容を検索つきで読めます）

| 文書 | 内容 |
|---|---|
| [はじめに](https://atinfinity.github.io/saddletag/user/getting-started/) | インストール、タグの印刷、1 枚の画像での検出、姿勢推定、動画での追跡 |
| [マーカーの作り方](https://atinfinity.github.io/saddletag/user/markers/) | マーカーの各部分、作り方（`saddletag gen`）、大きさの選び方、印刷と画面表示の注意 |
| [使い方](https://atinfinity.github.io/saddletag/user/usage/) | API（`detect` の引数、戻り値、`Tracker`、レンズモデル、調整用の定数） |
| [評価](https://atinfinity.github.io/saddletag/user/evaluation/) | 合成画像での評価（AprilTag 3、ArUco との比較）、自然画像での誤検出 |
| [既知の弱点](https://atinfinity.github.io/saddletag/user/limitations/) | 苦手な条件と、その測定 |
| [アルゴリズム](https://atinfinity.github.io/saddletag/dev/algorithm/) | マーカーの設計と、検出の各段階 |
| [アーキテクチャ](https://atinfinity.github.io/saddletag/dev/architecture/) | モジュール構成、データの流れ、定数の置き場所 |
| [開発](https://atinfinity.github.io/saddletag/dev/development/) | 開発環境、テスト、CI、ベンチマークの再現 |
| [実機での撮影](https://atinfinity.github.io/saddletag/dev/field-test/) | カメラの校正と撮影の手順 |
| [関連研究](https://atinfinity.github.io/saddletag/dev/prior_art/) | 近い設計の調査 |

リンク先はサイトのページです。同じ文書はリポジトリの `docs/` にあり、一覧は `docs/README.md` です。

## 主な制限

枠が欠ける遮蔽、強い直線ブレ（24 px）、画面に出したタグの大きな傾きと映り込み（`tilted=True` で改善。1.0 m・70° の画面＋映り込みは 11% から 79%、速度は 1080p で約 1.95 倍）、小さいタグと込み入った背景、魚眼の周辺、ID が 32 個だけ、実機は未検証、などがあります。詳しくは [既知の弱点](https://atinfinity.github.io/saddletag/user/limitations/) を参照してください。

## 関連研究

チェッカーの交点（サドル点）を特徴点にするマーカー・校正板には CALTag、ChArUco、PuzzleBoard などがあり、交点の白黒や向きに符号を載せる方式は符号化構造光に先例があります。SaddleTag との違い、調べた範囲、読めなかった資料は [関連研究](https://atinfinity.github.io/saddletag/dev/prior_art/) にまとめています。

> [!NOTE]
> この調査は、新規性や特許について何かを主張するものではありません。調べた範囲で見つからなかったことは、存在しないことを意味しません。

評価の一部（`benchmarks/eval_survey.py fmac`）は、次の論文のカメラパラメータと 6 自由度の走査を踏襲しています（論文の再現ではありません。[評価](https://atinfinity.github.io/saddletag/user/evaluation/) を参照）。

## 参考文献

1. Guillaume J. Laurent, Patrick Sandoz. "FMAC: a Fair Fiducial Marker Accuracy Comparison Software." arXiv:2601.07723 [cs.CV], 2026. https://arxiv.org/abs/2601.07723 （doi:[10.48550/arXiv.2601.07723](https://doi.org/10.48550/arXiv.2601.07723)）

## ライセンス

Copyright 2026 atinfinity

[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)（[LICENSE](https://github.com/atinfinity/saddletag/blob/main/LICENSE)、[NOTICE](https://github.com/atinfinity/saddletag/blob/main/NOTICE)）
