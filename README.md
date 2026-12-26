# SaddleTag

*A square fiducial marker whose 16 data bits are saddle points (checker crossings), with a detector in Python + OpenCV + numpy. The pose is estimated from the 24 to 36 sub-pixel saddle points inside the tag, not only from its 4 corners. All numbers so far come from synthetic images. Documentation is in Japanese: <https://atinfinity.github.io/saddletag/>*

ビットそのものをサドル点（チェッカー模様の交点）にした正方形のフィデューシャルマーカーと、その検出器の試作です。Python + OpenCV + numpy だけで動きます。

![難しい条件での検出例（合成画像）](https://atinfinity.github.io/saddletag/saddletag_hard_cases.png)

難しい条件での検出例です（合成画像で、実機ではありません）。ぼけ（σ=3 px）、直線ブレ（12 px）、白飛び（×1.7）、内側 20% の遮蔽、2.5 m の遠方、60° の傾き、75° の傾き、円盤状の強いピンぼけ（半径 1 モジュール）、辺 10% の遮蔽（`occluded=True`。既定でも読めます）、24 px の直線ブレ（`strong_blur=True`）、円筒に沿って曲がった紙（端の接線の角 23°）、日中の窓を背にした強い逆光（窓の外の空がタグの白の 64 倍明るい）です。緑が四隅を結ぶ枠、マゼンタが読み取ったサドル点、左下の「19 of 20 OK」などは、その条件で作った合成画像 20 枚のうち、正しい ID を返し（別の ID はなし）、四隅が正解から平均 3 px 以内だった枚数です。各条件の 1 枚目をそのまま載せていて、検出できた画像を選んではいません。条件の詳細は [評価](https://atinfinity.github.io/saddletag/user/evaluation/#難しい条件での検出例) にあります。

![合成動画での追跡結果](https://atinfinity.github.io/saddletag/saddletag_tracking.gif)

合成動画（実機ではありません）を `st.Tracker()` で追跡した結果です。5 枚のタグが傾き・距離を変えながら動き、全フレームで ID が正しく読めています（60 フレーム、960×540）。条件の詳細は [評価](https://atinfinity.github.io/saddletag/user/evaluation/#図) にあります。

> [!IMPORTANT]
> 性能の数値はすべて合成画像での結果です。実機のカメラや印刷物では未検証です。

## 特長

- 4×4 = 16 ビットの各ビットが 2×2 の小さなチェッカーで、全ビットの中心がサブピクセル特徴点（サドル点）になる。辞書は 32 ID、回転を含む最小ハミング距離 5、2 ビットまで訂正。
- **姿勢の点が多い**: AprilTag や ArUco のように外枠の 4 隅ではなく、内部のサドル点（ID によって 24〜36 点）から姿勢を求める。
- **しきい値を使わない読み取り**: 各ビットは対角どうしの明るさの差の符号で読むので、白飛びやむらで明るさがずれても値が変わりにくい（タグの候補を探す段では二値化を使う）。
- **ぼけたまま合わせ込む**: ぼけたタグは、既知の模様全体をガウス＋直線ブレのモデルで画像に合わせ込む。
- 板や箱に並べた複数のタグから、1 つの姿勢を求められる。`st.Layout`（タグの配置）と `Layout.pose(dets, K, dist)` で、小さいタグの傾きの取り違えも減る（合成画像での結果）。
- 動画では `st.Tracker()` が前フレームの周辺だけを探す。追跡中に指が枠にかかったタグは、その周辺だけ自動で読み直す。1 枚の画像でも、何も見つからなかったフレームだけ、枠の一部が隠れたタグを自動で立て直す（`occluded=False` で止める）。魚眼・広角レンズ（`lens=...`）の読み直しもある。
- Python + OpenCV + numpy だけで動き、`pip install saddletag` で入る。1280×720 の鮮明な画像で 1 フレーム約 2.3 ms（Apple M3、単一スレッド）。

![同じ傾いたタグで、AprilTag と ArUco が使う外枠の 4 隅（左）と、SaddleTag が使う内部のサドル点（右）](https://atinfinity.github.io/saddletag/img/pose_points.png)

![並進誤差の比較（距離 2.5 m、ガウスぼけ σ=3 px、直線ブレ 12 px、白飛び 1.7 倍。対数目盛の横棒）](https://atinfinity.github.io/saddletag/img/error_chart.png)

2 枚とも合成画像（実機ではありません）です。上は姿勢に使う点の違い（左は外枠の 4 隅、右は内部のサドル点）、下は並進誤差の中央値（小さいほど良い）です。

合成画像での比較（AprilTag 3 は tag36h11、ArUco は OpenCV の DICT_6X6_250。タグ 100 mm 角、ぼけ・ブレ・白飛びは距離 0.75 m）:

| 条件 | 指標 | SaddleTag | AprilTag 3 | ArUco |
|---|---|---|---|---|
| 距離 2.5 m | 並進誤差 mm | 0.73 | 1.9 | 31 |
| ガウスぼけ σ=3 px | 並進誤差 mm | 0.06 | 0.42 | 8.5 |
| 直線ブレ 12 px | 並進誤差 mm | 0.34 | 0.66 | 17 |
| 白飛び ゲイン 1.7 倍 | 並進誤差 mm | 0.14 | 6.4 | 8.8 |
| タグの内側を 20% 遮蔽 | 検出率 % | 100 | 2 | 8 |
| 辺を 10% 遮蔽 | 検出率 % | 90 | 12 | 10 |
| 魚眼 180°・画面の端（`lens=...`） | 検出率 % | 68 | 20 | 0 |

- 辺 10% の遮蔽は、SaddleTag の既定（何も見つからなかったフレームだけ枠を立て直す。`occluded=True` でも同じ 90%）の値です。`occluded=False` では 2% です。`lens=...` の行は、SaddleTag だけ読み直しを有効にした結果です。AprilTag 3 と ArUco には同じ立て直し・読み直しを掛けていません。
- すべて合成画像での結果で、実機では未検証です。条件の詳細と乱数シードによる幅は [評価](https://atinfinity.github.io/saddletag/user/evaluation/) にあります。

### 苦手なこと

- ID は 32 個です（AprilTag の tag36h11 は 587 個、DICT_6X6_250 は 250 個）。同時に使うタグが数十枚を超える用途には向きません。
- 大きく傾けると ArUco より落ちます。画面に出したタグを映り込みのある状態で 70° 以上傾けた場合に差が大きく（1.0 m・75° で 60%、ArUco は 70%。70° では 92% と 97%）、紙でも 75° では既定の検出率が 74%（ArUco は 84%）です。
- 紙のタグが窓を背にして暗く写る逆光では、ふつうの二値化だけでは、窓がタグの後ろにあるときに読めません（合成。タグの白が窓のないときより 4 段暗く写る EV-4 の窓がタグの後ろにあるときは 15%、ArUco は 67%）。明るい画素を除いて見直すと 86% に上がります。この見直しは、何も見つからなかったフレームでは既定で走り、`backlight=True` ならほかのタグが読めたフレームでも走ります（画面の 2% 以上が飽和した画像は検出が約 2.5 倍遅くなります）。6 段暗く写る EV-6 も、暗いタグに合わせた最後の見直しで 0% から 89% になります（窓の輝度がタグの白の 256 倍で 8 段暗い EV-8 は読めません）。別の ID は返しません。定数の大半が推測のモデルでの比較で、実機では未検証です。
- 円盤状の強いピンぼけ（半径がモジュールの 1 倍）では、検出率が 4 割ほどに落ちます（鮮明な画像は 96%。ArUco は 20%）。別の ID は返しません。
- 直線ブレのある画像では、処理時間が鮮明な画像の約 2 倍になります（1280×720 の直線ブレ 12 px で 4.4 ms。ArUco も同じ 4.4 ms）。

詳しくは [既知の弱点](https://atinfinity.github.io/saddletag/user/limitations/) にあり、全体の見どころはプロジェクトページの [トップ](https://atinfinity.github.io/saddletag/) にあります。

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
| [使い方](https://atinfinity.github.io/saddletag/user/usage/) | マーカーの生成、`detect` の引数の一覧、戻り値、コマンドライン |
| [レンズの歪みと魚眼](https://atinfinity.github.io/saddletag/user/lens/) | 歪みの補正の手順、魚眼・広角画像をそのまま読む `lens=` |
| [検出の引数](https://atinfinity.github.io/saddletag/user/detect-options/) | `detect` の引数ごとの働き、費用、使いどころ |
| [姿勢と配置](https://atinfinity.github.io/saddletag/user/pose/) | `pose`、`poses`、誤差の見積もり `pose_cov`、複数のタグの配置 `Layout` |
| [動画 Tracker](https://atinfinity.github.io/saddletag/user/tracker/) | 動画での追跡、見失ったときの探し直し、動きのゆがみの補正 |
| [階調と調整用の定数](https://atinfinity.github.io/saddletag/user/tuning/) | `set_gamma` と、書き換えられる定数 |
| [API リファレンス](https://atinfinity.github.io/saddletag/user/api/) | 公開の関数・クラス・定数の書式、引数、戻り値、例外 |
| [評価](https://atinfinity.github.io/saddletag/user/evaluation/) | 合成画像での評価（AprilTag 3、ArUco との比較）、自然画像での誤検出 |
| [既知の弱点](https://atinfinity.github.io/saddletag/user/limitations/) | 苦手な条件と、その測定 |
| [アルゴリズム](https://atinfinity.github.io/saddletag/dev/algorithm/) | マーカーの設計と、検出の各段階 |
| [アーキテクチャ](https://atinfinity.github.io/saddletag/dev/architecture/) | モジュール構成、データの流れ、定数の置き場所 |
| [開発](https://atinfinity.github.io/saddletag/dev/development/) | 開発環境、テスト、CI、ベンチマークの再現 |
| [実機での撮影](https://atinfinity.github.io/saddletag/dev/field-test/) | カメラの校正と撮影の手順 |
| [関連研究](https://atinfinity.github.io/saddletag/dev/prior_art/) | 近い設計の調査 |

リンク先はサイトのページです。同じ文書はリポジトリの `docs/` にあり、一覧は `docs/README.md` です。

## 主な制限

枠が欠ける遮蔽、強い直線ブレ（24 px。見直しなしで 65%、見直すと 91%）、画面に出したタグの大きな傾きと映り込み（1.0 m・75° の画面＋映り込みは既定で 60%、80° は 25%）、小さいタグと込み入った背景、近くの大きいタグと一緒に写った遠くの小さいタグ（既定の `detect` では、近いタグが読めると落としやすい。`far_tags=True` で改善し、`Tracker` は既定で使う）、紙のタグが窓を背にする逆光、タグが 1 つも写らないフレームの時間（強いブレ・逆光・小さいタグ・枠の隠れたタグを自動で見直すので約 2 倍。`strong_blur=False, backlight=False, far_tags=False, occluded=False` で止められる）、魚眼の周辺、ID が 32 個だけ、実機は未検証、などがあります。詳しくは [既知の弱点](https://atinfinity.github.io/saddletag/user/limitations/) を参照してください。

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
