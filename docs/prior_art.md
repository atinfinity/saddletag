# 先行研究の調査

SaddleTag の設計に近い既存のマーカー・校正パターンを調べた記録です。Issue #16 の成果物です。

> [!NOTE]
> この文書は、新規性や特許について何かを主張するものではありません。「見つからなかった」ことは「存在しない」ことを意味しません。調べた範囲と、読めなかったものを末尾にまとめています。

## 比較の軸

SaddleTag の設計は次の 5 点です（`README.md`、`src/saddletag/__init__.py` 冒頭）。

1. 10×10 モジュールの正方形。外周 1 モジュールが黒枠。
2. 内側の 4×4 ブロックはそれぞれ 2×2 の小さなチェッカーで、**その極性（どの対角が白か）が 1 ビット**。
3. 復号は対角の差分 `(TL+BR) - (TR+BL)` で行い、しきい値が要らない。
4. 各ビットの中心（サドル点）をサブピクセル精緻化し、特徴点にする。
5. 模様全体を画像に合わせ込む（ぼけ・小さいタグ向け）。

「確認」欄は、何を読んだかを表します。

- **本文**：論文 PDF などを取得し、該当部分を読んだ。
- **一部**：序論・関連研究など一部だけ読んだ。
- **要旨**：要旨や検索結果の抜粋だけ。設計の細部は未確認。

## 最も近い 3 件

### CALTag（Atcheson, Heide, Heidrich, VMV 2010）

- 出典：https://www.cs.ubc.ca/labs/imager/tr/2010/Atcheson_VMV2010_CALTag/ （論文 PDF は同ページの `files/caltag.pdf`）。確認：本文。
- チェッカーボードの各マスの中に、M×N（論文では 4×4、枠 K=2）の白黒マスで ID を入れる。16 ビットのうち 10 ビットが ID、6 ビットが CRC-6。誤り訂正はなく検出のみ。
- 校正点はチェッカーの交点（サドル点）で、サドル点検出器でサブピクセル化する。「四角形の角に線をあてはめて求める方式より、サドル点検出器のほうが精度が出る」と論文は主張している。
- 見つかった一部のマーカーから、格子全体にホモグラフィを RANSAC で合わせ、見つからなかったマスの角も補う。
- **似ている点**：チェッカーの交点を特徴点にする。ID 検出と点の局在を分ける。全体の合わせ込みで見えない点を補う。
- **違う点**：ビットはマスの**中**の白黒パターンで、交点の極性ではない。ビット自体は特徴点にならない。SaddleTag ではビットそのものがサドル点になる。

### PuzzleBoard（Stelldinger, Schönherr, Biermann, 2024）

- 出典：arXiv:2409.20127 https://arxiv.org/abs/2409.20127 。確認：一部（HTML 版を要約ツール経由で読んだ。細部の数値は原文での再確認が望ましい）。
- 普通のチェッカーボードの**辺の中央**に小さい円を置き、円の有無でビットを表す。3×3 の部分から 18 ビットで位置が決まる。ビットは辺の中点と両端の角の濃淡の比較で読む。
- 角は Hessian ベースのサドルフィルタで検出し、グレー値の重心でサブピクセル化する。隣接関係から格子を組み立て、ビットを多数決して基本パターンと相関で照合する。
- 低解像度に強い（辺 5 px で誤りなく復号、3.33 px で約 15% のビット誤り）、ChArUco では 7×7 の ArUco マーカーを確実に復号するのに、通常はチェッカーの辺が 25 px 以上要ると述べている。
- **似ている点**：チェッカーの交点（サドル点）を特徴点にし、部分的にしか見えなくても位置が決まる。小さく写っても読める点を重視している。
- **違う点**：ビットは辺の円で、交点の極性ではない。1 枚の孤立したタグではなく、広い校正用の格子。

### TopoTag（Yu, Hu, Dai。IEEE TVCG 27(9), 2021 と検索結果にある。arXiv 初版は 2019）

- 出典：arXiv:1908.01450 https://arxiv.org/abs/1908.01450 。確認：本文（一部）。コードの配布条件（検索結果には研究用途限定とあった）は、配布ページで確認していないため**未確認**。
- 黒い領域の中の白い連結成分（ノード）の個数・入れ子（トポロジー）で ID を表し、全ビットを ID に使える（回転判別用のビットを取らない）。
- 各ノードの頂点を特徴点に使い、四隅だけでなく多数の点で姿勢を求める。
- 遮蔽には「主要なトポロジー構造が保たれる限り」耐えるとされる。
- **似ている点**：四隅の 4 点だけでなく、タグ内部の多数の点を姿勢推定に使う。
- **違う点**：ビットはトポロジー（連結成分の有無）で、サドル点ではない。特徴点も交点ではなく連結成分の頂点。なお DeepTag（arXiv:2105.13731）はこれを「固定領域を持つチェッカーボード型マーカー」と説明するが、それは DeepTag の分類で、TopoTag 本文の主張とは別。

## 校正パターン系（チェッカーボードの交点を使うもの）

### ChArUco（OpenCV）

- 出典：OpenCV の ChArUco 検出チュートリアル（https://docs.opencv.org/4.x/df/d4a/tutorial_charuco_detection.html ）。確認：**要旨**。取得を試みたが 403 または Cloudflare の確認画面で本文を読めなかった。検索結果の抜粋で確認したのは、「ArUco マーカーでチェッカーボードの位置を決め、マーカーから ChArUco の角を補間する。普通のチェッカーボードは全体が見えている必要があるが、ChArUco は部分的な視野でも使える」という点まで。一次論文は見つけていない。
- 構成上、ID は ArUco マーカー（ビットは白黒マスの中）が持ち、校正点はチェッカーの交点。
- **似ている点**：チェッカーの交点を高精度な特徴点にする。
- **違う点**：ID は別の ArUco マーカーが担い、交点自体は ID を持たない。PuzzleBoard の論文は、7×7 の ArUco 部分の復号に大きな解像度が要ると指摘している（上記）。

### Deltille grids / DelTag（Ha, Perdoch, Alismail, Kweon, Sheikh, ICCV 2017）

- 出典：https://openaccess.thecvf.com/content_iccv_2017/html/Ha_Deltille_Grids_for_ICCV_2017_paper.html （PDF を取得して読んだ）。確認：本文。
- 正三角形のタイル模様。角は 3 本の線が交わる「モンキーサドル」で、多項式曲面のあてはめでサブピクセル化する。
- 論文の「極性（polarity）」は、あてはめた曲面から得た**交わる線の向き（角度）**で、格子の一部が見えている場合の添字付けに使う。ビットを表すものではない。絶対位置の特定には別途、三角形のバーコード（DelTag）を使う。
- **似ている点**：サドル点を多項式曲面のあてはめで精緻化する。
- **違う点**：「極性」は添字付け用の向きで、データのビットではない。絶対 ID はバーコード側が担う。

### 自己識別チェッカーボード系（Fiala & Shu 2008 ほか）

- Fiala & Shu, "Self-identifying patterns for plane-based camera calibration", Machine Vision and Applications 19 (2008). DOI 10.1007/s00138-007-0093-z。確認：**要旨**（検索結果の抜粋）。ARTag のマーカーを並べた板で校正する。校正点は各マーカーの角で、チェッカーの交点ではないと CALTag 論文が整理している（CALTag 論文 2 章。この整理を介した確認）。
- CALTag の関連研究にある Yu & Peng (2006) は、チェッカーボードの角と中央に二重三角形を足して位置決めする。全体が見えている必要があり、向きも一意に決まらないと CALTag 論文が述べている（孫引き。原文は未確認）。

### チェッカーボードの角検出（ID を持たないもの）

- Geiger ほか, "Automatic camera and range sensor calibration using a single shot", ICRA 2012（libcbdetect）。 https://www.cvlibs.net/publications/Geiger2012ICRA.pdf 。確認：本文（角検出と精緻化の節）。2 本のエッジの向きを持つ角のプロトタイプで角を検出し、勾配に直交する条件でサブピクセル化し、エッジの向きも精緻化する。ID・ビットはない。SaddleTag のサドル点の精緻化に近い発想（交点＋2 本の線）だが、符号化とは無関係。
- Duda & Frese, "Accurate detection and localization of checkerboard corners for calibration", BMVC 2018。確認：**要旨**（検索結果の抜粋）。局所 Radon 変換をボックスフィルタで近似する角検出器。ID はない。
- Bennett & Lasenby, "ChESS", CVIU 118 (2014), arXiv:1301.5491。確認：**要旨**。チェッカーボードの頂点だけに反応する高速な検出器。ID はない。
- OCamCalib（Scaramuzza ほか, IROS 2006）。確認：**未確認**に近い。検索で二次資料（他論文による説明）を見ただけで、角抽出の仕組みは確認できなかった。

## マーカー系（ビットを別の形で表すもの）

### ArUco（Garrido-Jurado ほか, Pattern Recognition 2014）

- 出典：doi:10.1016/j.patcog.2014.01.005 。確認：一部（序論・符号化の節を、公開されている PDF から読んだ）。
- 黒枠の内側に N×N の白黒マスを並べ、マスの白黒が 1 ビット。ID の距離を最大化する辞書生成と、色分割による遮蔽マスクが特徴。特徴点は主に四隅。
- SaddleTag は、四角形検出と黒枠の考え方は ArUco 流（README でも比較している）。違うのは、ビットがマスの色ではなく 2×2 の極性で、各ビットが交点を持つこと。

### AprilTag / AprilTag 2 / AprilTag 3

- AprilTag 3 の「柔軟なレイアウト」は Krogius, Haggenmiller, Olson, IROS 2019 https://april.eecs.umich.edu/media/pdfs/krogius2019iros.pdf 。確認：一部（序論）。枠の外側にデータビットを置く、円形・中空など、タグの形を自由にできる。ビットは白黒のセル。
- AprilTag（Olson 2011）と AprilTag 2（Wang & Olson 2016）の原論文は**未確認**（上記論文と、ほかの論文での説明を通して知っているのみ）。
- 特徴点は四隅が中心。SaddleTag は内側に 16 個の追加の点を持つ。

### STag（Benligiray, Topal, Akinlar, 2019）

- 出典：arXiv:1707.06292 。確認：本文（一部）。
- 外側の正方形の枠で検出・粗い射影変換を求め、内側の円形の枠で姿勢を安定させる。ビットは円の内側に敷き詰めた円盤（48 個）で、白黒。ビットは特徴点ではない。
- 違い：ビットが特徴点にならない。内側の円の枠で補正する点は、模様全体の合わせ込みとは別の手法。

### ChromaTag（DeGol, Bretl, Hoiem, ICCV 2017）

- 出典：https://openaccess.thecvf.com/content_ICCV_2017/papers/DeGol_ChromaTag_A_Colored_ICCV_2017_paper.pdf 。確認：一部（序論・関連研究）。
- 補色の対（LAB の A/B チャンネル）で偽の候補を早く落とし、グレースケールで精密に位置を決める。速さが主眼（700 fps 超とされる）。ビットは AprilTag 型。
- 違い：色を使う。SaddleTag は白黒のみ。

### RUNE-Tag（Bergamasco ほか, CVPR 2011 / TPAMI 2016）

- 出典：https://cvg.cit.tum.de/_media/spezial/bib/bergamasco-pami16.pdf 。確認：一部（序論）。
- 円形のドットを同心円状に並べ、巡回符号で ID を表す。ドットの中心（楕円の中心）が特徴点で、遮蔽に強い（検索結果の抜粋では、RUNE-129 が 50% 遮蔽まで 100% 認識とされるが、論文では確認していない）。
- 違い：ドットが基本要素で、交点ではない。遮蔽に強い点は、SaddleTag の「枠が欠けると弱い」とは逆の長所。

### X-Tag（Birdal, Dobryden, Ilic, 3DV 2016）

- 出典：https://campar.in.tum.de/pub/tbirdal20163dv/tbirdal20163dv.pdf 。確認：**要旨**（検索結果の抜粋のみ。PDF は取得できなかった）。
- 黒い中央領域のまわりに、ランダムに並べた 5 個以上の黒い円を置く。復号は幾何ハッシュ・ハフ投票に似た検索。
- 名前の「X」と、X-corner の関係は未確認。上の要旨からは、交点を使う設計とは読み取れなかった。

## FMAC 論文が比較しているもの

- Guillaume J. Laurent, Patrick Sandoz, "FMAC: a Fair Fiducial Marker Accuracy Comparison Software", arXiv:2601.07723 [cs.CV], 2026（v1、2026-01-12）。https://arxiv.org/abs/2601.07723 、doi:10.48550/arXiv.2601.07723 。確認：本文（HTML 版を要約ツール経由で）。
- 比較対象は ArUco（OpenCV 4.13.0）、AprilTag（3.4.5）、STag、TopoTag の 4 つ。ChArUco や CALTag など、チェッカーボード・サドル点系のマーカーは比較に入っていない（CALTag は参考文献にあるだけ）。
- この文書での扱い：SaddleTag の比較対象（ArUco、AprilTag 3）は FMAC の 4 つのうち 2 つにあたる。STag と TopoTag は SaddleTag の評価に入っていない。

## サーベイ論文（Issue #16 が挙げる参考文献）

いずれも本文を読めていない（Springer は認証画面へのリダイレクト、ACM は 403）。検索結果の抜粋で分かる範囲だけを書く。

- Kalaitzakis ほか, "Fiducial Markers for Pose Estimation", J. Intell. Robot. Syst. 101 (2021), doi:10.1007/s10846-020-01307-9。確認：**要旨**。ARTag、AprilTag、ArUco、STag の 4 つを比較している。チェッカーボード・サドル点系は比較対象に入っていない（検索結果の抜粋による）。
- Jurado-Rodríguez ほか, "Planar fiducial markers: a comparative study", Virtual Reality (2023), doi:10.1007/s10055-023-00772-5。確認：**未確認**。論文自体の要旨も取れず、他の論文が「ArUco が総じて良い成績」と紹介していることを知っただけ。
- "Artificial Markers: A Comprehensive Systematic Review and Design Framework", ACM Computing Surveys 58(9) (2026), doi:10.1145/3793661。確認：**要旨**。88 本の論文をスノーボール法で集め、形態とアルゴリズムの分類と設計指針を示すとのこと。分類のどこに SaddleTag 型が入るかは未確認。

これらを読めば、本文で触れていない近い設計（例：AprilGrid、LFTag、Pi-Tag、CCTag）が見つかる可能性がある。

## まとめ

### 近い設計

- **サドル点を特徴点にして、ID をつける**という大きな枠は、CALTag（マスの中に 4×4 のコード）と PuzzleBoard（辺の円でビット）が近い。ChArUco もチェッカーの交点を使う点では近い。
- **タグ内部の多数の点を姿勢推定に使う**点は TopoTag と CALTag（各マーカーが 4 つの角を持つ）に近い。
- **サドル点の精緻化**（2 本の線の交点としての扱い）は libcbdetect、Deltille、ChESS など、チェッカーボードの角検出に近い。

### この設計で既知の例が見つからなかった点

調べた範囲では、次の組み合わせを持つ例を見つけられなかった。

- 2×2 チェッカーの極性そのものを 1 ビットとし、**各ビットの中心がサドル点になる**（ビットが特徴点を兼ねる）。
- その極性を**対角の差分**で、しきい値なしに復号する。
- それを黒枠つきの**孤立した正方形タグ**（ArUco 風の四角形検出）に入れる。
- 既知の模様全体を画像にあてはめ、ぼけ（ガウスと直線ブレ）を画像から推定する。

ただし、これは「調べた範囲で見つからなかった」だけで、「存在しない」ことは意味しない。

### 調べきれていない範囲

- サーベイ 3 件（上節）の本文。
- 一次資料を本文で読めていないもの：ChArUco の出典、X-Tag、Fiala & Shu、Duda & Frese、ChESS、OCamCalib、AprilTag（初版・2）、Yu & Peng。
- 上記のうち PuzzleBoard と FMAC は、要約ツール経由で読んでいるため、数値などは原文での再確認が必要。
- 特許文献は調べていない。検索に次の 2 件が出た。US 11113819（NVIDIA、"Graphical fiducial marker identification suitable for augmented reality, virtual reality, and robotics"、2019 年出願）と、その継続とみられる US 12322114。検索結果の抜粋では、画像から角の候補点を検出し、AprilTag・ARTag・ARToolKit などのマーカーを識別する方法とのこと。請求項や本文は読んでおらず、SaddleTag との関係は不明。
- 検索はウェブ検索のみ。IEEE Xplore、Google Scholar、引用の辿り直しはしていない。2D コード（QR 系）、AR 用のマーカー全般、校正用のコード化パターン（位相シフト、de Bruijn、Uniform Marker Fields、Dothraki など。PuzzleBoard の関連研究に名前が出るのみ）は調べていない。
- 日本語・中国語の文献は調べていない。
- 「極性でビットを表す」という言い回し以外の用語（例：交点の向き、X 接合部のコード、コード化された X-corner）での検索は 1 回だけ。
