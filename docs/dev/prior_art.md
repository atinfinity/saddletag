# 関連研究

SaddleTag の設計に近い既存のマーカー、校正パターン、符号化構造光を調べた記録です（Issue #16）。1 回目の調査（PR #23）に 2 回目（2026-12、PR #63）の調査を足して 1 つにまとめ、その後 3 回目（2026-12-19）の追加調査で未確認の項目を読み直しました。

> [!NOTE]
> この文書は、新規性や特許について何かを主張するものではありません。「見つからなかった」ことは「存在しない」ことを意味しません。調べた範囲と読めなかった資料は、末尾の「調べきれていない範囲」と「未確認の項目」にまとめています。

## 比較の軸

SaddleTag の設計は次の 5 点です（[アルゴリズム](algorithm.md)、`src/saddletag/__init__.py` の冒頭）。

1. 10×10 モジュールの正方形。外周 1 モジュールが黒枠。
2. 内側の 4×4 ブロックはそれぞれ 2×2 の小さなチェッカーで、**その極性（どちらの対角が白か）が 1 ビット**。どのビットの中心もサドル点（X コーナー）になる。
3. 復号は対角の差分 `(TL+BR) - (TR+BL)` で行い、しきい値が要らない。辞書は 32 ID、回転を含む最小ハミング距離 5。
4. サドル点をサブピクセル精緻化し、姿勢推定の特徴点にする。サドル点は各ビットの中心の 16 点に、隣り合うブロックの境目にできる点を加えた 24〜36 点（ID による。`_SADDLES`）。姿勢推定（`pose()`）はこのサドル点だけを使い、外枠の 4 隅は使わない。
5. 模様全体を画像に合わせ込む（ぼけ・小さいタグ向け）。

「確認」欄は、何を読んだかを表します。

- **本文**: 論文 PDF、特許の明細書、公式文書などを取得し、該当部分を読んだ。
- **一部**: 序論・関連研究・手法の節など、一部だけ読んだ。
- **要旨**: 要旨、書誌データベース、検索結果の抜粋だけ。設計の細部は未確認。
- **孫引き**: 他の文献の説明を通してだけ知っている。
- **未確認**: 書誌（題・著者・会場）以外は読めていない。

HTML 版を語で検索して該当箇所だけ読んだものは、「一部」としています。ただし Mantis Vision のファミリーの特許は、請求項を全文読んでいるので、明細書を語で検索して読んだ分も含めて「本文」としています。

## 一覧

### サドル点（交点）そのものに符号を載せるもの

| 手法 | 種類 | ビットの表し方 | 特徴点 | ID・符号 | 誤り訂正 | 確認 |
|---|---|---|---|---|---|---|
| SaddleTag | 孤立タグ | 2×2 チェッカーの極性 | サドル点 24〜36 点（各ビットの中心の 16 点を含む） | 32 ID | あり（最小距離 5） | — |
| Mantis Vision の特許 | 符号化構造光 | 極大・極小の点のまわりの 4 個の「サドル」点の白黒 | 極大・極小の点 | 32 種類の文字を De Bruijn 系列で並べた位置の符号 | 隣のサドル・極大との整合による検証（符号距離の保証はない） | 本文 |
| Xu ほか | 符号化構造光 | チェッカーの角の向き（4 通り） | チェッカーの角 | GF(4) の擬似乱数系列による位置の符号 | 記述を見つけていない | 要旨 |

### サドル点を特徴点に使うが、ビットは別の要素にあるもの

| 手法 | 種類 | ビットの表し方 | 特徴点 | ID・符号 | 誤り訂正 | 確認 |
|---|---|---|---|---|---|---|
| CALTag | 校正板 | マスの中の 4×4 の白黒セル | チェッカーの交点 | 10 ビット | なし（CRC-6 で検出のみ） | 本文 |
| ChArUco ボード | 校正板 | 白いマスの中の ArUco | チェッカーの交点（ArUco から補間） | ArUco の辞書 | ArUco の辞書による | 本文 |
| ChArUco ダイヤモンド | 孤立マーカー | 3×3 のチェッカーの中の 4 個の ArUco | 4 隅がチェッカーの交点 | ArUco の ID 4 個の組 | ArUco の辞書による | 本文 |
| PuzzleBoard | 校正板 | 辺の中央の小円の有無 | チェッカーの交点 | 位置の符号（3×3 で 18 ビット） | あり（多数決と相互相関。ボードが十分大きければ約 40% のビット誤りまで） | 本文 |
| Deltille / DelTag | 校正板 | 三角形のバーコード | モンキーサドル | 論文は AprilTag と同様の符号とする。コードの 25h7 の表では 242 符号（三角形の回転のもとでの有効性は未確認） | あり（ハミング距離 h で ⌊(h−1)/2⌋ ビット） | 本文 |
| TCAD | 校正板 | マスの中の任意の図柄 | X 接合部 | 図柄による | なし | 一部 |
| Fractal Markers | 入れ子のマーカー | ArUco 型の白黒セル | 外の 4 隅と内部の角（チェッカー型の角を含む） | 辞書なし（内側のマーカーを区別する無作為なビットとみられる） | 記述を見つけていない | 一部（III・IV 節） |
| ArDVRC | 検出法 | ArUco の白黒セル | 角を 3 種類（チェッカー型を含む）に分類 | ArUco の辞書 | ArUco の辞書による | 一部 |

### ビットがマス・形・色にあり、交点を特徴点にしないもの

| 手法 | ビットの表し方 | 特徴点 | 確認 |
|---|---|---|---|
| ArUco | 白黒セル | 外枠の 4 隅 | 一部 |
| AprilTag 3 | 白黒セル（形は柔軟） | 外枠の 4 隅 | 一部 |
| Uniform Marker Fields | 白黒の正方モジュール（4 向き De Bruijn トーラス） | モジュールの辺と消失点 | 孫引き |
| Five Shades of Grey | 灰色 5 段階のモジュール | モジュールの辺 | 孫引き |
| STag | 円の内側の 48 個の円盤 | 外の正方形と内の円 | 一部 |
| TopoTag | 連結成分の入れ子 | 連結成分の頂点 | 一部 |
| LFTag | 黒い領域の位置の小さなずれ | 未確認 | 要旨 |
| AstraTag | 三角セルの白黒（48 ビット） | 外枠の 4 隅 | 一部 |
| ChromaTag | AprilTag 型＋色 | 外枠 | 一部 |
| RUNE-Tag | 同心円上のドット | ドットの中心 | 一部 |
| Pi-Tag | 辺上のドットの間隔（複比） | ドットの中心 | 要旨 |
| CCTag | 同心の輪 | 円の中心 | 要旨 |
| X-Tag | 中央領域のまわりの黒い円 | 円 | 要旨 |
| CyberCode | 未確認 | 未確認 | 未確認 |
| Fourier tag | 未確認 | 未確認 | 孫引き |

## 最も近い先例

### 符号化構造光: サドル点・角に符号を載せるもの

#### Mantis Vision の特許（US 8090194 B2、優先日 2006-11-21）

- 出典: "3D geometric modeling and motion capture using both single and dual imaging." 発明者 Eyal Gordon, Gur Arie Bittan。https://patents.google.com/patent/US8090194B2/en 。確認: 本文（明細書、請求項、図。3 回目の調査で請求項 32 項の全文と図のシートも読んだ）。
- 投影パターンの各「特徴」は、中心の点（極大＝白か極小＝黒）と、まわりの 4 個の「サドル」点（それぞれ白か黒）の計 5 点からなり、32 種類の文字になる。明細書では、サドル点は「最大でも最小でもない明るさで、白は最大に近く、黒は最小に近い」と説明されている。
- 特徴の位置は極大・極小の点（キャリア）で決め、「残るのはサドル点を識別して特徴の種類を決めること」とある。
- 文字は De Bruijn 系列から作った 2 値の行列を菱形のタイルに写し、平滑化と 2 値化で白黒の模様にする。
- **似ている点**: サドル点の白黒をビットとして読む。サドル点が符号を担う。
- **違う点**:
  - 投影する構造光で、符号は位置を表す。孤立したタグの ID ではない。
  - US 8090194 では、位置の特徴点は極大・極小で、サドル点は識別に使う。SaddleTag ではサドル点そのものが位置の特徴点になる。
  - 請求項 32 項のどれにも "saddle" の語はない。請求項 1 は、特徴の種類をエピポーラ線で分ける構成（epipolar separation）である。
  - 誤り訂正は符号の距離で保証する形ではない。明細書に、隣のサドルと極大の既知の値を特徴の検証と誤り訂正に使う、とある。例として、4 個のサドルのうち 1 個が識別できなくても、他の 3 個が検証済みなら補える。
- サドルの「白・黒」は、サドル点の明るさの水準（白は最大に近く、黒は最小に近い）として定義されている。対角の極性（どちらの対角が白か）としての記述はない。図では、サドルはキャリア（極大・極小）の間の橋が白か黒かとして描かれている。「ビットは対角の入れ替えではなく、サドル点の明るさの水準を表す」とするのは、図と明細書からの**解釈**で、明細書がそう書いているわけではない。
- 同じファミリー（いずれも優先日 2006-11-21、題名 "3D geometric modeling and 3D video content creation"）の請求項も読んだ（確認: 本文。請求項は全文、明細書は語で検索して該当箇所）。
  - US 8538166 B2（https://patents.google.com/patent/US8538166B2/en ）の請求項 1 と 3 は、極大・極小・サドルの位置を位置決めに使う。2 枚目のパターンで極大と極小を反転させ、2 枚の画像の差から要素の位置を取り出す。このため「サドルは識別だけに使う」は 8538166 には当てはまらない。
  - US 9367952 B2、US 10140753 B2、US 10902668 B2 の請求項に "saddle" の語はない。請求項の中身はエピポーラ線の間隔、特徴の種類の繰り返し、幾何的な変形である。
  - ファミリー全体で、請求項にも明細書にも、対角の極性の記述は見つからなかった。

#### Xu, Xi, Zhang, Shi（ICRA 2010）

- 出典: "Real-time 3D shape measurement system based on single structure light pattern." ICRA 2010, pp. 121–126, doi:10.1109/ROBOT.2010.5509168。同じ著者らの雑誌版は Optics & Laser Technology 43(1), 2011, doi:10.1016/j.optlastec.2010.04.008。書誌は Crossref で確認した。確認: 要旨（IEEE の要旨の文言を検索結果の抜粋で読んだ。本文は取得できなかった）。
- 要旨によれば、チェッカーの角を基本要素にし（位置が精度よく求まるため）、角の向きで基本要素を符号化する。
- 同じ発明者の特許 WO 2012/125706 A2（Michigan State University、優先日 2011-03-15、https://patents.google.com/patent/WO2012125706A2/en ）では、記号の主軸とエピポーラ線の角度（4 通り）を GF(4) の符号とし、長さ 63 の擬似乱数系列で並べる。記号の位置は、高コントラストのチェッカーの角を Harris 法で局所的に求めて決める。確認: 本文（明細書の文章。角度の数値は抽出テキストで崩れていた）。
- **似ている点**: チェッカーの角を特徴点にし、その角に符号を載せる。
- **違う点**: 2 値の極性ではなく 4 通りの向き。構造光の位置の符号で、ID ではない。誤り訂正の記述は見つけていない。

### 平面の基準マーカー・校正板

#### CALTag（Atcheson, Heide, Heidrich, VMV 2010）

- 出典: https://www.cs.ubc.ca/labs/imager/tr/2010/Atcheson_VMV2010_CALTag/ （論文 PDF は同ページの `files/caltag.pdf`）。確認: 本文。
- チェッカーボードの各マスの中に、M×N（論文では 4×4、枠 K=2）の白黒マスで ID を入れる。16 ビットのうち 10 ビットが ID、6 ビットが CRC-6。誤り訂正はなく検出のみ。
- 校正点はチェッカーの交点（サドル点）で、サドル点検出器でサブピクセル化する。論文は「四角形の角に線をあてはめて求める方式より、サドル点検出器のほうが精度が出る」と主張している。
- 見つかった一部のマーカーから、格子全体にホモグラフィを RANSAC で合わせ、見つからなかったマスの角も補う。
- **似ている点**: チェッカーの交点を特徴点にする。ID の検出と点の局在を分ける。全体の合わせ込みで見えない点を補う。
- **違う点**: ビットはマスの**中**の白黒パターンで、交点の極性ではない。ビット自体は特徴点にならない。SaddleTag ではビットそのものがサドル点になる。

#### ChArUco ボードとダイヤモンド（OpenCV）

- 出典: OpenCV のチュートリアル "Detection of ChArUco Boards"（https://docs.opencv.org/4.x/df/d4a/tutorial_charuco_detection.html ）と "Detection of Diamond Markers"。確認: 本文（ウェブ版は取得できなかったため、OpenCV のリポジトリにある原稿 `doc/tutorials/objdetect/charuco_detection/` と `charuco_diamond_detection/` を読んだ）。学術論文としての一次資料は見つけていない。
- ボード: 「ArUco の角は精度が高くない。チェッカーの角は 2 つの黒いマスに挟まれるので精度よく求まるが、全体が見えている必要がある」とし、ArUco でチェッカーの角の位置を補間する。
- ダイヤモンド: 3×3 のチェッカーの白いマスに 4 個の ArUco を置いた 1 個のマーカー。4 隅はチェッカーの角で、ID は 4 個の ArUco の ID の組。
- **似ている点**: チェッカーの交点を高精度な特徴点にする。ダイヤモンドは 1 個の孤立マーカーで、4 隅が交点。
- **違う点**: ID は ArUco（マスの中の白黒セル）が担い、交点自体は ID を持たない。

#### PuzzleBoard（Stelldinger, Schönherr, Biermann, GCPR 2024）

- 出典: arXiv:2409.20127 https://arxiv.org/abs/2409.20127 （arXiv の注記に GCPR 2024 とある）。確認: 本文（PDF からテキストを取り出して読んだ。arXiv:2409.20127v1）。
- 普通のチェッカーボードの**辺の中央**に小さい円を置き、円の有無でビットを表す。ビットは辺の中点と両端の角の濃淡を比べて読む。基本パターンは 501×501 ピースで、2 つの (3,3)₂ De Bruijn 環で作る。3×3 で 18 ビット（向きが既知なら一意）、4×4 の 30 ビットなら常に一意。誤り訂正は、繰り返すビットの多数決と、パターンとの相互相関で行い、ボードが十分大きければ約 40% のビット誤りまで許される。
- 角は Hessian ベースのサドルフィルタで検出し、グレー値の重心でサブピクセル化する。
- 低解像度に強い。辺 5 px で格子全体が誤りなく復号され、辺 3.33 px でも、符号ビットの約 15% が誤る一方で、検出された角の位置はすべて正しかった。ChArUco で 7×7 の ArUco マーカーを確実に復号するには、通常はチェッカーの辺が 25 px 以上要ると述べているが、この主張に引用も実験も論文中に見当たらない。
- **似ている点**: チェッカーの交点を特徴点にし、小さく写っても読めることを重視する。
- **違う点**: ビットは辺の円で、交点の極性ではない。孤立したタグではなく、広い校正用の格子。

#### Fractal Markers（Romero-Ramirez, Muñoz-Salinas, Medina-Carnicer, IEEE Access 2019）

- 出典: doi:10.1109/ACCESS.2019.2951204。確認: 一部（III・IV 節。IEEE の HTML 本文）。
- ArUco 型のマーカーを入れ子にする。外の 4 隅に加えて、内部の角（白黒セルの境目にできる角）を姿勢の精緻化と遮蔽時の追跡に使う。角は 3 種類に分類され、その 1 つはチェッカー型の角（Fig. 10 の図そのものは見ていない）。
- ID は辞書ではなく、内側のマーカーどうしを区別する無作為なビット（自身の 3 通りの回転と異なることだけが条件）とみられる。照合は有効なマーカーの集合と 4 通りの向きで比べるだけで、誤り訂正の記述は見つけていない。
- **似ている点**: タグ内部の角（交点を含む）を姿勢推定に使う。
- **違う点**: ビットはセルの白黒で、交点の数や位置はビットの並びで変わる。SaddleTag は、どのビットにも必ず交点が 1 個できる。

#### ArDVRC（Schoun, Oagaz, Choi, IEEE ICIR 2021）

- 出典: "Corner-based Square Fiducial Marker Detection for Hand-manipulated AR Objects." doi:10.1109/ICIR51845.2021.00014、https://graphics.ucdenver.edu/publications/schoun_ICIR_2021.pdf 。確認: 一部（手法の節）。
- 2 値化せず、角（白・黒・チェッカー型の 3 種類）から対角の組を探してマーカーを見つける。辺の遮蔽に強くすることが目的。ID の読み取りは ArUco のまま。
- **似ている点**: 指で辺が隠れる場合を狙う（SaddleTag の `occluded=True` と同じ課題）。
- **違う点**: マーカーは ArUco で、符号化の設計ではなく検出法。

#### Deltille grids / DelTag（Ha ほか, ICCV 2017）

- 出典: https://openaccess.thecvf.com/content_iccv_2017/html/Ha_Deltille_Grids_for_ICCV_2017_paper.html 。確認: 本文。
- 正三角形のタイル模様。角は 3 本の線が交わる「モンキーサドル」で、多項式曲面のあてはめでサブピクセル化する。
- 論文の「極性（polarity）」は、あてはめた曲面から得た**交わる線の向き**で、格子の添字付けに使う。ビットではない。絶対位置は別の三角形のバーコード（DelTag）で決める。
- 論文（本文）では、DelTag は 2 値の符号を三角形に埋め込んだもので、AprilTag と同様（"similarly to AprilTags"）とある。ハミング距離 h なら ⌊(h−1)/2⌋ ビットを訂正し、⌊h/2⌋ ビットを検出できる（例 d25h7）。ID の数は論文に書かれていない。公式のコード（https://github.com/deltille/detector 、確認: 一部）を読むと、AprilTag の符号表（Tag16h5、25h7、25h9、36h9、36h11）を再利用しており、25h7 の表は 242 符号とある（おそらく d25h7 は 242 ID）。三角形の回転のもとでも最小距離 7 が保たれるかは書かれておらず、**未確認**。
- **似ている点**: サドル点を曲面のあてはめで精緻化する。
- **違う点**: 「極性」は添字付け用の向きで、データのビットではない。

#### TCAD（Xing, Yu, Ma, IROS 2017）

- 出典: "A New Calibration Technique for Multi-Camera Systems of Limited Overlapping Field-of-Views." doi:10.1109/IROS.2017.8206482、https://people.eecs.berkeley.edu/~yima/psfile/TCAD_IROS_final_1_0.pdf 。確認: 一部（序論・関連研究）。
- CALTag に似た校正板で、マスの中に 2 値の符号の代わりに手書き文字などの任意の図柄を入れ、X 接合部を方向つきの勾配フィルタで探す。
- 関連研究で、CALTag のような「マスの中のタグ」は低解像度・高雑音で弱いと整理している。
- **違う点**: ビットは持たない（図柄の照合）。

#### TopoTag（Yu, Hu, Dai）

- 出典: arXiv:1908.01450 https://arxiv.org/abs/1908.01450 。雑誌版は IEEE TVCG 27(9):3769–3780, 2021, doi:10.1109/TVCG.2020.2988466。確認: 一部（論文）。コードの配布条件は GitHub（https://github.com/herohuyongtao/topotag ）の README で確認した（確認: 本文）。研究用途に限り、商用利用は禁止。配布物は Win32 のバイナリ（DLL と LIB）、ヘッダ、モデルの .dat、test/main.cpp で、検出器のソースは含まれていない。ライセンスファイルはない。
- 白い連結成分（ノード）の入れ子で ID を表し、各ノードの頂点を姿勢推定に使う。
- **似ている点**: 四隅だけでなく、タグ内部の多数の点を姿勢推定に使う。
- **違う点**: ビットはトポロジーで、特徴点も交点ではない。

### その他のマーカー・校正パターン

- **ArUco**（Garrido-Jurado ほか, Pattern Recognition 2014, doi:10.1016/j.patcog.2014.01.005）。確認: 一部。黒枠の内側の白黒マスが 1 ビット。SaddleTag の四角形検出と黒枠は ArUco 流。違うのは、ビットがマスの色ではなく 2×2 の極性で、各ビットが交点を持つこと。
- **AprilTag 3**（Krogius, Haggenmiller, Olson, IROS 2019, https://april.eecs.umich.edu/media/pdfs/krogius2019iros.pdf ）。確認: 一部（序論）。ビットは白黒のセルで、形を柔軟にできる。AprilTag の初版と 2 は**未確認**。
- **Uniform Marker Fields**（Szentandrási ほか, ISMAR 2012）と **Five Shades of Grey**（Herout ほか, CVPR 2013）。確認: 孫引き（Paldy, CESCG 2013 と TCAD の説明。CVPR の本文は取得できなかった）。白黒（後に灰色 5 段階）のモジュールを並べ、どの窓も一意になる 4 向き De Bruijn トーラスで位置を決める。モジュールの辺と消失点から格子を求める。ビットはモジュールの色。
- **STag**（Benligiray, Topal, Akinlar, arXiv:1707.06292）。確認: 一部。円の内側の 48 個の円盤がビット。
- **LFTag**（Wang, arXiv:2006.00842）。確認: 要旨。黒い領域の小さな位置のずれでデータを表す。
- **AstraTag**（Thakur, Vrba, Saska, arXiv:2606.27566, 2026）。確認: 一部（HTML 版）。Spidron 模様の 48 個の三角セルの白黒がビット。姿勢は外枠の 4 隅。GRS 符号を名乗るが、論文の時点ではハミング距離での照合。
- **ChromaTag**（DeGol, Bretl, Hoiem, ICCV 2017）。確認: 一部。補色の対で候補を早く落とす。ビットは AprilTag 型。
- **RUNE-Tag**（Bergamasco ほか, CVPR 2011 / TPAMI 2016）、**Pi-Tag**（Bergamasco, Albarelli, Torsello, MVA 2013, doi:10.1007/s00138-012-0469-6）、**CCTag**（Calvet ほか, CVPR 2016, doi:10.1109/CVPR.2016.67）、**X-Tag**（Birdal, Dobryden, Ilic, 3DV 2016）。確認: RUNE-Tag は一部、Pi-Tag・CCTag・X-Tag は要旨。いずれも円・ドットが基本要素で、交点は使わない。
- **自己識別パターン**: Fiala & Shu（Machine Vision and Applications 19, 2008, doi:10.1007/s00138-007-0093-z）は ARTag を並べた板で、校正点は各マーカーの角。Yu & Peng (2006) はチェッカーに二重三角形を足す。どちらも CALTag 論文の説明による孫引き。
- **CyberCode**（Rekimoto, Ayatsuka, DARE 2000, doi:10.1145/354666.354667。書誌は Crossref で確認）と **Fourier tag**（TopoTag の関連研究で名前だけ見た。書誌は未確認）。初期の視覚タグとして挙がっていたため一覧に入れたが、どちらも設計を読めておらず、ビットの表し方や特徴点は未確認。確認: CyberCode は未確認、Fourier tag は孫引き。

### チェッカーボードの角検出（ID を持たないもの）

- Geiger ほか, ICRA 2012（libcbdetect）。確認: 本文（角検出と精緻化の節）。2 本のエッジの向きを持つ角のプロトタイプで角を検出し、勾配に直交する条件でサブピクセル化する。SaddleTag のサドル点の精緻化に近い発想だが、符号化とは無関係。
- Duda & Frese, BMVC 2018。確認: 要旨。局所 Radon 変換で角を検出する。
- Bennett & Lasenby, "ChESS", CVIU 118 (2014), arXiv:1301.5491。確認: 要旨。
- OCamCalib（Scaramuzza ほか, IROS 2006）。確認: 未確認。

### 特許（サドル点や交点に触れるもの）

Mantis Vision のファミリー 5 件は請求項を読みました。その他の特許の請求項は読んでいません。いずれも、関係の有無を判断したものではありません。

- 上記の Mantis Vision（US 8090194 B2 ほか）と Michigan State University（WO 2012/125706 A2）。
- Intuitive Surgical, WO 2010/078009 A1（優先日 2008-12-31）。手術器具のマーカー。ID は点の有無（6 ビットの ID と 7 ビットの検査）。角を位置決めに使い、「角はサドル点を含みうる」とある。確認: 一部。
- Waymo, US 10432912 B2（優先日 2017-09-29）。校正ターゲット。ID は環状のバーコード。マーカーの中心の十字は暗 2・明 2 の領域の交わり。確認: 一部。
- Cognex, US 9946947 B2（優先日 2012-10-31）。画像からサドル点状の構造を探して 2D コード（主に DotCode）の格子を求める。データは格子点の濃淡を読むもので、サドル点の極性からは読まない。確認: 一部。
- NVIDIA, US 11113819 B2 と US 12322114 B2（題名 "Graphical fiducial marker identification ..."）。画像から角の候補点を検出し、AprilTag・ARTag などのマーカーを識別する方法。Google Patents の本文テキスト（明細書と請求項）に "saddle" と "checker" の語は出てこない（語の検索だけで、通読はしていない）。サドル点に触れていないと見られるが、図は見ていない。確認: 一部。

## FMAC 論文が比較しているもの

- Guillaume J. Laurent, Patrick Sandoz, "FMAC: a Fair Fiducial Marker Accuracy Comparison Software", arXiv:2601.07723 [cs.CV], 2026。https://arxiv.org/abs/2601.07723 。確認: 本文（PDF からテキストを取り出して読んだ）。
- 比較対象は ArUco（OpenCV 4.13.0）、AprilTag（3.4.5）、STag、TopoTag の 4 つ。ChArUco や CALTag など、チェッカーボード・サドル点系のマーカーは比較に入っていない。
- 評価は画像 10,000 枚、6 自由度は Halton 列で標本化（奥行き 500〜1500 mm、roll と pitch は ±45°、yaw は 360°）、マーカーは 50×50 mm。`benchmarks/eval_survey.py` の fmac の条件とも矛盾しない。
- SaddleTag の比較対象（ArUco、AprilTag 3）は、このうち 2 つにあたる。STag と TopoTag は SaddleTag の評価に入っていない。
- `benchmarks/eval_survey.py fmac` の「FMAC 方式」の評価は、この論文の再現ではない。カメラパラメータと 6 自由度の走査だけを踏襲し、レイトレーシング・ピンぼけ・回折は再現していない。

## サーベイ論文（Issue #16 が挙げる参考文献）

3 件の読み方は次のとおり違います。書誌は Semantic Scholar と Crossref で確認しました（Kalaitzakis の正式な題名は Unpaywall の書誌）。

- Jurado-Rodríguez, Muñoz-Salinas, Garrido-Jurado, Medina-Carnicer, "Planar fiducial markers: a comparative study", Virtual Reality 27(3), 1733–1749 (2023), doi:10.1007/s10055-023-00772-5。確認: 本文（コルドバ大学のリポジトリにある著者の投稿版、http://hdl.handle.net/10396/33618 。表紙に Preprint submitted to Elsevier April 2022 とあり、出版版とは違いうる）。13 方式（QR、ARToolKit、ArUco、AprilTag、STag、TopoTag、DeepTag、ChromaTag、JuMarker、VuMark など）を比べており、チェッカーボード・サドル点系のマーカーは対象外（CALTag は表 1 で入手不可）。ChArUco は説明に出るだけ。結論の要点は、精度・距離・角度・速度では ArUco3 が最良、ジッタが最小で AR に推奨なのは AprilTag3、遮蔽には DeepTag。
- Kalaitzakis ほか, "Fiducial Markers for Pose Estimation", J. Intell. Robot. Syst. 101 (2021), doi:10.1007/s10846-020-01307-9。正式な題名は "Fiducial Markers for Pose Estimation: Overview, Applications and Experimental Comparison of the ARTag, AprilTag, ArUco and STag Markers"。確認: 要旨（Springer の記事ページ。本文は購読が必要）。4 つを精度・検出率・計算量で比べ、影や動きぼけを模した雑音も含む。
- Ribeiro Neto, Meiguins, Araújo, dos Santos, "Artificial Markers: A Comprehensive Systematic Review and Design Framework", ACM Computing Surveys 58(9) (2026), doi:10.1145/3793661。確認: 一部（ACM の HTML。分類の章と語の検索）。88 本の論文をスノーボール法で集め、内在的な特徴（Dimension、Chrominance、Morphology、Encode、Material）と外在的な特徴（Robustness、Detection Algorithms）で分類する。saddle、checker、X-corner、ChArUco、PuzzleBoard は全文で 0 回で、サドル点やチェッカー型のマーカーの区分はない。CALTag は、サブピクセルの特徴点の例と階層的な形態の例としてだけ出てくる。SaddleTag 型を当てはめるなら、Layout は grid、Visual Elements は矩形、Encode は numeric とみられるが、これは**推測**。

## まとめ

### 近い設計

- **サドル点・角そのものに符号を載せる**発想は、符号化構造光に先例がある。Mantis Vision の特許（サドル点の白黒で特徴の種類を表す）と、Xu ほか（チェッカーの角の向きで符号化する）。どちらも投影パターンの位置の符号で、平面の基準マーカーではない。
- **サドル点を特徴点にして ID をつける**平面のマーカー・校正板では、CALTag（マスの中に 4×4 のコード）、ChArUco（ボードとダイヤモンド）、PuzzleBoard（辺の円でビット）が近い。
- **タグ内部の多数の点を姿勢推定に使う**点は、TopoTag、Fractal Markers、CALTag に近い。
- **サドル点の精緻化**は、libcbdetect、Deltille、ChESS など、チェッカーボードの角検出に近い。

### この設計で既知の例が見つからなかった点

調べた範囲では、次の組み合わせを持つ例を見つけられませんでした。

- 平面の基準マーカーで、2×2 チェッカーの極性そのものを 1 ビットとし、**各ビットの中心がサドル点になる**（ビットが特徴点を兼ねる）。
- その極性を**対角の差分**で、しきい値なしに復号する。
- それを黒枠つきの**孤立した正方形タグ**に入れ、最小距離 5 の辞書で誤りを訂正する。
- 既知の模様全体を画像にあてはめ、ぼけ（ガウスと直線ブレ）を画像から推定する。

これは「調べた範囲で見つからなかった」だけで、「存在しない」ことは意味しません。また、「交点の白黒や向きでデータを表す」こと自体には構造光の先例があるため、それだけを新しい点とは言えません。

### 調べきれていない範囲

- 特許は、検索に出たものを読んだだけで、体系的には調べていない。
- 検索はウェブ検索と書誌 API（Crossref、Semantic Scholar、arXiv）だけ。IEEE Xplore、Google Scholar、CNKI、引用の辿り直しはしていない。
- 日本語の文献は、CiNii Research を一般的な技術語で検索し（CiNii の検索は主に題名と書誌が対象とみられる）、サドル点や X コーナーにビットを載せる視覚マーカーは、題名からは見つからなかった。J-STAGE は検索 API がエラーを返し、ウェブの検索結果も検索語が反映されず、検索できなかった。本文や要旨までは調べていない。中国語は 1 回だけ検索した。

## 未確認の項目

- サーベイ: Kalaitzakis ほか 2021 の本文（要旨まで）、Ribeiro Neto ほか 2026 の未読の節（誤り訂正・ハミング距離に触れる箇所など）。
- 本文を読めていない一次資料: Xu ほか（ICRA 2010、OL&T 2011）、Uniform Marker Fields（ISMAR 2012）、Five Shades of Grey（CVPR 2013）、X-Tag、Fiala & Shu、Yu & Peng、Duda & Frese、ChESS、OCamCalib、AprilTag（初版・2）、CyberCode、Fourier tag（書誌も未確認）。
- DelTag の三角形の回転のもとでの最小距離、Fractal Markers の Fig. 10 の角の分類の図。
- J-STAGE の検索（検索できていない）。日本語の文献の本文と要旨。CiNii で近い分野として出た「De Bruijn Sequenceパターンに基づく平面校正冶具による多視点距離画像の統合」（2007）は、模様がチェッカーかどうかが未確認。
- Mantis のファミリー以外の特許の請求項。
