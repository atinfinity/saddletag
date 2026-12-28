"""姿勢の誤差の見積もり（Detection.pose_cov、Layout.pose の cov）を、合成画像の実際の誤差と比べる評価 (#229)。

場面: 640x480、f = 600、タグ 50 mm 1 枚。一辺 20 / 24 / 30 / 40 / 55 / 80 / 130 / 200 px、傾き 0〜5 / 20 / 40 / 60 度（±5 度）、
ぼけ 0.6 / 1.5、ノイズ 2 / 5、背景 255 / 110 / 30 を一様に引く。背景は一様な明るさ、実機の画像は使わない。
場面 i の乱数は default_rng([seed, i]) で、部分に分けて回しても、全体を 1 本で回しても同じ場面になる。
誤差 e = (R_推定 R_真^T の回転ベクトル, t_推定 - t_真) を共分散で測った値を d2 = e^T cov^-1 e（自由度 6）とする。

  python benchmarks/eval_pose_cov.py run --what single --seed S --n 3200 [--offset 0] --out 部分.jsonl
  python benchmarks/eval_pose_cov.py run --what occ    --seed S --n 600 --out ...      （C7: 枠の 1 辺か角を灰色で隠す、55〜200 px）
  python benchmarks/eval_pose_cov.py run --what layout --seed S --n 1000 --out ...     （C9: eval_layout.py の場面）
  python benchmarks/eval_pose_cov.py run --what calib  --seed S --n 800 --out ...      （報告だけ: 焦点距離を 1% 違えた K を渡す）
  python benchmarks/eval_pose_cov.py run --what line   --seed S --n 800 --out ...      （報告だけ: 直線ブレ）
  python benchmarks/eval_pose_cov.py table 部分1.jsonl ... [--speed speed.json] [--write]
  python benchmarks/eval_pose_cov.py speed [--out speed.json] [--n 300]

main との対比（#249。同じ画像を main の src と今の src の両方で測って差を出し、受け入れ基準の案の全項目を判定する）:

  python benchmarks/eval_pose_cov.py batch --outdir D --main-src <main の src> [--main-rev b2eaa74] --seeds 777 [--what single occ layout line layoutbg dark bend]
  python benchmarks/eval_pose_cov.py run --what single --seed S --n 3200 --part 0/8 --main-src <main の src> --out D/x.jsonl   （batch が呼ぶ 1 部分。--what に layoutbg・dark もある）
  python benchmarks/eval_pose_cov.py cmp D/*.jsonl [--bend D] [--speed speed.json] [--expect-same]
  SPEED_LOCK=<ファイル> python benchmarks/eval_pose_cov.py speed --main-src <main の src> --lock 名前 --out speed.json

  layoutbg = 背景 255/110/30/0、ぼけ 0.6/1.5/2.25 を振った Layout（余白 1）。dark = 暗い縁の 420 条件（eval_dark_edge の場面）。
  bend = eval_bend_pose の gen を main と今の src で回して cmp --bend で読む。対比つきの run は行ごとに main の値を持ち、
  <out>.meta.json に両方の src の指紋を書く（main と今の src が同じ場所・同じ内容・--main-rev と違うときは止める）。

#256 の判定（cmp --target-fix。--kind-changes とは同時に使えない。既定の判定は変えない）:
  対象の検出 = 密な合わせ込みを試して捨てた（blur が None で iso がある）、weak でない検出（main の側だけで決める）。対象の検出は動いてよく、
  完全一致（E1・E2・E3・X1・X2）は main に対象の検出がない場面だけに掛ける。そのかわり、全場面に E0（変わった検出は全部 main で対象の検出）、
  D0（検出の数と ID の一覧が同じ）、E4（読み = ID・hamming・四隅・H が同じ検出は、対象かどうかによらず pose・poses・cov・印が完全一致）、
  HM0（読みが変わった検出で hamming が増えない）を掛ける。対象の中は K0〜K5（single・tgt・dark）、G1・G3（single）、G2（tgt）、H1・H2（shade）、
  H3（occs = 小さいタグの遮蔽。読みが同じ検出は完全一致、対象の検出は悪くなっていない）で判定する。件数が足りない項目は「判定なし」（合格にしない）と出し、
  マージを止めない判定なし（暗い縁の K、H3・H3w）とそれ以外（止める）を分けて数える。OR1・OR1s・OR2・OR2b（向きと印）は single・tgt・shade・dark・occs をまたいで数える。
  trk・trks（Tracker の段。同じタグ・同じ姿勢で雑音だけ引き直した 4 枚を順に入れ、3 枚目以降の Tracker.pose・pose_cov を見る）は TR1〜TR4 で判定し、
  trkg（single の場面を 5 フレーム。1 乱数 1500 場面）は TR5・TR5b（はっきり読める一般のタグに、新しい印が余計に付かない・pose が悪くならない）で判定する。
  trkm・trksm（1 フレーム 0.3 px の平行移動つき）は同じ数を表に出すだけで合否に入れない。--diff-rev・--speed を付けないときは E7・T2 を「未測定」の判定なしにする。
  python benchmarks/eval_pose_cov.py batch --outdir D --main-src <main の src> --seeds 777 --target-fix [--resume] --what single dark tgt shade occs trk trks trkm trksm trkg trkgm trke trkn trkd
  python benchmarks/eval_pose_cov.py cmp D/*.jsonl --target-fix --tuning
  数の定数（CMP_N_TF・CHG_CRIT・TRK_CRIT・OR1S_MAX・OR2_MIN・S13_MAX）はまだ固定ではない。予行とユーザーの判断で変わりうる。

C8（Tracker）と C10（今の動作）は tests/test_pose_cov.py と既存の試験で見る。C11 は speed。1 行 = 1 場面。
table は seed ごとに集計し、全部の seed で満たしたものを合格とする。

#263 で変えた判定（道具の穴をふさぐ。検出器は変えない。#253 の最終確認は 4 項目が不合格で、例外としてマージした（記録はそのまま）。）:
  KX: 同じ ID の検出は ID で組にする（並び順では組にしない）。種類が変わった検出は hamming も変わってよい（hamming は KH が見る）。
      検出が 1 つ出入りする場面は、残りの検出の全部が上の規則で説明できるときだけ "gl"。同じ ID が 2 つ以上残る場面は説明できない。
  KH（新）: 組になった検出で、補正なし（hamming 0）と補正 1 までの利用者について、失うタグの数 <= 得るタグの数（増えた検出のうち見せたタグ）。
  B2・B3: sig・sig_all が同じ場面は今までどおり厳密に一致。違う場面は B2d（回転・奥行きの悪化）、B2s（違う場面の割合 0.5% 以下）、B3d（被覆）で見る。
  この読み直しは「道具が壊れていないか」の確認で、新しい基準の検証ではない（設計は #253 の数字を見たあとに書いた）。
"""
import argparse
import contextlib
import hashlib
import importlib
import json
import os
import sys
import time
from pathlib import Path

for _v in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):    # numpy を読む前に 1 スレッドにする
    os.environ[_v] = "1"

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import saddletag as st  # noqa: E402
import eval_layout as L  # noqa: E402

cv2.setNumThreads(1)
RESULTS = Path(__file__).resolve().parent / "results"
K, SIZE, M = L.K, 0.05, st.M
CHI95, CHI999 = 12.59, 22.46
PX = (20, 24, 30, 40, 55, 80, 130, 200)
TILT = (0, 20, 40, 60)
BLUR = (0.6, 1.5)
NOISE = (2, 5)
BG = (255, 110, 30)
ROT_BAD = 5.0
I3, Z3 = np.eye(3), np.zeros(3)
GRAY = 128.0
FINAL_SEEDS = (293641, 915382)     # 最終の判定に使う乱数。調整には使わない
SCENES = {"single": 3200, "occ": 600, "layout": 1000}
SPEED_EXTRA_MS = 0.15              # C11: pose_cov は poses() の中央値 + この値以下

# 受け入れ基準（issue #229 に貼った表と同じ値）
CRIT = {
    "C1": dict(lo=0.90, hi=0.99),
    "C2": dict(small=0.84, mid=0.87, big=0.93),
    "C3": dict(each=0.88),
    "C4": dict(comp_lo=0.4, comp_hi=1.4, med_d2=0.3),
    "C5": dict(unflagged=0.002, flagged=0.85),
    "C6": dict(px40=0.03, px80=0.005),
    "C7": dict(cover=0.85),
    "C9": dict(lo=0.85, hi=0.995),
}


def rodr(v):
    return cv2.Rodrigues(np.asarray(v, float).reshape(3, 1))[0]


def logR(R):
    return cv2.Rodrigues(R)[0].ravel()


def err6(r, t, R0, t0):
    return np.r_[logR(rodr(r) @ R0.T), np.ravel(t) - np.ravel(t0)]


def _d2(C, e):
    return float(e @ np.linalg.solve(C, e))


# ------------------------------------------------------------------ 場面
def _draw(rng, px, tilt, blur, noise, bg):
    tid = int(rng.integers(0, 32))
    R0, t0 = L.look_pose(rng, L.F * SIZE / px, tilt + rng.uniform(-5, 5) if tilt else rng.uniform(0, 5), px * 0.8 + 10)
    return tid, R0, t0


def _poly(R0, t0, xs, ys):
    """タグの面の多角形（モジュール単位、中心が原点）の画素座標。"""
    X = np.array([[x, y, 0.0] for x, y in zip(xs, ys)]) * (SIZE / M)
    q = (X @ R0.T + t0) @ K.T
    return (q[:, :2] / q[:, 2:]).astype(np.float32)


def occlude(img, R0, t0, rng, noise):
    """枠の 1 辺（枠 1 モジュール + 外側 0.5）か角（2x2 モジュール）を、灰色（128 + ノイズ）で隠す。"""
    h = M / 2 + 0.5
    k = int(rng.integers(4))
    if rng.random() < 0.5:                                     # 辺
        poly = [(-h, -h), (h, -h), (h, -M / 2 + 1.0), (-h, -M / 2 + 1.0)]
    else:                                                      # 角
        poly = [(-h, -h), (-M / 2 + 1.5, -h), (-M / 2 + 1.5, -M / 2 + 1.5), (-h, -M / 2 + 1.5)]
    c, s = np.cos(k * np.pi / 2), np.sin(k * np.pi / 2)
    xs = [c * x - s * y for x, y in poly]
    ys = [s * x + c * y for x, y in poly]
    m = np.zeros(img.shape, np.uint8)
    cv2.fillConvexPoly(m, np.round(_poly(R0, t0, xs, ys) * 16).astype(np.int32), 1, cv2.LINE_8, 4)
    out = img.astype(np.float64)
    out[m > 0] = GRAY + rng.normal(0, noise, int(m.sum()))
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def line_blur(img, rng):
    """直線ブレ: 長さ 5〜9 px、向きは乱数の一様なカーネル。"""
    n = int(rng.integers(5, 10))
    ker = np.zeros((n, n), np.float32)
    ker[n // 2, :] = 1.0 / n
    a = rng.uniform(0, 180)
    Mx = cv2.getRotationMatrix2D(((n - 1) / 2, (n - 1) / 2), a, 1.0)
    ker = cv2.warpAffine(ker, Mx, (n, n), flags=cv2.INTER_LINEAR)
    return cv2.filter2D(img, -1, ker / ker.sum(), borderType=cv2.BORDER_REPLICATE)


SMALL_PX = (24, 30, 40, 55)
SHADE_PX = (24, 30, 40, 55, 80)


def _frame_rng(seed, i, frame):
    """Tracker の段（#256）の 2 フレーム目以降の乱数。0 フレーム目は場面の乱数のまま（tgt・shade と同じ画像）。"""
    return np.random.default_rng([seed, i, 258, frame])


# 手持ちのカメラで 30 fps の動き（Tracker の段の trkgm・trkm・trksm）。1 フレームあたりの変化で、符号は場面ごとに乱数（rng [seed, i, 259]）。
# 画像は 640x480 で、動画の評価（eval_camera_video: 1280x720、30 fps、遅い 3.25・速い 11.75 px/フレーム）の遅い方を、画像の幅の比（1/2）で縮めた 1.6 px/フレームより少し速い 2 px/フレームにした。
# 面内回転 0.5 度/フレーム（15 度/秒）は手首を回す程度、拡大縮小 0.4%/フレーム（12%/秒）は腕を前後に動かす程度、傾き 0.4 度/フレーム（12 度/秒）は手首をひねる程度。
# 5 フレームの合計は 8 px・2.5 度・2%・2 度で、フレームごとの真値を作り直す。
MOTION = dict(px=2.0, roll=0.5, scale=0.004, tilt=0.4)


def _moved(R0, t0, frame, move, seed=0, i=0):
    """フレーム frame のタグの姿勢（R, t）: move が真なら、1 フレームあたり MOTION だけ、画像内の平行移動（向きは乱数）・タグの面内回転・拡大縮小（奥行き）・傾き（タグの面内の軸まわり）が変わる。
    タグの中心の画像内の位置は、平行移動の分だけ動く（回転・傾きでは動かない）。frame = 0 や move = 0 は静止。"""
    if not (frame and move):
        return R0, t0
    r = np.random.default_rng([seed, i, 259])
    ang, ph, sg = r.uniform(0, 2 * np.pi), r.uniform(0, 2 * np.pi), r.choice([-1.0, 1.0], 3)
    R = R0 @ rodr(np.array([np.cos(ph), np.sin(ph), 0.0]) * np.radians(MOTION["tilt"] * sg[0] * frame)) @ rodr([0, 0, np.radians(MOTION["roll"] * sg[1] * frame)])
    c = K @ t0
    uv = c[:2] / c[2] + frame * MOTION["px"] * np.array([np.cos(ang), np.sin(ang)])
    return R, np.linalg.inv(K) @ np.r_[uv, 1.0] * (t0[2] * (1 + MOTION["scale"] * sg[2] * frame))


def small_scene(seed, i, what="tgt", frame=0, move=0.0):
    """#253 の足す場面 tgt: 周りが暗く（背景 30）ぼけの大きい（1.5）小さいタグ（24〜55 px）。乱数は [seed, i, 256]（同じ場面を前の評価と同じに作る）。
    what="occs"（#256 の H3）: 同じ大きさのタグで、ぼけ・背景は乱数から選び、枠の一部を `occlude` で隠す（隠し方は occ と同じ）。
    frame > 0（Tracker の段）: 同じタグ・同じ姿勢で、ノイズだけ引き直した画像。move > 0 なら、そのうえで 1 フレームあたり move px だけ平行移動する
    （返す t0 はそのフレームの位置。静止の move = 0 は前と同じ）。"""
    rng = np.random.default_rng([seed, i, 256])
    px = float(rng.choice(SMALL_PX))
    tilt = float(rng.choice(TILT))
    blur, noise, bg = float(rng.choice(BLUR)), float(rng.choice(NOISE)), float(rng.choice(BG))      # 乱数の進み方を前の評価と同じにする
    if what != "occs":
        blur, bg = 1.5, 30.0
    tid, R0, t0 = _draw(rng, px, tilt, blur, noise, bg)
    if frame:
        rng = _frame_rng(seed, i, frame)
        R0, t0 = _moved(R0, t0, frame, move, seed, i)
    img = L.render([(tid, I3, Z3, SIZE)], R0, t0, blur, noise, rng, bg)
    if what == "occs":
        img = occlude(img, R0, t0, rng, noise)
    return img, tid, R0, t0, dict(seed=seed, i=i, what=what, px=px, tilt=tilt, blur=blur, noise=noise, bg=bg)


def shade_scene(seed, i, frame=0, move=0.0):
    """#253 の足す場面 shade: タグの上を、ぼけと同じ幅の影の縁（明るさ 0.5〜0.75 倍）が横切る。乱数は [seed, i, 256]（前の評価と同じ場面）。
    frame > 0（Tracker の段）: 同じタグ・姿勢・影で、ノイズだけ引き直した画像。move > 0 ならタグだけ平行移動する（影は画像に固定）。"""
    from scipy.special import erf
    rng = np.random.default_rng([seed, i, 256])
    px = float(rng.choice(SHADE_PX))
    tilt = float(rng.choice(TILT))
    blur, noise, bg = float(rng.choice(BLUR)), float(rng.choice(NOISE)), float(rng.choice(BG))
    tid, R0, t0 = _draw(rng, px, tilt, blur, noise, bg)
    img = L.render([(tid, I3, Z3, SIZE)], R0, t0, blur, 0.0, rng, bg).astype(np.float64)
    c = K @ t0
    c = c[:2] / c[2]                                      # 画像の中のタグの中心
    a = rng.uniform(0, 2 * np.pi)
    n = np.array([np.cos(a), np.sin(a)])
    off = rng.uniform(-0.3, 0.3) * px
    f = rng.uniform(0.5, 0.75)
    if frame:
        rng = _frame_rng(seed, i, frame)
        R0, t0 = _moved(R0, t0, frame, move, seed, i)
        img = L.render([(tid, I3, Z3, SIZE)], R0, t0, blur, 0.0, rng, bg).astype(np.float64)
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    w = 0.5 * (1 + erf(((xx - c[0]) * n[0] + (yy - c[1]) * n[1] - off) / max(blur, 0.5) / np.sqrt(2)))
    img = np.clip(img * (1 - w * (1 - f)) + rng.normal(0, noise, img.shape) + 0.5, 0, 255).astype(np.uint8)
    return img, tid, R0, t0, dict(seed=seed, i=i, what="shade", px=px, tilt=tilt, blur=blur, noise=noise, bg=bg)


def single_scene(seed, i, what, frame=0, move=0.0):
    if what in ("tgt", "occs"):
        return small_scene(seed, i, what, frame, move)
    if what == "shade":
        return shade_scene(seed, i, frame, move)
    rng = np.random.default_rng([seed, i])
    pxs = tuple(p for p in PX if p >= 55) if what == "occ" else PX
    px = float(rng.choice(pxs))
    tilt = float(rng.choice(TILT))
    blur, noise, bg = float(rng.choice(BLUR)), float(rng.choice(NOISE)), float(rng.choice(BG))
    tid, R0, t0 = _draw(rng, px, tilt, blur, noise, bg)
    if frame and what == "single":                       # trkg（Tracker の段・一般のタグ）: 同じタグ・同じ姿勢で、ノイズだけ引き直した画像（frame = 0 は前と同じ）
        rng = _frame_rng(seed, i, frame)
        R0, t0 = _moved(R0, t0, frame, move, seed, i)
    img = L.render([(tid, I3, Z3, SIZE)], R0, t0, blur, noise, rng, bg)
    if what == "occ":
        img = occlude(img, R0, t0, rng, noise)
    elif what == "line":
        img = line_blur(img, rng)
    return img, tid, R0, t0, dict(seed=seed, i=i, what=what, px=px, tilt=tilt, blur=blur, noise=noise, bg=bg)


def _covmod(mod):
    return importlib.import_module(mod.__name__ + "._cov")


def _is_target(d):
    """#256 の対象の検出: 密な合わせ込みを試して捨てた（blur が None で iso がある）、weak でない検出。"""
    return bool(d.blur is None and getattr(d, "iso", None) is not None and not getattr(d, "_weak", False))


def _frame(dets, ok_ids):
    """1 枚の画像の検出の一覧の量（#256）: 全検出の数 nall、ok_ids にない ID の数 nwrong、検出ごとの指紋 dp と、対象の検出かどうか dks。"""
    return dict(nall=len(dets), nwrong=sum(int(d.id) not in ok_ids for d in dets), dp=[_dsig([d]) for d in dets],
                dks=[_is_target(d) for d in dets])


def _single_fields(mod, d, Kc, R0, t0, probe=False):
    """検出 d（モジュール mod のもの）の誤差の行。probe のときは、main との完全一致を見るための量（bn・q・ch・ph）も足す。"""
    sols = d.poses(Kc, None, SIZE)
    C, amb = d.pose_cov(Kc, None, SIZE)
    e = err6(sols[0][0], sols[0][1], R0, t0)
    out = dict(d2=_d2(C, e), z=(e / np.sqrt(np.diag(C))).tolist(), amb=bool(amb),
               rot=[float(np.degrees(np.linalg.norm(err6(s[0], s[1], R0, t0)[:3]))) for s in sols],
               sd_rot=float(np.degrees(np.sqrt(np.trace(C[:3, :3])))), sd_tz=float(np.sqrt(C[5, 5]) / t0[2] * 100),
               tz=float(e[5] / t0[2] * 100), te=[float(v / t0[2] * 100) for v in e[3:]],
               meas=bool(_covmod(mod)._is_measured(d)), weak=bool(getattr(d, "_weak", False)), tg=_is_target(d))
    if probe:
        out.update(_probe(mod, d, Kc, C, amb, sols))
        out["ce"] = _corner_err(d, R0, t0)
    return out


def run_single(seed, i, what, main=None):
    """main: `_load_main` で読んだ main のモジュール。あれば同じ画像を main でも測り、row["main"] に入れる（今の行のキーは変えない）。"""
    img, tid, R0, t0, row = single_scene(seed, i, what)
    return _single_on(img, tid, R0, t0, row, seed, i, what, main)


def _single_on(img, tid, R0, t0, row, seed, i, what, main):
    dets = st.detect(img)
    ds = [d for d in dets if d.id == tid]
    row["det"] = len(ds)
    Kc = K.copy()
    if what == "calib":                                         # 焦点距離を ±1% 違えた K を渡す（向きは乱数）
        Kc[:2, :2] *= 1.01 if np.random.default_rng([seed, i, 7]).random() < 0.5 else 0.99
    if main is not None:
        row["dsig"] = _dsig(dets)
        row["dk"], row["tid"] = _dk(dets), int(tid)
        row.update(_frame(dets, {int(tid)}))
        dm = main.detect(img)
        dsm = [d for d in dm if d.id == tid]
        row["main"] = dict(det=len(dsm), dsig=_dsig(dm), dk=_dk(dm), **_frame(dm, {int(tid)}))
        if len(dsm) == 1:
            row["main"].update(_single_fields(main, dsm[0], Kc, R0, t0, True))
            if what != "calib":
                row["main"]["tp"] = _trk(main, img, tid)
    if len(ds) != 1:
        return row
    row.update(_single_fields(st, ds[0], Kc, R0, t0, main is not None))
    if main is not None and what != "calib":
        row["tp"] = _trk(st, img, tid)
    return row


def _one_tag_rows(lay, good):
    """配置内の検出したタグを 1 枚ずつ Layout.pose に渡した結果（使ったタグ 1 枚）: 姿勢・cov の指紋、Layout の印、同じタグの Detection.pose_cov の印。"""
    out = []
    for d in good:
        p = lay.pose([d], K)
        if p is None:
            continue
        size = lay._tags[d.id][2]
        out.append(dict(id=int(d.id), used=len(p.ids), ph=_h(p.rvec, p.tvec), ch=_h(p.cov), amb=bool(p.ambiguous),
                        dflag=bool(d.pose_cov(K, None, size)[1])))
    return out


def _layout_fields(lay, dets, vis, R0, t0, probe=False):
    good = [d for d in dets if d.id in vis]
    out = dict(ndet=len(good))
    if probe:
        out["one"] = _one_tag_rows(lay, good)
    p = lay.pose(dets, K) if len(good) >= 2 else None
    if p is None:
        return out
    shown = {d.id for d in good}
    out["used"] = len([k for k in p.ids if k in shown])
    e = np.r_[logR(rodr(p.rvec) @ R0.T), p.tvec.ravel() - t0]
    out.update(d2=_d2(p.cov, e), z=(e / np.sqrt(np.diag(p.cov))).tolist(), amb=bool(p.ambiguous),
               rot=float(np.degrees(np.linalg.norm(e[:3]))))
    if probe:
        out["ph"] = _h(p.rvec, p.tvec) + repr(tuple(int(k) for k in p.ids))
    return out


def run_layout(seed, i, what="layout", main=None):
    """what = layoutbg: 背景 255/110/30/0、ぼけ 0.6/1.5/2.25 を振った Layout（余白 1）。"""
    with _layout_axes(what == "layoutbg"):
        img, lay, R0, t0, vis, row, rng = L.scene(seed, i)
    row["what"] = what
    dets = st.detect(img)
    if main is not None:
        row["dsig"], row["dk"], row["vis"] = _dsig(dets), _dk(dets), sorted(int(v) for v in vis)
        row.update(_frame(dets, {int(k) for k in lay._tags}))
        dm = main.detect(img)
        old = sys.modules[main.__name__ + ".layout"].Layout.__new__(sys.modules[main.__name__ + ".layout"].Layout)
        old.__dict__.update(lay.__dict__)
        row["main"] = dict(dsig=_dsig(dm), dk=_dk(dm), **_frame(dm, {int(k) for k in lay._tags}), **_layout_fields(old, dm, vis, R0, t0, True))
    row.update(_layout_fields(lay, dets, vis, R0, t0, main is not None))
    return row


def cmd_run(a):
    t0 = time.time()
    main = _setup_compare(a) if a.main_src else None
    if a.part:
        k, nn = (int(v) for v in a.part.split("/"))
        if not 0 <= k < nn:
            sys.exit("--part I/N: 0 <= I < N が要る")
        lo, hi = a.offset + a.n * k // nn, a.offset + a.n * (k + 1) // nn
    else:
        lo, hi = a.offset, a.offset + a.n
    _wait_lock()
    for old in (a.out, a.out + ".meta.json"):       # 前の回の同じ名前の出力は、この run が作り直す（途中で落ちても古い jsonl が残らない）
        if Path(old).exists():
            Path(old).unlink()
    with open(a.out + ".part", "w") as f:       # 途中で止まった出力を、そろった出力と取り違えないように、終わってから名前を変える（batch --resume が使う）
        for i in range(lo, hi):
            cv2.setRNGSeed((a.seed * 100003 + i) % 2147483647)
            if a.what in ("layout", "layoutbg"):
                row = run_layout(a.seed, i, a.what, main)
            elif a.what == "dark":
                row = run_dark(a.seed, i, a.per, main)
            elif a.what in TRK_WHATS:
                row = run_trk(a.seed, i, a.what, main)
            elif a.what in STAGE_WHATS:
                row = run_stage(a.seed, i, a.what, main)
            else:
                row = run_single(a.seed, i, a.what, main)
            f.write(json.dumps(row) + "\n")
            f.flush()
    os.replace(a.out + ".part", a.out)
    if main is not None:
        Path(a.out + ".meta.json.part").write_text(json.dumps(a._meta))
        os.replace(a.out + ".meta.json.part", a.out + ".meta.json")
    print(f"seed {a.seed} {a.what} scenes {lo}..{hi - 1}: {time.time() - t0:.0f} s -> {a.out}")


# ------------------------------------------------------------------ 集計と判定
def _stats(S):
    """曖昧でない検出 S（行のリスト）の d2 の割合などの数字。"""
    if not S:
        return dict(n=0, cover=float("nan"), cover999=float("nan"), med_d2=float("nan"), comp=[float("nan")] * 6)
    d2 = np.array([r["d2"] for r in S])
    z = np.array([r["z"] for r in S])
    return dict(n=len(S), cover=float(np.mean(d2 <= CHI95)), cover999=float(np.mean(d2 <= CHI999)),
                med_d2=float(np.median(d2) / 5.35), comp=[float(v) for v in np.sqrt(np.median(z ** 2, 0) / 0.455)])


def _cov_of(S, lo=0, hi=1e9):
    return _stats([r for r in S if lo <= r["px"] <= hi]) if any(lo <= r["px"] <= hi for r in S) else None


def judge_single(rows):
    """C1〜C6（what = single の行、検出できた場面）。戻り値: {番号: dict(values=..., passed=...)} と報告だけの数字。"""
    D = [r for r in rows if r["det"] == 1]
    U = [r for r in D if not r["amb"]]
    out = {}
    s = _stats(U)
    out["C1"] = dict(values=dict(cover=s["cover"], n=s["n"]), passed=CRIT["C1"]["lo"] <= s["cover"] <= CRIT["C1"]["hi"])
    empty = dict(cover=float("nan"))                  # その大きさの検出が 0 件なら、落ちずに不合格（nan の比較は偽）
    sm, mi, bg = (_cov_of(U, lo, hi) or empty for lo, hi in ((20, 30), (40, 55), (80, 200)))
    c2 = CRIT["C2"]
    out["C2"] = dict(values=dict(small=sm["cover"], mid=mi["cover"], big=bg["cover"]),
                     passed=sm["cover"] >= c2["small"] and mi["cover"] >= c2["mid"] and bg["cover"] >= c2["big"])
    per_bg = {b: _stats([r for r in U if r["bg"] == b])["cover"] for b in BG}
    out["C3"] = dict(values={f"bg{int(b)}": v for b, v in per_bg.items()}, passed=min(per_bg.values()) >= CRIT["C3"]["each"])
    c4 = CRIT["C4"]
    out["C4"] = dict(values=dict(comp_min=min(s["comp"]), comp_max=max(s["comp"]), med_d2=s["med_d2"]),
                     passed=min(s["comp"]) >= c4["comp_lo"] and max(s["comp"]) <= c4["comp_hi"] and s["med_d2"] >= c4["med_d2"])
    sw = [r for r in D if len(r["rot"]) == 2 and r["rot"][0] > ROT_BAD and r["rot"][1] < ROT_BAD]
    unfl = sum(not r["amb"] for r in sw)
    c5 = CRIT["C5"]
    fl = 1 - unfl / len(sw) if sw else 1.0
    out["C5"] = dict(values=dict(unflagged_frac=unfl / len(U), swaps=len(sw), flagged=fl),
                     passed=unfl / len(U) <= c5["unflagged"] and fl >= c5["flagged"])
    a40 = [r["amb"] for r in D if r["px"] >= 40]
    a80 = [r["amb"] for r in D if r["px"] >= 80]
    out["C6"] = dict(values=dict(amb40=float(np.mean(a40)), amb80=float(np.mean(a80))),
                     passed=float(np.mean(a40)) <= CRIT["C6"]["px40"] and float(np.mean(a80)) <= CRIT["C6"]["px80"])
    rep = dict(cover999=s["cover999"], comp=s["comp"], n_det=len(D), n_scenes=len(rows),
               amb_by_px={int(p): float(np.mean([r["amb"] for r in D if r["px"] == p])) for p in PX if any(r["px"] == p for r in D)},
               cover_by_bg=per_bg, measured_frac=float(np.mean([r["meas"] for r in D])),
               tz_ratio_by_bg={int(b): float(np.sqrt(np.mean([r["z"][5] ** 2 for r in U if r["bg"] == b]))) for b in BG},
               cover_from_H=_stats([r for r in U if not r["meas"]])["cover"], cover_measured=_stats([r for r in U if r["meas"]])["cover"])
    return out, rep


def judge_other(rows, what):
    """C7 and C9 are judged as the criteria are worded: every detection with a `d2` (C7), every detection of a scene with
    2 or more tags detected (C9), `ambiguous` or not. The numbers without the ambiguous ones are reported next to them."""
    D = [r for r in rows if r.get("d2") is not None]
    if not D:
        return None, {}
    U = [r for r in D if not r["amb"]]
    cov_all = lambda S: float(np.mean([r["d2"] <= CHI95 for r in S])) if S else float("nan")
    if what == "occ":
        return dict(values=dict(cover=cov_all(D), n=len(D), cover_unflagged=cov_all(U), amb=float(np.mean([r["amb"] for r in D]))),
                    passed=cov_all(D) >= CRIT["C7"]["cover"]), {}
    if what == "layout":
        D2 = [r for r in D if r["ndet"] >= 2]
        U2 = [r for r in D2 if not r["amb"]]
        if not D2:
            return None, {}
        c = CRIT["C9"]
        s2 = _stats(D2)
        return dict(values=dict(cover=cov_all(D2), n=len(D2), cover_unflagged=cov_all(U2), amb=float(np.mean([r["amb"] for r in D2])),
                                comp_max=max(s2["comp"])), passed=c["lo"] <= cov_all(D2) <= c["hi"]), {}
    if not U:
        return None, {}
    s = _stats(U)
    return None, dict(cover=s["cover"], cover999=s["cover999"], comp=s["comp"], n=s["n"], n_all=len(D),
                      amb=float(np.mean([r["amb"] for r in D])))


def cmd_table(a):
    rows = [json.loads(line) for p in a.files for line in open(p) if line.strip()]
    if not rows:
        sys.exit("測定の行が 1 つもない")
    seeds = sorted({r["seed"] for r in rows})
    res = {}
    for sd in seeds:
        res[sd] = {}
        for what in ("single", "occ", "layout", "calib", "line"):
            S = [r for r in rows if r["seed"] == sd and r["what"] == what]
            if not S:
                continue
            ids = [r["i"] for r in S]
            if len(set(ids)) != len(ids):
                sys.exit(f"seed {sd} {what}: 同じ場面が重複している")
            if what == "single":
                j, rep = judge_single(S)
                res[sd]["single"] = dict(scenes=len(S), judge=j, report=rep)
            else:
                j, rep = judge_other(S, what)
                res[sd][what] = dict(scenes=len(S), judge=j, report=rep)
    print("| 番号 | " + " | ".join(f"seed {sd}" for sd in seeds) + " | 合否 |")
    print("|---|" + "---|" * (len(seeds) + 1))
    allpass, seen = True, []

    def line(name, getj):
        nonlocal allpass
        cells, ok = [], True
        for sd in seeds:
            j = getj(sd)
            if j is None:
                cells.append("未測定")
                ok = False
                continue
            ok &= j["passed"]
            cells.append(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in j["values"].items()))
        allpass &= ok
        seen.append((name, ok))
        print(f"| {name} | " + " | ".join(cells) + f" | {'合格' if ok else '不合格'} |")

    for c in ("C1", "C2", "C3", "C4", "C5", "C6"):
        line(c, lambda sd, c=c: res[sd].get("single", {}).get("judge", {}).get(c))
    line("C7", lambda sd: res[sd].get("occ", {}).get("judge"))
    print("| C8 | tests/test_pose_cov.py |" + " |" * len(seeds))
    line("C9", lambda sd: res[sd].get("layout", {}).get("judge"))
    print("| C10 | 既存の試験と差分 |" + " |" * len(seeds))
    speed = json.load(open(a.speed)) if a.speed else None
    if speed:
        keys = ("detect_ratio", "tracker_ratio")
        if all(k in speed for k in keys):
            ok = speed["extra_ms"] <= SPEED_EXTRA_MS and all(abs(speed[k] - 1) <= 0.02 for k in keys)
            note = ""
        else:
            ok, note = False, "（detect と Tracker.update の main との比が未測定）"
        allpass &= ok
        print("| C11 | " + ", ".join(f"{k}={v:.4g}" for k, v in speed.items() if k != "calls" and not isinstance(v, str)) + note + " |"
              + " |" * len(seeds) + f" {'合格' if ok else '不合格'} |")
    else:
        print("| C11 | 未測定（--speed がない） |" + " |" * len(seeds))
    full = tuple(seeds) == tuple(sorted(FINAL_SEEDS)) and all(
        {r["i"] for r in rows if r["seed"] == sd and r["what"] == w} == set(range(n)) for sd in seeds for w, n in SCENES.items())
    print("C1〜C7・C9 と C11（測った場合）の合否:", "全部合格" if allpass else "不合格あり", "(最終の乱数、全部の場面)" if full else "(最終の乱数の全部の場面ではない)")
    print("報告だけの数字:")
    for sd in seeds:
        print(f"-- seed {sd}")
        for what, v in res[sd].items():
            if v["report"]:
                print(f"  {what}: {json.dumps(v['report'], ensure_ascii=False)}")
    if a.write:
        out = dict(criteria=CRIT, seeds={str(sd): res[sd] for sd in seeds}, speed=speed)
        RESULTS.mkdir(exist_ok=True)
        old = RESULTS / "pose_cov.json"
        if old.exists() and "pooled" in json.loads(old.read_text()):
            sys.exit(f"{old} は cmp の結果（#249）。table の書式では上書きしない")
        (RESULTS / "pose_cov.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
        print("wrote", RESULTS / "pose_cov.json")


# ------------------------------------------------------------------ main との対比 (#249): 同じ画像を main と今の src の両方で測る
TUNING = (777, 778, 246801, 9920003, 9920021)     # 調整用の乱数。ほかは --allow-seed が要る
USED_SEEDS = (8840013, 8840037, 8840059, 8850017, 8850041, 8850071, 293641, 915382)    # 使用済みの最終確認の乱数。常に拒否する
LAYOUT_BG = (255, 110, 30, 0)
LAYOUT_BLUR = (0.6, 1.5, 2.25)
DARK_BG = ("0", "30", "110", "200", "230", "255", "tex")
DARK_MARGIN = (1, 2, 3)
DARK_PX = (20, 30, 50, 80, 130)
DARK_BLUR = (0.6, 1.5, 2.25, 3.0)
DARK_PER = 10                      # 条件ごとの場面数の既定（420 条件 x 10 = 4200 場面 / 乱数）
CMP_N = dict(single=3200, occ=600, layout=1000, line=1600, layoutbg=1000, dark=420 * DARK_PER, tgt=4000, shade=600)
# 1 回（約 1 分）に収める場面の数の目安（対比つき = 2 つの src で測る。この Mac、1 スレッド。tool.md の測定から）
CMP_PER_PART = dict(single=800, occ=600, layout=500, line=800, layoutbg=500, dark=600, calib=800, tgt=800, shade=300)
CMP_CRIT = dict(
    single=dict(lo=0.90, hi=0.99, comp_lo=0.4, comp_hi=1.4, rot_med=0.03, rot_rms=0.05,
                clip=8.0, rms_clip=1.2, cov95=0.95, n8=0.0015, n3=0.015, e_min=0.92, e_vs=0.03, e_px=30,
                flag_share=0.95, unflag_frac=0.0005, amb40_plus=0.0010, amb80_plus=0.0005, small_plus=0.035),
    occ=dict(lo=0.85, vs=0.010),
    layout=dict(lo=0.85, hi=0.995, comp=1.4),
    line=dict(),
    bend=dict(vs=0.005),
    dark=dict(cell=0.85, cell_n=20),
)
# --target-fix（#256）の場面数（1 乱数あたり）。調整用の乱数 5 つ分で、承認の数字（影 21000・対象 36000 など）を測った集合と同じ数にそろえる。まだ固定ではない
CMP_N_TF = {**CMP_N, "tgt": 7200, "shade": 4200, "occs": 3000, "trk": 6000, "trks": 4200, "trkm": 1000, "trksm": 1000, "trkg": 1500, "trkgm": 1500, "trke": 200, "trkn": 200, "trkd": 200}
# 1 回（約 1 分）に収める場面の数。--target-fix の batch が使う（この Mac、1 スレッド、2 つの src で測る。1 場面あたり 17〜49 ms、Tracker の段 76〜270 ms を、2 本同時に 30 場面ずつ測った値。予行で測り直す）
CMP_PER_PART_TF = dict(single=2000, occ=1600, layout=1500, line=1700, layoutbg=1800, dark=3400, calib=800, tgt=2300, shade=1200, occs=2100,
                       trk=750, trks=430, trkm=700, trksm=360, trkg=580, trkgm=530, trke=680, trkn=300, trkd=220)
TF_CRIT = dict(e_vs_main=0.005, flag_vs_main=0.010, layout_vs_main=0.005, detect_ratio=1.010)      # --target-fix（#256）だけで足す基準
S13_MAX = 30       # --target-fix の S13: 新しく印が付いた検出（N）がこの件数以上なら「判定なし」（前回固定した値。変えるにはユーザーの承認が要る）
CMP_SEEDS = 5                       # cmp が判定にまとめる乱数の数（--tuning で外す）
Z95 = 1.96
S6E_PX = (30, 40, 55, 80, 130, 200)
DIFF_OK = ("src/saddletag/_cov.py",)     # E7: main との差分に許すファイル
RESC_OK = ("src/saddletag/_stretch.py", "src/saddletag/lens.py")     # E7（--target-fix）: 救済した検出の `_resc` を元の画素に戻す行だけの追加なら許すファイル（承認 approved6.md）
RESC_ALLOWED = {        # E7: 許す差分の本文（wt6 c71f54f。追加の行・前後 1 行の文脈・見出しの関数名。インデントまで完全一致）
    "src/saddletag/_stretch.py": dict(
        func="def look(",
        before="                    setattr(d, name, (v[0], _map(Ai, v[1])))",
        added=['            rs = getattr(d, "_resc", None)',
               "            if isinstance(rs, tuple):       # the saddle reading of a rescued dense reading (#256): in the same pixels as `saddles`",
               "                Hs = Ai @ rs[2]",
               "                d._resc = (rs[0], _map(Ai, rs[1]), Hs / Hs[2, 2], rs[3])"],
        after="            d._plane = None"),
    "src/saddletag/lens.py": dict(
        func="def _back(",
        before="        d._remeas = (rem[0], r) if r_ok else None",
        added=['    rs = getattr(d, "_resc", None)',
               "    if isinstance(rs, tuple):       # the saddle reading of a rescued dense reading (#256): its points and its `H` go to the original pixels too",
               "        q = to_image(lens, v, rs[1])",
               "        Hq = cv2.findHomography(rs[0].astype(np.float64), q, 0)[0] if np.isfinite(q).all() and len(q) >= 4 else None",
               "        d._resc = (rs[0], q, Hq, rs[3]) if Hq is not None else None"],
        after="    return True"),
}
DOC_OK = ("src/saddletag/__init__.py", "src/saddletag/layout.py")     # E7: docstring だけの違いなら許すファイル
SIZE_CLASSES = {"20-30": (20, 30), "40-55": (40, 55), "80-200": (80, 200)}


@contextlib.contextmanager
def _layout_axes(on):
    """Layout の場面の背景とぼけを LAYOUT_BG・LAYOUT_BLUR に振る（余白は eval_layout の 1 のまま）。"""
    old = L.BG, L.BLUR
    if on:
        L.BG, L.BLUR = LAYOUT_BG, LAYOUT_BLUR
    try:
        yield
    finally:
        L.BG, L.BLUR = old


def _h(*arrs):
    h = hashlib.md5()
    for a in arrs:
        h.update(np.ascontiguousarray(a, np.float64).tobytes())
    return h.hexdigest()[:16]


def _dsig(ds):
    """検出の一覧の指紋: 順番・ID・四隅・H のバイト列。"""
    h = hashlib.md5()
    for d in ds:
        h.update(repr((int(d.id), int(d.hamming))).encode())
        h.update(np.ascontiguousarray(d.corners, np.float64).tobytes())
        h.update(np.ascontiguousarray(d.H, np.float64).tobytes())
    return h.hexdigest()[:16]


def _probe(mod, d, Kc, C, amb, sols):
    """main との完全一致を見るための量。bn: blur が None、q: 推定のぼけ s / モジュールの px、ch: pose_cov の指紋、ph: pose()・poses() の指紋。"""
    ph = _h(*[np.ravel(v) for v in d.pose(Kc, None, SIZE)], *[np.r_[np.ravel(s[0]), np.ravel(s[1]), s[2]] for s in sols])
    q = None
    if d.blur is not None:
        s = max(float(np.hypot(d.blur[0], d.blur[1] / np.sqrt(12.0))), _covmod(mod).BLUR_MIN)
        q = float(s / float(_covmod(mod)._geom(d.H)[1]))
    return dict(bn=d.blur is None, kd=_kind(d), q=q, ch=_h(C) + str(bool(amb)), ph=ph)


def _kind(d):
    """検出 d の読みの種類（#253）: s = サドル点（blur が None）、i = 等方のぼけ、l = 直線のブレ。"""
    return "s" if d.blur is None else ("l" if d.blur[1] > 0 else "i")


def _dk(ds):
    """検出の一覧の、1 つずつの [ID, hamming, 読みの種類, 四隅と H の指紋]（#253: 指紋が違う場面の説明に使う）。"""
    return [[int(d.id), int(d.hamming), _kind(d), _h(d.corners, d.H)] for d in ds]


def _corner_err(d, R0, t0):
    """検出 d の四隅の、本当の位置からの最大のずれ（px。頂点の回し方は一番近い向き）。"""
    h = SIZE / 2
    q = (R0 @ np.array([[-h, -h, 0], [h, -h, 0], [h, h, 0], [-h, h, 0]]).T).T + t0
    p = (K @ q.T).T
    gt, c = p[:, :2] / p[:, 2:], np.asarray(d.corners, float)
    return min(float(np.linalg.norm(np.roll(gt, r, 0) - c, axis=1).max()) for r in range(4))


def _trk(mod, img, tid):
    """新しい Tracker の最初のフレームの、ID tid のタグの Tracker.pose の指紋。"""
    T = mod.Tracker(K=K, size=SIZE)
    o = [d for d in T.update(img) if d.id == tid]
    return _h(*[np.ravel(v) for v in T.pose(o[0])]) if len(o) == 1 else None


def dark_conds():
    """暗い縁の 420 条件（背景 7 x 余白 3 x 一辺 5 x ぼけ 4）。eval_dark_edge の場面を使う。"""
    import eval_dark_edge as D
    return [D.Cond(f"m{m}_{px}px_b{bl:g}_bg{bg}", float(m), px, bl, bg, 0, 0, ())
            for bg in DARK_BG for m in DARK_MARGIN for px in DARK_PX for bl in DARK_BLUR]


def run_dark(seed, idx, per, main=None):
    """場面 idx = 条件の番号 x per + 条件の中の番号。"""
    import eval_dark_edge as D
    cs = dark_conds()
    j, k = divmod(idx, per)
    c = cs[j]
    tid, R0, t0, img = D.scene(c, seed, k)
    row = dict(seed=seed, i=idx, what="dark", cond=c.name, bg=c.bg, margin=c.margin, px=c.px, blur=c.blur, k=k)
    return _single_on(img, tid, R0, t0, row, seed, idx, "dark", main)


def _tree_files(src):
    d = Path(src) / "saddletag"
    return {p.relative_to(d).as_posix(): p.read_bytes() for p in d.rglob("*.py")}


def _hash_files(files):
    h = hashlib.md5()
    for k in sorted(files):
        h.update(k.encode())
        h.update(files[k])
    return h.hexdigest()[:12]


TOOL_FILES = ("eval_pose_cov.py", "eval_bend_pose.py", "eval_fp_same.py")      # 道具の版の指紋に入れるファイル（benchmarks/ の中）


def _tool_hash():
    """道具（測る側と判定の側の benchmarks/ のファイル）の指紋。run の meta、speed・F1 の出力に入れ、cmp が今の道具と同じか確かめる。"""
    d = Path(__file__).resolve().parent
    return _hash_files({n: (d / n).read_bytes() for n in TOOL_FILES})


def _git_files(rev):
    import subprocess
    repo = Path(__file__).resolve().parents[1]
    names = subprocess.run(["git", "-C", str(repo), "ls-tree", "-r", "--name-only", rev, "src/saddletag"],
                           capture_output=True, text=True, check=True).stdout.split()
    return {n[len("src/saddletag/"):]: subprocess.run(["git", "-C", str(repo), "show", f"{rev}:{n}"], capture_output=True, check=True).stdout
            for n in names if n.endswith(".py")}


def check_main(main_src, main_rev="", allow_same=False):
    """main の src を読み、今の src と取り違えていないことを確かめる。戻り値: (main のモジュール, meta)。
    main_src が今の src と同じ場所、読んだモジュールが main_src の外、同じクラスを共有、main_rev の内容と違う、のどれかなら止める。
    内容の同じ別の場所（main 対 main の確認）は許し、meta の same に記録する。"""
    ms = Path(main_src).resolve()
    new_pkg = Path(st.__file__).resolve().parent
    if not (ms / "saddletag" / "__init__.py").exists():
        sys.exit(f"--main-src {ms} に saddletag/__init__.py がない")
    if new_pkg == ms / "saddletag" and not allow_same:
        sys.exit("--main-src が今の src と同じ場所（main と新しい src を取り違えている）。--allow-same で許す")
    mod = _load_main(ms)
    import stmain.layout  # noqa: F401
    if ms / "saddletag" not in Path(mod.__file__).resolve().parents:
        sys.exit(f"main として読んだ {mod.__file__} が --main-src の外")
    if mod.Detection is st.Detection or mod.detect is st.detect:
        sys.exit("main と今の src が同じオブジェクトを共有している")
    mh, nh = _hash_files(_tree_files(ms)), _hash_files(_tree_files(new_pkg.parent))
    if main_rev:
        gh = _hash_files(_git_files(main_rev))
        if gh != mh:
            sys.exit(f"--main-src の内容 {mh} が {main_rev} の src/saddletag {gh} と違う")
    return mod, dict(main_src=str(ms), new_src=str(new_pkg.parent), main_hash=mh, new_hash=nh, same=mh == nh, main_rev=main_rev)


def _setup_compare(a):
    if a.seed in USED_SEEDS:
        sys.exit(f"seed {a.seed} は使用済みの最終確認の乱数")
    if a.seed not in TUNING and not a.allow_seed:
        sys.exit(f"seed {a.seed} は調整用 {TUNING} にない。--allow-seed が要る")
    mod, meta = check_main(a.main_src, a.main_rev, a.allow_same)
    meta.update(what=a.what, seed=a.seed, offset=a.offset, n=a.n, part=a.part, per=a.per, tool_hash=_tool_hash())
    a._meta = meta          # meta は出力がそろったとき（cmd_run の最後）に jsonl のあとで置く。途中で落ちた回の出力を、そろったものと取り違えないため
    return mod


def _lock_path():
    return os.environ.get("SPEED_LOCK", "")


def _wait_lock(own=""):
    """環境変数 SPEED_LOCK の指すファイルがあれば（自分のものを除き）消えるまで待つ。"""
    p = _lock_path()
    while p and Path(p).exists() and (not own or Path(p).read_text().strip() != own):
        time.sleep(5)


# ---- 判定（行 = run の対比つきの出力。main 側の値は row["main"]）
def _side(r, which):
    return r if which == "new" else {**r, **r["main"]}


def _stats2(S):
    """_stats に、成分ごとの RMS（z の二乗平均の平方根）を足したもの。"""
    s = _stats(S)
    s["rms"] = [float(v) for v in np.sqrt(np.mean(np.array([r["z"] for r in S]) ** 2, 0))] if S else [float("nan")] * 6
    return s


def _it(id, text, main, new, ok, bound="", margin=None, ref=False, notes=None, na=False, soft=False):
    """判定の 1 行。ok が None は報告だけ。margin: main の値が絶対の基準にどれだけ余裕があるか（負 = 割っている）。
    per: 乱数ごとの新の値（参考。pool_judge が入れる）。notes: 表のあとに出す一覧の行。
    na が True（ok は None）は「判定なし」: 件数が足りず合否を出せない項目（#256）。報告とは区別して数え、最後の行に出す。
    soft が True の判定なしは、マージを止めない（暗い縁の K の件数不足、H3・H3w の件数不足だけ）。それ以外の判定なしは、終了コードを 0 以外にする。"""
    return dict(id=id, text=text, main=main, new=new, ok=ok, bound=bound, margin=margin, ref=ref, per="", notes=notes or [], na=na, soft=soft)


def _f3(v):
    return "nan" if v is None or v != v else f"{v:.3f}"


def _in_target(r):
    """この行（場面）の main の検出に、対象の検出（_is_target）があるか（#256）。単一タグの行も Layout の行も。"""
    m = r["main"]
    return bool(m.get("tg")) or any(m.get("dks", ()))


def _changed_dets(rows):
    """(変わった検出の数, そのうち main で対象でない検出の数)（#256）。検出ごとの指紋 dp が違う検出を数える。
    指紋がない行・検出の数が違う場面は、対象でない検出が変わったと数える（見落とさないため）。"""
    chg = out = 0
    for r in rows:
        m = r["main"]
        if "dp" not in r or "dp" not in m or len(r["dp"]) != len(m["dp"]):
            n = int(r["dsig"] != m["dsig"])
            chg += n
            out += n
            continue
        for a, b, k in zip(r["dp"], m["dp"], m["dks"]):
            if a != b:
                chg += 1
                out += not k
    return chg, out


def _d0(rows, what):
    """D0: 全場面で、正しい ID の検出の数・全検出の数・違う ID の数が main と同じ（#256）。比べる場面が 0 件は不合格。"""
    key = "ndet" if what in ("layout", "layoutbg") else "det"
    R = [r for r in rows if "nall" in r and "nall" in r["main"]]
    ids = lambda x: sorted(int(k[0]) for k in x["dk"]) if "dk" in x else None
    bad = [r for r in R if r.get(key, 0) != r["main"].get(key, 0) or r["nall"] != r["main"]["nall"] or r["nwrong"] != r["main"]["nwrong"]
           or ids(r) != ids(r["main"])]
    return _it("D0", f"検出の数: 正しい ID の検出・全検出・違う ID の数と、検出した ID の一覧（Layout で ID が別の ID に変わるのも見る）が main と同じ、違う場面 / {len(R)}。0 件は不合格",
               "-", str(len(bad)), not bad and bool(R))


def _tag_reads(x, ids):
    """行 x（新の行か row["main"]）の、ids の ID の検出ごとの読みの指紋（ID・hamming・四隅・H）の並び（ID 順）。"""
    return sorted((int(k[0]), dp) for k, dp in zip(x["dk"], x["dp"]) if int(k[0]) in ids)


def _same_read(rows, what):
    """E4（#256）の材料: 読み（ID・hamming・四隅・H の指紋）が main と同じ検出を持つ場面と、そのうち pose・poses・pose_cov・印が違う場面。
    単一タグの行は、正しい ID の検出の読み。Layout の行は、配置の中のタグの検出のすべての読みが同じ場面で、Layout.pose・使った 1 枚ずつの結果。
    対象の検出かどうかによらず、全種類の場面を見る（対象の検出の読みが同じなら、cov だけ変えてはいけない）。"""
    lay = what in ("layout", "layoutbg")
    same, bad = [], []
    for r in rows:
        m = r["main"]
        if "dk" not in r or "dk" not in m or "dp" not in r or "dp" not in m:
            continue
        if lay:
            ids = set(r.get("vis", ()))
            a, b = _tag_reads(r, ids), _tag_reads(m, ids)
            if not a or a != b:
                continue
            diff = any(r.get(k) != m.get(k) for k in ("ph", "d2", "z", "amb", "one"))
        else:
            tid = r.get("tid")
            a, b = _tag_reads(r, {tid}), _tag_reads(m, {tid})
            if len(a) != 1 or a != b:
                continue
            diff = r.get("ph") != m.get("ph") or r.get("ch") != m.get("ch")
        same.append(r)
        if diff:
            bad.append(r)
    return same, bad


def _hamming_up(rows):
    """HM0（#256）の材料: 同じ ID の検出がどちらにも 1 つずつあり、読み（四隅か H）が変わった検出の数と、そのうち hamming が増えた数。"""
    n = up = 0
    for r in rows:
        m = r["main"]
        if "dk" not in r or "dk" not in m:
            continue
        a, b = {}, {}
        for d, side in ((r["dk"], a), (m["dk"], b)):
            for k in d:
                side.setdefault(int(k[0]), []).append(k)
        for i, x in a.items():
            y = b.get(i)
            if len(x) == 1 and y and len(y) == 1 and x[0][3] != y[0][3]:
                n += 1
                up += x[0][1] > y[0][1]
    return n, up


def _exact_items(rows, probe_pose=True, what=None, gate=False):
    """動作の完全一致: 検出の一覧、pose・poses、Tracker.pose（または Layout.pose）、blur が None の検出と q が 0.45 以上の検出の pose_cov。
    gate（#256）: main で対象の検出を持つ場面を、E1・E2・E3・X1・X2 から除く（対象の検出の中は K 系・H 系で判定する）。
    そのかわり E0（変わった検出が全部 main で対象の検出）と D0（検出の数が同じ。gate によらず全場面）を足す。
    gate=False は全場面・全検出に掛ける（E1 は検出の一覧の全体を比べるので、対象の検出が変わった場面も見逃さない）。"""
    items = []
    need = what != "calib"        # calib は報告だけ（0 件でも不合格にしない）
    if gate:
        chg, out = _changed_dets(rows)
        items.append(_it("E0", f"変わる範囲: 四隅か H が違う検出 {chg} 件のうち、main で対象の検出でないもの。0 件でなければ不合格（{len(rows)} 場面。0 場面も不合格）",
                         "-", str(out), out == 0 and (bool(rows) or not need)))
        if need:
            items.append(_d0(rows, what))
            same, bad4 = _same_read(rows, what)
            items.append(_it("E4", f"読み（ID・hamming・四隅・H）が main と同じ検出の pose・poses・pose_cov（cov・印）が完全一致。対象の検出かどうかによらない"
                             f"（pose と cov だけ変わる直しを見逃さないため）。不一致の場面 / 読みが同じ場面 {len(same)}。0 件は不合格", "-", str(len(bad4)), not bad4 and bool(same),
                             notes=[f"{r['seed']}・{r['i']}・{_g(r.get('px', '-'))}: ph {r.get('ph') == r['main'].get('ph')}・ch {r.get('ch') == r['main'].get('ch')}" for r in bad4[:20]]))
            hn, hup = _hamming_up(rows)
            items.append(_it("HM0", f"読みが変わった検出（同じ ID の検出で四隅か H が違う {hn} 件）のうち、hamming が増えたもの。0 件でなければ不合格", "-", str(hup), hup == 0))
        base = [r for r in rows if not _in_target(r)]
    else:
        base = rows
    n = len(base)
    bad = sum(r["dsig"] != r["main"]["dsig"] for r in base)
    items.append(_it("E1", f"detect の結果（順番・ID・四隅・H）が main と完全一致{'（main に対象の検出がない場面だけ）' if gate else ''}、不一致の場面 / {n}。0 件は不合格",
                     "-", str(bad), bad == 0 and (n > 0 or not need)))
    rows = base
    both = [r for r in rows if "ph" in r and "ph" in r["main"]]
    if probe_pose:
        bad = sum(r["ph"] != r["main"]["ph"] for r in both)
        lost = sum(("ph" in r) != ("ph" in r["main"]) for r in rows)
        items.append(_it("E2", f"pose・poses（Layout は Layout.pose の rvec・tvec・ids）が完全一致、不一致 / 両方で測れた {len(both)}、片方だけ {lost}",
                         "-", str(bad), bad == 0 and lost == 0 and bool(both)))
    tp = [r for r in rows if "tp" in r or "tp" in r["main"]]
    if tp or (need and what not in ("layout", "layoutbg")):     # Layout の行には Tracker.pose がない。それ以外で 0 件は不合格
        bad = sum(r.get("tp") != r["main"].get("tp") for r in tp)
        items.append(_it("E3", f"Tracker.pose（最初のフレーム）が完全一致、不一致 / {len(tp)}。0 件は不合格", "-", str(bad), bad == 0 and bool(tp)))
    # X1: 両方で測れた検出の pose_cov の 6x6（ch の先頭 16 文字）が main と完全一致（Layout の行は d2 と z）
    cm = [r for r in rows if "ch" in r and "ch" in r["main"]]
    lm = [r for r in rows if r["what"] in ("layout", "layoutbg") and r.get("d2") is not None and r["main"].get("d2") is not None]
    cm = [r for r in cm if r["what"] not in ("layout", "layoutbg")]
    bad = sum(r["ch"][:16] != r["main"]["ch"][:16] for r in cm) + sum(r["d2"] != r["main"]["d2"] or r["z"] != r["main"]["z"] for r in lm)
    items.append(_it("X1", f"pose_cov の 6x6 が main と完全一致（Layout の行は d2・z）、不一致 / {len(cm) + len(lm)}。0 件は不合格", "-", str(bad), bad == 0 and (bool(cm or lm) or not need)))
    # X2: main で曖昧の印が付いた検出は、新でも付く
    am = [r for r in rows if "amb" in r and "amb" in r["main"]]
    bad = sum(bool(r["main"]["amb"]) and not r["amb"] for r in am)
    items.append(_it("X2", f"main で曖昧の印が付いた検出が新で外れた数 / {len(am)}。0 件は不合格", "-", str(bad), bad == 0 and (bool(am) or not need)))
    return items


def _swaps(rows):
    """向きの取り違え（最初の解が 5 度超、2 番目が 5 度未満）の件数と、そのうち曖昧の印が付かない件数。"""
    sw = [r for r in rows if r.get("det") == 1 and len(r["rot"]) == 2 and r["rot"][0] > ROT_BAD and r["rot"][1] < ROT_BAD]
    return len(sw), sum(not r["amb"] for r in sw)


def _z3(S):
    """検出 S の並進の z（x・y・奥行）の絶対値。n x 3。"""
    return np.abs(np.array([r["z"][3:6] for r in S], float)).reshape(-1, 3)


def _cover3(az):
    """成分ごとの被覆（絶対値が 1.96 以下の割合）。"""
    return az.mean(0) if len(az) else np.full(3, np.nan)


def _clip_rms(az):
    return np.sqrt((np.minimum(az, CMP_CRIT["single"]["clip"]) ** 2).mean(0)) if len(az) else np.full(3, np.nan)


def _s6(P):
    """並進の裾の判定 S6a〜S6e と報告。P: 両方で検出した場面の行。曖昧でない（両方で）場面だけを使う。"""
    c = CMP_CRIT["single"]
    Q = [r for r in P if not r["amb"] and not r["main"]["amb"]]
    n = len(Q)
    zn, zm = _z3([r for r in Q]), _z3([_side(r, "main") for r in Q])
    f3 = lambda v: " ".join(_f3(float(x)) for x in v)
    its = []
    rn, rm = _clip_rms(zn), _clip_rms(zm)
    its.append(_it("S6a", f"並進の RMS 比（z の絶対値を {c['clip']:g} で頭打ち。報告。両方で曖昧でない n {n}）", f3(rm), f3(rn),
                   None))
    cn, cm = _cover3(zn <= Z95), _cover3(zm <= Z95)
    its.append(_it("S6b", f"並進の成分別の 95% 被覆（z の絶対値 {Z95} 以下の割合。報告）", f3(cm), f3(cn), None))
    k8n, k8m = int((zn > c["clip"]).any(1).sum()), int((zm > c["clip"]).any(1).sum())
    inc = (k8n - k8m) / n if n else float("nan")
    its.append(_it("S6c", f"並進のどれかが z の絶対値 {c['clip']:g} 超の検出の割合の増加（報告。件数 / {n}）", str(k8m), f"{k8n}（{inc:+.4f}）",
                   None))
    k3n, k3m = float((zn > 3).any(1).mean()) if n else float("nan"), float((zm > 3).any(1).mean()) if n else float("nan")
    its.append(_it("S6d", "並進のどれかが z の絶対値 3 超の検出の割合（報告）", _f3(k3m), _f3(k3n), None))
    vm, vn = [], []
    for px in S6E_PX:
        sel = [k for k, r in enumerate(Q) if r["px"] == px]
        if not sel:
            vm.append(f"{px}:なし")
            vn.append(f"{px}:なし")
            continue
        a, b = float(np.min(_cover3(zm[sel] <= Z95))), float(np.min(_cover3(zn[sel] <= Z95)))
        vm.append(f"{px}:{_f3(a)}")
        vn.append(f"{px}:{_f3(b)}")
    its.append(_it("S6e", f"大きさ別（{c['e_px']} px 以上の {len(vm)} 段）の並進の被覆（3 成分の最小。報告）",
                   " ".join(vm), " ".join(vn), None))
    rn0, rm0 = np.sqrt((zn ** 2).mean(0)) if n else np.full(3, np.nan), np.sqrt((zm ** 2).mean(0)) if n else np.full(3, np.nan)
    its.append(_it("S6r", "並進の RMS 比（頭打ちなし。報告）", f3(rm0), f3(rn0), None))
    lines = ["z の絶対値 8 超（新か main のどちらか）: 乱数・場面・px・ぼけ・背景・meas・q・z（新）・z（main）"]
    for k, r in enumerate(Q):
        if (zn[k] > c["clip"]).any() or (zm[k] > c["clip"]).any():
            lines.append(f"{r['seed']}・{r['i']}・{r['px']:g}・{r['blur']:g}・{r['bg']:g}・{'meas' if r.get('meas') else '密'}・"
                         f"{_f3(r['main'].get('q')) if r['main'].get('q') is not None else '-'}・{f3(r['z'][3:6])}・{f3(r['main']['z'][3:6])}")
    its.append(_it("S6l", f"並進のどれかが z の絶対値 8 超の検出の一覧（報告、{len(lines) - 1} 件）", "-", "-", None, notes=lines))
    return its


def _s11(P):
    """報告: 大きさ x 背景 x ぼけの 48 条件ごとの並進の被覆（3 成分の最小）と頭打ち RMS の最大。main 0.95 以上かつ新 0.90 未満に * を付ける。"""
    Q = [r for r in P if not r["amb"] and not r["main"]["amb"]]
    lines = ["| 条件 | n | main 被覆 | 新 被覆 | 頭打ち RMS（新の最大） | 印 |", "|---|---|---|---|---|---|"]
    low_m = low_n = flag = 0
    for px in PX:
        for bg in BG:
            for bl in BLUR:
                S = [r for r in Q if r["px"] == px and r["bg"] == bg and r["blur"] == bl]
                if not S:
                    continue
                zn, zm = _z3(S), _z3([_side(r, "main") for r in S])
                a, b = float(np.min(_cover3(zm <= Z95))), float(np.min(_cover3(zn <= Z95)))
                mark = a >= 0.95 and b < 0.90
                low_m += a < 0.95
                low_n += b < 0.95
                flag += mark
                lines.append(f"| {px:g} px・背景 {bg:g}・ぼけ {bl:g} | {len(S)} | {_f3(a)} | {_f3(b)} | {_f3(float(np.max(_clip_rms(zn))))} | {'*' if mark else ''} |")
    return _it("S11", "大きさ x 背景 x ぼけの条件ごとの並進の被覆（報告）。0.95 未満の条件数 main / 新、main 0.95 以上 → 新 0.90 未満（*）の数", str(low_m),
               f"{low_n}、* {flag}", None, notes=lines)


def _rate(S):
    return float(np.mean([bool(r["amb"]) for r in S])) if S else float("nan")


def _is_swap(r):
    return r.get("det") == 1 and len(r["rot"]) == 2 and r["rot"][0] > ROT_BAD and r["rot"][1] < ROT_BAD


def _m1(P, id, label, tf=False):
    """M1・L1・D1: 両方で曖昧の印が付かない検出（Q）の c95（d2 が CHI95 以下の割合）が main と新で等しい。tf（#256）: main で対象の検出がある場面を除く。"""
    Q = [r for r in P if not r["amb"] and not r["main"]["amb"] and r.get("d2") is not None and r["main"].get("d2") is not None
         and not (tf and _in_target(r))]
    km = sum(r["main"]["d2"] <= CHI95 for r in Q)
    kn = sum(r["d2"] <= CHI95 for r in Q)
    n = max(len(Q), 1)
    ex = sum(_in_target(r) for r in P)
    return _it(id, f"{label}: 両方で曖昧の印が付かない検出（{f'main で対象の検出がある場面を除く。除いた場面 {ex} / {len(P)}。' if tf else ''}n {len(Q)}）の c95 が main と等しい。0 件は不合格",
               f"{km} / {len(Q)} = {_f3(km / n)}", f"{kn} / {len(Q)} = {_f3(kn / n)}", bool(Q) and km == kn)


def _flag_report(P, id, label):
    """報告: 新しく印が付いた検出の数と c95、20〜30 px と 40 px 以上の印の率（main / 新）、サンプルごとの c95。"""
    sm = [x for x in (_side(r, "main") for r in P) if not x["amb"]]
    sn = [x for x in P if not x["amb"]]
    cv = lambda S: _f3(float(np.mean([x["d2"] <= CHI95 for x in S]))) if S else "nan"
    N = [r for r in P if r["amb"] and not r["main"]["amb"]]
    sml = [r for r in P if 20 <= r["px"] <= 30]
    big = [r for r in P if r["px"] >= 40]
    return _it(id, f"{label}: 各標本（印なし）の c95、新しく印が付いた数と c95、印の率（20〜30 px・40 px 以上。報告）",
               f"{cv(sm)}（n {len(sm)}） 印 {_f3(float(np.mean([bool(r['main']['amb']) for r in sml])) if sml else float('nan'))} "
               f"{_f3(float(np.mean([bool(r['main']['amb']) for r in big])) if big else float('nan'))}",
               f"{cv(sn)}（n {len(sn)}） 新たに印 {len(N)} 件 c95 {cv(N)} 印 {_f3(_rate(sml))} {_f3(_rate(big))}", None)


def _judge_single(rows, what, tf=False):
    c = CMP_CRIT["single"]
    P = [r for r in rows if r.get("det") == 1 and r["main"].get("det") == 1]
    mn = {w: [s for s in (_side(r, w) for r in P) if not s["amb"]] for w in ("main", "new")}
    if not mn["main"] or not mn["new"]:      # 印なしの検出が 0 件では c95 などが測れない。落ちずに不合格にする
        return [_it("S0", "場面 / 両方で 1 つ検出 / 曖昧を除く（main・新）。印なしが 0 件は不合格", f"{len(rows)}",
                    f"{len(P)} / {len(mn['main'])} / {len(mn['new'])}", False), _m1(P, "M1", "単一タグ", tf)]
    sm, sn = _stats2(mn["main"]), _stats2(mn["new"])
    its = []
    its.append(_it("S0", "場面 / 両方で 1 つ検出 / 曖昧を除く（main・新）", f"{len(rows)}", f"{len(P)} / {len(mn['main'])} / {len(mn['new'])}", None))
    ok = c["lo"] <= sn["cover"] <= c["hi"]
    vs = TF_CRIT["e_vs_main"]
    if tf:       # #256: main -0.005 以上を足す（絶対の範囲だけでは、被覆が main から大きく下がっても通ってしまう）
        ok = ok and sn["cover"] >= sm["cover"] - vs - 1e-12
    its.append(_it("S1", f"c95 {c['lo']}〜{c['hi']}{f'、main -{vs} 以上' if tf else ''}（曖昧を除く新の標本）", _f3(sm["cover"]), _f3(sn["cover"]), ok,
                   f"{c['lo']}〜{c['hi']}" + (f"・main -{vs}" if tf else ""), min(sm["cover"] - c["lo"], c["hi"] - sm["cover"])))
    its.append(_m1(P, "M1", "単一タグ", tf))
    for key, lab, fn in (("cls", "大きさ別（px）", lambda r, lo, hi: lo <= r["px"] <= hi),
                         ("bg", "背景別", None)):
        parts = SIZE_CLASSES if fn else {str(int(b)): b for b in BG}
        vm, vn = [], []
        for nm, v in parts.items():
            sel = (lambda r, v=v: v[0] <= r["px"] <= v[1]) if fn else (lambda r, v=v: r["bg"] == v)
            vm.append(f"{nm}:{_f3(_stats2([r for r in mn['main'] if sel(r)])['cover'])}")
            vn.append(f"{nm}:{_f3(_stats2([r for r in mn['new'] if sel(r)])['cover'])}")
        its.append(_it("S2" if fn else "S3", f"{lab} c95（報告。main・新それぞれの印なしの標本）", " ".join(vm), " ".join(vn), None))
    its.append(_it("S4", "c999（報告）", _f3(sm["cover999"]), _f3(sn["cover999"]), None))
    k3 = (3, 4, 5)
    its.append(_it("S5", "並進 x・y・奥行の中央比（報告）",
                   " ".join(_f3(sm["comp"][k]) for k in k3), " ".join(_f3(sn["comp"][k]) for k in k3), None))
    pp = [r for r in P if "main" in r]
    its += _s6(pp)
    its.append(_s11(pp))
    its.append(_it("S7", "回転 3 成分の中央比（報告）", " ".join(_f3(sm["comp"][k]) for k in (0, 1, 2)),
                   " ".join(_f3(sn["comp"][k]) for k in (0, 1, 2)), None))
    its.append(_it("S8", "回転 3 成分の RMS 比（報告）", " ".join(_f3(sm["rms"][k]) for k in (0, 1, 2)),
                   " ".join(_f3(sn["rms"][k]) for k in (0, 1, 2)), None))
    if what == "single":
        jm, _ = judge_single([_side(r, "main") for r in rows])
        jn, _ = judge_single(rows)
        fmt = lambda j, k: " ".join(f"{a}={v:.4g}" if isinstance(v, float) else f"{a}={v}" for a, v in j[k]["values"].items())
        sw = [r for r in P if _is_swap(r)]
        uf = [r for r in sw if not r["amb"]]
        swm = [r for r in P if _is_swap(_side(r, "main"))]
        ufm = [r for r in swm if not r["main"]["amb"]]
        share = 1 - len(uf) / len(sw) if sw else float("nan")
        ok9 = bool(sw) and share >= c["flag_share"]
        fv = TF_CRIT["flag_vs_main"]
        if tf:       # #256: main -0.010 以上を足す
            ok9 = ok9 and bool(swm) and share >= 1 - len(ufm) / len(swm) - fv - 1e-12
        its.append(_it("S9a", f"向きの取り違え（{len(sw)} 件）に印が付く割合が {c['flag_share']:.0%} 以上{f'、main -{fv:.3f} 以上' if tf else ''}", f"{1 - len(ufm) / len(swm):.4f}" if swm else "nan",
                       f"{share:.4f}", ok9, f">= {c['flag_share']}" + (f"・main -{fv}" if tf else "")))
        frac = len(uf) / len(P) if P else float("nan")
        its.append(_it("S9b", f"向きの取り違えで印が付かない検出の割合が {c['unflag_frac']:.2%} 以下（両方で 1 つ検出 {len(P)} 件）",
                       f"{len(ufm)} / {len(P)}", f"{len(uf)} / {len(P)} = {frac:.5f}", bool(P) and frac <= c["unflag_frac"], f"<= {c['unflag_frac']}",
                       c["unflag_frac"] - len(ufm) / len(P) if P else None,
                       notes=["印が付かない取り違え: 乱数・場面・px・ぼけ・背景・読み"] + [
                           f"{r['seed']}・{r['i']}・{r['px']:g}・{r['blur']:g}・{r['bg']:g}・{'meas' if r.get('meas') else '密'}" for r in uf]))
        its.append(_it("S9r", "向きの取り違え（旧 C5: 取り違え 0.2% 以下、85% 以上に印。報告）", fmt(jm, "C5"), fmt(jn, "C5"), None))
        its.append(_it("S10", "曖昧（旧 C6: 40 px 以上 3%、80 px 以上 0.5% 以下）", fmt(jm, "C6"), fmt(jn, "C6"), jn["C6"]["passed"]))
        d40 = _rate([r for r in P if r["px"] >= 40]) - float(np.mean([bool(r["main"]["amb"]) for r in P if r["px"] >= 40] or [float("nan")]))
        d80 = _rate([r for r in P if r["px"] >= 80]) - float(np.mean([bool(r["main"]["amb"]) for r in P if r["px"] >= 80] or [float("nan")]))
        its.append(_it("S10b", f"印の率の増加（新 − main）が 40 px 以上で {c['amb40_plus'] * 100:.2f} pt 以下、80 px 以上で {c['amb80_plus'] * 100:.2f} pt 以下",
                       "-", f"{d40 * 100:+.3f} pt / {d80 * 100:+.3f} pt", bool(d40 <= c["amb40_plus"] + 1e-12 and d80 <= c["amb80_plus"] + 1e-12),
                       f"<= {c['amb40_plus'] * 100:.2f} / {c['amb80_plus'] * 100:.2f} pt"))
        small = [r for r in P if 20 <= r["px"] <= 30]
        d20 = _rate(small) - (float(np.mean([bool(r["main"]["amb"]) for r in small])) if small else float("nan"))
        its.append(_it("S12", f"20〜30 px の印の率の増加（新 − main）が {c['small_plus'] * 100:.1f} pt 以下（n {len(small)}）",
                       "-", f"{d20 * 100:+.3f} pt", bool(small) and d20 <= c["small_plus"] + 1e-12, f"<= {c['small_plus'] * 100:.1f} pt"))
        Nn = [r for r in small if r["amb"] and not r["main"]["amb"]]
        Ff = [r for r in small if r["main"]["amb"]]
        shn = sum(_is_swap(r) for r in Nn) / len(Nn) if Nn else float("nan")
        shf = sum(_is_swap(_side(r, "main")) for r in Ff) / len(Ff) if Ff else 0.0
        if tf:       # #256: 報告。N が S13_MAX 件以上のときだけ「判定なし」（マージを止める）
            its.append(_it("S13", f"20〜30 px: 新しく印が付いた検出（N {len(Nn)}）の取り違えの割合と、main で印が付いた検出（F {len(Ff)}）の割合（報告）。"
                           f"N が {S13_MAX} 件以上なら「判定なし」", f"F {shf:.4f}", f"N {shn:.4f}", None, f"報告・N < {S13_MAX}", na=len(Nn) >= S13_MAX))
        else:
            its.append(_it("S13", f"20〜30 px: 新しく印が付いた検出（N {len(Nn)}）の取り違えの割合が、main で印が付いた検出（F {len(Ff)}）以上",
                           f"F {shf:.4f}", f"N {shn:.4f}", bool(Nn) and bool(Ff) and shn >= shf, ">= F"))
        Nall = [r for r in P if r["amb"] and not r["main"]["amb"]]
        by = lambda S, w: " ".join(f"{nm}:{_f3(_rate([_side(r, w) for r in S if lo <= r['px'] <= hi]))}" for nm, (lo, hi) in SIZE_CLASSES.items())
        its.append(_it("S14", "新しく印が付いた検出の数・c95・最初の解が 5 度超ずれている割合、大きさ別の印の率（報告）", by(P, "main"),
                       f"{len(Nall)} 件 c95 {_f3(float(np.mean([r['d2'] <= CHI95 for r in Nall])) if Nall else float('nan'))} "
                       f"5度超 {_f3(float(np.mean([r['rot'][0] > ROT_BAD for r in Nall])) if Nall else float('nan'))} / {by(P, 'new')}", None))
    return its


def judge_occ(rows):
    c = CMP_CRIT["occ"]
    P = [r for r in rows if r.get("d2") is not None and r["main"].get("d2") is not None]
    cv = lambda w: float(np.mean([_side(r, w)["d2"] <= CHI95 for r in P])) if P else float("nan")
    m, n = cv("main"), cv("new")
    return [_it("O1", f"隠れ: 全検出の c95 が {c['lo']} 以上かつ main -{c['vs']} 以上（n {len(P)}）", _f3(m), _f3(n),
                n >= c["lo"] and n >= m - c["vs"], f">= {c['lo']}", m - c["lo"])]


def _rot_report(rows, id, label, rot_key):
    """報告（#256）: detect の指紋が違う検出（変わった検出）の回転誤差の良（5 度超減）・悪（5 度超増）の数と、悪くなった検出で印がない数。
    rot_key: 行の回転誤差の取り方（単一タグは rot[0]、Layout は rot）。奥行き（tz）が行にあるときは 1 ポイント超の良・悪も数える。"""
    ch = [r for r in rows if r.get("det", r.get("ndet", 0)) and r["main"].get("det", r["main"].get("ndet", 0)) and "dsig" in r and r["dsig"] != r["main"]["dsig"]
          and rot_key(r) is not None and rot_key(r["main"]) is not None]
    g = sum(rot_key(r["main"]) - rot_key(r) > ROT_BAD for r in ch)
    b = [r for r in ch if rot_key(r) - rot_key(r["main"]) > ROT_BAD]
    dz = [r for r in ch if "tz" in r and "tz" in r["main"]]
    dg = sum(abs(r["main"]["tz"]) - abs(r["tz"]) > 1 for r in dz)
    db = sum(abs(r["tz"]) - abs(r["main"]["tz"]) > 1 for r in dz)
    return _it(id, f"{label}: detect が変わった検出 {len(ch)} 件の回転 5 度超の良・悪、悪くなった検出で印なし、奥行き 1 ポイント超の良・悪（報告）", "-",
               f"回転 良 {g}・悪 {len(b)}（印なし {sum(not r['amb'] for r in b)}）、奥行き 良 {dg}・悪 {db}（{len(dz)} 件で測れた）", None)


def judge_line(rows, tf=False):
    P = [r for r in rows if r.get("det") == 1 and r["main"].get("det") == 1]
    its = [_m1(P, "L1", "直線のブレ", tf), _flag_report(P, "L1r", "直線のブレ")]
    if tf:
        its.append(_rot_report(P, "L1d", "直線のブレ", lambda r: r["rot"][0]))
    return its


def judge_layout(rows, what="layout", tf=False):
    c = CMP_CRIT["layout"]
    ref = what == "layoutbg"
    ok2 = lambda r: r.get("d2") is not None and r["main"].get("d2") is not None
    P = [r for r in rows if ok2(r) and r["ndet"] >= 2 and r["main"]["ndet"] >= 2]
    sm = _stats2([_side(r, "main") for r in P])
    sn = _stats2([_side(r, "new") for r in P])
    its = []
    nm = "Layout" if not ref else "Layout（背景 x ぼけ）"
    # Y0: 両方で複数枚の解（1 枚に落ちない）の場面は、誤差の見積もりが main と完全一致する
    P0 = [r for r in rows if ok2(r) and r.get("used", 0) >= 2 and r["main"].get("used", 0) >= 2 and not (tf and _in_target(r))]
    bad = sum(r["d2"] != r["main"]["d2"] or r["z"] != r["main"]["z"] or r["amb"] != r["main"]["amb"] for r in P0)
    ex0 = sum(_in_target(r) for r in rows if ok2(r) and r.get("used", 0) >= 2 and r["main"].get("used", 0) >= 2) if tf else 0
    its.append(_it("Y0", f"{nm}: 複数枚の解（両方で 1 枚に落ちない場面 {len(P0)}{f'。main で対象の検出がある場面を除いた数 {ex0}' if tf else ''}）で d2・z・amb が main と完全一致、不一致 / {len(P0)}。0 件は不合格",
                   "-", str(bad), bad == 0 and bool(P0)))
    # Y0b: 検出した配置内のタグを 1 枚ずつ Layout.pose に渡した結果（使ったタグ 1 枚）。姿勢・cov は main と完全一致、印は減らず、
    # Layout の印は同じタグの Detection.pose_cov の印と一致（main・新とも）。該当 0 件は不合格。
    pairs = [(a, b) for r in rows if "one" in r and "one" in r["main"] and not (tf and _in_target(r)) for a, b in zip(r["one"], r["main"]["one"])
             if a["used"] == 1 and b["used"] == 1]
    bad = sum(a["ph"] != b["ph"] or a["ch"] != b["ch"] or (b["amb"] and not a["amb"]) for a, b in pairs)
    badf = sum(a["amb"] != a["dflag"] or b["amb"] != b["dflag"] for a, b in pairs)
    gain = sum(a["amb"] and not b["amb"] for a, b in pairs)
    ex1 = sum(_in_target(r) for r in rows if "one" in r and "one" in r["main"]) if tf else 0
    its.append(_it("Y0b", f"{nm}: 1 枚ずつ Layout.pose に渡した結果（使ったタグ 1 枚、{len(pairs)} 件{f'。main で対象の検出がある場面を除いた数 {ex1}' if tf else ''}）で姿勢・cov が main と完全一致し、印が減らず、"
                   f"Layout の印が Detection.pose_cov の印と一致、不一致 {bad}・印の食い違い {badf}。0 件は不合格。新しく印が付いた {gain} 件（報告）",
                   f"印 {sum(b['amb'] for a, b in pairs)}", f"印 {sum(a['amb'] for a, b in pairs)}（新たに {gain}）、不一致 {bad + badf}",
                   bool(pairs) and bad == 0 and badf == 0))
    vs = TF_CRIT["layout_vs_main"]
    its.append(_it("Y1", f"{nm}: c95 が {c['lo']}〜{c['hi']}{f'、main -{vs} 以上' if tf else ''}（2 枚以上 n {sn['n']}）", _f3(sm["cover"]), _f3(sn["cover"]),
                   c["lo"] <= sn["cover"] <= c["hi"] and (not tf or sn["cover"] >= sm["cover"] - vs - 1e-12),
                   f"{c['lo']}〜{c['hi']}" + (f"・main -{vs}" if tf else ""), min(sm["cover"] - c["lo"], c["hi"] - sm["cover"]), ref))
    if tf:
        its.append(_rot_report(P, "Y3d", nm, lambda r: r.get("rot")))
    ok = max(sn["comp"]) <= c["comp"]
    its.append(_it("Y2", f"{nm}: 6 成分の中央比が {c['comp']} 以下", " ".join(_f3(v) for v in sm["comp"]), " ".join(_f3(v) for v in sn["comp"]), ok,
                   f"<= {c['comp']}", c["comp"] - max(sm["comp"]), ref))
    if ref:
        for key, vals in (("bg", LAYOUT_BG), ("blur", LAYOUT_BLUR)):
            a, b = [], []
            for v in vals:
                S = [r for r in P if r[key] == v]
                a.append(f"{v:g}:{_f3(_stats2([_side(r, 'main') for r in S])['cover'])}")
                b.append(f"{v:g}:{_f3(_stats2([_side(r, 'new') for r in S])['cover'])}")
            its.append(_it("Y4" + key, f"{nm}: {key} 別の c95（報告）", " ".join(a), " ".join(b), None, ref=True))
        for it in its:
            if it["id"] in ("Y0", "Y0b"):
                it["ref"] = False
    return its


def judge_dark(rows, tf=False):
    c = CMP_CRIT["dark"]
    P = [r for r in rows if r.get("det") == 1 and r["main"].get("det") == 1]
    S = {w: [x for x in (_side(r, w) for r in P) if not x["amb"]] for w in ("main", "new")}
    its = [_m1(P, "D1", "暗い縁", tf), _flag_report(P, "D1r", "暗い縁")]
    cells = {}
    for w in ("main", "new"):
        for x in S[w]:
            cells.setdefault((w, x["cond"]), []).append(x["d2"] <= CHI95)
    nc = sorted({k[1] for k in cells})
    big = lambda w, k: (w, k) in cells and len(cells[(w, k)]) >= c["cell_n"]       # 曖昧でない n が cell_n 以上のセルだけ数える
    cv = lambda w, k: float(np.mean(cells[(w, k)]))
    low = {w: [(cv(w, k), k) for k in nc if big(w, k) and cv(w, k) < c["cell"]] for w in ("main", "new")}
    worst = {w: min(((cv(w, k), k) for k in nc if big(w, k)), default=(float("nan"), "")) for w in ("main", "new")}
    its.append(_it("D2", f"暗い縁: c95 < {c['cell']} のセル数（報告、合否なし。セル = 条件、曖昧でない n {c['cell_n']} 以上、全 {len(nc)} 条件）",
                   str(len(low["main"])), str(len(low["new"])), None))
    its.append(_it("D3", "暗い縁: 最悪のセルの c95（n が大きいセルだけ。報告）", f"{_f3(worst['main'][0])} {worst['main'][1]}", f"{_f3(worst['new'][0])} {worst['new'][1]}", None))
    drops = sorted(((cv("main", k) - cv("new", k), k) for k in nc if big("main", k) and big("new", k)), reverse=True)[:5]
    its.append(_it("D4", "暗い縁: main からの c95 の低下が大きい 5 セル（報告。条件 低下 main → 新 n）", "-", "-", None, notes=[
        f"{k} {d:+.3f} {cv('main', k):.3f} → {cv('new', k):.3f} n {len(cells[('new', k)])}" for d, k in drops]))
    return its


KC_IDS = ("E1", "E2", "E3", "X1", "X2", "M1", "L1", "D1", "Y0", "Y0b")      # --kind-changes: 完全一致・c95 が等しい項目は、detect の指紋が前と同じ場面だけで判定する
KC_REPORT = ("S13",)      # --kind-changes: 印の付き方を変えたときの項目（新しく印が付いた検出の取り違えの割合）。#253 は印の規則を変えないので報告だけ


def _xb(rows):
    """XB1（#253）: 前の版で blur があった（密な読み）検出が、新でサドル点（blur が None）に戻った数。0 件でなければ不合格。
    比べる検出（両方で 1 つ検出して量がある場面）が 0 件でも不合格。"""
    both = [r for r in rows if "bn" in r and "bn" in r["main"]]
    back = sum((not r["main"]["bn"]) and r["bn"] for r in both)
    nb = sum(not r["main"]["bn"] for r in both)
    return _it("XB1", f"密な読みがサドル点に戻る検出（前は blur あり・新は blur が None）の数 / 両方で測れた {len(both)}（前で blur あり {nb}）。0 件でなければ不合格。比べる検出が 0 件も不合格",
               "-", str(back), back == 0 and bool(both))


def _match_dk(a, b):
    """main の dk（a）と新の dk（b）を、ID ごとに突き合わせる（#263）。(1) 完全に同じ項目どうしを先に組にする、(2) 残りが main・新とも 1 つずつなら組にする、
    (3) 残りが main・新とも 1 つ以上で、どちらかが 2 つ以上なら突き合わせ不能（dk には四隅がなく指紋だけなので、近さでは選べない）。並び順は使わない。
    戻り値: (組 [(main の項目, 新の項目)]、main だけの項目、新だけの項目、突き合わせ不能の ID があるか)。"""
    ids = []
    for x in list(a) + list(b):
        if x[0] not in ids:
            ids.append(x[0])
    pairs, only_a, only_b, amb = [], [], [], False
    for i in ids:
        ra, rb = [x for x in a if x[0] == i], [x for x in b if x[0] == i]
        for x in list(ra):
            if x in rb:
                rb.remove(x)
                ra.remove(x)
                pairs.append((x, x))
        if len(ra) == 1 and len(rb) == 1:
            pairs.append((ra[0], rb[0]))
        elif ra and rb:
            amb = True
        else:
            only_a += ra
            only_b += rb
    return pairs, only_a, only_b, amb


def _pair_kind(x, y):
    """組（main の項目 x、新の項目 y）の説明（#263）: "same"、"kind"（読みの種類が変わった。hamming の違いは問わない）、
    "ll"（直線のまま指紋が違う。hamming は同じ）、None（等方・サドル点のまま何か違う、種類が同じで hamming が違う）。hamming の変化は KH が見る。"""
    if x == y:
        return "same"
    if x[2] != y[2]:
        return "kind"
    if x[2] == "l" and x[1] == y[1]:
        return "ll"
    return None


def _explain(r):
    """指紋が前と違う 1 場面（行）が何で説明できるか（#253、#263 で突き合わせを直した）。検出は ID ごとに _match_dk で 1 つずつ突き合わせる（並び順は使わない）。
    "kind": 読みの種類（サドル点 s・等方 i・直線 l）が変わった検出がある、"ll": 種類が同じ直線のまま四隅が動いた検出だけ（hamming は同じ）、
    "gl": 検出が増えた・減った（単一の場面では検出がタグ 1 つだけの出入り。Layout では main の検出が全部そのまま残り、見せたタグが 1 つ増えただけ。条件は変更前のまま）。単一の場面では、残りの検出の全部が上の規則で説明できること、
    None: 説明できない（サドル点・等方で何か変わった、種類が同じで hamming が変わった、ほかの検出が出入りした、突き合わせ不能、並び順だけ違う、など）。同じ指紋なら "same"。"""
    a, b = r["main"].get("dk"), r.get("dk")
    if a is None or b is None:
        return None
    if a == b:
        return "same"
    pairs, only_a, only_b, amb = _match_dk(a, b)
    if amb:
        return None
    ks = [_pair_kind(x, y) for x, y in pairs]
    if None in ks:
        return None
    if only_a or only_b:
        vis = r.get("vis")
        if len(only_a) + len(only_b) != 1:
            return None
        if vis is None:
            # 単一の場面: 変更前と同じ条件（(ID, hamming) の集合の差がちょうど 1 つで、どちらにも同じ (ID, hamming) が重ならず、その ID が見せたタグ）。
            ka, kb = [(x[0], x[1]) for x in a], [(x[0], x[1]) for x in b]
            sym = set(ka) ^ set(kb)
            one = len(set(ka)) == len(ka) and len(set(kb)) == len(kb) and len(sym) == 1
            return "gl" if one and r.get("tid") is not None and next(iter(sym))[0] == r["tid"] else None
        # 変更 A（2026-12-28 にユーザーが承認）: Layout で main の検出が全部そのまま残り、見せたタグが 1 つ増えただけの場面（変更前と同じ条件）
        if all(k == "same" for k in ks) and len(b) == len(a) + 1 and all(x in b for x in a) and only_b and only_b[0][0] in vis and only_b[0][0] not in {x[0] for x in a}:
            return "gl"
        return None
    return "kind" if "kind" in ks else "ll" if "ll" in ks else None


def _kh(rows):
    """KH（#263、合否）: hamming の変化を、使う人が許す訂正の数 h = 0・1 のそれぞれで差し引きする。突き合わせた組（両方で読めた同じ ID）と、
    増えた検出のうち見せたタグのもの。失う = main が h 以下で新が h 超、得る = main が h 超で新が h 以下の組 + 増えた検出で hamming が h 以下。
    h = 0・1 の両方で 失う <= 得る、組が 0 件は不合格。"""
    npair = up = down = ngain = namb = 0
    lose, gain, lost_rows = {0: 0, 1: 0}, {0: 0, 1: 0}, {0: [], 1: []}
    for r in rows:
        a, b = r["main"].get("dk"), r.get("dk")
        if a is None or b is None:
            continue
        pairs, _, only_b, amb = _match_dk(a, b)
        if amb:
            namb += 1
            continue
        ok_ids = set(r["vis"]) if r.get("vis") is not None else ({r["tid"]} if r.get("tid") is not None else set())
        for x, y in pairs:
            npair += 1
            up += y[1] > x[1]
            down += y[1] < x[1]
            for h in (0, 1):
                if x[1] <= h < y[1]:
                    lose[h] += 1
                    lost_rows[h].append(f"hamming {x[1]} → {y[1]} で失う（h = {h}）seed {r['seed']} i {r['i']} ID {x[0]}")
                elif y[1] <= h < x[1]:
                    gain[h] += 1
        ids_a = {x[0] for x in a}
        new_hams = {}
        for y in only_b:
            if y[0] in ok_ids and y[0] not in ids_a:      # main がその場面で読んでいない、見せたタグだけ（同じ ID は 1 つと数える。hamming は大きいほう）
                new_hams[y[0]] = max(new_hams.get(y[0], 0), y[1])
        for hm in new_hams.values():
            ngain += 1
            for h in (0, 1):
                gain[h] += hm <= h
    ok = npair > 0 and all(lose[h] <= gain[h] for h in (0, 1))
    return _it("KH", f"hamming（訂正の数）の変化。突き合わせた組 {npair}（hamming が増えた {up}、減った {down}）と、増えた検出のうち見せたタグ {ngain} 件（突き合わせ不能の場面 {namb} は数えない）。"
               f"h = 0・1 のそれぞれで、失う（main が h 以下で新が h 超）が得る（main が h 超で新が h 以下の組 + 増えた検出で h 以下）以下。組が 0 件は不合格",
               "-", f"h0 失う {lose[0]} 得る {gain[0]}、h1 失う {lose[1]} 得る {gain[1]}", ok, "失う <= 得る（h = 0・1）",
               notes=[f"KH {t}" for t in (lost_rows[0] + lost_rows[1])[:10]])


def _kind_report(rows):
    """--kind-changes の報告（2 行）。KC: detect の指紋が前と違う場面の数と、その c95（印なしの検出。前 / 新）。
    KX: その違う場面を「読みの種類が変わった検出」「直線 → 直線で四隅が動いた検出」「検出の増減」で説明し、説明できない場面の数（0 でなければ報告）。"""
    diff = [r for r in rows if r["dsig"] != r["main"]["dsig"]]
    P = [r for r in diff if r.get("det") == 1 and r["main"].get("det") == 1 and r.get("d2") is not None and r["main"].get("d2") is not None]
    cv = lambda S: (f"{float(np.mean([x['d2'] <= CHI95 for x in S])):.3f}（n {len(S)}）" if S else "nan（n 0）")
    kc = _it("KC", f"detect の指紋が前と違う場面 {len(diff)} / {len(rows)} の、両方で 1 つ検出した {len(P)} 件の c95（印なしの検出。報告）",
             cv([r["main"] for r in P if not r["main"]["amb"]]), cv([r for r in P if not r["amb"]]), None)
    ex = [(r, _explain(r)) for r in diff]
    n = {k: sum(e == k for _, e in ex) for k in ("kind", "ll", "gl")}
    bad = [r for r, e in ex if e is None]
    note = [f"説明できない場面 seed {r['seed']} i {r['i']}: 前 {r['main'].get('dk')} 新 {r.get('dk')}" for r in bad[:10]]
    kx = _it("KX", f"dsig（道具の指紋: ID・hamming・四隅・H）が前と違う場面 {len(diff)} の内訳: 読みの種類が変わった検出がある {n['kind']}、直線 → 直線で四隅が動いた検出だけ {n['ll']}、"
             f"検出の増減（タグ 1 つの出入り）{n['gl']}、説明できない {len(bad)}。説明できない場面が 1 件でも不合格（種類が変わった検出の hamming の変化は KH が見る）",
             "-", f"説明できない {len(bad)} / {len(diff)}", not bad, "= 0", notes=note)
    # 増えた検出（前になくて新にある ID）が見せたタグだけか（合否。厳しくする側）と、Layout の「見せたタグが 1 つ増えただけ」の場面（報告）
    gained, alien, fresh = [], [], []
    for r in diff:
        ma, nb = r["main"].get("dk"), r.get("dk")
        if ma is None or nb is None:
            continue
        ia, ib = {x[0] for x in ma}, {x[0] for x in nb}
        ok_ids = set(r["vis"]) if r.get("vis") is not None else ({r["tid"]} if r.get("tid") is not None else set())
        for x in nb:
            if x[0] not in ia:
                gained.append((r, x))
                if x[0] not in ok_ids:
                    alien.append((r, x))
        if r.get("vis") is not None and ia <= ib and len(ib - ia) == 1 and (ib - ia) <= set(r["vis"]) and len(nb) == len(ma) + 1 and _explain(r) == "gl":
            fresh.append(r)
    kx2 = _it("KX2", f"増えた検出（前になくて新にある ID）{len(gained)} 件のうち、見せたタグでない ID の検出。0 件でなければ不合格",
              "-", str(len(alien)), not alien, "= 0",
              notes=[f"見せたタグでない ID {x[0]} seed {r['seed']} i {r['i']}" for r, x in alien[:10]])
    ham = {h: sum(x[1] == h for _, x in gained) for h in sorted({x[1] for _, x in gained})}
    lay = [r for r in diff if r.get("vis") is not None and r.get("d2") is not None and r["main"].get("d2") is not None]
    farther = [r for r in lay if r["d2"] > CHI95 >= r["main"]["d2"]]
    nof = [(r, x) for r, x in gained if not r.get("amb") and r.get("d2") is not None and r["d2"] > CHI95]
    kxa = _it("KXa", f"報告（変更案 A で「説明できる」とした増えた検出の質）: 増えた検出 {len(gained)} 件（hamming {ham}）のうち、新に印がなく d2 が c95 の限度を超える場面 {len(nof)}。"
              f"Layout で d2 が c95 の限度を超える側に動いた場面 {len(farther)}",
              "-", f"Layout で見せたタグが増えただけの場面 {len(fresh)}", None)
    return [kc, kx, kx2, kxa, _kh(rows)]


KC3_LIMIT = {"single": 0.01, "occ": 0.005, "layout": 0.015, "layoutbg": 0.015, "dark": 0.002, "line": 0.35}      # dsig が前と違う場面の割合の上限（#253）


def _kc_judge(what, rows):
    """--kind-changes で、dsig が前と違う場面そのものに合否を付ける（#253）。
    KC1: 印なしの検出の c95（line は新が main 以上、single は main −0.05 以上。新の検出が 30 件未満は判定なし）。
    KC2: 四隅か H が変わった検出で、回転が 5° 超悪くなって新に印がない数 0、main が読めて新が読めない検出 0。
    KC3: dsig が違う場面の割合が上限以下で、同じ場面が 1 つ以上ある。"""
    diff = [r for r in rows if r["dsig"] != r["main"]["dsig"]]
    its = []
    both = [r for r in diff if r.get("d2") is not None and r["main"].get("d2") is not None] if what in ("layout", "layoutbg") else \
        [r for r in diff if r.get("det") == 1 and r["main"].get("det") == 1 and r.get("d2") is not None and r["main"].get("d2") is not None]
    if what in ("single", "line"):
        nm, nn = [r["main"] for r in both if not r["main"]["amb"]], [r for r in both if not r["amb"]]
        cm = float(np.mean([x["d2"] <= CHI95 for x in nm])) if nm else float("nan")
        cn = float(np.mean([x["d2"] <= CHI95 for x in nn])) if nn else float("nan")
        slack = 0.0 if what == "line" else 0.05
        judged = len(nn) >= 30 and len(nm) >= 30
        ok = (cn >= cm - slack) if judged else None
        its.append(_it("KC1", f"dsig が違う場面の c95（印なし。両方で検出）: {'新が main 以上' if what == 'line' else '新が main −0.05 以上'}。30 件未満は判定なし",
                       f"{cm:.3f}（n {len(nm)}）", f"{cn:.3f}（n {len(nn)}）" + ("" if judged else "（判定なし）"), ok, ">= main" if what == "line" else ">= main - 0.05"))
    rot0 = lambda x: x["rot"][0] if isinstance(x.get("rot"), (list, tuple)) and len(x["rot"]) == 2 else x.get("rot") if isinstance(x.get("rot"), (int, float)) else None
    rotbad = [r for r in both if rot0(r) is not None and rot0(r["main"]) is not None and rot0(r) - rot0(r["main"]) > ROT_BAD and not r["amb"]]
    lost = [r for r in diff if {x[0] for x in r["main"].get("dk") or []} - {x[0] for x in r.get("dk") or []}]
    its.append(_it("KC2", f"dsig が違う場面 {len(diff)} の、回転が 5° 超悪くなって新に印がない検出（比べた {len(both)}）と、main が読めて新が読めない検出。どちらも 0。"
                   ,
                   "-", f"回転 {len(rotbad)}、読めない {len(lost)}", not rotbad and not lost, "= 0",
                   notes=[f"KC2 seed {r['seed']} i {r['i']}" for r in (rotbad + lost)[:10]]))
    n = len(rows)
    same = n - len(diff)
    lim = KC3_LIMIT[what]
    its.append(_it("KC3", f"dsig が違う場面の割合 {len(diff)} / {n} が {lim * 100:g}% 以下。同じ場面が 0 件は不合格",
                   "-", f"{100 * len(diff) / max(n, 1):.2f}%、同じ {same}", n > 0 and same > 0 and len(diff) <= lim * n, f"<= {lim * 100:g}%"))
    return its


SMALL_ID = {"tgt": "TG", "shade": "SH"}


def _event(r):
    """事象: 測った点で、印がなく、位置の z の絶対値が 8 を超える。"""
    return bool(r.get("meas")) and not r["amb"] and max(abs(v) for v in r["z"][3:]) > 8


def judge_small(what, rows):
    """tgt（周りが暗くぼけた小さいタグ）と shade（影）の判定（#253、design4・design5）。基準は変えない:
    読めなくなった検出 0、前になくて新にある事象 0（1 件ずつ数える。差し引きではない）、変わった検出の回転 5° 超の悪化 0 と奥行き 1 ポイント超の悪化 0。
    比べる検出（前で 1 つ検出）が 0 件なら不合格。"""
    q = SMALL_ID[what]
    B = [r for r in rows if r["main"].get("det") == 1]
    P = [r for r in B if r["det"] == 1]
    lost = [r for r in B if r["det"] != 1]
    gain = [r for r in rows if r["main"].get("det") != 1 and r["det"] == 1]
    evb, evn = [r for r in P if _event(r["main"])], [r for r in P if _event(r)]
    new_only = [r for r in P if _event(r) and not _event(r["main"])]
    gone = [r for r in P if _event(r["main"]) and not _event(r)]
    ch = [r for r in P if r["dsig"] != r["main"]["dsig"]]
    rot = [r for r in ch if r["rot"][0] - r["main"]["rot"][0] > ROT_BAD]
    dep = [r for r in ch if abs(r["tz"]) - abs(r["main"]["tz"]) > 1]
    its = [_it(f"{q}1", f"[{what}] 読めなくなった検出（前で 1 つ検出・新で 1 つでない）/ 前で検出 {len(B)}（場面 {len(rows)}）。前で検出が 0 件は不合格",
               "-", str(len(lost)), not lost and bool(B), "= 0"),
           _it(f"{q}2", f"[{what}] 前になくて新にある事象（測った点・印なし・位置の z の絶対値が 8 超。1 件ずつ数える）/ 両方で検出 {len(P)}。前だけの事象（解消）{len(gone)}。0 件は不合格",
               str(len(evb)), f"{len(evn)}（新だけ {len(new_only)}）", not new_only and bool(P), "新だけ = 0",
               notes=[f"新しい事象 seed {r['seed']} i {r['i']} px {r['px']:.0f} tilt {r['tilt']:.0f}: z の絶対値 {[round(abs(v), 1) for v in r['z'][3:]]}" for r in new_only[:10]]),
           _it(f"{q}3", f"[{what}] 変わった検出（指紋が違う）{len(ch)} 件の、回転が 5° 超悪くなった数（最初の解）。両方で検出が 0 件は不合格",
               "-", str(len(rot)), not rot and bool(P), "= 0"),
           _it(f"{q}4", f"[{what}] 変わった検出 {len(ch)} 件の、奥行きの誤差が 1 ポイント超悪くなって新に印がない数は 0。印がある悪化は、1 ポイント超良くなった数以下（変更案 B。2026-12-28 にユーザーが承認）。両方で検出が 0 件は不合格",
               "-", f"印なし {len([r for r in dep if not r['amb']])}、印あり {len([r for r in dep if r['amb']])}（良くなった {len([r for r in ch if abs(r['main']['tz']) - abs(r['tz']) > 1])}）",
               not [r for r in dep if not r["amb"]] and len([r for r in dep if r["amb"]]) <= len([r for r in ch if abs(r["main"]["tz"]) - abs(r["tz"]) > 1]) and bool(P),
               "印なし = 0、印あり <= 良くなった数")]
    cv = lambda S: f"{float(np.mean([x['d2'] <= CHI95 for x in S])):.3f}（n {len(S)}）" if S else "nan"
    med = lambda v: f"{float(np.median(v)):.3f}" if len(v) else "nan"
    dep_nf = [r for r in dep if not r["amb"]]
    dep_fl = [r for r in dep if r["amb"]]
    imp = [r for r in ch if abs(r["main"]["tz"]) - abs(r["tz"]) > 1]
    its.append(_it(f"{q}9", f"[{what}] 報告（変更案 B の形。合否に入れない）: 奥行きが 1 ポイント超悪くなった検出 {len(dep)} のうち、新に印がないもの・印があるもの。1 ポイント超良くなった検出 {len(imp)}",
                   "-", f"印なし {len(dep_nf)}、印あり {len(dep_fl)}（良くなった {len(imp)}）", None))
    its.append(_it(f"{q}7", f"[{what}] 報告: 新しく読めた検出（前は検出なし）{len(gain)}、c95（印なし。両方で検出）、変わった検出の回転・奥行きの誤差の絶対値の中央値",
                   f"{cv([r['main'] for r in P if not r['main']['amb']])} 回転 {med([r['main']['rot'][0] for r in ch])} 奥行き {med([abs(r['main']['tz']) for r in ch])}",
                   f"{cv([r for r in P if not r['amb']])} 回転 {med([r['rot'][0] for r in ch])} 奥行き {med([abs(r['tz']) for r in ch])}", None))
    il = [r for r in P if "kd" in r and "kd" in r["main"] and r["main"]["kd"] == "i" and r["kd"] == "l"]
    cnt = {}
    for r in P:
        if "kd" in r and "kd" in r["main"] and r["kd"] != r["main"]["kd"]:
            cnt[f"{r['main']['kd']}→{r['kd']}"] = cnt.get(f"{r['main']['kd']}→{r['kd']}", 0) + 1
    ce = [(r["main"]["ce"], r["ce"]) for r in il if "ce" in r and "ce" in r["main"]]
    wd = [b - a for a, b in ce]
    rd = [r["rot"][0] - r["main"]["rot"][0] for r in il]
    if what == "tgt":
        frac = len(il) / max(len(P), 1)
        mworse = (float(np.median([b for _, b in ce])) - float(np.median([a for a, _ in ce]))) if ce else float("nan")
        its.append(_it("TG5", f"[tgt] 等方 → 直線に変わった検出が両方で検出 {len(P)} の 4.5% 以下（{len(il)} 件）。比べる検出 0 件・等方 → 直線 0 件は不合格",
                       "-", f"{100 * frac:.2f}%", bool(P) and bool(il) and frac <= 0.045, "<= 4.5%"))
        its.append(_it("TG6", f"[tgt] 等方 → 直線 {len(il)} 件の、四隅の最大誤差の中央値の悪化が +0.10 px 以下（{mworse:+.3f}）、0.5 px 超悪くなった検出 {sum(w > 0.5 for w in wd)}、回転が 2° 超悪くなった検出 {sum(w > 2 for w in rd)}。後ろの 2 つは 0",
                       "-", f"{mworse:+.3f}、{sum(w > 0.5 for w in wd)}、{sum(w > 2 for w in rd)}",
                       bool(ce) and len(ce) == len(il) and mworse <= 0.10 and not any(w > 0.5 for w in wd) and not any(w > 2 for w in rd), "<= +0.10、0、0"))
    its.append(_it(f"{q}8", f"[{what}] 報告: 読みの種類が変わった検出 {cnt}（s サドル点・i 等方・l 直線）。等方 → 直線 {len(il)} 件（両方で検出 {len(P)} の {100 * len(il) / max(len(P), 1):.1f}%）の"
                   f"四隅の最大誤差の中央値（px）、0.1 px 超・0.15 px 超悪くなった数、最大",
                   med([a for a, _ in ce]), f"{med([b for _, b in ce])}、{sum(b - a > 0.1 for a, b in ce)}・{sum(b - a > 0.15 for a, b in ce)}、{max((b - a for a, b in ce), default=float('nan')):+.3f}", None))
    return its


# ------------------------------------------------------------------ #256: 対象の検出の判定（--target-fix）
# 対象の検出 = 密な合わせ込みを試して捨てた（blur が None で iso がある）、weak でない検出（main の側だけで決める）。
# 対象の検出は動いてよいので、完全一致は「main に対象の検出がない場面」だけに掛け（E0・D0 で変わる範囲と検出の数を見る）、
# 対象の中は K0〜K5（single・tgt・dark）、G1・G3（single）、G2（tgt）、H1・H2（shade）、H3（occs）、OR1・OR2（向きと印）で判定する。
CHG_CRIT = dict(k0=80, k1=0.25, p90=2.0, over3=0.02, good=0.70, bad=0.05, rot_half=0.5, unflag_bad=0, z3=0.10, min_n=30, g1=1, g2=0.10, g2_main=50,
                k3_dark_few=40, k3_dark_bad=2, min_n_tgt=150, min_n_dark=20, k5_min=20, g1_main=4, g1_frac=0.25, h1_rot=0.20, h3_min=30, h2_vs=0.010)
TF_WHATS = ("single", "occ", "layout", "line", "layoutbg", "dark", "tgt", "shade", "occs", "trk", "trks", "trkm", "trksm", "trkg", "trkgm", "trke", "trkn", "trkd", "calib")
ORIENT_WHATS = ("single", "tgt", "shade", "dark", "occs")      # OR1・OR2 に集める場面（向きと印を測る単一タグの場面）


def _changed(rows):
    """変わった検出 = 両方で 1 つ検出して、detect の指紋が違う場面の行。"""
    return [r for r in rows if r.get("det") == 1 and r["main"].get("det") == 1 and r["dsig"] != r["main"]["dsig"] and "tz" in r["main"] and "tz" in r]


def _is_event(r):
    """事象 = サドル点を測った読み（meas）で、印がなく、位置の誤差が見積もりの 8 倍を超える検出。"""
    return bool(r.get("meas")) and not r["amb"] and max(abs(v) for v in r["z"][3:6]) > 8


def _g(v):
    return f"{v:g}" if isinstance(v, (int, float)) else str(v)


def _judge_changed(rows, what, label):
    """K0〜K5（#256）: 変わった検出（_changed）の良否。single・tgt・dark で使う。
    変わった検出の最小件数: tgt は 150 件未満で不合格、dark は 20 件未満で「判定なし」（件数と一覧を報告）、single は 30 件未満で報告（0 件は不合格）。"""
    c = CHG_CRIT
    P = _changed(rows)
    n = len(P)
    need = c["min_n_tgt"] if what == "tgt" else c["min_n_dark"] if what == "dark" else c["min_n"]
    judge = n >= need
    na = what == "dark"
    if judge:
        ok = lambda v: bool(v)
        why = ""
    elif what == "tgt":
        ok = lambda v: False
        why = f"（変わった検出が {need} 件未満は不合格）"
    elif na:
        ok = lambda v: None
        why = f"（変わった検出が {need} 件未満のため「判定なし」。件数と全件の一覧を書く）"
    else:
        ok = lambda v: None if n else False
        why = f"（変わった検出が {need} 件未満のため報告。0 件は不合格）"
    nf = lambda: dict(na=True, soft=True) if (na and not judge) else {}
    its = [_it("K0", f"{label}: 変わった検出の数（両方で 1 つ検出して指紋が違う）。{c['k0']} 以上" if what == "single" else f"{label}: 変わった検出の数（報告）",
               "-", str(n), (n >= c["k0"]) if what == "single" else None, f">= {c['k0']}" if what == "single" else "")]
    if not P:
        return its + [_it(k, f"{label}: {t}。変わった検出が 0 件", "-", "-", False) for k, t in
                      (("K1", "奥行き誤差の中央値"), ("K2", "奥行き誤差の 90% 点・3% 超"), ("K3", "0.5 ポイント超の良否"), ("K4", "回転 5 度超の良否"), ("K5", "印なしの検出の位置"))]
    dm = np.array([abs(r["main"]["tz"]) for r in P])
    dn = np.array([abs(r["tz"]) for r in P])
    rm = np.array([r["main"]["rot"][0] for r in P])
    rn = np.array([r["rot"][0] for r in P])
    fl = np.array([bool(r["amb"]) for r in P], bool)
    fm = np.array([bool(r["main"]["amb"]) for r in P], bool)
    mm, mn_ = float(np.median(dm)), float(np.median(dn))
    ratio = mn_ / mm if mm > 0 else float("inf")
    its.append(_it("K1", f"{label}: 変わった検出の奥行き誤差の中央値が main の {c['k1']} 倍以下{why}", f"{mm:.2f}%", f"{mn_:.2f}%（{ratio:.2f} 倍）", ok(ratio <= c["k1"]), f"<= {c['k1']} 倍", **nf()))
    p90, o3 = float(np.percentile(dn, 90)), float((dn > 3).mean())
    its.append(_it("K2", f"{label}: 変わった検出の新の奥行き誤差の 90% 点が {c['p90']}% 以下、3% 超が {c['over3']:.0%} 以下{why}",
                   f"{float(np.percentile(dm, 90)):.2f}%・{int((dm > 3).sum())} 件", f"{p90:.2f}%・{int((dn > 3).sum())} 件", ok(p90 <= c["p90"] and o3 <= c["over3"]), f"<= {c['p90']}%・{c['over3']:.0%}", **nf()))
    good, bad = int((dm - dn > 0.5).sum()), int((dn - dm > 0.5).sum())
    few = what == "dark" and n < c["k3_dark_few"]       # 暗い縁で変わった検出が 40 件未満: 悪くなった検出は件数（2 件以下）で見る
    bad_ok = bad <= c["k3_dark_bad"] if few else bad / n <= c["bad"]
    bad_txt = f"{c['k3_dark_bad']} 件以下（変わった検出が {c['k3_dark_few']} 件未満のとき。{c['k3_dark_few']} 件以上は {c['bad']:.0%} 以下）" if what == "dark" else f"{c['bad']:.0%} 以下"
    its.append(_it("K3", f"{label}: 奥行き誤差が 0.5 ポイント超動いた検出（{good + bad} 件）の、良くなった割合が {c['good']:.0%} 以上、悪くなった割合が {bad_txt}（割合の分母は変わった検出の数 {n}）{why}",
                   "-", f"良 {good}（{good / n:.0%}）・悪 {bad}（{bad / n:.1%}）", ok(good / n >= c["good"] and bad_ok),
                   f">= {c['good']:.0%}・" + (f"<= {c['k3_dark_bad']} 件（{c['k3_dark_few']} 件未満）" if few else f"<= {c['bad']:.0%}"), **nf()))
    rg, rb = int((rm - rn > ROT_BAD).sum()), int((rn - rm > ROT_BAD).sum())
    ru = int(((rn - rm > ROT_BAD) & ~fl).sum())
    its.append(_it("K4", f"{label}: 最初の解の回転が 5 度超動いた検出で、悪くなった数が良くなった数の半分以下、悪くなって印がないものが {c['unflag_bad']} 件{why}",
                   "-", f"良 {rg}・悪 {rb}（印なし {ru}）", ok(rb <= c["rot_half"] * rg and ru <= c["unflag_bad"]), f"悪 <= 良 x {c['rot_half']}・印なし <= {c['unflag_bad']}", **nf()))
    U = [r for r in P if not r["amb"]]
    z3 = [r for r in U if max(abs(v) for v in r["z"][3:6]) > 3]
    m3 = [r for r in P if not r["main"]["amb"] and max(abs(v) for v in r["main"]["z"][3:6]) > 3]
    its.append(_it("K5", f"{label}: 変わった検出のうち新で印がないもの（{len(U)} 件）で、位置の誤差が見積もりの 3 倍を超える割合が {c['z3']:.0%} 以下。印なしが {c['k5_min']} 件未満は{'「判定なし」' if na else '不合格'}",
                   f"{len(m3)} / {int((~fm).sum())}", f"{len(z3)} / {len(U)}",
                   (None if na else False) if len(U) < c["k5_min"] else ok(len(z3) / len(U) <= c["z3"]), f"<= {c['z3']:.0%}",
                   **(dict(na=True, soft=True) if na and (len(U) < c["k5_min"] or not judge) else {})))
    worse = [r for r in P if abs(r["tz"]) - abs(r["main"]["tz"]) > 1 or r["rot"][0] - r["main"]["rot"][0] > ROT_BAD]
    its.append(_it("KW", f"{label}: 悪くなった検出（奥行き 1 ポイント超か回転 5 度超。報告。{len(worse)} 件）", "-", f"{len(worse)} 件、印なし {sum(not r['amb'] for r in worse)}", None, notes=[
        f"{r['seed']}・{r['i']}・{_g(r['px'])}・{_g(r['blur'])}・{_g(r['bg'])}: 奥行き {r['main']['tz']:.2f} → {r['tz']:.2f}%、回転 {r['main']['rot'][0]:.1f} → {r['rot'][0]:.1f} 度、印 {r['main']['amb']} → {r['amb']}" for r in worse]))
    te = lambda w: " ".join(f"{float(np.median([abs(_side(r, w)['te'][k]) for r in P if 'te' in _side(r, w)] or [float('nan')])):.2f}" for k in range(3))
    its.append(_it("KT", f"{label}: 変わった検出の並進誤差 x・y・奥行き ÷ 奥行き（中央値、%。報告）", te("main"), te("new"), None))
    its.append(_it("KF", f"{label}: 変わった検出の印の数（報告）", f"{int(fm.sum())} / {n}", f"{int(fl.sum())} / {n}", None))
    return its


def _events(rows, label, what):
    """G1・G3（single）、G2（tgt）: 事象（_is_event）が新でどれだけ減るか。
    G1: 新だけの事象（新にあって main にない）0 件、かつ新の事象が main の 1/4 以下。main が 4 件未満は、新だけの事象があれば不合格、なければ「判定なし」（比べる検出が 0 件は不合格）。
    G2: 新が main の 10% 以下（端数切り捨て）で、main が 50 件以上。G3: 位置の誤差が見積もりの 8 倍超（印なし）の検出が main 以下。"""
    c = CHG_CRIT
    P = [r for r in rows if r.get("det") == 1 and r["main"].get("det") == 1 and "z" in r and "z" in r["main"]]
    em = [r for r in P if _is_event(r["main"])]
    en = [r for r in P if _is_event(r)]
    only = [r for r in en if not _is_event(r["main"])]
    lst = [f"{'main' if w == 'm' else '新'} {r['seed']}・{r['i']}・{r['px']:g}・{r['blur']:g}・{r['bg']:g}: z {[round(v, 1) for v in (r['main'] if w == 'm' else r)['z'][3:6]]}"
           for w, S in (("m", em), ("n", en)) for r in S]
    its = []
    if what == "single":
        enough = len(em) >= c["g1_main"]
        its.append(_it("G1", f"{label}: 事象（測った点・印なし・x・y・z のどれか 1 成分で位置の誤差が見積もりの 8 倍超）が、新だけにあるもの 0 件で、新の件数が main の 1/4 以下。"
                       f"main が {c['g1_main']} 件未満なら、新だけの事象が 1 件でもあれば不合格、なければ「判定なし」（{len(P)} 検出）", str(len(em)), f"{len(en)}（新だけ {len(only)}）",
                       (not only and len(en) <= c["g1_frac"] * len(em)) if P and enough else (False if only else None if P else False),
                       f"新だけ = 0・<= main の 1/4・main >= {c['g1_main']}", notes=lst, na=bool(P) and not enough and not only))
        o8 = lambda S, w: sum((not _side(r, w)["amb"]) and max(abs(v) for v in _side(r, w)["z"][3:6]) > 8 for r in S)
        its.append(_it("G3", f"{label}: 位置の誤差が見積もりの 8 倍超（印なし、全検出）が main 以下", str(o8(P, "main")), str(o8(P, "new")), bool(P) and o8(P, "new") <= o8(P, "main")))
    else:
        its.append(_it("G2", f"{label}: 事象が新で main の {c['g2']:.0%} 以下（端数切り捨て）、main が {c['g2_main']} 件未満は不合格（{len(P)} 検出）", str(len(em)), str(len(en)),
                       len(em) >= c["g2_main"] and len(en) <= int(c["g2"] * len(em)), f"<= {c['g2']:.0%}（端数切り捨て）・main >= {c['g2_main']}", notes=lst))
    return its


def _worse_better(r):
    """変わった検出 r が悪くなったか（奥行き 1 ポイント超か回転 5 度超）、良くなったか（悪くなっておらず、どちらかが同じだけ良くなった）。"""
    dz = abs(r["tz"]) - abs(r["main"]["tz"])
    dr = r["rot"][0] - r["main"]["rot"][0]
    worse = dz > 1 or dr > ROT_BAD
    return worse, (not worse) and (dz < -1 or dr < -ROT_BAD)


def _not_worse(P, id, label, min_n, strict=False, soft=False):
    """変わった検出 P が悪くなっていない（H1・H3w の共通部分）。
    いつでも不合格: 回転が 5 度超悪くなって印なし、奥行きが 1 ポイント超悪くなって印なし（件数が足りなくても。悪化があるのに「判定なし」にはしない）。
    P が min_n 件以上のときの不合格: 印がある悪化（回転か奥行き）が良くなった数（回転か奥行き）を超える。
    strict（H1）: 上の 2 つめと、奥行きが 1 ポイント超悪くなった数が良くなった数を超える（印の有無によらず）を、件数によらず不合格にする。
    悪化がなく P が min_n 件未満なら「判定なし」（0 件も。合格にはしない）。soft: 判定なしでもマージを止めない。"""
    nf_rot = [r for r in P if r["rot"][0] - r["main"]["rot"][0] > ROT_BAD and not r["amb"]]
    nf_dep = [r for r in P if abs(r["tz"]) - abs(r["main"]["tz"]) > 1 and not r["amb"]]
    wb = [_worse_better(r) for r in P]
    fl_w = sum(w and bool(r["amb"]) for (w, _), r in zip(wb, P))
    better = sum(b for _, b in wb)
    dep_w = sum(abs(r["tz"]) - abs(r["main"]["tz"]) > 1 for r in P)
    dep_b = sum(abs(r["main"]["tz"]) - abs(r["tz"]) > 1 for r in P)
    enough = len(P) >= min_n
    hard = bool(nf_rot or nf_dep)
    other = fl_w > better or (strict and dep_w > dep_b)
    if hard or (other and (enough or strict)):
        ok = False
    else:
        ok = True if enough else None
    na = ok is None
    return _it(id, f"{label}: 変わった検出 {len(P)} 件で、回転が 5 度超悪くなって印なし {len(nf_rot)}・奥行きが 1 ポイント超悪くなって印なし {len(nf_dep)}（どちらも 0。件数が少なくても不合格）、"
               f"印がある悪化 {fl_w} が良くなった数 {better} 以下" + (f"、奥行きが 1 ポイント超悪くなった数 {dep_w} が良くなった数 {dep_b} 以下（件数によらず）" if strict else "")
               + f"。悪化がなく {min_n} 件未満のときだけ「判定なし」", "-",
               f"印なし 回転 {len(nf_rot)}・奥行き {len(nf_dep)}、印あり悪化 {fl_w}、良くなった {better}" + (f"、奥行き 悪 {dep_w}・良 {dep_b}" if strict else ""), ok,
               "印なし = 0・印あり悪化 <= 良くなった数" + ("・奥行きの悪 <= 良" if strict else ""), na=na, soft=na and soft,
               notes=[f"{r['seed']}・{r['i']}・{_g(r['px'])}: 奥行き {r['main']['tz']:.2f} → {r['tz']:.2f}%、回転 {r['main']['rot'][0]:.1f} → {r['rot'][0]:.1f} 度、印 {r['amb']}"
                      for r in nf_rot + nf_dep])


def judge_shade(rows):
    """影の場面（H1・H2。#256）。変わった検出 = 両方で 1 つ検出して detect の指紋が違う場面。
    H1（前回固定した線 + 奥行きの悪化で印なし 0）: 回転・奥行きの悪化で印なし 0、奥行きの悪 <= 良、印あり悪化 <= 良化、回転が 5 度超悪くなった数（印ありを含む）が
    変わった検出の 20% 以下。変わった検出が 30 件未満でも、悪化があれば不合格（悪化がなく 30 件未満のときだけ判定なし）。
    H2: 印なしの検出の c95 が main -0.010 以上。HD: 数の報告。"""
    c = CHG_CRIT
    P = [r for r in rows if r.get("det") == 1 and r["main"].get("det") == 1 and r.get("d2") is not None and r["main"].get("d2") is not None]
    ch = _changed(P)
    rm = np.array([r["main"]["rot"][0] for r in ch])
    rn = np.array([r["rot"][0] for r in ch])
    dm = np.array([abs(r["main"]["tz"]) for r in ch])
    dn = np.array([abs(r["tz"]) for r in ch])
    worse = rn - rm > ROT_BAD
    share = float(worse.sum()) / len(ch) if ch else float("nan")
    nw = _not_worse(ch, "H1", "影", c["min_n"], strict=True)
    nw["text"] += f" 回転が 5 度超悪くなった数（印ありを含む）{int(worse.sum())} / {len(ch)} が {c['h1_rot']:.0%} 以下。比べる検出（両方で 1 つ検出 {len(P)}）が 0 件は不合格"
    if not P:
        nw.update(ok=False, na=False)
    elif ch and share > c["h1_rot"] + 1e-12:         # 変わった検出が少なくても、回転の悪化が 20% を超えれば不合格（H1 の元の線）
        nw.update(ok=False, na=False, soft=False)
    elif nw["ok"] is not None:
        nw["ok"] = bool(nw["ok"])
    cm = [r["main"]["d2"] <= CHI95 for r in P if not r["main"]["amb"]]
    cn = [r["d2"] <= CHI95 for r in P if not r["amb"]]
    c95m = float(np.mean(cm)) if cm else float("nan")
    c95n = float(np.mean(cn)) if cn else float("nan")
    vs = c["h2_vs"]
    return [_it("HD", f"影: 両方で 1 つ検出 {len(P)} 場面のうち変わった検出 {len(ch)}。回転 5 度超 良 {int((rm - rn > ROT_BAD).sum())} / 悪 {int(worse.sum())}、"
                f"奥行き 1 ポイント超 良 {int((dm - dn > 1).sum())} / 悪 {int((dn - dm > 1).sum())}（報告）",
                f"{len(P)} 場面", f"変わった {len(ch)}、悪で印あり {int((worse & np.array([bool(r['amb']) for r in ch], bool)).sum())}", None),
            nw,
            _it("H2", f"影: 印なしの検出の c95 が main -{vs:.3f} 以上（n main {len(cm)} / 新 {len(cn)}）。標本が 0 件は不合格",
                _f3(c95m), _f3(c95n), bool(cm) and bool(cn) and c95n >= c95m - vs - 1e-12, f">= main - {vs}", c95m - c95n)]


def judge_occs(rows):
    """H3（#256）: 小さいタグの遮蔽。対象でない検出は main と完全一致（E0・D0・E1・E2・E3・X1・X2）、対象の検出は悪くなっていない（H3w）。
    H3 は 2 つをまとめた行: 完全一致（読みが同じ検出の pose・cov・印の E4 を含む）か H3w のどれかが不合格なら不合格（件数が少なくても）。
    すべて通っても変わった対象の検出が 30 件未満なら「判定なし」（合格にしない。マージは止めない）。"""
    ex = _exact_items(rows, what="occs", gate=True)
    P = [r for r in rows if r.get("det") == 1 and r["main"].get("det") == 1 and r.get("d2") is not None and r["main"].get("d2") is not None]
    w = _not_worse(_changed(P), "H3w", "小さいタグの遮蔽", CHG_CRIT["h3_min"], soft=True)
    bad = [it["id"] for it in ex if it["ok"] is False]
    head = _it("H3", f"小さいタグの遮蔽（{len(rows)} 場面）: 対象でない検出は main と完全一致（不合格の項目: {' '.join(bad) or 'なし'}）、対象の検出は悪くなっていない（H3w）。"
               f"場面が 0 件は不合格、変わった対象の検出が {CHG_CRIT['h3_min']} 件未満は「判定なし」", "-",
               "一致" if not bad else f"不一致 {' '.join(bad)}",
               False if bad or not rows or w["ok"] is False else w["ok"], "完全一致・H3w", na=bool(rows) and not bad and w["ok"] is None, soft=True)
    return [head, w] + ex


OR1S_MAX = 18        # OR1s: 影の変わった検出で、向きが違うのに印がない検出の数の上限（予行の結果を見たあとに決め直した線。承認 approved6.md。予行の値は 11）
OR1S_SCENES = 21000  # OR1s は影の場面がこの数のときだけ判定する（上限は、この場面数で決めた）
OR2_MIN = 0.55       # OR2: 対象と影の変わった検出で、向きが正しく印がない検出の数が main のこの倍以上（提案）
OR2_MAIN_MIN = 100   # OR2: main の数がこれ未満なら判定なし


def _orient_counts(rows, changed_only=False):
    """向きと印の数（#256）。両方で 1 つ検出した行（changed_only なら、さらに detect の指紋が違う行 = 変わった検出）で、main・新の順に
    (向きが違うのに印なし = 最初の解が 5 度超ずれていて、もう一方の解より悪く、印がない、向きが正しく印なし = 最初の解が 5 度以内で印がない)、検出数。"""
    P = [r for r in rows if r.get("det") == 1 and r["main"].get("det") == 1 and r.get("rot") and r["main"].get("rot")]
    if changed_only:
        P = [r for r in P if r["dsig"] != r["main"]["dsig"]]
    wrong = lambda x: (not x["amb"]) and x["rot"][0] > ROT_BAD and (len(x["rot"]) < 2 or x["rot"][0] > x["rot"][1])
    right = lambda x: (not x["amb"]) and x["rot"][0] <= ROT_BAD
    m = [x["main"] for x in P]
    return (sum(wrong(x) for x in m), sum(right(x) for x in m)), (sum(wrong(x) for x in P), sum(right(x) for x in P)), len(P)


def judge_orient(rows_by_what):
    """OR1・OR1s・OR2・OR2b（#256）: 向きと印。rows_by_what: {場面の種類: 全乱数をまとめた行}。数の定数は上にまとめた（まだ固定ではない）。
    OR1: 向きが違うのに印がない検出の合計（single・tgt・shade・dark・occs）が、新で main 以下。場面の種類ごとの数（影だけの数を含む）を必ず出す。
    OR1s: 影の変わった検出だけで、向きが違うのに印がない検出が新で OR1S_MAX 件以下。影の場面が OR1S_SCENES でなければ「判定なし」。
    OR2: 対象の条件（tgt）と影の変わった検出で、向きが正しく印がない検出が新で main の OR2_MIN 倍以上。main が OR2_MAIN_MIN 件未満は「判定なし」。
    OR2b: 1 枚（single）の変わった検出で、向きが正しく印がない検出が新で main 以上。
    比べる検出が 0 件は「判定なし」。"""
    per = {w: _orient_counts(rows_by_what[w]) for w in ORIENT_WHATS if rows_by_what.get(w)}
    n = sum(v[2] for v in per.values())
    tm, tn = sum(v[0][0] for v in per.values()), sum(v[1][0] for v in per.values())
    fmt = lambda k: " ".join(f"{w}:{v[0][k]}→{v[1][k]}" for w, v in per.items()) or "なし"
    na = n == 0
    its = [_it("OR1", f"向きが違う（最初の解が 5 度超ずれ、もう一方の解より悪い）のに印がない検出の合計（比べる検出 {n}）が新で main 以下。場面の種類ごと（main→新）: {fmt(0)}。比べる検出が 0 件は「判定なし」",
               str(tm), str(tn), None if na else tn <= tm, "合計 <= main", na=na)]
    sh = rows_by_what.get("shade")
    shc = _orient_counts(sh, True) if sh else None
    sha = per.get("shade")
    full = bool(sh) and len(sh) == OR1S_SCENES
    its.append(_it("OR1s", f"向きが違うのに印がない検出のうち、影の変わった検出（{shc[2] if shc else 0}）だけの数が新で {OR1S_MAX} 件以下。影の場面が {OR1S_SCENES} 件でなければ「判定なし」"
                   f"（影の場面 {len(sh) if sh else 0}。影の全検出では main→新 {sha[0][0] if sha else '-'}→{sha[1][0] if sha else '-'}）",
                   str(shc[0][0]) if shc else "-", str(shc[1][0]) if shc else "判定なし（影の行がない）",
                   (shc[1][0] <= OR1S_MAX) if full else None, f"<= {OR1S_MAX}（提案）", na=not full))
    ts = [_orient_counts(rows_by_what[w], True) for w in ("tgt", "shade") if rows_by_what.get(w)]
    m2, n2 = sum(v[0][1] for v in ts), sum(v[1][1] for v in ts)
    na2 = not ts or m2 < OR2_MAIN_MIN
    its.append(_it("OR2", f"向きが正しく（最初の解が 5 度以内）印がない、対象の条件と影の変わった検出の数が新で main の {OR2_MIN} 倍以上。main が {OR2_MAIN_MIN} 件未満は「判定なし」"
                   f"（印が増えると減る。余計な印の指標）", str(m2), f"{n2}（{n2 / m2:.2f} 倍）" if m2 else str(n2), None if na2 else n2 >= OR2_MIN * m2, f">= main x {OR2_MIN}（提案）", na=na2))
    sg = _orient_counts(rows_by_what["single"], True) if rows_by_what.get("single") else None
    its.append(_it("OR2b", "向きが正しく印がない、1 枚の変わった検出の数が新で main 以上", str(sg[0][1]) if sg else "-", str(sg[1][1]) if sg else "判定なし（1 枚の行がない）",
                   (sg[1][1] >= sg[0][1]) if sg and sg[2] else None, ">= main（提案）", na=not (sg and sg[2])))
    return its


# ---- Tracker の段（#256）: 同じタグ・同じ姿勢で、ノイズだけ引き直した 4 枚を順に Tracker に入れる。3 枚目以降（履歴が 3 枚以上）の印と姿勢を見る
# trk・trks・trkg は静止（合否は静止の場面だけ）、trkm・trksm は MOTION の動きつき（表に出すだけ）、trkgm は trkg に MOTION の動きをつけたもの（trkg と同じ線で合否に入れる）。
# trke・trkn・trkd は報告だけの小さい段（縁・複数のタグ・レンズの歪み）。合否は例外 0・新だけの消失 0・印なしの悪化 0 だけ。
TRK_FRAMES = 4
TRK_FROM = 2
TRK_WHATS = ("trk", "trks", "trkm", "trksm", "trkg", "trkgm")
TRKG_WHATS = ("trkg", "trkgm")           # 一般のタグ（single の場面）。TR5・TR5b・TR5n で判定する
STAGE_WHATS = ("trke", "trkn", "trkd")   # 報告だけの小さい段
TRKG_FRAMES = 5          # trkg・trkgm: single の場面を 5 フレーム（3 フレーム目以降の 3 枚を見る）
STAGE_FRAMES = 5
STAGE_DISTS = ([-0.2, 0, 0, 0, 0], [0.1, 0, 0, 0, 0], [-0.30, 0.10, 0, 0, 0])      # Brown（OpenCV の dist）。bench_distortion の「k1=-0.2」「k1=+0.1」「広角」
TRK_CRIT = dict(tr1_ratio=0.5, tr1_main=10, tr1n=3, tr2_ratio=0.25, tr2_main=8, tr2_only=12, tr2_only_trks=3, tr3_unflag=6, tr3_worse_trks=8, tr4_ratio=0.45, tr4_main=10, tr5_frac=0.005,
                min_frac=0.5)      # tr2_only（trk の新だけの事象の場面）12・tr3_unflag（trk + trks の印なしの悪化）6・tr3_worse_trks（trks の悪化）8 は、予行の結果を見たあとに決め直した線（承認 approved6.md）。min_frac: 比べるフレームが期待の数のこの割合を切ったら判定なし（半分を切ると、どのフレームが消えたかで結果が変わるため）


def _trk_series(mod, frames, tids, dist=None):
    """モジュール mod の新しい Tracker に frames（各 (画像, [(R, t)（tids の順の本当の姿勢）])）を順に入れ、tids の ID ごとに、各フレームの検出の指紋・対象かどうか・その ID の検出の数 nid と、
    TRK_FROM 枚目以降は Tracker.pose・Tracker.pose_cov の量（rot: 回転誤差、alt: poses の中の最良の回転誤差、tz、z、amb、th: pose・cov・印の指紋）を返す（ID ごとのフレームのリストのリスト）。
    例外が出たフレームは exc に書く（nid は 0 か、結果なし）。"""
    T = mod.Tracker(K=K, dist=dist, size=SIZE)
    out = [[] for _ in tids]
    ids = {int(t) for t in tids}
    for f, (img, poses) in enumerate(frames):
        try:
            ds = T.update(img)
        except Exception as e:
            for ti in range(len(tids)):
                out[ti].append(dict(dsig="exc", nid=0, nall=0, nwrong=0, dp=[], dks=[], exc=f"{type(e).__name__}: {e}"[:80]))
            continue
        for ti, tid in enumerate(tids):
            o = [d for d in ds if d.id == tid]
            fr = dict(dsig=_dsig(ds), nid=len(o), **_frame(ds, ids))
            if f >= TRK_FROM and len(o) == 1:
                R0, t0 = poses[ti]
                try:
                    rv, tv = T.pose(o[0])
                    C, amb = T.pose_cov(o[0])
                    e = err6(rv, tv, R0, t0)
                    fr.update(ok=True, rot=float(np.degrees(np.linalg.norm(e[:3]))), tz=float(e[5] / t0[2] * 100), amb=bool(amb),
                              z=(e / np.sqrt(np.diag(C))).tolist(), tg=_is_target(o[0]), th=_h(np.ravel(rv), np.ravel(tv), C) + str(bool(amb)),
                              alt=min(float(np.degrees(np.linalg.norm(err6(s[0], s[1], R0, t0)[:3]))) for s in o[0].poses(K, dist, SIZE)),
                              meas=bool(_covmod(mod)._is_measured(o[0])))
                except Exception as e:
                    fr.pop("ok", None)
                    fr["exc"] = f"{type(e).__name__}: {e}"[:80]
            out[ti].append(fr)
    return out


def _mark_alone(mod_new, mod_main, frames, tids, ns, ms):
    """新だけ消えたフレーム（TRK_FROM 枚目以降で、新の nid が 0、main の nid が 1 以上）の画像を、Tracker を通さず detect だけに入れ、その ID の検出の数 alone を
    新・main の両方のフレームの記録に書く。_lost_origin が、消失が単体の detect 由来か切り出し由来かを分けるのに使う。detect が例外を出したときは alone を書かない（測っていない扱い）。"""
    for k, tid in enumerate(tids):
        for f in range(TRK_FROM, len(frames)):
            a, b = ns[k][f], ms[k][f]
            if a.get("exc") or b.get("exc") or a["nid"] != 0 or b["nid"] < 1:
                continue
            try:
                na = sum(d.id == tid for d in mod_new.detect(frames[f][0]))
                nb = sum(d.id == tid for d in mod_main.detect(frames[f][0]))
            except Exception:
                continue
            a["alone"], b["alone"] = na, nb


def run_trk(seed, i, what, main=None):
    """what = trk（tgt の条件）・trks（影）・trkg（一般のタグ single。5 フレーム）・trkm・trksm・trkgm（それぞれに MOTION の動きをつけたもの）。行: fr（新の各フレーム）と main.fr。
    画像は 1 回だけ作り、新と main に同じものを入れる。真値（R, t）はフレームごとに作り直す。"""
    base = {"trk": "tgt", "trkm": "tgt", "trkg": "single", "trkgm": "single"}.get(what, "shade")
    move = what in ("trkm", "trksm", "trkgm")
    frames_n = TRKG_FRAMES if what in TRKG_WHATS else TRK_FRAMES
    img, tid, R0, t0, row = single_scene(seed, i, base)
    row["what"] = what
    frames = []
    for f in range(frames_n):
        im, _, Rf, tf, _ = single_scene(seed, i, base, f, move)
        frames.append((im, [(Rf, tf)]))
    ns = _trk_series(st, frames, [tid])
    row["fr"] = ns[0]
    if main is not None:
        ms = _trk_series(main, frames, [tid])
        _mark_alone(st, main, frames, [tid], ns, ms)
        row["main"] = dict(fr=ms[0])
    return row


def _pose_at(rng, dist_m, tilt_deg, u, v):
    """look_pose と同じ姿勢の作り方で、板の中心の画素位置 (u, v) を指定する。"""
    az, roll = rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi)
    R = rodr(np.array([np.cos(az), np.sin(az), 0.0]) * np.radians(tilt_deg)) @ rodr([0, 0, roll])
    return R, np.linalg.inv(K) @ np.array([u, v, 1.0]) * dist_m


def stage_scene(seed, i, what):
    """報告だけの小さい段の場面。(タグの ID の並び, 本当の姿勢 (R, t) の並び, 画像を作る関数 img(f), dist, 行の情報)。画像は STAGE_FRAMES 枚、毎回ノイズを引き直す。乱数は [seed, i, 260]。
    trke: 縁（辺か角）にタグの全体が入る位置の 1 枚。Tracker の切り出し（タグの大きさの 0.6 倍の余白）が画像の端で切れる。
    trkn: 2〜3 枚のタグを、間を 0.5 辺あけて 1 列に並べた場面（隣のタグが切り出しに入る）。
    trkd: レンズの歪み（STAGE_DISTS）。dist を Tracker・poses に渡す。レンダラは synth_distort（光線追跡）。"""
    rng = np.random.default_rng([seed, i, 260])
    tilt = float(rng.choice(TILT))
    blur, noise, bg = float(rng.choice(BLUR)), float(rng.choice(NOISE)), float(rng.choice(BG))
    W, H = L.W, L.H
    info = dict(seed=seed, i=i, what=what, tilt=tilt, blur=blur, noise=noise, bg=bg)
    if what == "trkn":
        n = int(rng.choice([2, 3]))
        px = float(rng.choice([30, 40, 55, 80]))
        ids = [int(v) for v in rng.choice(32, n, replace=False)]
        pitch = SIZE * 1.5
        tb = [np.array([(k - (n - 1) / 2) * pitch, 0.0, 0.0]) for k in range(n)]
        half = px * (n + 0.5 * (n - 1)) / 2 + px * 0.4 + 10
        R, t = _pose_at(rng, L.F * SIZE / px, tilt + rng.uniform(-5, 5) if tilt else rng.uniform(0, 5), rng.uniform(half, W - half), rng.uniform(half, H - half))
        poses = [(R, R @ b + t) for b in tb]
        info.update(px=px, n=n)
        img = lambda f: L.render([(ids[k], I3, tb[k], SIZE) for k in range(n)], R, t, blur, noise, _frame_rng(seed, i, f), bg)
        return ids, poses, img, None, info
    px = float(rng.choice([30, 40, 55, 80, 130]))
    tid = int(rng.integers(0, 32))
    dist_m, tl = L.F * SIZE / px, (tilt + rng.uniform(-5, 5) if tilt else rng.uniform(0, 5))
    if what == "trke":
        m = px * 0.71 + 3                                            # 4 隅が画像に入る最小の余白（傾きで縮むので、これより少し余裕がある）
        side = int(rng.integers(4))
        u, v = rng.uniform(m, W - m), rng.uniform(m, H - m)
        if rng.random() < 0.25:                                       # 角
            u = m + rng.uniform(0, 0.2 * px) if side in (0, 2) else W - m - rng.uniform(0, 0.2 * px)
            v = m + rng.uniform(0, 0.2 * px) if side in (0, 1) else H - m - rng.uniform(0, 0.2 * px)
        else:
            d = rng.uniform(0, 0.2 * px)
            u, v = (m + d, v) if side == 0 else (W - m - d, v) if side == 1 else (u, m + d) if side == 2 else (u, H - m - d)
        R, t = _pose_at(rng, dist_m, tl, u, v)
        info.update(px=px, uv=[float(u), float(v)])
        return [tid], [(R, t)], (lambda f: L.render([(tid, I3, Z3, SIZE)], R, t, blur, noise, _frame_rng(seed, i, f), bg)), None, info
    # trkd
    import synth_distort as sd
    dist = np.asarray(STAGE_DISTS[int(rng.integers(len(STAGE_DISTS)))], float)
    model = sd.Brown(K, dist)
    mods = st.module_matrix(tid)
    for _ in range(20):                                               # 4 隅が（歪みを入れて）画像に入る位置を探す
        R, t = L.look_pose(rng, dist_m, tl, px * 0.8 + 10)
        if sd.in_view(model, SIZE, mods.shape[0], R, t, W, H):
            break
    else:
        R, t = _pose_at(rng, dist_m, tl, W / 2, H / 2)
    info.update(px=px, dist=dist.tolist())
    base = np.full((H, W), int(round(bg * 0.75 + 25)), np.uint8)

    def img(f):
        cv2.setRNGSeed(int((seed * 100003 + i * 7 + f) % 2147483647))
        return sd.render_distorted(mods, SIZE, model, R, t, base, blur=blur, noise=noise * 1.0, white=216, black=25)[0]
    return [tid], [(R, t)], img, dist, info


def run_stage(seed, i, what, main=None):
    """報告だけの小さい段（trke・trkn・trkd）。行: fr（先頭のタグの新の各フレーム）・main.fr、タグが複数なら extra（tid・fr・mfr）。"""
    ids, poses, img, dist, row = stage_scene(seed, i, what)
    frames = [(img(f), poses) for f in range(STAGE_FRAMES)]
    ns = _trk_series(st, frames, ids, dist)
    ms = _trk_series(main, frames, ids, dist) if main is not None else None
    if main is not None:
        _mark_alone(st, main, frames, ids, ns, ms)
    row["tid"] = ids[0]
    row["fr"] = ns[0]
    if main is not None:
        row["main"] = dict(fr=ms[0])
    row["extra"] = [dict(tid=ids[k], fr=ns[k], mfr=ms[k] if ms else None) for k in range(1, len(ids))]
    return row


def _scene_key(r):
    """場面の鍵（種類・乱数・i・ID）。乱数をまとめた標本で、同じ i の別の場面が 1 つに数えられないように、場面を集合や辞書で数えるときはこれを使う。"""
    return (r.get("what"), r.get("seed"), r["i"], r.get("tid"))


def _trk_pairs(rows):
    """TRK_FROM 枚目以降の (新のフレーム, main のフレーム, 場面の行)。"""
    return [(a, b, r) for r in rows for a, b in list(zip(r["fr"], r["main"]["fr"]))[TRK_FROM:]]


def _lost_origin(a, b):
    """新だけの消失（新の nid が 0、main は 1 以上）のフレームの出どころ。a・b は (新, main) のそのフレーム。
    "alone": そのフレームの画像を Tracker を通さず detect だけに入れると、main はその ID を検出し新は検出しない（単体の detect 由来。0 件でなければならない）。
    "crop": 単体の detect では新も main と同じ（以上）に検出する。消えたのは Tracker の切り出しの違いによる（切り出し由来。main だけの消失以下でなければならない）。
    "unk": 記録に単体の detect の数（alone）がない。測っていないので、合格にしない（判定なし）。"""
    if "alone" not in a or "alone" not in b:
        return "unk"
    return "alone" if a["alone"] < b["alone"] else "crop"


def _lost_verdict(kc, other, judged=True):
    """新だけの消失・重複・結果なし・例外の合否（TRn・TR5n・TS1 で共通）: 単体の detect 由来が 1 件でも、または新だけの重複・結果なし・例外が 1 件でもあれば不合格。
    切り出し由来が main だけの消失（lost_main）を超えても不合格。単体の detect の数がない消失があれば（ほかの不合格がなければ）None（判定なし）。"""
    if kc["lost_alone"] or other or kc["lost_crop"] > kc["lost_main"]:
        return False
    return None if kc["lost_unk"] else True


def _pair_kinds(pr):
    """(新, main, 行) の対（TRK_FROM 枚目以降）を、検出の状態で分ける。戻り値: (比べられる対 F, 数の辞書)。
    lost_new・lost_main・lost_both: 新だけ・main だけ・両方で、その ID の検出が 0。dup_new・dup_main・dup_both: 同じ ID が 2 つ以上（検出が 0 の側がないときだけ）。
    noresult_new・noresult_main: 検出は 1 つなのに pose・pose_cov が出ていない（例外）。exc: 新で Tracker.update か pose が例外。比べられる対 F は両方で検出が 1 つで結果がある対。
    expected: 期待の対の数 = どちらかに検出がある対（trkg・trkgm は呼び出し側で全部の対にする）。"""
    c = dict(lost_new=0, lost_main=0, lost_both=0, dup_new=0, dup_main=0, dup_both=0, noresult_new=0, noresult_main=0, exc=0, exc_main=0, pairs=len(pr),
             expected=sum(1 for a, b, r in pr if a["nid"] or b["nid"]), lost_alone=0, lost_crop=0, lost_unk=0)
    F = []
    for a, b, r in pr:
        na, nb = a["nid"], b["nid"]
        if na == 0 or nb == 0:
            c["lost_both" if na == nb else "lost_new" if na == 0 else "lost_main"] += 1
            if na == 0 and nb != 0:
                c["lost_" + _lost_origin(a, b)] += 1
        elif na > 1 or nb > 1:
            c["dup_both" if na > 1 and nb > 1 else "dup_new" if na > 1 else "dup_main"] += 1
        elif not (a.get("ok") and b.get("ok")):
            if not a.get("ok") and not a.get("exc"):
                c["noresult_new"] += 1
            elif not b.get("ok") and not b.get("exc"):
                c["noresult_main"] += 1
        else:
            F.append((a, b, r))
    return F, c


def _raw_exc(rows):
    """生の記録（対に分ける前）のすべてのフレーム（0〜1 フレーム目も、main がその ID を失ったフレームも、複数のタグの extra も）から、例外の数を数える: (新, main)。
    trk・trks・trkm・trksm・trkg・trkgm・小さい段のすべてがこの 1 つの関数を使う。"""
    n = m = 0
    for r in rows:
        n += sum(bool(f.get("exc")) for f in r["fr"])
        m += sum(bool(f.get("exc")) for f in r["main"]["fr"])
        for e in r.get("extra", []):
            n += sum(bool(f.get("exc")) for f in e["fr"])
            m += sum(bool(f.get("exc")) for f in (e.get("mfr") or []))
    return n, m


def _kinds_text(c, nF):
    """_pair_kinds の数の説明（表に出す。除いたフレームを全部数える）。"""
    return (f"比べる {nF} / 全 {c['pairs']}。除いた: 新だけ消失 {c['lost_new']}・main だけ消失 {c['lost_main']}・両方消失 {c['lost_both']}、同じ ID が 2 つ以上 新だけ {c['dup_new']}・main だけ {c['dup_main']}・両方 {c['dup_both']}、"
            f"結果なし 新 {c['noresult_new']}・main {c['noresult_main']}、例外 新 {c['exc']}・main {c['exc_main']}。"
            f"新だけ消失の出どころ: 単体の detect 由来 {c['lost_alone']}（0 が必要）・切り出し由来 {c['lost_crop']}（main だけの消失 {c['lost_main']} 以下が必要）・単体の detect を測っていない {c['lost_unk']}（あれば判定なし）")


def _worse(a, b):
    """新の回転が main より 5 度超悪い、または奥行きが 1 ポイント超悪い。"""
    return a["rot"] - b["rot"] > ROT_BAD or abs(a["tz"]) - abs(b["tz"]) > 1


def _tr3_counts(F):
    """TR3 の数。F は _pair_kinds の比べられる対。戻り値: (main で対象でない対の数, 変わった数, 悪化の数（印ありも含む）, 改善の数, 悪化で印なしの対のリスト)。"""
    N = [(a, b) for a, b, r in F if not b["tg"]]
    ch = [(a, b) for a, b in N if a["th"] != b["th"]]
    wo = [(a, b, r) for a, b, r in F if not b["tg"] and a["th"] != b["th"] and not a["amb"] and _worse(a, b)]
    nw = sum(_worse(a, b) for a, b in ch)
    nb = sum((not _worse(a, b)) and (abs(b["tz"]) - abs(a["tz"]) > 1 or b["rot"] - a["rot"] > ROT_BAD) for a, b in ch)
    return len(N), len(ch), nw, nb, wo


def judge_tr3u(rows_by_what):
    """TR3u: 印なしの悪化（回転 5 度超か奥行き 1 ポイント超悪く、新の pose_cov に曖昧の印がない）のフレームの、trk（対象の条件）と trks（影）の合計が TRK_CRIT["tr3_unflag"] 以下。
    予行の結果を見たあとに決め直した線（承認 approved6.md）。trk か trks の行がない、または比べるフレームが 0 か期待の min_frac 倍を切ったら「判定なし」（マージを止める）。内訳は報告に出す。"""
    c = TRK_CRIT
    if not all(rows_by_what.get(w) for w in ("trk", "trks")):
        return [_it("TR3u", f"Tracker（対象の条件と影の合計）: 悪化で印なしのフレームが {c['tr3_unflag']} 以下（trk か trks の行がない）", "-", "判定なし", None, f"<= {c['tr3_unflag']}", na=True)]
    pk = {w: _pair_kinds(_trk_pairs(rows_by_what[w])) for w in ("trk", "trks")}
    short = [w for w in pk if not pk[w][0] or len(pk[w][0]) < c["min_frac"] * pk[w][1]["expected"]]      # 比べるフレームが 0 か、期待の min_frac 倍を切った（TR3 の他の項目と同じ下限）
    if short:
        return [_it("TR3u", f"Tracker（対象の条件と影の合計）: 悪化で印なしのフレームが {c['tr3_unflag']} 以下（{'・'.join(short)} の比べるフレームが 0 か、期待の {c['min_frac']} 倍を切った）", "-", "判定なし", None, f"<= {c['tr3_unflag']}", na=True)]
    cnt = {w: _tr3_counts(pk[w][0]) for w in ("trk", "trks")}
    wo = {w: cnt[w][4] for w in cnt}
    tot = sum(len(v) for v in wo.values())
    where = "、".join(f"{w} {len(wo[w])}（" + "・".join(f"{r.get('seed')}:{r['i']}" for a, b, r in wo[w]) + "）" for w in ("trk", "trks"))
    return [_it("TR3u", f"Tracker（対象の条件 trk と影 trks の合計）: 悪化（回転 5 度超か奥行き 1 ポイント超）で印がないフレームが {c['tr3_unflag']} 以下（予行の後に決め直した線）。内訳 {where}",
                "-", str(tot), tot <= c["tr3_unflag"], f"<= {c['tr3_unflag']}")]


def judge_trk(rows, label="Tracker", judged=True, stage=None):
    """Tracker の段（#256）。judged が False（動きつきの場面）は、数を出すだけで合否を付けない。数の定数は TRK_CRIT（まだ固定ではない）。
    TR1: 向きの取り違え（Tracker.pose が 5 度超ずれ、poses の中に 5 度以内の解がある）で印がないフレームが新で main の 0.5 倍以下。main が 10 件未満は「判定なし」。
    stage が "trks"（影）のときは、TR1・TR2 を「検出が変わった場面」（その場面のどれかのフレームで detect の指紋が違う場面。履歴の前のフレームも見る）の、比べるフレームだけで測る（残りは検出が main と同じで、この変更では動かせないため）。
    比（0.5・0.25 倍）は変えない。main が下限（10 件・8 件）未満なら「判定なし」でなく「新が main 以下」を見る。変わった場面が 0 なら「判定なし」。
    TR1n: main で向きが正しく印なしだったフレームが、新で印なしの取り違えになった場面が 3 以下（main で印ありだったものは報告）。
    TR2: 事象（印なし・測った点・位置の誤差が見積もりの 8 倍超）のフレームが新で main の 1/4 以下（main が 8 件未満は「判定なし」）、新だけの事象の場面が 12 以下（trks は 3 以下）。
    TR3: main で対象でない検出のフレームで、Tracker.pose・pose_cov が変わった割合は報告だけ。合否は悪化と改善の数で見る。悪化 = 回転 5 度超か奥行き 1 ポイント超悪く（印ありも含む）、改善 = 悪化がなく同じ基準で良い。
    trk は悪化が改善以下、trks は悪化が 8 フレーム以下。印なしの悪化は trk と trks の合計で見る（judge_tr3u。ここでは数を出す）。
    TR4: 向きが正しく印がないフレーム（detect が変わった検出のある場面の、すべての比べるフレーム）が新で main の 0.45 倍以上（main が 10 件未満は「判定なし」）。
    TRn: 除いたフレーム（検出が消えた・同じ ID が 2 つ以上・結果なし・例外）の数を種類ごとに全部出す。新だけの重複・結果なしは 1 件でも不合格、新の例外は動きつきでも 1 件で不合格（動きつきのそれ以外は報告だけ）。
    新だけの消失は出どころで分ける（_lost_origin）: 単体の detect 由来は 1 件でも不合格、切り出し由来は main だけの消失以下、単体の detect を測っていない消失があれば「判定なし」。
    比べるフレームが、期待（どちらかに検出がある対）の 0.5 倍（TRK_CRIT の min_frac）を切ったら TR1〜TR4 と TRn のどれも「判定なし」（新だけの消失があれば不合格）。"""
    c = TRK_CRIT
    pr = _trk_pairs(rows)
    F, kc = _pair_kinds(pr)
    kc["exc"], kc["exc_main"] = _raw_exc(rows)
    low = judged and (not F or len(F) < c["min_frac"] * kc["expected"])          # 比べるフレームが 0 か、期待（どちらかに検出がある対）の半分を切った: 判定なし
    gate = (lambda v: v) if judged else (lambda v: None)
    swap = lambda x: x["rot"] > ROT_BAD and x["alt"] < ROT_BAD and not x["amb"]
    good = lambda x: x["rot"] <= ROT_BAD and not x["amb"]
    ev = lambda x: bool(x["meas"]) and not x["amb"] and max(abs(v) for v in x["z"][3:6]) > 8
    chg_sc = {_scene_key(r) for a, b, r in F if a["dsig"] != b["dsig"]}
    trks = stage == "trks"
    moved = {_scene_key(r) for a, b, r in F if any(x["dsig"] != y["dsig"] for x, y in zip(r["fr"], r["main"]["fr"]))}      # 検出が変わった場面: その場面のどのフレーム（履歴の前の 0〜1 枚目も）でも検出が違う
    P1 = [x for x in F if _scene_key(x[2]) in moved] if trks else F        # TR1・TR2 の母集団（trks は検出が変わった場面だけ）
    pop = f"（検出が変わった {len(moved)} 場面のフレーム {len(P1)}）" if trks else ""
    sm, sn = sum(swap(b) for a, b, r in P1), sum(swap(a) for a, b, r in P1)
    s_only = sum(swap(a) and not swap(b) for a, b, r in P1)
    na = not F
    na1 = not P1
    tag = "" if judged else "（動きつき。合否なし）"
    if trks:
        v1 = None if na1 else (sn <= c["tr1_ratio"] * sm) if sm >= c["tr1_main"] else sn <= sm
        t1 = f"main が {c['tr1_main']} 件未満は「新が main 以下」"
    else:
        v1 = (sn <= c["tr1_ratio"] * sm) if sm >= c["tr1_main"] else None
        t1 = f"main が {c['tr1_main']} 件未満は「判定なし」"
    its = [_it("TR1", f"{label}{tag}: 向きの取り違えで印がないフレーム（Tracker.pose。{TRK_FROM + 1} 枚目以降。比べるフレーム {len(F)}）{pop}が新で main の {c['tr1_ratio']} 倍以下。{t1}。新だけ {s_only}",
               str(sm), str(sn), gate(v1), f"<= main x {c['tr1_ratio']}" + ("（main が下限未満は <= main）" if trks else ""), na=judged and v1 is None),
           ]
    n1 = {_scene_key(r) for a, b, r in F if good(b) and swap(a)}
    n1f = {_scene_key(r) for a, b, r in F if b["amb"] and swap(a)}
    its.append(_it("TR1n", f"{label}{tag}: main で向きが正しく印なしだったフレームが、新で印なしの取り違えになった場面が {c['tr1n']} 以下（main で印ありだったものが印なしの取り違えになった場面は報告: {len(n1f)}）",
                   "-", str(len(n1)), gate(len(n1) <= c["tr1n"]) if not na else None, f"<= {c['tr1n']} 場面", na=judged and na))
    em, en = sum(ev(b) for a, b, r in P1), sum(ev(a) for a, b, r in P1)
    eo = {_scene_key(r) for a, b, r in F if ev(a) and not ev(b)}          # 新だけの事象の場面は、trks も全フレームで数える（母集団を絞って隠さない）
    only_max = c["tr2_only_trks"] if trks else c["tr2_only"]
    if len(eo) > only_max:
        v2 = False
    elif trks and na1:
        v2 = None
    elif em < c["tr2_main"]:
        v2 = (en <= em) if trks else None
    else:
        v2 = en <= c["tr2_ratio"] * em
    its.append(_it("TR2", f"{label}{tag}: 事象（印なし・測った点・位置の誤差が見積もりの 8 倍超）のフレーム（比べるフレーム {len(F)}）{pop}が新で main の {c['tr2_ratio']} 倍以下。"
                   f"main が {c['tr2_main']} 件未満は{'「新が main 以下」' if trks else '「判定なし」'}。新だけの事象の場面が {only_max} 以下（{len(eo)}）", str(em), str(en), gate(v2) if not na else None,
                   f"<= main x {c['tr2_ratio']}・新だけ <= {only_max} 場面", na=judged and (na or v2 is None)))
    nN, nch, nw, nb, wo = _tr3_counts(F)
    frac = nch / nN if nN else float("nan")
    if trks:
        v3, t3, b3 = nw <= c["tr3_worse_trks"], f"悪化（印ありも含む）が {c['tr3_worse_trks']} フレーム以下（{nw}）", f"悪化 <= {c['tr3_worse_trks']}"
    else:
        v3, t3, b3 = nw <= nb, f"悪化（印ありも含む。{nw}）が改善（{nb}）以下", "悪化 <= 改善"
    its.append(_it("TR3", f"{label}{tag}: main で対象でない検出のフレーム（{nN}）で Tracker.pose・pose_cov が変わった割合（報告 {nch}、{frac:.2%}）。合否は、{t3}"
                   f"（悪化 = 回転 5 度超か奥行き 1 ポイント超悪く、改善 = 悪化がなく同じ基準で良い）。悪化で印なし {len(wo)}（trk + trks の合計は TR3u で見る）", "-",
                   f"変わった {nch} / {nN}、悪化 {nw}・改善 {nb}、悪化で印なし {len(wo)}", gate(v3) if nN else None, b3, na=judged and not nN))
    C = [(a, b) for a, b, r in F if _scene_key(r) in chg_sc]
    gm, gn = sum(good(b) for a, b in C), sum(good(a) for a, b in C)
    its.append(_it("TR4", f"{label}{tag}: 変わった検出のある場面（{len(chg_sc)} 場面。比べるフレーム {len(C)}）の、向きが正しく印がないフレームが新で main の {c['tr4_ratio']} 倍以上。main が {c['tr4_main']} 件未満は「判定なし」",
                   str(gm), str(gn), gate(gn >= c["tr4_ratio"] * gm) if gm >= c["tr4_main"] else None, f">= main x {c['tr4_ratio']}", na=judged and (na or gm < c["tr4_main"])))
    new_only = kc["lost_new"] + kc["dup_new"] + kc["noresult_new"] + kc["exc"]
    other = kc["dup_new"] + kc["noresult_new"] + kc["exc"]
    lv = _lost_verdict(kc, other)
    ok_n = (False if kc["exc"] else None) if not judged else lv if (lv is not True or not (not pr or low)) else None      # 動きつき（judged=False）も、新の例外は 1 件で不合格
    its.append(_it("TRn", f"{label}{tag}: 除いたフレームの数と、新だけの重複・結果なし・例外が 0、新だけの消失は単体の detect 由来が 0・切り出し由来が main だけの消失以下"
                   f"（比べるフレームが期待 {kc['expected']} の {c['min_frac']:.0%} 未満は「判定なし」）。" + _kinds_text(kc, len(F)), f"消失 {kc['lost_main']}・重複 {kc['dup_main']}",
                   f"新だけ {new_only}（消失 {kc['lost_new']}（単体 {kc['lost_alone']}・切り出し {kc['lost_crop']}・未測定 {kc['lost_unk']}）・重複 {kc['dup_new']}・結果なし {kc['noresult_new']}・例外 {kc['exc']}）",
                   ok_n, "単体由来 0・切り出し由来 <= main の消失・重複等 0", na=ok_n is None and judged))
    if low:
        its = [dict(it, ok=None, na=True, text=it["text"] + f"（比べるフレーム {len(F)} が期待 {kc['expected']} の {c['min_frac']:.0%} 未満）") if it["id"] in ("TR1", "TR1n", "TR2", "TR3", "TR4") else it for it in its]
    return its


def judge_trkg(rows, label="Tracker（一般のタグ）"):
    """Tracker の段の、一般のタグ（trkg・trkgm。single の場面を 5 フレーム、3 フレーム目以降を見る。trkgm は MOTION の動きつき）。新しい印が、はっきり読めるタグに余計に付かないことを見る。
    TR5: main で対象でない検出のフレームのうち、向きが正しい（main・新とも 5 度以内）のに main は印なしで新は印ありのフレームの割合が 0.5% 以下（TRK_CRIT の tr5_frac。まだ固定ではない）。
    TR5b: 同じフレームで Tracker.pose・pose_cov が変わった数（報告）、新で回転 5 度超か奥行き 1 ポイント超悪化して印ありの数（報告。うち main で正しかったもの）、悪化で印なしの数（0 が合格）。
    TR5n: 除いたフレーム（消失・重複・結果なし・例外・main で対象・向きが 5 度超・main が既に印あり）の数を種類ごとに全部出す。新だけの消失・重複・結果なし・例外は 1 件でも不合格。
    比べるフレームが全部の対（期待。読めるタグなので）の 0.5 倍（min_frac）を切ったら、TR5・TR5b・TR5n は「判定なし」（新だけの消失があれば TR5n は不合格）。"""
    c = TRK_CRIT
    pr = _trk_pairs(rows)
    F, kc = _pair_kinds(pr)
    kc["expected"] = len(pr)
    kc["exc"], kc["exc_main"] = _raw_exc(rows)
    low = not F or len(F) < c["min_frac"] * kc["expected"]
    N = [(a, b) for a, b, r in F if not b["tg"]]
    mb = [(a, b) for a, b in N if b["rot"] > ROT_BAD]
    nb = [(a, b) for a, b in N if b["rot"] <= ROT_BAD and a["rot"] > ROT_BAD]
    mf = [(a, b) for a, b in N if b["rot"] <= ROT_BAD and a["rot"] <= ROT_BAD and b["amb"]]
    ex = [(a, b) for a, b in N if a["rot"] <= ROT_BAD and b["rot"] <= ROT_BAD and not b["amb"] and a["amb"]]
    ch = [(a, b) for a, b in N if a["th"] != b["th"]]
    wo = [(a, b) for a, b in ch if not a["amb"] and _worse(a, b)]
    wf = [(a, b) for a, b in ch if a["amb"] and _worse(a, b)]
    wf_ok = [(a, b) for a, b in wf if b["rot"] <= ROT_BAD]
    frac = len(ex) / len(N) if N else float("nan")
    new_only = kc["lost_new"] + kc["dup_new"] + kc["noresult_new"] + kc["exc"]
    cut = " 比べるフレームが期待の半分未満" if low else ""
    ok5 = None if (not N or low) else frac <= c["tr5_frac"]
    ok5b = None if (not N or low) else not wo
    lv = _lost_verdict(kc, kc["dup_new"] + kc["noresult_new"] + kc["exc"])
    okn = lv if (lv is not True or not (not pr or low)) else None
    brk = f"除いた（比べた {len(F)} のうち）: main で対象 {len(F) - len(N)}・main の向きが 5 度超 {len(mb)}・新の向きが 5 度超 {len(nb)}・main が既に印あり {len(mf)}（残り {len(N) - len(mb) - len(nb) - len(mf)}）"
    return [_it("TR5", f"{label}: main で対象でない検出のフレーム（{len(N)}）のうち、向きが正しい（5 度以内）のに main は印なしで新は印ありのフレームの割合が {c['tr5_frac']:.1%} 以下（{len(ex)}）。{brk}",
                "-", (f"{len(ex)} / {len(N)}（{frac:.2%}）" if N else "判定なし") + cut, ok5, f"<= {c['tr5_frac']:.1%}", na=ok5 is None),
            _it("TR5b", f"{label}: 同じフレーム（{len(N)}）で Tracker.pose・pose_cov が変わった数（報告 {len(ch)}）、新で回転 5 度超か奥行き 1 ポイント超悪化して印ありの数（報告 {len(wf)}。うち main で正しかった {len(wf_ok)}）、"
                f"悪化で印なしの数（0 が合格）", "-", f"変わった {len(ch)}、印ありの悪化 {len(wf)}（main で正しかった {len(wf_ok)}）、悪化で印なし {len(wo)}" + cut, ok5b, "印なしの悪化 0", na=ok5b is None),
            _it("TR5n", f"{label}: 除いたフレームの数を全部出す。新だけの同じ ID が 2 つ以上・結果なし・例外が 0、新だけの消失は単体の detect 由来が 0・切り出し由来が main だけの消失以下（比べるフレームが期待 {kc['expected']} の {c['min_frac']:.0%} 未満は「判定なし」）。"
                + _kinds_text(kc, len(F)), f"消失 {kc['lost_main']}・重複 {kc['dup_main']}",
                f"新だけ {new_only}（消失 {kc['lost_new']}（単体 {kc['lost_alone']}・切り出し {kc['lost_crop']}・未測定 {kc['lost_unk']}）・重複 {kc['dup_new']}・結果なし {kc['noresult_new']}・例外 {kc['exc']}）" + cut, okn,
                "単体由来 0・切り出し由来 <= main の消失・重複等 0", na=okn is None)]


def judge_stage(rows, label="Tracker（小さい段）"):
    """報告だけの小さい段（trke・trkn・trkd。縁・複数のタグ・レンズの歪み）。合否は 3 つだけ: TS0 新の例外 0、TS1 新だけの消失・重複 0、TS2 印なしの悪化 0（新の回転が main より 5 度超か奥行きが 1 ポイント超悪く、印がない）。
    ほかは数を出す（TSn: 除いたフレームの数、余計な印、pose・cov が変わった数、印ありの悪化）。複数のタグの場面は、タグごとに数える。"""
    pr = []
    for r in rows:
        pr += _trk_pairs([r])
        for e in r.get("extra", []):
            pr += _trk_pairs([dict(r, fr=e["fr"], main=dict(fr=e["mfr"]))])
    F, kc = _pair_kinds(pr)
    kc["exc"], kc["exc_main"] = _raw_exc(rows)
    ch = [(a, b) for a, b, r in F if a["th"] != b["th"]]
    wo = [(a, b) for a, b in ch if not a["amb"] and _worse(a, b)]
    wf = [(a, b) for a, b in ch if a["amb"] and _worse(a, b)]
    ex = [(a, b) for a, b, r in F if not b["tg"] and a["rot"] <= ROT_BAD and b["rot"] <= ROT_BAD and not b["amb"] and a["amb"]]
    tg = sum(bool(b["tg"]) for a, b, r in F)
    low = not F or len(F) < TRK_CRIT["min_frac"] * kc["expected"]          # 比べるフレームが 0 か期待の半分未満: 失敗がなければ判定なし（止める側）
    exc_n = kc["exc"] + kc["noresult_new"]
    lv = _lost_verdict(kc, kc["dup_new"])
    verdict = lambda bad: False if bad else None if low else True
    cut = f"（比べるフレーム {len(F)} が期待 {kc['expected']} の {TRK_CRIT['min_frac']:.0%} 未満）" if low else ""
    return [_it("TS0", f"{label}: 新の例外（Tracker.update・pose・pose_cov。どのフレームでも、main がその ID を失ったフレームでも）が 0（比べるフレーム {len(F)} / {kc['pairs']}）{cut}",
                f"例外 {kc['exc_main']}", str(exc_n), verdict(exc_n), "0", na=verdict(exc_n) is None),
            _it("TS1", f"{label}: 新だけの同じ ID が 2 つ以上が 0、新だけの消失（main は検出あり、新は検出なし）は単体の detect 由来が 0・切り出し由来が main だけの消失以下。"
                f"main だけの消失 {kc['lost_main']}・両方 {kc['lost_both']}、main だけの重複 {kc['dup_main']}（報告）{cut}",
                f"消失 {kc['lost_main']}・重複 {kc['dup_main']}", f"消失 {kc['lost_new']}（単体 {kc['lost_alone']}・切り出し {kc['lost_crop']}・未測定 {kc['lost_unk']}）・重複 {kc['dup_new']}",
                lv if (lv is not True or not low) else None, "単体由来 0・切り出し由来 <= main の消失", na=(lv if (lv is not True or not low) else None) is None),
            _it("TS2", f"{label}: 印なしの悪化（新の回転が main より 5 度超か奥行きが 1 ポイント超悪く、印がない）が 0。印ありの悪化 {len(wf)}（報告）{cut}", "-", str(len(wo)), verdict(len(wo)), "0", na=verdict(len(wo)) is None),
            _it("TSn", f"{label}: 報告: 比べるフレーム {len(F)}（main で対象 {tg}）のうち、向きが正しいのに main は印なしで新は印ありの余計な印 {len(ex)}、pose・cov が変わった {len(ch)}。" + _kinds_text(kc, len(F)), "-", "-", None)]


def judge_what(what, rows, kc=False, tf=False):
    """_judge_what に XB1（#253）を足す。kc（--kind-changes）では KC_IDS の項目を detect の指紋が同じ場面だけで判定し、違う場面は KC に報告する。KC_REPORT は報告だけ。"""
    if tf:
        return _judge_what_tf(what, rows)
    its = _judge_what(what, rows)
    if kc and what != "calib" and rows and all("dsig" in r and "dsig" in r.get("main", {}) for r in rows):
        same = [r for r in rows if r["dsig"] == r["main"]["dsig"]]
        sub = {it["id"]: it for it in _judge_what(what, same)}
        its = [dict(sub[it["id"]], text=f"[dsig が同じ {len(same)} / {len(rows)} 場面] " + sub[it["id"]]["text"]) if it["id"] in KC_IDS and it["id"] in sub
               else dict(it, ok=None, text=it["text"] + "（#253 では報告だけ。新しく印が付いた検出 N が 30 件以上なら判定なし。マージしない）") if it["id"] in KC_REPORT else it
               for it in its]
        its += _kind_report(rows)
        if what in KC3_LIMIT:
            its += _kc_judge(what, rows)
    if what in ("single", "dark", "tgt", "shade"):
        its.append(_xb(rows))
    return its


def _judge_what(what, rows):
    """1 つの乱数の、1 種類の場面の行から判定の行を作る。"""
    if what in ("single", "calib"):
        its = _judge_single(rows, what) if what == "single" else []
    elif what == "occ":
        its = judge_occ(rows)
    elif what == "line":
        its = judge_line(rows)
    elif what in ("layout", "layoutbg"):
        its = judge_layout(rows, what)
    elif what == "dark":
        its = judge_dark(rows)
    elif what in SMALL_ID:
        return judge_small(what, rows)
    else:
        its = []
    return its + _exact_items(rows, probe_pose=what != "calib", what=what)


BEND_DIFF_LIMIT = 0.005     # B2s: sig が違う場面の割合の上限（KC3 の occ と同じ値を借りた。曲がった紙で調整した値ではない）
BEND_DEPTH_BAD = 1.0        # B2d: 奥行きの誤差の悪化（ポイント。TG4 と同じ）
BEND_COVER_MIN_N = 30       # B3d: 違う場面がこれ未満なら判定なし（KC1 と同じ）


def judge_bend(M, N):
    """曲がった紙（#263 で B2・B3 を分けた）: 円筒を使ったタグ（N の used）の回転の被覆が main から CMP_CRIT["bend"] の幅より下がらない（B1）。M・N は eval_bend_pose の gen の行（同じ順）。
    同じ場面 = sig と sig_all がどちらも一致（eval_bend_pose の C10 と同じ。行に sig がなければ全部を同じ場面として扱う）。
    B2・B3: 同じ場面で pose・poses・pose_cov の 6x6 が完全一致。B2d: 違う場面で、回転が 5° 超悪くなって新に印がない数 0、奥行きが 1 ポイント超悪くなって新に印がない数 0、
    印がある悪化は 1 ポイント超良くなった数以下。B2s: 違う場面の割合 0.5% 以下。B3d: 違う場面の回転の被覆が main -0.05 以上（used に限らない全行。B1 は used だけ。30 枚未満は判定なし）。"""
    c = CMP_CRIT["bend"]
    if [(r["spec"], r["size"], r["tilt"], r["seed"], r["i"]) for r in M] != [(r["spec"], r["size"], r["tilt"], r["seed"], r["i"]) for r in N]:
        raise ValueError("main と新しい src の行が同じ場面でない")

    def err(r):
        return float(np.degrees(np.linalg.norm(cv2.Rodrigues(r["Rt"] @ rot3(r["pose"][0]).T)[0].ravel())))

    def cover(rows):
        k = 0
        for r in rows:
            e = cv2.Rodrigues(r["Rt"] @ rot3(r["pose"][0]).T)[0].ravel()
            k += float(e @ np.linalg.solve(np.asarray(r["cov"])[:3, :3], e)) < 7.815
        return k / max(len(rows), 1)

    def depth(r):
        return float(abs(np.ravel(r["pose"][1])[2] - np.ravel(r["tt"])[2]) / abs(np.ravel(r["tt"])[2]) * 100)
    used = [bool(r["used"]) for r in N]
    um, un = [r for r, u in zip(M, used) if u], [r for r, u in zip(N, used) if u]
    cm, cn = cover(um), cover(un)
    eq = lambda a, b: np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)
    same_scene = lambda a, b: "sig" not in a or "sig" not in b or (a["sig"] == b["sig"] and a.get("sig_all") == b.get("sig_all"))
    flags = [same_scene(a, b) for a, b in zip(M, N)]
    SM, SN = [a for a, f in zip(M, flags) if f], [b for b, f in zip(N, flags) if f]
    DM, DN = [a for a, f in zip(M, flags) if not f], [b for b, f in zip(N, flags) if not f]
    bad = sum(not (eq(a["pose"][0], b["pose"][0]) and eq(a["pose"][1], b["pose"][1]) and len(a["poses"]) == len(b["poses"])
                   and all(eq(p[0], q[0]) and eq(p[1], q[1]) and p[2] == q[2] for p, q in zip(a["poses"], b["poses"]))) for a, b in zip(SM, SN))
    badc = sum(not eq(a["cov"], b["cov"]) for a, b in zip(SM, SN))
    chg = sum(bool(a["amb"]) != bool(b["amb"]) for a, b in zip(M, N))
    off = sum(bool(a["amb"]) and not bool(b["amb"]) for a, b in zip(M, N))
    rot_bad = sum(err(b) - err(a) > ROT_BAD and not b["amb"] for a, b in zip(DM, DN))
    dep_w = [b for a, b in zip(DM, DN) if depth(b) - depth(a) > BEND_DEPTH_BAD]
    dep_nf, dep_fl = [b for b in dep_w if not b["amb"]], [b for b in dep_w if b["amb"]]
    dep_good = sum(depth(a) - depth(b) > BEND_DEPTH_BAD for a, b in zip(DM, DN))
    moved = sum(bool(a.get("bent")) != bool(b.get("bent")) or bool(a["used"]) != bool(b["used"]) or a.get("n_meas") != b.get("n_meas") for a, b in zip(DM, DN))
    cdm, cdn = cover(DM), cover(DN)
    judged = len(DN) >= BEND_COVER_MIN_N
    nd = len(DN)
    return [_it("B1", f"曲がった紙: 円筒を使ったタグ {len(un)} 枚（全 {len(N)} 枚）の回転の被覆が main -{c['vs']} 以上", _f3(cm), _f3(cn), bool(un) and cn >= cm - c["vs"]),
            _it("B2", f"曲がった紙: 同じ場面（sig が一致。{len(SN)} / {len(N)}）で pose・poses が完全一致、不一致 / {len(SN)}。同じ場面が 0 件は不合格", "-", str(bad), bad == 0 and bool(SN)),
            _it("B2d", f"曲がった紙: 違う場面 {nd} 枚で、回転が 5° 超悪くなって新に印がない数 {rot_bad}、奥行きが 1 ポイント超悪くなって新に印がない数 {len(dep_nf)}（どちらも 0）、"
                f"印がある悪化 {len(dep_fl)} は 1 ポイント超良くなった数 {dep_good} 以下。違う場面が 0 件なら合格。報告: 違う場面の bent・used・n_meas が変わった数 {moved}",
                "-", f"違う場面 {nd}、回転 {rot_bad}、奥行き 印なし {len(dep_nf)}・印あり {len(dep_fl)}（良くなった {dep_good}）",
                rot_bad == 0 and not dep_nf and len(dep_fl) <= dep_good and bool(N), "印なし = 0、印あり <= 良くなった数"),
            _it("B2s", f"曲がった紙: sig が違う場面の割合 {nd} / {len(N)} が {BEND_DIFF_LIMIT * 100:g}% 以下（KC3 の occ の値を借りた。根拠は弱い）",
                "-", f"{100 * nd / max(len(N), 1):.2f}%", bool(N) and nd <= BEND_DIFF_LIMIT * len(N), f"<= {BEND_DIFF_LIMIT * 100:g}%"),
            _it("B3", f"曲がった紙: 同じ場面 {len(SN)} / {len(N)} で pose_cov の 6x6 の不一致 / {len(SN)}。同じ場面が 0 件は不合格", "-", str(badc), badc == 0 and bool(SN)),
            _it("B3d", f"曲がった紙: 違う場面 {nd} 枚（used に限らない）の回転の被覆が main -0.05 以上（30 枚未満は判定なし）", _f3(cdm) if nd else "nan", (_f3(cdn) if nd else "nan") + ("" if judged else "（判定なし）"),
                (cdn >= cdm - 0.05) if judged else None, ">= main - 0.05"),
            _it("B3b", f"曲がった紙: 印が変わった画像（報告）と、印あり → なしの数 / {len(N)}", "-", f"変化 {chg}、印あり → なし {off}", off == 0 and bool(N))]


def _judge_what_tf0(what, rows):
    """--target-fix（#256）の判定。tgt・shade の main の判定（judge_small の TG1〜TG8・SH 系）は使わず、K 系・G 系・H 系に置き換える（影には「新だけの事象」を見る項目がない）。
    そのほかの既存の項目は main のものを使い、S1・S9a・Y1 には main との比較を足す。M1・L1・D1・Y0・Y0b は main で対象の検出がある場面を除く（除いた数を出す）。
    対象の検出がある場面は E0・D0・E4・K 系・H 系などで見る。S13 は報告（N が S13_MAX 件以上なら判定なし）。"""
    if what == "occs":
        return judge_occs(rows)
    if what == "shade":
        return judge_shade(rows) + _exact_items(rows, what=what, gate=True) + [_xb(rows)]
    if what in TRKG_WHATS:
        return judge_trkg(rows, {"trkg": "Tracker（一般のタグ）", "trkgm": "Tracker（一般のタグ・動き）"}[what])
    if what in STAGE_WHATS:
        return judge_stage(rows, {"trke": "Tracker（縁）", "trkn": "Tracker（複数のタグ）", "trkd": "Tracker（歪み）"}[what])
    if what in TRK_WHATS:
        return judge_trk(rows, {"trk": "Tracker（対象の条件）", "trks": "Tracker（影）", "trkm": "Tracker（対象の条件・動き）", "trksm": "Tracker（影・動き）"}[what], what in ("trk", "trks"), what)
    if what in ("single", "calib"):
        its = _judge_single(rows, what, True) if what == "single" else []
    elif what == "occ":
        its = judge_occ(rows)
    elif what == "line":
        its = judge_line(rows, True)
    elif what in ("layout", "layoutbg"):
        its = judge_layout(rows, what, True)
    elif what == "dark":
        its = judge_dark(rows, True)
    else:
        its = []
    if what == "single":
        its += _judge_changed(rows, what, "1 枚") + _events(rows, "1 枚", what)
    if what == "dark":
        its += _judge_changed(rows, what, "暗い縁")
    if what == "tgt":
        its += _judge_changed(rows, what, "対象の条件") + _events(rows, "対象の条件", what)
    its += _exact_items(rows, probe_pose=what != "calib", what=what, gate=what != "occ")
    if what in ("single", "dark", "tgt"):
        its.append(_xb(rows))
    return its


ROWS_WHATS = ("single", "occ", "layout", "line", "layoutbg", "dark", "tgt", "shade", "occs")


def judge_rows(what, rows):
    """RC（--target-fix）: 記録の行に検出の数の欄（det。layout・layoutbg は ndet）が新・main ともそろっていることを確かめる。欄のない行が 1 つでもあれば不合格。
    各段の判定の中の絞り込み（det == 1 など）とは突き合わせない。行の数の過不足は _check_inputs が見る。
    検出の数の内訳（新・main とも 1、新だけ 0、main だけ 0、両方 0、それ以外）は報告として表に出す（合否は D0 などが見る）。"""
    key = "ndet" if what in ("layout", "layoutbg") else "det"
    c = dict(both=0, lost_new=0, lost_main=0, none=0, other=0, nokey=0)
    for r in rows:
        a, b = r.get(key), r["main"].get(key)
        if a is None or b is None:
            c["nokey"] += 1
        elif key == "ndet":
            c["both" if a == b else "other"] += 1
        elif a == 1 and b == 1:
            c["both"] += 1
        elif a == 0 and b == 1:
            c["lost_new"] += 1
        elif a == 1 and b == 0:
            c["lost_main"] += 1
        elif a == 0 and b == 0:
            c["none"] += 1
        else:
            c["other"] += 1
    tot = sum(c.values())
    note = "検出の数が同じ" if key == "ndet" else "比べる（新・main とも 1）"
    return [_it("RC", f"{what}: 記録の行 {len(rows)} に、検出の数の欄が新・main ともそろっている（そろっていない行 {c['nokey']}）。判定の中の絞り込みとは突き合わせない。"
                f"内訳（報告）: {note} {c['both']}・新だけ 0 {c['lost_new']}・main だけ 0 {c['lost_main']}・両方 0 {c['none']}・それ以外 {c['other']}",
                str(len(rows)), str(len(rows) - c["nokey"]), tot == len(rows) and not c["nokey"], "欄のない行 0")]


def _judge_what_tf(what, rows):
    its = _judge_what_tf0(what, rows)
    return its + judge_rows(what, rows) if what in ROWS_WHATS else its


def rot3(r):
    return cv2.Rodrigues(np.asarray(r, np.float64).reshape(3, 1))[0]


def judge_speed(sps, tf=False):
    """T1: pose_cov が poses に足す時間（extra_ms）の、複数回の測定の中央値。T2・T3（detect・Tracker.update の比）は報告だけ。
    tf（#256）: T2（detect の比の中央値が 1.010 以下。未測定は不合格）は合否に入れる。T3 は報告のまま。"""
    sps = [sps] if isinstance(sps, dict) else list(sps)
    ex = [sp["extra_ms"] for sp in sps]
    med = float(np.median(ex))
    mx = [sp["main_extra_ms"] for sp in sps if "main_extra_ms" in sp]
    its = [_it("T1", f"pose_cov が poses に足す時間の中央値が {SPEED_EXTRA_MS} ms 以下（{len(sps)} 回: " + " ".join(f"{v:.3f}" for v in ex) + "）",
               f"{float(np.median(mx)):.3f}" if mx else "-", f"{med:.3f}", med <= SPEED_EXTRA_MS, f"<= {SPEED_EXTRA_MS}",
               SPEED_EXTRA_MS - float(np.median(mx)) if mx else None)]
    for k, nm in (("detect_ratio", "detect"), ("tracker_ratio", "Tracker.update")):
        v = [sp[k] for sp in sps if k in sp]
        t2 = tf and k == "detect_ratio"
        med2 = float(np.median(v)) if v else float("nan")
        lim = TF_CRIT["detect_ratio"]
        its.append(_it("T2" if k == "detect_ratio" else "T3", f"{nm} の時間（新 / main の比{f'の中央値が {lim} 以下。未測定は不合格' if t2 else '、報告のみ'}。{len(v)} 回）", "1",
                       (" ".join(f"{x:.4f}" for x in v) + (f"（中央値 {med2:.4f}）" if t2 else "")) if v else "未測定",
                       (bool(v) and med2 <= lim) if t2 else None, f"<= {lim}" if t2 else ""))
    return its


def pool_judge(what, rows_by_seed, kc=False, tf=False):
    """全乱数の行を 1 つにして 1 回判定する（合否はこれ）。乱数ごとの新の値は per（参考）に入れる。戻り値: (items, {seed: items})。"""
    seeds = sorted(rows_by_seed)
    items = judge_what(what, [r for sd in seeds for r in rows_by_seed[sd]], kc, tf)
    each = {sd: {it["id"]: it for it in judge_what(what, rows_by_seed[sd], kc, tf)} for sd in seeds}
    for it in items:
        it["per"] = " / ".join(each[sd][it["id"]]["new"] if it["id"] in each[sd] else "-" for sd in seeds)
    return items, {sd: list(v.values()) for sd, v in each.items()}


def render_items(items):
    lines = ["| 項目 | 内容 | main | 新 | 基準 | main の余裕 | 合否 | 参考: 乱数ごとの新 |", "|---|---|---|---|---|---|---|---|"]
    for it in items:
        verdict = ("判定なし" if it.get("na") else "報告") if it["ok"] is None else ("参考: " if it["ref"] else "") + ("合格" if it["ok"] else "不合格")
        lines.append(f"| {it['id']} | {it['text']} | {it['main']} | {it['new']} | {it['bound']} | "
                     f"{'' if it['margin'] is None else format(it['margin'], '+.3f')} | {verdict} | {it.get('per', '')} |")
    for it in items:
        if it.get("notes"):
            lines += ["", f"{it['id']}:"] + it["notes"]
    return lines


def all_pass(items):
    return all(it["ok"] for it in items if it["ok"] is not None and not it["ref"])


def na_ids(items, soft=None):
    """「判定なし」の項目（件数不足で合否を出せないもの）。soft が True ならマージを止めないもの、False なら止めるものだけ。"""
    return [it["id"] for it in items if it.get("na") and not it["ref"] and (soft is None or bool(it.get("soft")) == soft)]


def _load_cmp(files):
    """cmp の入力 jsonl を読み、{(what, seed): 行} にする。同じ場面の重複、main の値のない行、src の食い違いは止める。"""
    rows, metas = {}, []
    for f in files:
        mp = Path(str(f) + ".meta.json")
        if not mp.exists():
            sys.exit(f"{f}: 対比の meta（{mp.name}）がない。--main-src つきで run したものだけ読める")
        metas.append(json.loads(mp.read_text()))
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                if "main" not in r:
                    sys.exit(f"{f}: main の値がない行")
                rows.setdefault((r["what"], r["seed"]), []).append(r)
    if len({(m["main_hash"], m["new_hash"]) for m in metas}) != 1:
        sys.exit("ファイルごとに main か新しい src の内容が違う（src の指紋が揃わない）")
    for k, v in rows.items():
        ids = [r["i"] for r in v]
        if len(set(ids)) != len(ids):
            sys.exit(f"{k}: 同じ場面が重複している")
    return rows, metas[0]


def _code_dump(text):
    """ソースの構文木（docstring を除く）の文字列。docstring だけの違いを無視するのに使う。"""
    import ast
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            b = node.body
            if b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant) and isinstance(b[0].value.value, str):
                node.body = b[1:] or [ast.Pass()]
    return ast.dump(tree)


def resc_only_diff(diff_text, n=None):
    """git diff -U1 の出力（1 ファイル分）が、許した 2 かたまりのうち、そのファイルの 1 かたまりと完全に同じかどうか。戻り値: (合うか, 理由)。
    推測では判定しない。許すのは RESC_ALLOWED（wt6 c71f54f の `_stretch.py` +4 行、`lens.py` +5 行）の本文だけ: 追加の行がインデントまで完全に一致し、消した行が 0 で、
    かたまりが 1 つだけで、前後の 1 行の文脈と、かたまりの見出しの関数名も一致する（許した行が別の場所に入ったら不合格）。n はファイル名（なければ差分から読む）。"""
    import re
    if n is None:
        m = re.search(r"^diff --git a/(\S+) b/", diff_text, re.M)
        n = m.group(1) if m else ""
    want = RESC_ALLOWED.get(n)
    if want is None:
        return False, f"{n or '?'} は許したファイルでない"
    hunks, cur = [], None
    for ln in diff_text.splitlines():
        if ln.startswith(("new file", "deleted file", "old mode", "new mode", "rename", "similarity")):
            return False, f"ファイルの作成・削除・名前変更・権限の変更（{ln[:20]}）"
        if ln.startswith("@@"):
            m = re.match(r"@@ [^@]*@@ ?(.*)", ln)
            cur = dict(func=m.group(1) if m else "", lines=[])
            hunks.append(cur)
        elif cur is not None and ln[:1] in (" ", "+", "-"):
            cur["lines"].append(ln)
    if len(hunks) != 1:
        return False, f"かたまりが {len(hunks)} 個（1 個だけ許す）"
    h = hunks[0]
    if any(x.startswith("-") for x in h["lines"]):
        return False, "消した行がある"
    if not h["func"].startswith(want["func"]):
        return False, f"かたまりの見出しの関数が違う（{h['func'][:40]}。{want['func']} が必要）"
    exp = [" " + want["before"]] + ["+" + x for x in want["added"]] + [" " + want["after"]]
    if h["lines"] != exp:
        return False, "追加の行か前後の文脈が、許した本文と違う"
    return True, f"許した本文と完全に一致（追加 {len(want['added'])} 行）"


def judge_diff(rev, tf=False):
    """E7: main の版（rev）から今の HEAD までの src の差分が、_cov.py だけ（__init__.py・layout.py は docstring だけの違いなら許す）。
    tf（#256）: __init__.py も差分に許す（検出の直しが入る場所。その分、E0・D0・K 系・H 系で見る）。"""
    diff_ok = DIFF_OK + (("src/saddletag/__init__.py",) if tf else ())
    doc_ok = tuple(n for n in DOC_OK if n not in diff_ok)
    import subprocess
    repo = Path(__file__).resolve().parents[1]
    git = lambda *args: subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout
    names = git("diff", "--name-only", rev, "HEAD", "--", "src").split()
    other, doc, resc, resc_notes = [], [], [], []
    for n in names:
        if n in diff_ok:
            continue
        if tf and n in RESC_OK:
            ok, why = resc_only_diff(git("diff", "-U1", rev, "HEAD", "--", n), n)
            (resc if ok else other).append(n + ("" if ok else f"（{why}）"))
            if ok:
                resc_notes.append(f"{n}: {why}\n" + git("diff", "-U1", rev, "HEAD", "--", n))
            continue
        if n in doc_ok:
            try:
                same = _code_dump(git("show", f"{rev}:{n}")) == _code_dump(git("show", f"HEAD:{n}"))
            except (SyntaxError, subprocess.CalledProcessError):
                same = False
            (doc if same else other).append(n)
        else:
            other.append(n)
    extra = f"、{'・'.join(Path(n).name for n in RESC_OK)} は 許した 2 かたまり（`_resc` を元の画素に戻す行。本文が完全に一致するもの）だけなら可（差分を出力するので人も見る）" if tf else ""
    it = _it("E7", f"src の差分（{rev} から HEAD）が {' だけ、'.join(Path(n).name for n in diff_ok)} だけ（{'・'.join(Path(n).name for n in doc_ok)} は docstring だけなら可{extra}）",
             "-", f"{len(names)} ファイル: {' '.join(names) or 'なし'}" + (f"（docstring だけ: {' '.join(doc)}）" if doc else "") + (f"（`_resc` を戻す行だけ: {' '.join(Path(n).name for n in resc)}）" if resc else ""),
             not other and bool(names))
    if resc_notes:
        it["notes"] = [ln for s in resc_notes for ln in s.splitlines()]
    return [it]


def cmp_json(meta, items, per_seed, calib=None):
    """pose_cov.json の中身: まとめた判定（pooled）と、乱数ごとの値（per_seed）。cmp --write で書く。
    meta は src の指紋と版だけ（手元の場所は書かない）。calib: 焦点距離の誤差を入れた前の測定（cmp では測り直さないので、前のファイルから引き継ぐ）。"""
    return dict(criteria=CMP_CRIT, meta={k: meta[k] for k in ("main_rev", "main_hash", "new_hash", "same") if k in meta}, calib=calib or {}, pooled=[{k: v for k, v in it.items() if k != "notes"} for it in items],
                per_seed={w: {str(sd): [{k: v for k, v in it.items() if k != "notes"} for it in its] for sd, its in d.items()} for w, d in per_seed.items()})


def _check_inputs(a, tf):
    """cmp --target-fix（#256）: 読む jsonl のすべてが、同じ src・同じ道具で作られ、予定の job が全部そろっていることを確かめる（足りなければ止める）。
    1) meta の道具の指紋（tool_hash）が今の道具と同じ。違えば止める（道具を変えたら流し直す）。
    2) meta の main・新の src を今もう一度見た指紋が、meta の指紋と同じ（測ったあとに src が変わっていない）。
    3) 同じ（種類, 乱数）の部分（part k/N）が 0..N-1 全部あり、行数が予定どおり。--partial でなければ TF_WHATS の全種類（報告だけの calib は除く）が全乱数にそろっている。"""
    metas = {f: json.loads(Path(str(f) + ".meta.json").read_text()) for f in a.files}
    cur = _tool_hash()
    stale = [Path(f).name for f, m in metas.items() if m.get("tool_hash") != cur]
    if stale:
        sys.exit(f"道具の指紋が今と違う（今 {cur}、違う記録 {len(stale)} 件: {' '.join(stale[:3])}）。同じ道具で流し直す")
    seen = {}
    for m in metas.values():
        for k, h in (("main_src", "main_hash"), ("new_src", "new_hash")):
            if m[k] not in seen:
                try:
                    seen[m[k]] = _hash_files(_tree_files(m[k]))
                except OSError:
                    seen[m[k]] = "ない"
            if seen[m[k]] != m[h]:
                sys.exit(f"{k} {m[k]} の今の指紋 {seen[m[k]]} が、測ったときの {m[h]} と違う（測ったあとに src が変わった）")
    parts = {}
    for f, m in metas.items():
        n_rows = sum(1 for line in open(f) if line.strip())
        pk, pn = (int(v) for v in m["part"].split("/")) if m.get("part") else (0, 1)
        want = m["n"] * (pk + 1) // pn - m["n"] * pk // pn
        if n_rows != want:
            sys.exit(f"{Path(f).name}: 行数 {n_rows} が予定 {want} と違う（途中で落ちた回の出力）")
        parts.setdefault((m["what"], m["seed"]), []).append((pk, pn, m["n"]))
    for key, v in parts.items():
        if len({(pn, n) for _, pn, n in v}) != 1 or sorted(k for k, _, _ in v) != list(range(v[0][1])):
            sys.exit(f"{key[0]} seed {key[1]}: 部分がそろっていない（{sorted(v)}）。予定の job が全部ない、または別の分け方の出力が混ざっている")
    if not getattr(a, "partial", False):
        seeds = {sd for _, sd in parts}
        miss = [f"{w}:{sd}" for w in TF_WHATS if w != "calib" for sd in sorted(seeds) if (w, sd) not in parts]
        if miss:
            sys.exit(f"予定の job が足りない: {' '.join(miss[:10])}（一部だけの確認は --partial）")
        if not a.bend:
            sys.exit("bend（曲がった紙）がない。batch の --what に bend を入れて --bend を付ける（一部だけの確認は --partial）")


def _check_speed(a, meta, files):
    """cmp --target-fix --speed: speed の出力の main・新の src と道具の指紋が、読んだ run と同じことを確かめる。"""
    cur = _tool_hash()
    for f in files:
        sp = json.loads(Path(f).read_text())
        if (sp.get("main_hash"), sp.get("new_hash")) != (meta["main_hash"], meta["new_hash"]):
            sys.exit(f"{f}: speed を測った src の指紋 {sp.get('main_hash')}/{sp.get('new_hash')} が run の {meta['main_hash']}/{meta['new_hash']} と違う（古い測定。測り直す）")
        if sp.get("tool_hash") != cur:
            sys.exit(f"{f}: speed の道具の指紋 {sp.get('tool_hash')} が今 {cur} と違う")


def cmd_cmp(a):
    if getattr(a, "target_fix", False):
        if a.kind_changes:
            sys.exit("--target-fix と --kind-changes は同時に使えない（どちらも完全一致を緩める。別々に判定する）")
        _check_inputs(a, True)
    rows, meta = _load_cmp(a.files)
    if meta["same"] and not a.expect_same:
        sys.exit("main と新しい src の内容が同じ（取り違えの疑い）。main 対 main の確認なら --expect-same")
    if not meta["same"] and a.expect_same:
        sys.exit("--expect-same なのに main と新しい src の内容が違う")
    print(f"main src {meta['main_hash']} ({meta['main_src']}{', rev ' + meta['main_rev'] if meta['main_rev'] else ''}) / "
          f"新 src {meta['new_hash']} ({meta['new_src']}) / 同一: {'はい' if meta['same'] else 'いいえ'}")
    seeds = sorted({k[1] for k in rows})
    if not a.tuning and len(seeds) != CMP_SEEDS:
        sys.exit(f"乱数が {CMP_SEEDS} つでない（{seeds}）。5 乱数をまとめて判定する（調整用の確認は --tuning）")
    tf = getattr(a, "target_fix", False)
    if tf and a.kind_changes:
        sys.exit("--target-fix と --kind-changes は同時に使えない（どちらも完全一致を緩める。別々に判定する）")
    allit, per_seed, pooled_rows = [], {}, {}
    for what in (TF_WHATS if tf else ("single", "occ", "layout", "line", "layoutbg", "dark", "tgt", "shade", "calib")):
        by = {sd: rows[(what, sd)] for sd in seeds if (what, sd) in rows}
        if not by:
            continue
        miss = [sd for sd in seeds if (what, sd) not in rows]
        if miss:
            sys.exit(f"{what}: seed {miss} の行がない")
        counts = {sd: len(v) for sd, v in by.items()}
        want = (CMP_N_TF if tf else CMP_N).get(what)
        if want and not a.tuning and any(n < want for n in counts.values()):
            sys.exit(f"{what}: 場面数が足りない {counts}（1 乱数あたり {want} 要る。調整用の確認は --tuning）")
        print(f"\n## {what}（場面数 {counts}" + (f"、全部そろう数 {want}" if want else "") + "。判定は全乱数をまとめた 1 つの標本）")
        items, per_seed[what] = pool_judge(what, by, a.kind_changes, tf)
        pooled_rows[what] = [r for sd in sorted(by) for r in by[sd]]
        print("\n".join(render_items(items)))
        allit += items
    if tf and any(w in pooled_rows for w in ORIENT_WHATS):
        its = judge_orient(pooled_rows)
        print("\n## 向きと印（場面の種類をまたぐ合計）\n" + "\n".join(render_items(its)))
        allit += its
    if tf and any(w in pooled_rows for w in ("trk", "trks")):
        its = judge_tr3u(pooled_rows)
        print("\n## Tracker（対象の条件と影をまたぐ合計）\n" + "\n".join(render_items(its)))
        allit += its
    if a.diff_rev:
        its = judge_diff(a.diff_rev, tf)
        print("\n## 差分の範囲\n" + "\n".join(render_items(its)))
        allit += its
    elif tf:
        its = [_it("E7", "src の差分が __init__.py・_cov.py だけ（--diff-rev を付けて測る）", "-", "未測定", None, "未測定は合格にしない", na=True)]
        print("\n## 差分の範囲\n" + "\n".join(render_items(its)))
        allit += its
    if a.expect_same:
        bad = 0
        tot = 0
        for v in rows.values():
            for r in v:
                tot += 1
                m = r["main"]
                bad += any(k in r and r[k] != m.get(k) for k in ("d2", "z", "amb", "rot", "det", "used", "ndet"))
        print(f"\nmain 対 main: 誤差の値（d2・z・amb・rot・検出数）が違う場面 {bad} / {tot}")
        if bad:
            return 1
    if a.bend:
        import eval_bend_pose as B
        bs = a.bend_seeds or seeds
        want = {"main": str(Path(meta["main_src"]) / "saddletag" / "__init__.py"), "new": str(Path(meta["new_src"]) / "saddletag" / "__init__.py")}
        for lab in ("main", "new"):
            if B.gen_srcs(a.bend, lab, bs) != want[lab]:
                sys.exit(f"bend: {lab} の gen を作った src が、run の meta の {lab} の src と違う（取り違え）")
        Mr, Nr = B.load_gen(a.bend, "main", bs), B.load_gen(a.bend, "new", bs)
        its = judge_bend(Mr, Nr)
        print(f"\n## bend（seed {bs}、{len(Nr)} 場面）\n" + "\n".join(render_items(its)))
        allit += its
    if a.speed:
        if tf:
            _check_speed(a, meta, a.speed)
        its = judge_speed([json.loads(Path(f).read_text()) for f in a.speed], tf)
        print("\n## speed\n" + "\n".join(render_items(its)))
        allit += its
    elif tf:
        its = [_it("T2", f"detect の時間（新 / main の比の中央値が {TF_CRIT['detect_ratio']} 以下。--speed を付けて測る）", "1", "未測定", None, "未測定は合格にしない", na=True)]
        print("\n## speed\n" + "\n".join(render_items(its)))
        allit += its
    if a.write:
        RESULTS.mkdir(exist_ok=True)
        p = RESULTS / "pose_cov.json"
        calib = json.loads(p.read_text()).get("calib") if p.exists() else None
        p.write_text(json.dumps(cmp_json(meta, allit, per_seed, calib), indent=1, ensure_ascii=False))
        print("wrote", RESULTS / "pose_cov.json")
    ok = all_pass(allit)
    hard, soft = na_ids(allit, False), na_ids(allit, True)
    if not ok:
        head = "不合格あり: " + " ".join(it["id"] for it in allit if it["ok"] is False and not it["ref"])
    else:
        head = "不合格なし（判定なしが残っている）" if hard or soft else "全部合格"
    print("\n判定の合否（参考・報告を除く）:", head + (f"。判定なし（マージを止める。相談する）: {' '.join(hard)}" if hard else "")
          + (f"。判定なし（マージは止めない。件数と一覧を書く）: {' '.join(soft)}" if soft else ""))
    return 0 if (ok and not hard) or a.expect_same else 1


def _part_done(outf, want, hashes):
    """batch --resume: 部分の出力 outf が、want 行そろい、meta の src の指紋が今の（main, 新）と同じなら True。指紋が違えば止める（途中で src を変えた）。"""
    mp = Path(str(outf) + ".meta.json")
    if not (outf.exists() and mp.exists()):
        return False
    meta = json.loads(mp.read_text())
    if (meta["main_hash"], meta["new_hash"]) != hashes:
        sys.exit(f"{outf.name}: 出力を作ったときの src の指紋が今と違う（{meta['main_hash']}/{meta['new_hash']} と {hashes[0]}/{hashes[1]}）。src を変えたら別の出力先で最初から")
    if meta.get("tool_hash") != _tool_hash():
        sys.exit(f"{outf.name}: 出力を作ったときの道具の指紋 {meta.get('tool_hash')} が今 {_tool_hash()} と違う。道具を変えたら別の出力先で最初から")
    return sum(1 for line in open(outf) if line.strip()) == want


def cmd_batch(a):
    """run を、約 1 分ずつの部分に分けて同時に a.jobs（3 まで）本回す。bend は eval_bend_pose の gen を main と新しい src で回す。"""
    import subprocess
    if not 1 <= a.jobs <= 3:
        sys.exit("--jobs は 1〜3")
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    bench = Path(__file__).resolve().parent
    new_src = Path(a.new_src).resolve() if a.new_src else Path(st.__file__).resolve().parents[1]
    n_of = dict(CMP_N_TF if a.target_fix else CMP_N)
    for kv in a.n or []:
        k, v = kv.split("=")
        n_of[k] = int(v)
    jobs, skipped = [], 0
    hashes = (_hash_files(_tree_files(Path(a.main_src).resolve())), _hash_files(_tree_files(new_src))) if a.resume else None
    for sd in a.seeds:
        if sd in USED_SEEDS or (sd not in TUNING and not a.allow_seed):
            sys.exit(f"seed {sd}: 調整用でない／使用済み")
        for what in a.what:
            if what == "bend":
                for size in (48, 96):
                    for tilt in (0, 45):
                        for label, src in (("main", a.main_src), ("new", str(new_src))):
                            cmd = [sys.executable, str(bench / "eval_bend_pose.py"), "gen", "--label", label, "--seeds", str(sd), "--sizes", str(size),
                                   "--tilts", str(tilt), "--out", str(out)] + (["--per", str(a.bend_per)] if a.bend_per else [])
                            if sd not in (777, 778, 246801):
                                cmd.append("--final")
                            jobs.append((cmd, src))
                continue
            n = n_of[what]
            parts = max(1, -(-n // (CMP_PER_PART_TF if a.target_fix else CMP_PER_PART)[what]))
            for k in range(parts):
                outf = out / f"{what}_{sd}_{k}of{parts}.jsonl"
                if a.resume and _part_done(outf, n * (k + 1) // parts - n * k // parts, hashes):
                    skipped += 1
                    continue
                cmd = [sys.executable, str(Path(__file__).resolve()), "run", "--what", what, "--seed", str(sd), "--n", str(n), "--part", f"{k}/{parts}",
                       "--out", str(out / f"{what}_{sd}_{k}of{parts}.jsonl"), "--main-src", a.main_src] + (["--main-rev", a.main_rev] if a.main_rev else []) \
                    + (["--allow-same"] if a.allow_same else []) + (["--allow-seed"] if a.allow_seed else []) + (["--per", str(a.per)] if what == "dark" else [])
                jobs.append((cmd, str(new_src)))
    print(f"{len(jobs)} job、同時 {a.jobs}" + (f"（そろっている {skipped} 本は飛ばした）" if a.resume else ""))
    if a.dry:
        for cmd, src in jobs:
            print("PYTHONPATH=" + src + ":" + str(bench), " ".join(cmd))
        return 0
    base = dict(os.environ, OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    run, failed, t0 = [], 0, time.time()
    todo = list(jobs)
    while todo or run:
        while todo and len(run) < a.jobs:
            _wait_lock()
            cmd, src = todo.pop(0)
            run.append(subprocess.Popen(cmd, env=dict(base, PYTHONPATH=src + ":" + str(bench))))
        time.sleep(1)
        for p in [p for p in run if p.poll() is not None]:
            run.remove(p)
            failed += p.returncode != 0
    print(f"全 job {len(jobs)} 終了（失敗 {failed}）、{time.time() - t0:.0f} 秒")
    return 1 if failed else 0


# ------------------------------------------------------------------ 時間 (C11)
def _load_main(src):
    """main の saddletag（`src` は saddletag/ を含む dir）を別名 stmain で読む。"""
    import importlib.util
    d = Path(src) / "saddletag"
    sp = importlib.util.spec_from_file_location("stmain", d / "__init__.py", submodule_search_locations=[str(d)])
    mod = importlib.util.module_from_spec(sp)
    sys.modules["stmain"] = mod
    sp.loader.exec_module(mod)
    return mod


def cmd_speed(a):
    """C11。d.poses() と d.pose_cov() の呼び出し時間（各検出を 7 回、全部の呼び出しの中央値。pose_cov は poses を含む）。
    --main-src（main の saddletag/ を含む dir）があれば、detect と Tracker.update（K あり）を main と交互に測った比
    （各画像の中央値の比の中央値）と、Layout.pose の時間（main 相当と今）も測る。なければ detect_ratio、tracker_ratio は
    出さず、table は C11 を未測定（不合格）にする。1 スレッドで、ほかの計算がない Mac で単独に回すこと。"""
    lock = _take_lock(a.lock) if a.lock else None
    try:
        _speed(a)
    finally:
        if lock:
            Path(lock).unlink(missing_ok=True)


def _take_lock(owner):
    """SPEED_LOCK（環境変数が指すファイル）を自分の名前で置く。すでにあれば止める。終わったら呼び側が消す。"""
    p = _lock_path()
    if not p:
        sys.exit("--lock には環境変数 SPEED_LOCK（ロックのファイル）が要る")
    try:
        with open(p, "x") as f:
            f.write(owner)
    except FileExistsError:
        sys.exit(f"{p} がすでにある（{Path(p).read_text().strip()}）")
    return p


def _speed(a):
    rng = np.random.default_rng(a.seed)
    tp, tc, mp, mc = [], [], [], []
    sm = None
    fp = dict(tool_hash=_tool_hash(), new_hash=_hash_files(_tree_files(Path(st.__file__).resolve().parents[1])))
    if a.main_src:
        sm, _meta = check_main(a.main_src, a.main_rev, a.allow_same)
        fp.update(main_hash=_meta["main_hash"], new_hash=_meta["new_hash"])
    for i in range(a.n):
        px = float(rng.choice([30, 55, 130]))
        tid, R0, t0 = _draw(rng, px, float(rng.choice(TILT)), 1.0, 2, 110.0)
        img = L.render([(tid, I3, Z3, SIZE)], R0, t0, 0.8, 2, rng, 110.0)
        ds = [d for d in st.detect(img) if d.id == tid]
        if len(ds) != 1:
            continue
        d = ds[0]
        dm = [x for x in sm.detect(img) if x.id == tid] if sm is not None else []
        pairs = [(d, tp, tc)] + ([(dm[0], mp, mc)] if len(dm) == 1 else [])
        for rep_ in range(7):
            for dd, lp, lc in (pairs if rep_ % 2 else pairs[::-1]):      # main と新を交互に（順番も入れ替える）
                a0 = time.perf_counter()
                dd.poses(K, None, SIZE)
                a1 = time.perf_counter()
                dd.pose_cov(K, None, SIZE)
                a2 = time.perf_counter()
                lp.append((a1 - a0) * 1000)
                lc.append((a2 - a1) * 1000)
    out = dict(calls=len(tp), poses_ms=float(np.median(tp)), pose_cov_ms=float(np.median(tc)),
               extra_ms=float(np.median(tc) - np.median(tp)), **fp)       # fp: main・新の src と道具の指紋（cmp が今の測定と同じか確かめる）
    if mp:
        out.update(main_poses_ms=float(np.median(mp)), main_pose_cov_ms=float(np.median(mc)), main_extra_ms=float(np.median(mc) - np.median(mp)))
    if a.main_src:
        import stmain.layout as ml
        rng = np.random.default_rng(777)
        cv2.setRNGSeed(777)
        c = time.perf_counter
        imgs = []
        for px in (30, 55, 130):
            for bl in (0.6, 1.5):
                tid, R0, t0 = _draw(rng, px, 20, bl, 2, 110.0)
                imgs.append([L.render([(tid, I3, Z3, SIZE)], R0, t0, bl, 2, rng, 110.0) for _ in range(6)])
        r = []
        for cl in imgs:
            for g in cl:
                m_, n_ = [], []
                for k in range(41):
                    for f, lst in ((sm.detect, m_), (st.detect, n_))[::1 if k % 2 else -1]:
                        t1 = c()
                        f(g)
                        lst.append(c() - t1)
                r.append((np.median(m_), np.median(n_)))
        r = np.array(r) * 1e3
        out["detect_main_ms"], out["detect_ratio"] = float(np.median(r[:, 0])), float(np.median(r[:, 1] / r[:, 0]))
        r = []
        for cl in imgs:
            m_, n_ = [], []
            for k in range(41):
                for mod, lst in ((sm, m_), (st, n_))[::1 if k % 2 else -1]:
                    T = mod.Tracker(K=K, size=SIZE)
                    T.update(cl[0])
                    for g in cl[1:]:
                        t1 = c()
                        T.update(g)
                        lst.append(c() - t1)
            r.append((np.median(m_), np.median(n_)))
        r = np.array(r) * 1e3
        out["tracker_main_ms"], out["tracker_ratio"] = float(np.median(r[:, 0])), float(np.median(r[:, 1] / r[:, 0]))
        r = []
        for i in range(12):
            img, lay, *_ = L.scene(777, i)
            A = st.detect(img)
            old = ml.Layout.__new__(ml.Layout)
            old.__dict__.update(lay.__dict__)
            m_, n_ = [], []
            for k in range(21):
                for mod, lst in ((old, m_), (lay, n_))[::1 if k % 2 else -1]:
                    t1 = c()
                    mod.pose(A, K)
                    lst.append(c() - t1)
            r.append((np.median(m_), np.median(n_)))
        r = np.array(r) * 1e3
        out["layout_pose_main_ms"], out["layout_pose_ms"] = float(np.median(r[:, 0])), float(np.median(r[:, 1]))
    print(out)
    if a.out:
        Path(a.out).write_text(json.dumps(out))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--what", choices=("single", "occ", "layout", "calib", "line", "layoutbg", "dark", "tgt", "shade", "occs", "trk", "trks", "trkm", "trksm", "trkg", "trkgm", "trke", "trkn", "trkd"), default="single")
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--n", type=int, default=1000)
    r.add_argument("--offset", type=int, default=0)
    r.add_argument("--out", required=True)
    r.add_argument("--part", default="", help="I/N: [offset, offset+n) の N 等分の I 番目だけ回す（約 1 分ずつに分けて並列に回す）")
    r.add_argument("--per", type=int, default=DARK_PER, help="dark: 条件ごとの場面数（場面 = 420 条件 x per）")
    r.add_argument("--main-src", default="", help="main の saddletag/ を含む dir。あれば同じ画像を main でも測り、行の main に入れる（対比）")
    r.add_argument("--main-rev", default="", help="main-src の内容がこの git の版の src/saddletag と同じことを確かめる")
    r.add_argument("--allow-same", action="store_true", help="main-src が今の src と同じ場所でも許す（確認用）")
    r.add_argument("--allow-seed", action="store_true", help="調整用でない乱数を許す（対比のとき）")
    t = sub.add_parser("table")
    t.add_argument("files", nargs="+")
    t.add_argument("--speed", default="", help="speed の出力（C11）")
    t.add_argument("--write", action="store_true", help="benchmarks/results/pose_cov.json に書く")
    s = sub.add_parser("speed")
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--n", type=int, default=300)
    s.add_argument("--out", default="")
    s.add_argument("--main-src", default="", help="main の saddletag/ を含む dir（detect、Tracker.update、Layout.pose の比較）")
    s.add_argument("--main-rev", default="")
    s.add_argument("--allow-same", action="store_true")
    s.add_argument("--lock", default="", help="この名前で SPEED_LOCK を置いて測り、終わったら消す")
    c = sub.add_parser("cmp", help="対比つきの run の出力を判定する")
    c.add_argument("files", nargs="+")
    c.add_argument("--bend", default="", help="eval_bend_pose の gen の出力 dir（main と new の両方）")
    c.add_argument("--bend-seeds", type=int, nargs="*")
    c.add_argument("--speed", nargs="*", default=[], help="speed の出力（複数回分。T1 は extra_ms の中央値）")
    c.add_argument("--tuning", action="store_true", help="乱数が 5 つでない・場面数が足りない確認用の実行を許す（最終の判定には使わない）")
    c.add_argument("--diff-rev", default="", help="main の版。src の差分が _cov.py だけ（__init__.py・layout.py は docstring だけ）か確かめる（E7）")
    c.add_argument("--kind-changes", action="store_true", help="#253: E1〜E3・X1・X2 を detect の指紋が前と同じ場面だけで判定し、違う場面の数とその c95 を報告する。XB1 は常に判定する")
    c.add_argument("--target-fix", action="store_true", help="#256: 対象の検出（密な合わせ込みを捨てた検出）が変わってよい判定にする。--kind-changes とは同時に使えない。"
                   "tgt・shade・occs・trk・trks は --target-fix のときだけ #256 の項目で判定する")
    c.add_argument("--partial", action="store_true", help="--target-fix: 予定の job が全部そろっていなくても読む（一部だけの確認用。判定には使わない）")
    c.add_argument("--write", action="store_true", help="benchmarks/results/pose_cov.json に書く")
    c.add_argument("--expect-same", action="store_true", help="main 対 main の確認: 誤差の値の差が 0 であること")
    b = sub.add_parser("batch", help="対比つきの run を約 1 分ずつに分けて 3 本まで並列に回す")
    b.add_argument("--outdir", required=True)
    b.add_argument("--main-src", required=True)
    b.add_argument("--main-rev", default="")
    b.add_argument("--new-src", default="", help="今の src（既定: 読んだ saddletag の src）")
    b.add_argument("--seeds", type=int, nargs="+", required=True)
    b.add_argument("--what", nargs="+", default=["single", "occ", "layout", "line", "layoutbg", "dark", "bend", "tgt", "shade"],
                   choices=("single", "occ", "layout", "line", "layoutbg", "dark", "calib", "bend", "tgt", "shade", "occs", "trk", "trks", "trkm", "trksm", "trkg", "trkgm", "trke", "trkn", "trkd"))
    b.add_argument("--n", nargs="*", help="what=場面数（例 single=800）")
    b.add_argument("--per", type=int, default=DARK_PER)
    b.add_argument("--bend-per", type=int, default=0, help="bend: 条件ごとの枚数（0 = eval_bend_pose の既定）")
    b.add_argument("--jobs", type=int, default=3)
    b.add_argument("--allow-same", action="store_true")
    b.add_argument("--allow-seed", action="store_true")
    b.add_argument("--dry", action="store_true", help="コマンドを出すだけ")
    b.add_argument("--target-fix", action="store_true", help="#256: 場面数の既定と 1 回の場面数を --target-fix の値にする")
    b.add_argument("--resume", action="store_true", help="出力がそろっている部分は回さず、続きから回す（src が変わっていたら止める）")
    a = ap.parse_args()
    r = {"run": cmd_run, "table": cmd_table, "speed": cmd_speed, "cmp": cmd_cmp, "batch": cmd_batch}[a.cmd](a)
    if isinstance(r, int):
        sys.exit(r)


if __name__ == "__main__":
    main()
