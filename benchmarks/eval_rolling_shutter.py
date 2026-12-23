"""ローリングシャッター（行ごとに読み出しの時刻が違う）の合成評価 (#184)。

カメラの純粋な回転（パン・チルト）を、行ごとの時刻で掛けて描く。行 v の時刻は τ(v) = (v - v_c) / H
（読み出し 1 回 = 1。v_c は静止時のタグ中心の行）。出力の画素 (u, v) は、静止画の K·R(τ)^T·K^-1·(u, v, 1) を見る。
背景も同じ写像で動く（回転なら奥行きに依らず厳密）。形は D = 速さ × 読み出し時間 [px]（読み出し 1 回の間に
タグ中心の像が動く量）だけで決まる。向きは h（+x）/ down（+y、読み出しと同じ向き = 縦に伸びる）/ up（-y、縮む）/ diag。
値（読み出し 10〜33 ms、パン 30〜140 度/秒）は一般的な知識からの推測で、実機では測っていない。
H = 720、F = 920 で D = 18 / 36 / 72 px（33 ms なら 545 / 1090 / 2180 px/秒 = 34 / 68 / 136 度/秒）を現実の範囲、
D = 144（272 度/秒）を参考値とする。範囲外: カメラの並進、光軸まわりの回転、タグ自身の動き、ベイヤー、色。

正解: 四隅は画像に実際に写っている位置（静止時の点 p0 に対し v = [G(τ(v)) p0]_y の不動点）。姿勢は、
タグの中心の行が読まれた時刻（τ = 0）のもの。ブレありは、露光の中心がその行の τ(v)（露光時間 / 読み出し時間 = 1/8）。
基準は「同じ描画の経路で効果だけ 0」: ブレなしの条件は D = 0（静止）、ブレありの条件は「同じ動き・同じ露光の
グローバルシャッター」（行の項だけ 0。差は行ごとの時刻だけ）。標本化は 基準も処理後も
「テクスチャ → SS 格子へ双線形 1 回 → 基本ぼけ 0.7 px → INTER_AREA」。

判定の規則（本測定の前に固定、#184 の issue に掲載。1.0 度 / 1.0% / 20 度 / 5 ポイントは設計者の判断で決めた値で、
実機の要求から決めたものではない）:
  #180 の L1〜L3、W1〜W4（W5 は使わない）。セル = 大きさ × 傾き（× ブレ）、処理 = 動きの条件。基準の検出率が
  80% 未満のセルは判定しない。対象は「現実の範囲」だけで、参考値は数字だけ出す。弱点は追試でも当たったものに限る。
  1 枚・1 手法ごとに 3 つの姿勢: 検出（SaddleTag は saddles と obj_modules、ほかは 4 隅。IPPE + LM）、
  理想（同じ点の「写っている正しい位置」に同じ手順）、正解。ずれの 3 つ組（回転は度、並進は距離に対する %）:
  total = 検出 対 正解、phys = 理想 対 正解（物理的に避けられない分。判定しない）、det = 検出 対 理想。
  L4 姿勢: 共通集合 50 枚以上で、total の中央値が基準より 1.0 度以上、または 1.0% 以上大きい。
  L5 取り違え: 共通集合のうち det の回転が 20 度を超える割合が、基準（total が 20 度超）より 5 ポイント以上多い。
  W6: det の中央値が基準の total の中央値より 1.0 度 / 1.0% 以上大きく、かつ SaddleTag の total の中央値が
      ArUco と AprilTag の良いほう（共通集合 50 枚以上）より悪い。
  W7: L5 に当たり、かつその割合が ArUco と AprilTag の良いほうより 5 ポイント以上多い。
  規則の文の補足（実装での決め。投稿した規則の文にはない）: W6 は回転は回転どうし、並進は並進どうしで比べる。
  W7 の「良いほう」も、共通集合 50 枚以上の手法だけから選ぶ。
  四隅（L2・L3・W2）は「写っている四隅」に対して測る。物理的な分との切り分けは W2 の「ほかの手法より悪いか」で行う。
追試は seed 4321、当たったセルだけ（--cells）。

枚数: 1 セル N = 80 枚（chunk 10 枚）、タグなし 150 枚。N は本測定の前に決めた値（試しで時間を外挿）。

  uv run --group bench python benchmarks/eval_rolling_shutter.py run   --out OUT.jsonl [--n 80] [--nfree 150] [--workers 3] [--budget 55] [--root DIR]
  uv run --group bench python benchmarks/eval_rolling_shutter.py table OUT.jsonl [--rep REP.jsonl] [--write]
  uv run --group bench python benchmarks/eval_rolling_shutter.py figure OUT.jsonl --out DIR [--pylib DIR]

OUT.jsonl の 1 行 = 1 塊。画像ごとに、処理 × 手法の
[ok, wrong, far, 四隅の最大のずれ px, total 回転, total 並進 %, det 回転, det 並進 %, phys 回転, phys 並進 %] を残す。
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import saddletag as st
from saddletag import render as rd

cv2.setNumThreads(1)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_camera_still as ec  # noqa: E402
import eval_defocus as ed  # noqa: E402

RESULTS = HERE / "results"
METHODS = ed.METHODS                       # SaddleTag, ArUco, AprilTag
W0, H0 = 1280, 720
SS, PPM, QUIET, SIZE = rd.SS, rd.PPM, rd.QUIET, ed.SIZE
ISSUE = 184
N_DEFAULT, NFREE_DEFAULT, CHUNK = 80, 150, 10
SEED_BASE = 1234
NOISE_SEED = 5678
SIGMA = 2.0                                # ノイズ σ（8 bit の画素値）
EXPO = 1.0 / 8                             # 露光時間 / 読み出し時間（33 ms に対し 1/240 秒）
NSUB_STEP = 0.75                           # ブレの長さを何 px ごとに区切るか

# ---- 条件の表（数字は推測）
SIZES = (32, 48, 80, 160)
TILTS = (0, 45, 60)
BLUR_CELLS = ((48, 45), (160, 45))
DIRS = dict(h=(1.0, 0.0), down=(0.0, 1.0), up=(0.0, -1.0), diag=(0.7071067811865476, 0.7071067811865476))
REAL_D = (18, 36, 72)
REF_D = 144
# 処理の表: 名前 -> (D, 向き, 露光のブレ, ro)。ro = 1 が行ごとの時刻、0 がグローバルシャッター。
PROCS = {"base": (0, "h", False, 1.0)}
for _d in REAL_D:
    for _k in ("h", "down", "up"):
        PROCS[f"{_k} {_d}"] = (_d, _k, False, 1.0)
PROCS["diag 72"] = (72, "diag", False, 1.0)
PROCS["h 144"] = (REF_D, "h", False, 1.0)
PROCS["down 144"] = (REF_D, "down", False, 1.0)
BLUR_PROCS = {}
for _d in (36, 72):
    for _k in ("h", "down"):
        BLUR_PROCS[f"gs_blur {_k} {_d}"] = (_d, _k, True, 0.0)
        BLUR_PROCS[f"rs_blur {_k} {_d}"] = (_d, _k, True, 1.0)
ALL_PROCS = dict(PROCS, **BLUR_PROCS)
FREE_PROCS = ("base", "h 36", "h 72", "down 72", "h 144")
REF_PROCS = ("h 144", "down 144")          # 参考値。判定の対象にしない
JUDGED = [p for p in PROCS if p != "base" and p not in REF_PROCS]
JUDGED_BLUR = [p for p in BLUR_PROCS if p.startswith("rs_blur")]


def base_of(p):
    """処理 p の基準（差を測る相手）: ブレなしは base、ブレありは同じ動きのグローバルシャッター。"""
    return "base" if p in PROCS else p.replace("rs_blur", "gs_blur")


# ---------------------------------------------------------------- 描画と正解
def skew(k):
    return np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])


def rots(w, taus):
    """軸角ベクトル w（読み出し 1 回あたり）の時刻 taus での回転行列 (n, 3, 3)。"""
    taus = np.atleast_1d(np.asarray(taus, float))
    th = np.linalg.norm(w)
    if th == 0:
        return np.tile(np.eye(3), (len(taus), 1, 1))
    Kx = skew(w / th)
    a = th * taus
    return np.eye(3)[None] + np.sin(a)[:, None, None] * Kx + (1 - np.cos(a))[:, None, None] * (Kx @ Kx)


def G(K, w, taus):
    """静止時の画素 → 時刻 taus の画素（純回転のホモグラフィ）。"""
    return K @ rots(w, taus) @ np.linalg.inv(K)


def omega_for(K, c, d):
    """タグ中心 c の像が、読み出し 1 回の間にちょうど d（px、2 要素）動く回転（数値ヤコビアン）。"""
    e = 1e-6
    J = np.zeros((2, 2))
    for j in range(2):
        w = np.zeros(3)
        w[j] = e
        q = G(K, w, [1.0])[0] @ np.r_[c, 1]
        J[:, j] = (q[:2] / q[2] - c) / e
    return np.r_[np.linalg.solve(J, np.asarray(d, float)), 0.0]


def apparent(sc, w, p0, ro=1.0, H=H0):
    """静止時の画素 (N, 2) → ローリングシャッターの画像に写る位置（連続な行での不動点、30 回反復）。"""
    vc = sc["center"][1]
    p = np.array(p0, float)
    for _ in range(30):
        g = G(sc["K"], w, ro * (p[:, 1] - vc) / H)
        q = np.einsum("nij,nj->ni", g, np.c_[p0, np.ones(len(p0))])
        p = q[:, :2] / q[:, 2:]
    return p


def static_px(sc, mod, k):
    """モジュール座標 (N, 2)（k × k のタグ）→ 静止時の画素。"""
    P = np.c_[(np.asarray(mod, float) - k / 2) * SIZE / k, np.zeros(len(mod))]
    Q = (sc["K"] @ (sc["R"] @ P.T + sc["t"][:, None])).T
    return Q[:, :2] / Q[:, 2:]


def texture(modules):
    src = np.kron(np.pad(modules, QUIET, constant_values=1), np.ones((PPM, PPM), np.uint8))
    return (src * (215 - 30) + 30).astype(np.float32)


def tex_H(sc, k):
    """タグの紙のテクスチャ画素 → 静止時の画素の逆（ed.render と同じ配置）。"""
    S = np.array([[1 / PPM, 0, .5 / PPM - QUIET], [0, 1 / PPM, .5 / PPM - QUIET], [0, 0, 1]])
    Mm = np.array([[SIZE / k, 0, -SIZE / 2], [0, SIZE / k, -SIZE / 2], [0, 0, 1]])
    return sc["K"] @ np.c_[sc["R"][:, 0], sc["R"][:, 1], sc["t"]] @ Mm @ S


def inv_map(K, w, xs, ys, rows, ro, delta, vc, H):
    """出力の画素 (xs[i], ys[j]) → 静止時の画素。行 rows[j]（整数）の時刻 ro·(row - vc)/H + delta。"""
    Gi = np.linalg.inv(G(K, w, ro * (rows - vc) / H + delta))
    X = Gi[:, None, :, 0] * xs[None, :, None] + (Gi[:, :, 1] * ys[:, None] + Gi[:, :, 2])[:, None, :]
    return (X[..., 0] / X[..., 2]).astype(np.float32), (X[..., 1] / X[..., 2]).astype(np.float32)


def _box_of(pts, W, H, pad):
    return (int(max(0, np.floor(pts[:, 0].min()) - pad)), int(max(0, np.floor(pts[:, 1].min()) - pad)),
            int(min(W, np.ceil(pts[:, 0].max()) + pad)), int(min(H, np.ceil(pts[:, 1].max()) + pad)))


def _ss_grid(box):
    x0, y0, x1, y1 = box
    return ((np.arange((x1 - x0) * SS) - (SS - 1) / 2) / SS + x0, (np.arange((y1 - y0) * SS) - (SS - 1) / 2) / SS + y0)


def nsub_of(D):
    """露光のブレ（長さ D·EXPO px）を区切る時刻の数。"""
    return int(np.ceil(D * EXPO / NSUB_STEP)) + 1


def render_rs(modules, sc, w, ro=1.0, r_exp=0.0, nsub=1, W=W0, H=H0):
    """float32 の画像（ノイズなし）。modules が None ならタグなし（背景だけ）。w = 0 なら静止（基準）。
    ro: 行の時刻の係数（1 = ローリング、0 = グローバル）。r_exp: 露光時間 / 読み出し時間（nsub 個の時刻で平均）。"""
    vc = sc["center"][1]
    fx, fy = np.arange(W, dtype=float), np.arange(H, dtype=float)
    full = 0
    for j in range(nsub):
        dl = ((j + .5) / nsub - .5) * r_exp
        gx, gy = inv_map(sc["K"], w, fx, fy, fy, ro, dl, vc, H)
        full = full + cv2.remap(sc["bg"], gx, gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)
    full = full / nsub
    if modules is None:
        return cv2.GaussianBlur(full, (0, 0), ed.BASE_SIGMA)
    k = modules.shape[0]
    tex = texture(modules)
    Hi = np.linalg.inv(tex_H(sc, k))
    paper = np.float64([[-QUIET, -QUIET], [k + QUIET, -QUIET], [k + QUIET, k + QUIET], [-QUIET, k + QUIET]])
    box = _box_of(apparent(sc, w, static_px(sc, paper, k), ro, H), W, H, 11 + int(np.ceil(abs(r_exp) * 200)))
    xs, ys = _ss_grid(box)
    rows = np.clip(np.rint(ys), 0, H - 1)
    hi = 0
    for j in range(nsub):
        dl = ((j + .5) / nsub - .5) * r_exp
        mx, my = inv_map(sc["K"], w, xs, ys, rows, ro, dl, vc, H)
        h = cv2.remap(sc["bg"], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)
        d = Hi[2, 0] * mx + Hi[2, 1] * my + Hi[2, 2]
        tx = ((Hi[0, 0] * mx + Hi[0, 1] * my + Hi[0, 2]) / d).astype(np.float32)
        ty = ((Hi[1, 0] * mx + Hi[1, 1] * my + Hi[1, 2]) / d).astype(np.float32)
        t = cv2.remap(tex, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        inside = (tx >= 0) & (tx <= tex.shape[1] - 1) & (ty >= 0) & (ty <= tex.shape[0] - 1)
        hi = hi + np.where(inside, t, h)
    hi = cv2.GaussianBlur(hi / nsub, (0, 0), ed.BASE_SIGMA * SS)
    x0, y0, x1, y1 = box
    img = full.copy()
    img[y0:y1, x0:x1] = cv2.resize(hi, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    return img


def noisy(img, sigma, seed):
    """基準と処理後に同じノイズの配列を足す（cv2.setRNGSeed + cv2.randn）。sigma = 0 ならノイズなし。"""
    if sigma == 0:
        return ec.to_u8(img)
    n = np.empty(img.shape, np.float32)
    cv2.setRNGSeed(int(seed))
    cv2.randn(n, 0, sigma)
    return ec.to_u8(img + n)


def omega_of(sc, D, kind):
    return omega_for(sc["K"], sc["center"], D * np.array(DIRS[kind], float)) if D else np.zeros(3)


def render_proc(modules, sc, proc, W=W0, H=H0):
    """処理 proc（ALL_PROCS の名前）の float32 画像、真値の四隅（写っている位置）、w。"""
    D, kind, blur, ro = ALL_PROCS[proc]
    w = omega_of(sc, D, kind)
    img = render_rs(modules, sc, w, ro, EXPO if blur else 0.0, nsub_of(D) if blur else 1, W, H)
    return img, apparent(sc, w, sc["corners"], ro, H), w


# ---------------------------------------------------------------- 検出と姿勢
def detect_full(method, img, april_off=(0.0, 0.0)):
    """[(id, 4x2 の四隅, (saddles, obj_modules, Detection) か None)]。検出の設定は ec と同じ。姿勢は Detection.pose() で出す（#190）。"""
    if method == "SaddleTag":
        return [(int(d.id), np.asarray(d.corners, float), (np.asarray(d.saddles, float), np.asarray(d.obj_modules, float), d))
                for d in st.detect(img)]
    return [(i, c, None) for i, c in ec.detect_corners(method, img, april_off)]


def pose_from_points(obj, pts, K):
    """IPPE + LM（synth_common.pose_from_points と同じ手順、歪みなし）。戻り (R, t)。"""
    p = np.ascontiguousarray(pts, np.float64).reshape(-1, 1, 2)
    ok, r, t = cv2.solvePnP(obj, p, K, None, flags=cv2.SOLVEPNP_IPPE)
    r, t = cv2.solvePnPRefineLM(obj, p, K, None, r, t)
    return cv2.Rodrigues(r)[0], np.asarray(t, float).ravel()


def pose_diff(a, b):
    """姿勢 a = (R, t) の b に対するずれ: (回転 度, 並進 距離に対する %)。"""
    ang = np.degrees(np.arccos(np.clip((np.trace(a[0].T @ b[0]) - 1) / 2, -1, 1)))
    return float(ang), float(np.linalg.norm(a[1] - b[1]) / np.linalg.norm(b[1]) * 100)


def quad_obj():
    h = SIZE / 2
    return np.float64([[-h, -h, 0], [h, -h, 0], [h, h, 0], [-h, h, 0]])


def saddle_obj(mod):
    return np.c_[(np.asarray(mod, float) - st.M / 2.0) * (SIZE / st.M), np.zeros(len(mod))]


def match_order(c, gt):
    """c の巡回順（と向き）を、平均距離が最小になるよう gt に合わせる（ec.corner_max_err と同じ選び方）。"""
    best = None
    for x in (c, c[::-1]):
        for k in range(4):
            y = np.roll(x, k, 0)
            d = np.linalg.norm(y - gt, axis=1).mean()
            if best is None or d < best[0]:
                best = (d, y)
    return best[1]


def judge_one(method, dets, tid, sc, S, gt, ro, w, truth_pose, H=H0):
    """1 手法 1 枚の記録 [ok, wrong, far, 四隅の最大のずれ, total 回転, total 並進%, det 回転, det 並進%, phys 回転, phys 並進%]。"""
    c4 = ec.classify([(i, c) for i, c, _ in dets], tid, gt.mean(0), gt, S)
    best = None
    for i, c, ex in dets:
        if i == tid and np.linalg.norm(c.mean(0) - gt.mean(0)) < 0.3 * S:
            e = ec.corner_max_err(c, gt)
            if best is None or e < best[0]:
                best = (e, c, ex)
    K = sc["K"]
    if best is not None and method == "SaddleTag":
        sad, mod, det_obj = best[2]
        obj, pts = saddle_obj(mod), sad
        ideal = apparent(sc, w, static_px(sc, mod, st.M), ro, H)
    else:
        obj = quad_obj()
        pts = None if best is None else match_order(best[1], gt)
        ideal = gt
    ideal_pose = pose_from_points(obj, ideal, K)
    phys = pose_diff(ideal_pose, truth_pose)
    if best is None:
        return c4 + [None] * 4 + [round(phys[0], 4), round(phys[1], 4)]
    if method == "SaddleTag":
        r, tv = det_obj.pose(K, None, SIZE)
        det_pose = (cv2.Rodrigues(r)[0], np.asarray(tv, float).ravel())
    else:
        det_pose = pose_from_points(obj, pts, K)
    tot, dd = pose_diff(det_pose, truth_pose), pose_diff(det_pose, ideal_pose)
    return c4 + [round(v, 4) for v in (*tot, *dd, *phys)]


# ---------------------------------------------------------------- 1 場面
def make_scene(seed, size, tilt, i, W=W0, H=H0):
    r = np.random.default_rng(np.random.SeedSequence([seed, ISSUE, size, tilt, i]))
    sc = ec.scene(r, W, H, size, tilt)
    ids = {m: int(r.integers(0, ed.n_ids(m))) for m in METHODS}
    return sc, ids


def noise_seeds(size, tilt, blur, i):
    rn = np.random.default_rng(np.random.SeedSequence([NOISE_SEED, ISSUE, size, tilt, int(blur), i]))
    return {m: int(rn.integers(1, 2 ** 31 - 1)) for m in METHODS}


def run_scene(sc, ids, procs, seeds, sigma, april_off, W=W0, H=H0, keep=None):
    """1 場面の記録 {proc: {method: 記録}}。keep が dict なら u8 画像 keep[(proc, method)] も残す。"""
    rec = {p: {} for p in procs}
    truth = (sc["R"], sc["t"])
    for m in METHODS:
        mod = ed.modules_of(m, ids[m])
        for p in procs:
            img, gt, w = render_proc(mod, sc, p, W, H)
            u8 = noisy(img, sigma, seeds[m])
            if keep is not None:
                keep[(p, m)] = (u8, gt)
            rec[p][m] = judge_one(m, detect_full(m, u8, april_off), ids[m], sc, sc["S"], gt, ALL_PROCS[p][3], w, truth, H)
    return rec


def run_task(a):
    """a: dict(size, tilt, blur, chunk, n, seed, april_off, W, H)。size = 0 はタグなし。"""
    size, tilt, blur, chunk, n = a["size"], a["tilt"], a["blur"], a["chunk"], a["n"]
    seed, W, H = a["seed"], a["W"], a["H"]
    sigma = a.get("sigma", SIGMA)
    ed.detectors()
    t0 = time.time()
    imgs = []
    for i in range(chunk * n, (chunk + 1) * n):
        if size == 0:                                   # タグなし: 手法に依らず同じ画像。検出の個数を残す
            r = np.random.default_rng(np.random.SeedSequence([seed, ISSUE, 99, i]))
            sc = ec.scene(r, W, H, 80, 0)
            sd = int(np.random.default_rng(np.random.SeedSequence([NOISE_SEED, ISSUE, 99, i])).integers(1, 2 ** 31 - 1))
            rec = {}
            for p in FREE_PROCS:
                img, _, _ = render_proc(None, sc, p, W, H)
                u8 = noisy(img, sigma, sd)
                rec[p] = {m: len(ec.detect_corners(m, u8, a["april_off"])) for m in METHODS}
            imgs.append(rec)
            continue
        sc, ids = make_scene(seed, size, tilt, i, W, H)
        procs = list(BLUR_PROCS) if blur else list(PROCS)
        imgs.append(run_scene(sc, ids, procs, noise_seeds(size, tilt, blur, i), sigma, a["april_off"], W, H))
    return dict(size=size, tilt=tilt, blur=blur, chunk=chunk, n=n, seed=seed, april_off=a["april_off"], imgs=imgs,
                sec=round(time.time() - t0, 1))


# ---------------------------------------------------------------- 走らせる
def key_of(j):
    return (j["size"], j["tilt"], j["blur"], j["chunk"], j["n"], j["seed"])


def cells_of():
    c = [(s, t, 0) for s, t in itertools.product(SIZES, TILTS)]
    return c + [(s, t, 1) for s, t in BLUR_CELLS]


def tasks_of(n, nfree, chunk=CHUNK, seed=SEED_BASE, cells=None, april_off=(0.0, 0.0), W=W0, H=H0):
    cs = cells_of() + [(0, 0, 0)] if cells is None else list(cells)
    t = []
    for s, tl, bl in cs:
        total = nfree if s == 0 else n
        k = min(chunk, total)
        t += [dict(size=s, tilt=tl, blur=bl, chunk=c, n=k, seed=seed, april_off=april_off, W=W, H=H)
              for c in range(-(-total // k))]
    return t


def cmd_run(a):
    import os
    out = Path(a.out)
    root = Path(a.root) if a.root else Path("/nonexistent")      # --root なしなら排他は見ない
    lock, heavy = root / "SPEED_LOCK", root / "HEAVY" / a.tag
    done = set()
    if out.exists():
        done = {key_of(json.loads(line)) for line in open(out)}
    cells = [tuple(int(x) for x in c.split(",")) for c in a.cells] if a.cells else None
    tasks = [t for t in tasks_of(a.n, a.nfree, a.chunk, a.seed_base, cells) if key_of(t) not in done]
    print(f"{len(tasks)} tasks left", flush=True)
    if not tasks:
        return
    while lock.exists():
        print("SPEED_LOCK present, waiting", flush=True)
        time.sleep(60)
    if a.root:
        heavy.parent.mkdir(exist_ok=True)
        heavy.write_text(str(os.getpid()))
    t0 = time.time()
    import multiprocessing as mp
    try:
        april_off = ec.measure_april_off(seed=a.seed_base)
        print("april_off", april_off, flush=True)
        for t in tasks:
            t["april_off"] = april_off
        with mp.get_context("spawn").Pool(a.workers) as pool, open(out, "a") as f:
            it = iter(tasks)
            pending = []

            def feed():
                while len(pending) < a.workers and time.time() - t0 < a.budget and not lock.exists():
                    try:
                        t = next(it)
                    except StopIteration:
                        return
                    pending.append(pool.apply_async(run_task, (t,)))
            feed()
            while pending:
                time.sleep(0.5)
                for p in [p for p in pending if p.ready()]:
                    pending.remove(p)
                    r = p.get()
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                    print(r["size"], r["tilt"], r["blur"], r["chunk"], f"{r['sec']:.0f}s", flush=True)
                feed()
    finally:
        heavy.unlink(missing_ok=True)
    print(f"stopped after {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- 集計と判定
def load(path):
    return [json.loads(line) for line in open(path)]


def med(v):
    return float(np.median(v)) if len(v) else None


def p95(v):
    return float(np.percentile(v, 95)) if len(v) else None


def group_cells(rows):
    g = {}
    for r in sorted(rows, key=lambda r: (r["size"], r["tilt"], r["blur"], r["chunk"])):
        g.setdefault((r["size"], r["tilt"], r["blur"]), []).extend(r["imgs"])
    return g


EPS = ec.EPS
MIN_COMMON = 50
ROT_LIM, TR_LIM, SWAP_DEG, SWAP_PT = 1.0, 1.0, 20.0, 0.05


def cell_proc_stats(imgs, size, proc, method):
    """1 セル 1 処理 1 手法。共通集合 = 基準でも処理後でも正解だった画像。"""
    b = base_of(proc)
    pr = [(im[proc][method], im[b][method]) for im in imgs if proc in im]
    ok = [x for x, _ in pr if x[0]]
    both = [(x, y) for x, y in pr if x[0] and y[0]]
    l3 = sum((ec.is_big(x[3], size, "px") and not ec.is_big(y[3], size, "px")) or
             (ec.is_big(x[3], size, "rel") and not ec.is_big(y[3], size, "rel")) for x, y in both)
    swap = lambda v: float(np.mean([e > SWAP_DEG for e in v])) if len(v) else None      # noqa: E731
    return dict(n=len(pr), ok=len(ok), base_ok=sum(y[0] for _, y in pr), wrong=sum(x[1] for x, _ in pr),
                new_wrong=sum(1 for x, y in pr if x[1] and not y[1]), far=sum(x[2] for x, _ in pr),
                err_med=med([x[3] for x in ok]), err_p95=p95([x[3] for x in ok]), err_gt5=sum(x[3] > 5.0 for x in ok),
                common_n=len(both),
                common_err_med=med([x[3] for x, _ in both]), common_base_err_med=med([y[3] for _, y in both]),
                common_l3=l3, common_l3_frac=l3 / len(both) if both else None,
                rot_med=med([x[4] for x, _ in both]), base_rot_med=med([y[4] for _, y in both]),
                tr_med=med([x[5] for x, _ in both]), base_tr_med=med([y[5] for _, y in both]),
                det_rot_med=med([x[6] for x, _ in both]), det_tr_med=med([x[7] for x, _ in both]),
                phys_rot_med=med([x[8] for x, _ in both]), phys_tr_med=med([x[9] for x, _ in both]),
                swap_frac=swap([x[6] for x, _ in both]), base_swap_frac=swap([y[4] for _, y in both]))


def judge_cells(rows):
    """判定の規則（docstring）。戻り値: dict(cells=[…], w3=[…], free=[…])。SaddleTag の判定と、ArUco / AprilTag の数字。"""
    out = dict(cells=[], w3=[], free=[])
    for (size, tilt, blur), imgs in group_cells(rows).items():
        if size == 0:
            continue
        for p in (JUDGED_BLUR if blur else JUDGED):
            if p not in imgs[0]:
                continue
            s = cell_proc_stats(imgs, size, p, "SaddleTag")
            others = {m: cell_proc_stats(imgs, size, p, m) for m in METHODS[1:]}
            base_rate, rate = s["base_ok"] / s["n"], s["ok"] / s["n"]
            e = dict(size=size, tilt=tilt, blur=blur, proc=p, n=s["n"], base_rate=base_rate, rate=rate, st=s, others=others,
                     rules=[], skipped=base_rate < 0.8 - EPS)
            if s["new_wrong"]:
                out["w3"].append(dict(size=size, tilt=tilt, blur=blur, proc=p, new_wrong=s["new_wrong"], n=s["n"]))
            if not e["skipped"]:
                cn = s["common_n"]
                better = [o for o in others.values() if o["common_n"] >= MIN_COMMON]
                best_rate = max(o["ok"] / o["n"] for o in others.values())
                l1 = base_rate - rate >= 0.10 - EPS
                l2 = cn >= MIN_COMMON and s["common_err_med"] - s["common_base_err_med"] >= max(0.5, 0.01 * size) - EPS
                l3 = cn > 0 and s["common_l3_frac"] >= 0.02 - EPS
                l4_rot = cn >= MIN_COMMON and s["rot_med"] - s["base_rot_med"] >= ROT_LIM - EPS
                l4_tr = cn >= MIN_COMMON and s["tr_med"] - s["base_tr_med"] >= TR_LIM - EPS
                l5 = cn > 0 and s["swap_frac"] - s["base_swap_frac"] >= SWAP_PT - EPS
                r = e["rules"]
                if l1:
                    r.append("L1")
                if l2:
                    r.append("L2")
                if l3:
                    r.append("L3")
                if l4_rot or l4_tr:
                    r.append("L4")
                if l5:
                    r.append("L5")
                if l1 and rate <= best_rate - 0.10 + EPS:
                    r.append("W1")
                if (l2 and better and s["common_err_med"] > min(o["common_err_med"] for o in better)) or \
                        (l3 and better and s["common_l3_frac"] > min(o["common_l3_frac"] for o in better)):
                    r.append("W2")
                w6_rot = cn >= MIN_COMMON and s["det_rot_med"] - s["base_rot_med"] >= ROT_LIM - EPS and \
                    better and s["rot_med"] > min(o["rot_med"] for o in better)
                w6_tr = cn >= MIN_COMMON and s["det_tr_med"] - s["base_tr_med"] >= TR_LIM - EPS and \
                    better and s["tr_med"] > min(o["tr_med"] for o in better)
                if w6_rot or w6_tr:
                    r.append("W6")
                if l5 and better and s["swap_frac"] - min(o["swap_frac"] for o in better) >= SWAP_PT - EPS:
                    r.append("W7")
            out["cells"].append(e)
    for (size, tilt, blur), imgs in group_cells(rows).items():
        if size != 0:
            continue
        for p in FREE_PROCS:
            if p == "base" or p in REF_PROCS or p not in imgs[0]:
                continue
            for m in METHODS:
                new = sum(1 for im in imgs if im["base"][m] == 0 and im[p][m] >= 1)
                out["free"].append(dict(proc=p, method=m, n=len(imgs), base_images=sum(im["base"][m] >= 1 for im in imgs),
                                        images=sum(im[p][m] >= 1 for im in imgs), dets=sum(im[p][m] for im in imgs), new=new,
                                        rule=("W4" if new >= 2 else "limit" if new == 1 else None) if m == "SaddleTag" else None))
    return out


def hit_keys(j):
    """判定に当たったセル×処理×規則の集合（追試との突き合わせ用）"""
    k = {(e["size"], e["tilt"], e["blur"], e["proc"], r) for e in j["cells"] for r in set(e["rules"])}
    k |= {(0, 0, 0, f["proc"], f["rule"]) for f in j["free"] if f["rule"] and f["method"] == "SaddleTag"}
    k |= {(w["size"], w["tilt"], w["blur"], w["proc"], "W3") for w in j["w3"]}
    return k


def summary_of(rows):
    """処理 × 手法の集計（タグあり、ブレなしの 12 セルの合計と、ブレありの 2 セルの合計）と、向き・D・大きさごとの SaddleTag。"""
    g = group_cells(rows)
    out = {}
    for blur in (0, 1):
        for p in (BLUR_PROCS if blur else PROCS):
            for m in METHODS:
                recs = [(im[p][m], im[base_of(p)][m]) for (size, _, bl), ims in g.items() if size > 0 and bl == blur for im in ims if p in im]
                if not recs:
                    continue
                ok = [x for x, _ in recs if x[0]]
                both = [(x, y) for x, y in recs if x[0] and y[0]]
                out.setdefault(p, {})[m] = dict(
                    n=len(recs), ok=len(ok), wrong=sum(x[1] for x, _ in recs), far=sum(x[2] for x, _ in recs),
                    err_med=med([x[3] for x in ok]), err_p95=p95([x[3] for x in ok]), err_gt5=sum(x[3] > 5.0 for x in ok),
                    common_n=len(both), rot_med=med([x[4] for x, _ in both]), tr_med=med([x[5] for x, _ in both]),
                    det_rot_med=med([x[6] for x, _ in both]), det_tr_med=med([x[7] for x, _ in both]),
                    phys_rot_med=med([x[8] for x, _ in both]), phys_tr_med=med([x[9] for x, _ in both]),
                    swap_frac=float(np.mean([x[6] > SWAP_DEG for x, _ in both])) if both else None)
    return out


def by_size(rows):
    """処理 × 手法 × 大きさ（傾きをまとめる）。ブレなしだけ。検出率は全画像、姿勢は基準でも処理後でも検出できた共通集合だけ
    （total・phys・det とも同じ画像）。"""
    g = group_cells(rows)
    out = {}
    for p in PROCS:
        for size in SIZES:
            for m in METHODS:
                recs = [(im[p][m], im["base"][m]) for (s, _, bl), ims in g.items() if s == size and bl == 0 for im in ims]
                ok = [x for x, _ in recs if x[0]]
                both = [x for x, y in recs if x[0] and y[0]]
                out.setdefault(p, {}).setdefault(str(size), {})[m] = dict(
                    n=len(recs), ok=len(ok), common_n=len(both), err_med=med([x[3] for x in ok]),
                    rot_med=med([x[4] for x in both]), tr_med=med([x[5] for x in both]),
                    det_rot_med=med([x[6] for x in both]), det_tr_med=med([x[7] for x in both]),
                    phys_rot_med=med([x[8] for x in both]), phys_tr_med=med([x[9] for x in both]))
    return out


def by_tilt(rows):
    """処理 × 手法 × 傾き（大きさをまとめる）。ブレなしだけ。共通集合の total 回転の中央値・p90・20 度超の割合、
    det 回転の 20 度超の割合（L5 が見る量）、phys 回転の中央値。"""
    g = group_cells(rows)
    out = {}
    for p in PROCS:
        for tilt in TILTS:
            for m in METHODS:
                both = [im[p][m] for (s, t, bl), ims in g.items() if s > 0 and t == tilt and bl == 0 for im in ims
                        if im[p][m][0] and im["base"][m][0]]
                tot, det, ph = [x[4] for x in both], [x[6] for x in both], [x[8] for x in both]
                out.setdefault(p, {}).setdefault(str(tilt), {})[m] = dict(
                    common_n=len(both), rot_med=med(tot), rot_p90=float(np.percentile(tot, 90)) if tot else None,
                    rot_gt20=float(np.mean([e > SWAP_DEG for e in tot])) if tot else None,
                    det_gt20=float(np.mean([e > SWAP_DEG for e in det])) if det else None, phys_rot_med=med(ph))
    return out


def model_dict(offs=None):
    return dict(sizes=list(SIZES), tilts=list(TILTS), blur_cells=[list(c) for c in BLUR_CELLS], sigma=SIGMA, expo=EXPO,
                dirs=DIRS, real_d=list(REAL_D), ref_d=REF_D, procs={k: list(v) for k, v in ALL_PROCS.items()},
                free_procs=list(FREE_PROCS), ref_procs=list(REF_PROCS), judged=JUDGED, judged_blur=JUDGED_BLUR,
                seed_base=SEED_BASE, noise_seed=NOISE_SEED, res=[W0, H0], focal=920.0, base_sigma=ed.BASE_SIGMA, chunk=CHUNK,
                thresholds=dict(rot_deg=ROT_LIM, trans_pct=TR_LIM, swap_deg=SWAP_DEG, swap_points=SWAP_PT, min_common=MIN_COMMON),
                april_off=list(offs)[0] if offs else None)


def cmd_table(a):
    rows = load(a.cur)
    offs = {tuple(r["april_off"]) for r in rows}
    assert len(offs) == 1, offs
    j = judge_cells(rows)
    s = summary_of(rows)
    ncell = len({(r["size"], r["tilt"], r["blur"]) for r in rows if r["size"] > 0})
    f = lambda v: "-" if v is None else f"{v:.2f}"      # noqa: E731
    print(f"セル {ncell}、塊 {len(rows)}、AprilTag の画素中心のずれ {list(offs)[0]}")
    for m in METHODS:
        print(f"\n{m}（12 セル、ブレなしは 基準=base、ブレありは基準=gs_blur）\n"
              "処理 | 画像 | 検出 % | 別 ID | 遠方 | ずれ中央 | p95 | >5px | 共通n | total 回転 | total 並進% | det 回転 | phys 回転 | phys 並進% | 取り違え%")
        for p, v in s.items():
            e = v.get(m)
            if e:
                print(f"{p} | {e['n']} | {100 * e['ok'] / e['n']:.1f} | {e['wrong']} | {e['far']} | {f(e['err_med'])} | {f(e['err_p95'])} | "
                      f"{e['err_gt5']} | {e['common_n']} | {f(e['rot_med'])} | {f(e['tr_med'])} | {f(e['det_rot_med'])} | "
                      f"{f(e['phys_rot_med'])} | {f(e['phys_tr_med'])} | {f(None if e['swap_frac'] is None else 100 * e['swap_frac'])}")
    hits = hit_keys(j)
    rep = hit_keys(judge_cells(load(a.rep))) if a.rep else None
    print(f"\n判定: 判定したセル×処理 {len(j['cells'])}、基準 80% 未満で見送り {sum(e['skipped'] for e in j['cells'])}")
    for k in sorted(hits, key=str):
        print("当たり", k, "" if rep is None else ("追試でも当たり" if k in rep else "追試では当たらず"))
    if not hits:
        print("当たったセルなし")
    if a.write:
        from env_info import env_info
        RESULTS.mkdir(exist_ok=True)
        jp = RESULTS / "rolling_shutter.json"
        json.dump(dict(env=env_info(), model=model_dict(offs), summary=s, by_size=by_size(rows), by_tilt=by_tilt(rows), judgement=j,
                       hits=sorted(map(list, hits), key=str), replication=None if rep is None else sorted(map(list, hits & rep), key=str)),
                  open(jp, "w"), indent=1, ensure_ascii=False)
        print("wrote", jp)


# ---------------------------------------------------------------- 図
def _axes(pose, K, L):
    """姿勢 (R, t) のタグ座標の原点・x 軸・y 軸・z 軸（法線）の先端の画素位置 4 点。"""
    X = np.float64([[0, 0, 0], [L, 0, 0], [0, L, 0], [0, 0, 3 * L]])      # 法線 (z) は傾きが見えるよう 3 倍の長さ
    P = (K @ (pose[0] @ X.T + pose[1].reshape(3, 1))).T
    return P[:, :2] / P[:, 2:3]


def _crop(u8, gt, dets, S, axes=()):
    c = gt.mean(0)
    h = int(S * 1.0)
    x0, y0 = int(round(c[0] - h)), int(round(c[1] - h))
    pad = h + 2
    big = cv2.copyMakeBorder(u8, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    tile = big[y0 + pad:y0 + pad + 2 * h, x0 + pad:x0 + pad + 2 * h]
    z = max(1, int(360 / (2 * h)))
    tile = cv2.cvtColor(cv2.resize(tile, None, fx=z, fy=z, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)

    def draw(q, col):
        q = ((np.asarray(q) - [x0, y0]) + 0.5) * z
        cv2.polylines(tile, [np.round(q).astype(np.int32).reshape(-1, 1, 2)], True, col, 1, cv2.LINE_AA)
    draw(gt, (0, 200, 0))
    for _, cc in dets:
        draw(cc, (0, 0, 255))
    for pts, col in axes:                       # 姿勢の軸（x と y は細く、z = 法線は太く）。原点はタグ中心
        q = np.round(((pts - [x0, y0]) + 0.5) * z).astype(int)
        for k, th in ((1, 1), (2, 1), (3, 3)):
            cv2.line(tile, tuple(q[0]), tuple(q[k]), col, th, cv2.LINE_AA)
    return tile


def cmd_figure(a):
    if a.pylib:                                  # matplotlib がプロジェクトの環境にないとき、別の場所に入れたものを使う
        sys.path.insert(0, a.pylib)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Hiragino Sans", "sans-serif"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load(a.cur)
    offs = rows[0]["april_off"]
    j = judge_cells(rows)
    g = group_cells(rows)
    # ---- 図 1: 成功 3 + 失敗 3
    cases = []
    for label, sizes in (("小", (32, 48)), ("中", (80,)), ("大", (160,))):
        pick = None
        for size in sizes:
            for tilt in TILTS:
                es = [e for e in j["cells"] if e["size"] == size and e["tilt"] == tilt and not e["blur"] and e["proc"].endswith(" 72")
                      and e["proc"] != "diag 72" and not e["skipped"] and e["rate"] >= 0.8]
                if es and pick is None:
                    e = max(es, key=lambda e: e["st"]["phys_rot_med"] or 0)
                    pick = (size, tilt, e["proc"])
            if pick:
                break
        if pick is None:
            continue
        size, tilt, proc = pick
        imgs = g[(size, tilt, 0)]
        errs = [(im[proc]["SaddleTag"][3], i) for i, im in enumerate(imgs) if im[proc]["SaddleTag"][0]]
        m_ = float(np.median([e for e, _ in errs]))
        i = min(errs, key=lambda x: (abs(x[0] - m_), x[1]))[1]
        cases.append((size, tilt, proc, i, f"成功（{label}）"))
    hits = [e for e in j["cells"] if e["rules"] and e["proc"] not in REF_PROCS]
    ref = False
    if not hits:
        hits = [e for e in j["cells"] if e["proc"] in REF_PROCS]
        ref = True
    fails = []
    if hits:
        def strength(e):
            return (ALL_PROCS[e["proc"]][0], e["size"], e["tilt"], e["proc"])
        for e in sorted(hits, key=strength):
            imgs = g[(e["size"], e["tilt"], e["blur"])]
            for i, im in enumerate(imgs):
                r = im[e["proc"]]["SaddleTag"]
                if not r[0] or ec.is_big(r[3], e["size"], "px") or (r[6] is not None and r[6] > SWAP_DEG):
                    kind = "未検出" if not r[0] else "四隅の大外れ" if ec.is_big(r[3], e["size"], "px") else "姿勢の取り違え"
                    fails.append((e["size"], e["tilt"], e["proc"], i, f"失敗（{kind}）" + ("（参考）" if ref else "")))
                if len(fails) >= 3:
                    break
            if len(fails) >= 3:
                break
    cases += fails
    tiles = []
    for size, tilt, proc, i, label in cases:
        sc, ids = make_scene(a.seed, size, tilt, i)
        keep = {}
        sd = noise_seeds(size, tilt, ALL_PROCS[proc][2], i)
        rec = run_scene(sc, ids, [base_of(proc), proc], sd, SIGMA, offs, keep=keep)
        u0, gt0 = keep[(base_of(proc), "SaddleTag")]
        u1, gt = keep[(proc, "SaddleTag")]
        full = detect_full("SaddleTag", u1)
        dets = [(i_, c) for i_, c, _ in full]
        truth = (sc["R"], sc["t"])
        axes, extra = [(_axes(truth, sc["K"], 0.5 * SIZE), (0, 200, 0))], ""
        cand = [d for d in full if d[0] == ids["SaddleTag"] and np.linalg.norm(d[1].mean(0) - gt.mean(0)) < 0.3 * size]
        if cand:
            r_d, t_d = cand[0][2][2].pose(sc["K"], None, SIZE)
            dp = (cv2.Rodrigues(r_d)[0], np.asarray(t_d, float).ravel())
            axes.append((_axes(dp, sc["K"], 0.5 * SIZE), (0, 0, 255)))
            r_ = rec[proc]["SaddleTag"]
            extra = f"\n正解とのずれ {r_[4]:.1f} 度、理想の姿勢とのずれ {r_[6]:.1f} 度"
        both = np.hstack([_crop(u0, gt0, [(i_, c) for i_, c, _ in detect_full("SaddleTag", u0)], size),
                          _crop(u1, gt, dets, size, axes)])
        label = label.replace("成功（", "四隅は正しい（").replace("失敗（姿勢の取り違え）", "検出器が姿勢を取り違えた")
        tiles.append((both, f"{label}\n一辺 {size} px、傾き {tilt} 度、{proc}、画像 {i}{extra}"))
    if tiles:
        fig, axs = plt.subplots(2, 3, figsize=(15, 8))
        for ax in axs.ravel():
            ax.axis("off")
        for ax, (t, title) in zip(axs.ravel(), tiles):
            ax.imshow(cv2.cvtColor(t, cv2.COLOR_BGR2RGB))
            ax.set_title(title, fontsize=9)
        if len(fails) == 0:
            fig.text(0.5, 0.02, "失敗例なし（判定に当たった条件で失敗した画像がない）", ha="center")
        fig.suptitle("各枠の左: 基準、右: 処理後。緑: 正解の四隅（写っている位置）、赤: SaddleTag の検出。右の枠の線は姿勢の軸（太線 = 法線。長さは 3 倍）で、緑が正解の姿勢、赤が検出から求めた姿勢。\n理想の姿勢 = 同じ点の、写っている正しい位置から求めた姿勢（これとのずれが検出器の分）", fontsize=11)
        fig.tight_layout(rect=[0, 0.03, 1, 0.96], h_pad=5)
        fig.savefig(out / "fig1_examples.png", dpi=90)
        plt.close(fig)
    print("cases", cases)
    # ---- 図 2: グラフ（向きごとの列、12 セルを合計）
    s = summary_of(rows)
    xs = [0] + list(REAL_D) + [REF_D]
    fig, axs = plt.subplots(5, 3, figsize=(13, 15), sharex=True)
    cols = {"SaddleTag": "tab:red", "ArUco": "tab:blue", "AprilTag": "tab:green"}
    for c, kind in enumerate(("h", "down", "up")):
        names = ["base"] + [f"{kind} {d}" for d in REAL_D] + [f"{kind} {REF_D}"] if kind != "up" else ["base"] + [f"up {d}" for d in REAL_D]
        x = xs[:len(names)]
        for r, (key, tit) in enumerate((("rate", "検出率 %"), ("err_med", "四隅のずれの中央値 px"), ("rot_med", "total 回転の中央値 度"),
                                        ("tr_med", "total 並進の中央値 %"), ("phys_rot_med", "phys 回転の中央値 度"))):
            ax = axs[r, c]
            for m in METHODS:
                y = []
                for nm in names:
                    e = s[nm][m]
                    y.append(100 * e["ok"] / e["n"] if key == "rate" else e[key])
                ax.plot(x, y, "o-", color=cols[m], label="AprilTag 3" if m == "AprilTag" else m)
            ax.axvline(108, color="gray", ls=":")
            ax.set_title(f"{tit}（{kind}）", fontsize=9)
            ax.grid(alpha=.3)
            if r == 4:
                ax.set_xlabel("D（読み出し 1 回に動く px）。点線の右は参考値")
    h_, l_ = axs[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper right", ncol=3, fontsize=10, frameon=False)
    fig.suptitle("12 セル（大きさ 4 × 傾き 3）の合計。回転・並進は両方が検出できた画像だけ。\nphys は、同じ点を写っている正しい位置に置いて求めた姿勢のずれ（物理的な分）。\nArUco と AprilTag 3 はどちらも四隅を使うので、1 枚ごとの phys は同じ。SaddleTag は鞍点を使う", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out / "fig2_curves.png", dpi=80)
    plt.close(fig)
    # ---- 図 3: 傾きごとの姿勢のずれ（SaddleTag、h 方向、基準でも検出できた画像だけ）
    bt = by_tilt(rows)
    names = ["base"] + [f"h {d}" for d in REAL_D]
    shade = {0: "#08306b", 45: "#2171b5", 60: "#6baed6"}         # 傾きは順序のある量: 1 色相の濃淡
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True)
    for ax, key, tit in zip(axs, ("rot_med", "rot_p90"), ("回転のずれの中央値（度）", "回転のずれの p90（度）")):
        for tilt in TILTS:
            y = [bt[nm][str(tilt)]["SaddleTag"][key] for nm in names]
            ax.plot([0] + list(REAL_D), y, "o-", color=shade[tilt], lw=2)
            ax.annotate(f"傾き {tilt}°", (REAL_D[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center", color=shade[tilt], fontsize=10)
        ax.set_title(tit, fontsize=11)
        ax.set_xlabel("D（読み出し 1 回に動く px）。向きは h")
        ax.set_xlim(-3, 90)
        ax.grid(alpha=.3)
    fig.suptitle("SaddleTag の姿勢のずれ（正面を向いたタグ = 傾き 0° が最も大きい。大きさ 4 つをまとめた、基準でも検出できた画像）", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out / "fig3_tilt.png", dpi=90)
    plt.close(fig)
    print("wrote figures in", out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--n", type=int, default=N_DEFAULT, help="1 セルの枚数")
    r.add_argument("--nfree", type=int, default=NFREE_DEFAULT, help="タグなしの枚数")
    r.add_argument("--chunk", type=int, default=CHUNK, help="再開の単位（枚）")
    r.add_argument("--workers", type=int, default=3)
    r.add_argument("--budget", type=float, default=55)
    r.add_argument("--seed-base", type=int, default=SEED_BASE, help="場面の seed（追試は 4321）")
    r.add_argument("--cells", nargs="*", default=None, help="size,tilt,blur の列（追試で同じセルだけ測る）")
    r.add_argument("--root", default="", help="SPEED_LOCK と HEAVY/ のある所（他の重い処理と排他にするとき）")
    r.add_argument("--tag", default="184")
    t = sub.add_parser("table")
    t.add_argument("cur")
    t.add_argument("--rep", default="", help="追試の JSONL（当たりが再現したか）")
    t.add_argument("--write", action="store_true", help="benchmarks/results/rolling_shutter.json に書く")
    f = sub.add_parser("figure")
    f.add_argument("cur")
    f.add_argument("--out", required=True)
    f.add_argument("--seed", type=int, default=SEED_BASE)
    f.add_argument("--pylib", default="", help="matplotlib の入った場所（プロジェクトの環境にないとき）")
    a = ap.parse_args()
    if a.cmd == "run":
        a.budget = min(a.budget, 580)
    {"run": cmd_run, "table": cmd_table, "figure": cmd_figure}[a.cmd](a)


if __name__ == "__main__":
    main()
