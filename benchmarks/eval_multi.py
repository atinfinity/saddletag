"""近いタグと遠い小さいタグが一緒に写る画像・動画の評価 (#195)。

静止画: 小さいタグ (16〜32 px) と、近い 100 px のタグ (外側の余白 10 px ずつ込みで 120 px の正方形) を同じ画像に置く。
  配置 far (近いタグ 1 枚を遠い隅) / adj (小さいタグの横、間は小さいタグの一辺) / three (近いタグ 3 枚)、背景 無地と雑然。
  同じ画像で、SaddleTag の見直しなし (d。`strong_blur`・`backlight`・`far_tags` を False、#212 より前の既定と同じ)、`far_tags=True` (o)、「1 枚の画像」(1: 近いタグを除いて見直しなしで読む)、ArUco (ar)、AprilTag 3 (ap)。
  ArUco と AprilTag の画像は、同じ配置と姿勢で、それぞれのタグ (近いタグも同じ方式) を描く。設定は eval_defocus.detectors() と同じ。
陰性: 小さい ArUco / 小さい AprilTag / なし + 近い SaddleTag、雑然、far の配置。
動画: 720p、60 フレーム、近いタグと遠い小さいタグが動く (左右の半分に分けて、跳ね返りながら動く)。
  `Tracker()` (far_tags 既定) と `Tracker(far_tags=False)` を同じフレームで比べる。
変更前との一致: `--ref-src 別の木の src` で、その木の既定の `detect` (動画は、`far_tags` のある木なら `Tracker(far_tags=False)`、
  ない木なら `Tracker()`) の出力 (ID、四隅の配列、順番) のハッシュを同じ画像で取り (子プロセス、PYTHONPATH だけ差し替え)、
  `table` が突き合わせる。
変更前の `far_tags=True` (#199): その木が `far_tags` を持つときは、同じ画像で `detect(far_tags=True)` の採点、検出ごとのハッシュ、
  陰性の余分、動画は `Tracker()` (far_tags 既定) の集計も取る。`table` は、オン (この木の `far_tags=True`) との差 (失った / 回復、
  変更前の検出が ID・四隅の配列ごとオンに残るか、陰性、Tracker の動画) を出し、#199 の基準 1〜6 と 8 を判定する (基準 7 は別の道具)。
`table --crit 201` は、同じ比較で #201 の基準 1〜6 と 8 (効き目と動画の下限が違い、変更前の検出は同じ順で先頭に残ること) も判定し、
  結果の JSON の鍵は crit201 (既定は #199 だけの crit199)。基準 6 の室内写真は photo201.py、基準 7 は speed201.py。

  PYTHONPATH=SRC OMP_NUM_THREADS=1 python benchmarks/eval_multi.py run   --out DIR [--cond 720_0_sharp ...] [--seeds 777 778]
        [--what static video] [--layouts far adj three] [--sizes 16 20 24 28 32] [--n 75] [--nvideo 10] [--workers 3]
        [--budget 55] [--root DIR_OF_SPEED_LOCK] [--tag far-eval] [--ref-src OTHER_SRC] [--only-ref]
  python benchmarks/eval_multi.py table DIR [--seeds 777 778] [--write-json OUT.json] [--crit 199 201]
  python benchmarks/eval_multi.py dump  --dir IMGDIR [--cond 720_0_sharp] [--seed 777] [--size 16] [--idx 0 1]

`run` は何度でも再開できる (DIR の JSONL に終わった塊を足していく。--budget 秒を過ぎたら新しい塊を始めない)。
--root に SPEED_LOCK と HEAVY/ のある場所を渡すと、SPEED_LOCK がある間は待ち、動いている間は HEAVY/<tag> を置く。
1 塊 = 1 (種, 条件, サイズ) の 25 枚 (静止画。配置 × 背景 × 方式と陰性を全部) か、2 本の動画 (背景 2 × 画質 3)。
画像の作り方 (場面の乱数) は条件の画質によらず同じなので、鮮明 / ぼけ / ノイズは対応のある比較になる。
"""
import argparse
import hashlib
import json
import os
import subprocess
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
import eval_camera_still as ec  # noqa: E402  (scene / classify / detect_corners / to_u8)
import eval_defocus as ed  # noqa: E402  (render / modules_of / detectors / n_ids)

W0, H0 = 1280, 720
RES = {720: (1280, 720), 1080: (1920, 1080)}
SIZES = (16, 20, 24, 28, 32)                       # 小さいタグの一辺 [px]
SEEDS = (777, 778)                                 # 調整用の種。確認用の種は決めた回数だけ別に走らせる
N_PER = 75                                         # 1 (種, 条件, サイズ) の枚数
CHUNK = 25
QUAL = {"sharp": (0.0, 2.0), "blur": (1.0, 2.0), "noise": (0.0, 8.0)}     # 追加のガウスぼけ px、ノイズ σ (基本ぼけ 0.7 px は常に入る)
CONDS = {                                          # 名前 -> (解像度, 傾き, 画質)
    "720_0_sharp": (720, 0, "sharp"), "720_45_sharp": (720, 45, "sharp"), "720_60_sharp": (720, 60, "sharp"),
    "720_0_blur": (720, 0, "blur"), "720_0_noise": (720, 0, "noise"),
    "1080_0_sharp": (1080, 0, "sharp"), "1080_45_blur": (1080, 45, "blur"),
}
LAYOUTS = ("far", "adj", "three")
BGS = ("plain", "busy")
METHODS = ec.METHODS                               # SaddleTag, ArUco, AprilTag
NEG_KINDS = ("ArUco", "AprilTag", "none")
M = st.M
TAG, MARGIN = 100, 10                              # 近いタグの一辺と、外側の余白 [px]
PW = TAG + 2 * MARGIN                              # 近いタグの正方形の一辺 [px]
EDGE = 20                                          # 近いタグと画像の端の間 [px]
NEAR_R, NEAR_OK = 60.0, 30.0                       # 近いタグの中心から、この距離以内の検出は近いタグの検出 / 読めた判定
EPS = 1e-9
KEEP_TOL = 0.01                       # 参考: 変更前の検出が同じ ID で、四隅がこの px 以内で残るか (判定は配列の完全一致)
SHORT = {"SaddleTag": "sd", "ArUco": "ar", "AprilTag": "ap"}
# 動画
VQUALS = ("sharp", "blur", "noise")
NFRAMES = 60
VSPEED = (1.5, 3.0)                                # 小さいタグ、近いタグの速さ [px/フレーム]
FULL_MAX = 1.10                       # 基準 7: Tracker の全画面検出の回数は far_tags=False のこの倍まで
VGAP = 60                                          # 左右の半分の間の空き [px] (半分ずつに分けるので、タグどうしは重ならない)
NVIDEO, VCHUNK = 20, 2


# ---------------------------------------------------------------- 画像
def scene(seed, res, size, tilt, i):
    """位置・姿勢・背景・ID。画質によらない。真値の四隅は ec.scene (render と同じ式)。"""
    W, H = RES[res]
    r = np.random.default_rng(np.random.SeedSequence([seed, 1, res, size, tilt, i]))
    sc = ec.scene(r, W, H, size, tilt)
    sc["ids"] = {m: int(r.integers(0, ed.n_ids(m))) for m in METHODS}
    return sc


def noise(seed, res, size, tilt, i):
    W, H = RES[res]
    r = np.random.default_rng(np.random.SeedSequence([seed, 2, res, size, tilt, i]))
    cv2.setRNGSeed(int(r.integers(1, 2 ** 31 - 1)))
    n = np.empty((H, W), np.float32)
    cv2.randn(n, 0, 1.0)
    return n


def small_img(sc, n, method, bg, q):
    """小さいタグだけの画像。bg: busy は場面の背景、plain は一様 120。"""
    e, s = QUAL[q]
    b = sc["bg"] if bg == "busy" else np.full_like(sc["bg"], 120)
    img = ed.render(ed.modules_of(method, sc["ids"][method]), sc["S"], sc["K"], sc["R"], sc["t"], b, ("gauss", e))
    return ec.to_u8(img + s * n)


def patch(modules, e):
    """近いタグ: 一辺 TAG px (モジュールは最近傍で拡大。SaddleTag は 10 px / モジュールちょうど)、外側に余白 MARGIN px、
    基本ぼけ 0.7 px と画質の追加のぼけ e px (描画と同じ明暗 40〜210)。背景は ed.render と同じでぼかさない。ArUco / AprilTag (8 モジュール) も同じ 100 px。"""
    m = cv2.resize(modules.astype(np.float32), (TAG, TAG), interpolation=cv2.INTER_NEAREST)
    m = np.pad(m, MARGIN, constant_values=1)
    return cv2.GaussianBlur(m * 170 + 40, (0, 0), float(np.hypot(ed.BASE_SIGMA, e)))


def layout_pos(layout, sc, W, H):
    """近いタグの置き場所 [(j, x, y)]。j は ID を決める番号。far: 小さいタグと反対側の隅。three: 小さいタグのいる隅以外の 3 隅。
    adj: 小さいタグの四隅の bbox の右 (入らなければ左) に、正方形との間が小さいタグの一辺になるように (縦は中心をそろえる)。"""
    cx, cy = sc["center"]
    gt, size = sc["corners"], sc["S"]
    if layout == "far":
        return [(0, EDGE if cx > W / 2 else W - EDGE - PW, EDGE if cy > H / 2 else H - EDGE - PW)]
    if layout == "three":
        pos = []
        for j, (lx, ly) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
            if lx == (cx > W / 2) and ly == (cy > H / 2):
                continue
            pos.append((j, EDGE if lx == 0 else W - EDGE - PW, EDGE if ly == 0 else H - EDGE - PW))
        return pos
    x0, x1 = gt[:, 0].min(), gt[:, 0].max()
    x = int(round(x1 + size)) if x1 + size + PW + 5 <= W else int(round(x0 - size - PW))
    y = int(min(max(round(cy - PW / 2), 0), H - PW))
    assert 0 <= x <= W - PW, (x, W)
    return [(0, x, y)]


def with_near(a1, n, q, method, sc, pos):
    """小さいタグだけの画像に、近いタグ (その方式のタグ) を貼る。戻り値: (画像, [(ID, 中心)])"""
    e, s = QUAL[q]
    a2, bcs = a1.copy(), []
    for j, x, y in pos:
        bid = (sc["ids"][method] + 37 + j) % ed.n_ids(method)
        p = patch(ed.modules_of(method, bid), e)
        a2[y:y + PW, x:x + PW] = ec.to_u8(p + s * n[y:y + PW, x:x + PW])
        bcs.append((bid, np.array([x + PW / 2 - .5, y + PW / 2 - .5])))
    return a2, bcs


def rect_gap(a, b):
    """長方形 (x0, y0, x1, y1) どうしの間 [px] (重なるときは負)。"""
    dx = max(a[0] - b[2], b[0] - a[2])
    dy = max(a[1] - b[3], b[1] - a[3])
    if dx <= 0 and dy <= 0:
        return float(max(dx, dy))
    return float(np.hypot(max(dx, 0), max(dy, 0)))


def geometry(sc, pos, W, H):
    """[小さいタグ (余白込み) が画面の中, 近いタグの正方形が画面の中, 近いタグどうしが重ならない,
        小さいタグ (余白込み) と近いタグの正方形が重ならない, 小さいタグの四隅の bbox と最も近い正方形の間 px]"""
    q = sc["corners"]
    quiet = ed.QUIET * sc["S"] / M
    box = (q[:, 0].min() - quiet, q[:, 1].min() - quiet, q[:, 0].max() + quiet, q[:, 1].max() + quiet)
    tight = (q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max())
    rects = [(x, y, x + PW, y + PW) for _, x, y in pos]
    inside_s = box[0] >= 0 and box[1] >= 0 and box[2] <= W and box[3] <= H
    inside_n = all(r[0] >= 0 and r[1] >= 0 and r[2] <= W and r[3] <= H for r in rects)
    sep_n = all(not (a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]) for i, a in enumerate(rects) for b in rects[:i])
    sep_s = all(not (box[0] < r[2] and r[0] < box[2] and box[1] < r[3] and r[1] < box[3]) for r in rects)
    gap = min(rect_gap(tight, r) for r in rects)
    return [int(inside_s), int(inside_n), int(sep_n), int(sep_s), round(float(gap), 1)]


def digest(ds):
    """検出の列 (ID、四隅の配列 float64、順番) のハッシュ。"""
    h = hashlib.sha1()
    for d in ds:
        h.update(np.int64(d.id).tobytes())
        h.update(np.ascontiguousarray(d.corners, np.float64).tobytes())
    return h.hexdigest()[:16] + f".{len(ds)}"


def det_keys(ds):
    """検出ごとのハッシュ (ID、四隅の配列 float64)。別プロセスの結果と、同じ検出が残っているかを突き合わせる。"""
    return [hashlib.sha1(np.int64(d.id).tobytes() + np.ascontiguousarray(d.corners, np.float64).tobytes()).hexdigest()[:12] for d in ds]


def det_pts(ds):
    """検出ごとの (ID、四隅)。ハッシュが違うとき、四隅がどれだけ違うかを見る (許容 KEEP_TOL)。"""
    return [[int(d.id), np.asarray(d.corners, np.float64).tolist()] for d in ds]


def loose_missing(ref_pts, on_pts):
    """変更前の検出のうち、同じ ID で四隅の差が KEEP_TOL px 以内の検出がオンにないものの数。"""
    return sum(1 for i, c in ref_pts if not any(j == i and np.abs(np.array(c) - np.array(d)).max() <= KEEP_TOL for j, d in on_pts))


def has_far():
    import inspect
    return "far_tags" in inspect.signature(st.detect).parameters and "far_tags" in inspect.signature(st.Tracker).parameters


def to_dets(ds):
    return [(int(d.id), np.asarray(d.corners, float)) for d in ds]


def score(dets, tid, sc, size, bcs):
    """dets: [(id, 4x2)]。戻り値 [小さいタグ ok, 別 ID, それ以外の検出, 近いタグがすべてちょうど 1 回ずつ読めた, 近いタグの周りの検出数が枚数と違う]。
    近いタグの周り (中心から 60 px 以内) の検出は、小さいタグの採点から外す。"""
    nearby = [(i, c) for i, c in dets if any(np.linalg.norm(c.mean(0) - bc) <= NEAR_R for _, bc in bcs)]
    far = [(i, c) for i, c in dets if not any(np.linalg.norm(c.mean(0) - bc) <= NEAR_R for _, bc in bcs)]
    sm = ec.classify(far, tid, sc["center"], sc["corners"], size)
    good = all(sum(1 for i, c in nearby if i == big and np.linalg.norm(c.mean(0) - bc) < NEAR_OK) == 1 for big, bc in bcs)
    return [sm[0], int(sm[1]), sm[2], int(good), int(len(nearby) != len(bcs))]


def kept(ds_def, ds_on):
    """既定が返した検出がオンでも同じ ID・同じ四隅 (配列の完全一致) で返るか / 先頭にそのままの順で残るか。"""
    same = [any(u.id == v.id and np.array_equal(u.corners, v.corners) for v in ds_on) for u in ds_def]
    pre = len(ds_on) >= len(ds_def) and all(u.id == v.id and np.array_equal(u.corners, v.corners) for u, v in zip(ds_def, ds_on))
    return [int(all(same)), int(pre)]


def far_on(img):
    return st.detect(img, **{**plain_kw(), "far_tags": True})


def plain_kw():
    """見直しなしの引数 (#212 より前の既定と同じ)。変更前の木にない引数は渡さない。"""
    import inspect
    have = inspect.signature(st.detect).parameters
    return {k: False for k in ("strong_blur", "backlight", "far_tags") if k in have}


def extras(ds, bcs):
    """近いタグの正しい読み (同じ ID で中心が 30 px 未満) 以外の検出の数 (陰性の余分な検出)。"""
    ok = lambda d: any(d.id == big and np.linalg.norm(d.corners.mean(0) - bc) < NEAR_OK for big, bc in bcs)  # noqa: E731
    return sum(1 for d in ds if not ok(d))


# ---------------------------------------------------------------- 静止画 1 塊
def run_static(a):
    seed, cond, size, chunk, n = a["seed"], a["cond"], a["size"], a["chunk"], a["n"]
    res, tilt, q = CONDS[cond]
    W, H = RES[res]
    only = a["digest_only"]
    far = only and has_far()
    ed.detectors()
    t0 = time.time()
    imgs = []
    for i in range(chunk * n, (chunk + 1) * n):
        sc = scene(seed, res, size, tilt, i)
        nz = noise(seed, res, size, tilt, i)
        tid = sc["ids"]["SaddleTag"]
        pos = {lay: layout_pos(lay, sc, W, H) for lay in a["layouts"]}
        rec = dict(i=i, ev={}, dg={}, geo={lay: geometry(sc, pos[lay], W, H) for lay in a["layouts"]}, neg={}, f1={}, rf={}, rneg={})
        for bg in BGS:
            base = {m: small_img(sc, nz, m, bg, q) for m in METHODS}
            ds1 = st.detect(base["SaddleTag"], **plain_kw())
            rec["dg"][f"one.{bg}"] = digest(ds1)
            if not only:
                rec["ev"][f"one.{bg}"] = ec.classify(to_dets(ds1), tid, sc["center"], sc["corners"], size)[0]
            if not only or far:              # 1 枚の画像の far_tags=True (オン、または変更前の木のもの)
                ds1o = far_on(base["SaddleTag"])
                ok1, wr1 = (int(x) for x in ec.classify(to_dets(ds1o), tid, sc["center"], sc["corners"], size)[:2])
                rec["rf" if only else "f1"][f"one.{bg}"] = [ok1, det_keys(ds1o), det_pts(ds1o), wr1]
            for lay in a["layouts"]:
                e = {}
                for m in METHODS:
                    a2, bcs = with_near(base[m], nz, q, m, sc, pos[lay])
                    ds = st.detect(a2, **plain_kw())
                    rec["dg"][f"{lay}.{bg}.{SHORT[m]}"] = digest(ds)
                    if only:
                        if far and m == "SaddleTag":
                            dso = far_on(a2)
                            rec["rf"][f"{lay}.{bg}"] = [[int(x) for x in score(to_dets(dso), tid, sc, size, bcs)], det_keys(dso), det_pts(dso)]
                        continue
                    mid = sc["ids"][m]
                    if m == "SaddleTag":
                        dso = far_on(a2)
                        e["d"], e["o"] = score(to_dets(ds), tid, sc, size, bcs), score(to_dets(dso), tid, sc, size, bcs)
                        e["kp"] = kept(ds, dso)
                        e["ko"], e["kq"] = det_keys(dso), det_pts(dso)
                    else:
                        e[SHORT[m]] = score(ec.detect_corners(m, a2, a["april_off"]), mid, sc, size, bcs)
                if not only:
                    rec["ev"][f"{lay}.{bg}"] = e
        negpos = layout_pos("far", sc, W, H)
        for kind in NEG_KINDS:
            if kind == "none":
                a4 = ec.to_u8(sc["bg"].astype(np.float32) + QUAL[q][1] * nz)
            else:
                a4 = small_img(sc, nz, kind, "busy", q)
            bid = (tid + 37) % len(st.CODES)
            p = patch(st.module_matrix(bid), QUAL[q][0])
            x, y = negpos[0][1], negpos[0][2]
            a3 = a4.copy()
            a3[y:y + PW, x:x + PW] = ec.to_u8(p + QUAL[q][1] * nz[y:y + PW, x:x + PW])
            bcs = [(bid, np.array([x + PW / 2 - .5, y + PW / 2 - .5]))]
            d3, d4 = st.detect(a3), st.detect(a4)
            rec["dg"][f"neg.{kind}.near"], rec["dg"][f"neg.{kind}.one"] = digest(d3), digest(d4)
            if not only:
                rec["neg"][kind] = [extras(d3, bcs), extras(far_on(a3), bcs), len(d4)]
            elif far:
                rec["rneg"][kind] = extras(far_on(a3), bcs)
        imgs.append(rec)
    return dict(kind="static", seed=seed, cond=cond, size=size, chunk=chunk, n=n, layouts=list(a["layouts"]), only=only,
                src=str(st.__file__), far=far, imgs=imgs, sec=round(time.time() - t0, 1))


# ---------------------------------------------------------------- 動画
def bounce(p0, v, lo, hi, k):
    """区間 [lo, hi] の中を速さ v で動き、端で跳ね返る位置 (成分ごと)。"""
    L = hi - lo
    x = np.mod(p0 - lo + v * k, 2 * L)
    return lo + np.where(x <= L, x, 2 * L - x)


class Video:
    """近いタグ 1 枚と小さいタグ 1 枚が動く 720p の場面。小さいタグは左右どちらかの半分、近いタグは反対の半分の中を動く。
    位置・向き・ID・背景は画質にも Tracker にもよらない。傾きは 0 (正面)。"""

    def __init__(self, seed, size, vi):
        self.size = size
        r = np.random.default_rng(np.random.SeedSequence([seed, 3, size, vi]))
        W, H = RES[720]
        self.W, self.H = W, H
        F = 920.0
        self.K = np.array([[F, 0, W / 2 - .5], [0, F, H / 2 - .5], [0, 0, 1]])
        self.F = F
        self.dist = F * ed.SIZE / size
        m = 0.75 * size + 12
        right = bool(r.integers(0, 2))                                       # 小さいタグがいる半分
        s_lo = np.array([W / 2 + VGAP + m if right else m, m])
        s_hi = np.array([W - m if right else W / 2 - VGAP - m, H - m])
        self.s_lo, self.s_hi = s_lo, s_hi
        self.c0 = r.uniform(s_lo, s_hi)
        a = r.uniform(0, 2 * np.pi)
        self.vs = VSPEED[0] * np.array([np.cos(a), np.sin(a)])
        self.azim, self.roll = float(r.uniform(0, 360)), float(r.uniform(0, 360))
        n_lo = np.array([10.0 if right else W / 2 + VGAP + 10, 10.0])           # 近いタグの正方形の左上の範囲
        n_hi = np.array([W / 2 - VGAP - PW - 10 if right else W - PW - 10, H - PW - 10.0])
        self.n_lo, self.n_hi = n_lo, n_hi
        self.p0 = r.uniform(n_lo, n_hi)
        a = r.uniform(0, 2 * np.pi)
        self.vn = VSPEED[1] * np.array([np.cos(a), np.sin(a)])
        self.tid = int(r.integers(0, len(st.CODES)))
        self.big = (self.tid + 37) % len(st.CODES)
        self.bg = rd.background(W, H, r)
        self.mod_s, self.mod_n = st.module_matrix(self.tid), st.module_matrix(self.big)

    def small_c(self, k):
        return bounce(self.c0, self.vs, self.s_lo, self.s_hi, k)

    def near_xy(self, k):
        p = bounce(self.p0, self.vn, self.n_lo, self.n_hi, k)
        return int(round(p[0])), int(round(p[1]))

    def sc(self, k):
        c = self.small_c(k)
        off = ((c[0] - (self.W / 2 - .5)) * self.dist / self.F, (c[1] - (self.H / 2 - .5)) * self.dist / self.F)
        R, t = rd.pose_from(self.dist, 0.0, self.azim, self.roll, off)
        sc = dict(K=self.K, R=R, t=t, S=self.size, center=c)
        sc["corners"] = ec.eb.tag_quad(sc)
        return sc

    def frames(self, bg, q, seedkey):
        """(フレーム, 真値の列)。ノイズはフレームごとに別 (cv2 の乱数をフレームごとに固定する)。"""
        e, s = QUAL[q]
        b = self.bg if bg == "busy" else np.full_like(self.bg, 120)
        rng = np.random.default_rng(np.random.SeedSequence(seedkey))
        out, truth = [], []
        near = patch(self.mod_n, e)
        n = np.empty((self.H, self.W), np.float32)
        for k in range(NFRAMES):
            sc = self.sc(k)
            img = ed.render(self.mod_s, self.size, self.K, sc["R"], sc["t"], b, ("gauss", e))
            x, y = self.near_xy(k)
            img[y:y + PW, x:x + PW] = near
            cv2.setRNGSeed(int(rng.integers(1, 2 ** 31 - 1)))
            cv2.randn(n, 0, 1.0)
            out.append(ec.to_u8(img + s * n))
            truth.append((sc, np.array([x + PW / 2 - .5, y + PW / 2 - .5])))
        return out, truth

    def geometry(self, truth):
        """全フレームで、小さいタグ (余白込み) が画面の中 / 近いタグの正方形が画面の中 / 重ならない、でなかったフレーム数。"""
        bad = [0, 0, 0]
        for sc, bc in truth:
            x, y = int(round(bc[0] + .5 - PW / 2)), int(round(bc[1] + .5 - PW / 2))
            g = geometry(sc, [(0, x, y)], self.W, self.H)
            bad = [b + (1 - v) for b, v in zip(bad, (g[0], g[1], g[3]))]
        return bad


def run_tracker(trk, frames, truth, v):
    """1 本の動画を Tracker に通した集計。small: 小さいタグを正しく返したフレーム数、wrong: 別 ID の検出数、
    near: 近いタグを正しく返したフレーム数、far: それ以外の検出数 (近いタグの周りの余分も含む)、full: 全画面の検出の回数。"""
    sm = dict(small=0, wrong=0, far=0, near=0, nwrong=0)
    h = hashlib.sha1()
    for f, (sc, bc) in zip(frames, truth):
        ds = trk.update(f)
        for d in ds:
            h.update(np.int64(d.id).tobytes())
            h.update(np.ascontiguousarray(d.corners, np.float64).tobytes())
        h.update(b"|")
        dets = to_dets(ds)
        nearby = [(i, c) for i, c in dets if np.linalg.norm(c.mean(0) - bc) <= NEAR_R]
        rest = [(i, c) for i, c in dets if np.linalg.norm(c.mean(0) - bc) > NEAR_R]
        c = ec.classify(rest, v.tid, sc["center"], sc["corners"], v.size)
        sm["small"] += c[0]
        sm["wrong"] += c[1]
        sm["far"] += c[2]
        good = [1 for i, cc in nearby if i == v.big and np.linalg.norm(cc.mean(0) - bc) < NEAR_OK]
        sm["near"] += int(bool(good))
        sm["nwrong"] += len(nearby) - len(good)
    sm["full"] = trk.full_frames
    return sm, h.hexdigest()[:16]


def run_video(a):
    seed, size, chunk, nv = a["seed"], a["size"], a["chunk"], a["nv"]
    only = a["digest_only"]
    t0 = time.time()
    vids = []
    for vi in range(chunk * nv, (chunk + 1) * nv):
        v = Video(seed, size, vi)
        for bg in BGS:
            for q in VQUALS:
                frames, truth = v.frames(bg, q, [seed, 4, size, vi, VQUALS.index(q), BGS.index(bg)])
                rec = dict(vi=vi, bg=bg, q=q, geo=v.geometry(truth))
                if only:
                    if has_far():                # 変更前の木: far_tags=False の出力のハッシュと、Tracker() (far_tags 既定) の集計
                        rec["dg"] = run_tracker(st.Tracker(far_tags=False), frames, truth, v)[1]
                        rec["rf"] = run_tracker(st.Tracker(), frames, truth, v)[0]
                    else:
                        rec["dg"] = run_tracker(st.Tracker(), frames, truth, v)[1]
                else:
                    on, _ = run_tracker(st.Tracker(), frames, truth, v)
                    off, rec["dg"] = run_tracker(st.Tracker(far_tags=False), frames, truth, v)
                    rec["on"], rec["off"] = on, off
                vids.append(rec)
    return dict(kind="video", seed=seed, size=size, chunk=chunk, nv=nv, only=only, src=str(st.__file__), vids=vids,
                sec=round(time.time() - t0, 1))


def run_task(a):
    return run_static(a) if a["kind"] == "static" else run_video(a)


# ---------------------------------------------------------------- 走らせる
def fname(t):
    return f"s_{t['cond']}_{t['seed']}.jsonl" if t["kind"] == "static" else f"v_{t['seed']}.jsonl"


def key_of(j):
    if j["kind"] == "static":
        return ("static", j["seed"], j["cond"], j["size"], j["chunk"], j["n"], tuple(j["layouts"]))
    return ("video", j["seed"], j["size"], j["chunk"], j["nv"])


def tasks_of(a):
    t = []
    if "static" in a.what:
        for seed in a.seeds:
            for cond in a.cond:
                for size in a.sizes:
                    k = min(CHUNK, a.n)
                    t += [dict(kind="static", seed=seed, cond=cond, size=size, chunk=c, n=k, layouts=tuple(a.layouts))
                          for c in range(-(-a.n // k))]
    if "video" in a.what:
        for seed in a.seeds:
            for size in a.sizes:
                t += [dict(kind="video", seed=seed, size=size, chunk=c, nv=min(VCHUNK, a.nvideo))
                      for c in range(-(-a.nvideo // min(VCHUNK, a.nvideo)))]
    return t


def load_rows(path):
    return [json.loads(line) for line in open(path)] if Path(path).exists() else []


def cmd_run(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    print("saddletag:", st.__file__, flush=True)
    if a.expect_src:
        assert Path(st.__file__).resolve().is_relative_to(Path(a.expect_src).resolve()), (st.__file__, a.expect_src)
    if not a.digest_only:
        import inspect
        assert "far_tags" in inspect.signature(st.detect).parameters and "far_tags" in inspect.signature(st.Tracker).parameters, \
            "この木の saddletag には far_tags がない (評価は far_tags のある木で、変更前は --ref-src で)"
    if a.only_ref:
        return run_ref(a, out)
    tasks = []
    done = {}
    for t in tasks_of(a):
        f = out / fname(t)
        if f not in done:
            done[f] = {key_of(j) for j in load_rows(f)}
        t["digest_only"] = a.digest_only
        if key_of(t) not in done[f]:
            tasks.append(t)
    print(f"{len(tasks)} tasks left", flush=True)
    if tasks:
        run_pool(a, tasks, out)
    if a.ref_src:
        run_ref(a, out)


def run_pool(a, tasks, out):
    root = Path(a.root) if a.root else Path("/nonexistent")
    lock, heavy = root / "SPEED_LOCK", root / "HEAVY" / a.tag
    while lock.exists():
        print("SPEED_LOCK present, waiting", flush=True)
        time.sleep(30)
    if a.root:
        heavy.parent.mkdir(exist_ok=True)
        heavy.write_text(str(os.getpid()))
    t0 = time.time()
    import multiprocessing as mp
    try:
        april_off = None if a.digest_only or "static" not in a.what else ec.measure_april_off()
        for t in tasks:
            t["april_off"] = april_off
        with mp.get_context("spawn").Pool(a.workers) as pool:
            it = iter(tasks)
            pending = []

            def feed():
                while len(pending) < a.workers and time.time() - t0 < a.budget and not lock.exists():
                    try:
                        t = next(it)
                    except StopIteration:
                        return
                    pending.append((t, pool.apply_async(run_task, (t,))))
            feed()
            while pending:
                time.sleep(0.3)
                for item in [p for p in pending if p[1].ready()]:
                    pending.remove(item)
                    r = item[1].get()
                    with open(out / fname(item[0]), "a") as f:
                        f.write(json.dumps(r) + "\n")
                    print(r["kind"], r["seed"], r.get("cond", ""), r["size"], r["chunk"], f"{r['sec']:.0f}s", flush=True)
                feed()
    finally:
        if a.root:
            heavy.unlink(missing_ok=True)
    print(f"stopped after {time.time() - t0:.0f}s", flush=True)


def run_ref(a, out):
    """変更前の木 (--ref-src) の既定の detect / Tracker() の出力のハッシュを、同じ画像で取る (子プロセス)。"""
    cmd = [sys.executable, str(Path(__file__).resolve()), "run", "--out", str(out / "ref"), "--digest-only",
           "--expect-src", a.ref_src, "--workers", str(a.workers), "--budget", str(a.budget), "--n", str(a.n),
           "--nvideo", str(a.nvideo), "--what", *a.what, "--cond", *a.cond, "--layouts", *a.layouts,
           "--sizes", *map(str, a.sizes), "--seeds", *map(str, a.seeds)]
    if a.root:                                          # 子の間も HEAVY を置く (子は自分では置かない)
        root = Path(a.root)
        while (root / "SPEED_LOCK").exists():
            print("SPEED_LOCK present, waiting", flush=True)
            time.sleep(30)
        (root / "HEAVY").mkdir(exist_ok=True)
        (root / "HEAVY" / a.tag).write_text(str(os.getpid()))
    env = dict(os.environ, PYTHONPATH=a.ref_src, OMP_NUM_THREADS="1")
    try:
        p = subprocess.Popen(cmd, env=env)
        p.wait()
    finally:
        if a.root:
            (Path(a.root) / "HEAVY" / a.tag).unlink(missing_ok=True)
    print("ref pass exit", p.returncode, flush=True)


# ---------------------------------------------------------------- 集計と判定
def pct(k, n):
    return 100.0 * k / n if n else float("nan")


def collect(path, seeds):
    """静止画の行を、評価 (cond, layout, bg) ごとの足し込みと、陰性、変更前との突き合わせに."""
    d = Path(path)
    ev, neg, geo, one = {}, {}, {}, {}
    dg, tasks, srcs = {}, set(), set()
    ref, rf, rneg, rsrcs = {}, {}, {}, set()           # 変更前の木: 既定のハッシュ、far_tags=True の採点と検出のハッシュ、陰性の余分
    for f in sorted((d / "ref").glob("s_*.jsonl")) if (d / "ref").exists() else []:
        for r in load_rows(f):
            if r["seed"] in seeds:
                rsrcs.add(r["src"])
                for im in r["imgs"]:
                    for k, v in im["dg"].items():
                        ref[(r["seed"], r["cond"], r["size"], im["i"], k)] = v
                    if im.get("rf"):
                        rf[(r["seed"], r["cond"], r["size"], im["i"])] = im["rf"]
                        rneg[(r["seed"], r["cond"], r["size"], im["i"])] = im["rneg"]
    for f in sorted(d.glob("s_*.jsonl")):
        for r in load_rows(f):
            if r["seed"] not in seeds or r["only"]:
                continue
            assert (r["seed"], r["cond"], r["size"], r["chunk"]) not in tasks, ("同じ塊が 2 回ある", f, r["size"], r["chunk"])
            tasks.add((r["seed"], r["cond"], r["size"], r["chunk"]))
            srcs.add(r["src"])
            for im in r["imgs"]:
                for k, v in im["dg"].items():
                    dg[(r["seed"], r["cond"], r["size"], im["i"], k)] = v
                for lay, g in im["geo"].items():
                    x = geo.setdefault((r["cond"], lay), dict(n=0, bad=[0, 0, 0, 0], gap=[]))
                    x["n"] += 1
                    x["bad"] = [b + 1 - v for b, v in zip(x["bad"], g[:4])]
                    x["gap"].append(g[4])
                ikey = (r["seed"], r["cond"], r["size"], im["i"])
                rr_all = rf.get(ikey, {})
                for k, (ok1, keys1, pts1, wr1) in im.get("f1", {}).items():           # 1 枚の画像の far_tags=True: 変更前との差
                    x = one.setdefault((r["cond"], k.split(".")[1]), dict(n=0, on=0, cmp=0, ref=0, lost=0, gain=0, kfail=0, kpre=0, kloose=0, wrong=0))
                    x["n"] += 1
                    x["on"] += ok1
                    x["wrong"] += wr1
                    if k in rr_all:
                        x["cmp"] += 1
                        x["ref"] += rr_all[k][0]
                        x["lost"] += int(rr_all[k][0] == 1 and ok1 == 0)
                        x["gain"] += int(rr_all[k][0] == 0 and ok1 == 1)
                        x["kfail"] += int(not set(rr_all[k][1]) <= set(keys1))
                        x["kpre"] += int(keys1[:len(rr_all[k][1])] != rr_all[k][1])
                        x["kloose"] += int(loose_missing(rr_all[k][2], pts1) > 0)
                for k, e in im["ev"].items():
                    if k.startswith("one."):
                        continue
                    lay, bg = k.split(".")
                    x = ev.setdefault((r["cond"], lay, bg), dict(n=0, sz={}, c={}))
                    x["n"] += 1
                    s = x["sz"].setdefault(r["size"], dict(n=0, d=0, o=0, one=0))
                    s["n"] += 1
                    s["d"] += e["d"][0]
                    s["o"] += e["o"][0]
                    s["one"] += im["ev"][f"one.{bg}"]
                    c = x["c"]
                    for m in ("d", "o", "ar", "ap"):
                        c[m + "_ok"] = c.get(m + "_ok", 0) + e[m][0]
                    c["one_ok"] = c.get("one_ok", 0) + im["ev"][f"one.{bg}"]
                    for m in ("d", "o"):
                        c[m + "_wrong"] = c.get(m + "_wrong", 0) + e[m][1]
                        c[m + "_far"] = c.get(m + "_far", 0) + e[m][2]
                        c[m + "_nearbad"] = c.get(m + "_nearbad", 0) + (1 - e[m][3]) + e[m][4]
                    c["kept_fail"] = c.get("kept_fail", 0) + 1 - e["kp"][0]
                    if k in rr_all:               # 変更前の far_tags=True と同じ画像で比べる
                        rs, rkeys, rpts = rr_all[k]
                        for name, val in (("rf_n", 1), ("rf_ok", rs[0]), ("rf_wrong", rs[1]), ("rf_far", rs[2]),
                                          ("rf_nearbad", (1 - rs[3]) + rs[4]), ("lost", int(rs[0] == 1 and e["o"][0] == 0)),
                                          ("gain", int(rs[0] == 0 and e["o"][0] == 1)),
                                          ("rkeep_fail", int(not set(rkeys) <= set(e["ko"]))),
                                          ("rkeep_pre", int(e["ko"][:len(rkeys)] != rkeys)),
                                          ("rkeep_loose", int(loose_missing(rpts, e["kq"]) > 0))):
                            c[name] = c.get(name, 0) + val
                    c["prefix_fail"] = c.get("prefix_fail", 0) + 1 - e["kp"][1]
                    for m in ("ar", "ap"):
                        c[m + "_wrong"] = c.get(m + "_wrong", 0) + e[m][1]
                for kind, v in im["neg"].items():
                    x = neg.setdefault((r["cond"], kind), dict(n=0, d=0, o=0, one=0, o_img=0, one_img=0, rn=0, ro=0))
                    x["n"] += 1
                    if kind in rneg.get(ikey, {}):
                        x["rn"] += 1
                        x["ro"] += rneg[ikey][kind]
                    x["d"] += v[0]
                    x["o"] += v[1]
                    x["one"] += v[2]
                    x["o_img"] += int(v[1] > 0)
                    x["one_img"] += int(v[2] > 0)
    return dict(ev=ev, neg=neg, geo=geo, dg=dg, ref=ref, tasks=tasks, srcs=srcs, one=one, rsrcs=rsrcs)


def collect_video(path, seeds):
    d = Path(path)
    ev, geo, dg, ref, tasks, srcs = {}, [0, 0, 0, 0], {}, {}, set(), set()
    rfv = {}                                           # 変更前の木の Tracker() (far_tags 既定) の集計
    for f in sorted((d / "ref").glob("v_*.jsonl")) if (d / "ref").exists() else []:
        for r in load_rows(f):
            if r["seed"] in seeds:
                for v in r["vids"]:
                    ref[(r["seed"], r["size"], v["vi"], v["bg"], v["q"])] = v["dg"]
                    if v.get("rf"):
                        rfv[(r["seed"], r["size"], v["vi"], v["bg"], v["q"])] = v["rf"]
    for f in sorted(d.glob("v_*.jsonl")):
        for r in load_rows(f):
            if r["seed"] not in seeds or r["only"]:
                continue
            assert (r["seed"], r["size"], r["chunk"]) not in tasks, ("同じ塊が 2 回ある", f, r["size"], r["chunk"])
            tasks.add((r["seed"], r["size"], r["chunk"]))
            srcs.add(r["src"])
            for v in r["vids"]:
                key = (r["seed"], r["size"], v["vi"], v["bg"], v["q"])
                dg[key] = v["dg"]
                geo[0] += 1
                geo[1:] = [g + b for g, b in zip(geo[1:], v["geo"])]
                x = ev.setdefault((v["bg"], v["q"]), dict(n=0, on={}, off={}, sz={}, rn=0, ref={}))
                x["n"] += 1
                if key in rfv:
                    x["rn"] += 1
                    for k, val in rfv[key].items():
                        x["ref"][k] = x["ref"].get(k, 0) + val
                s = x["sz"].setdefault(r["size"], dict(n=0, on=0, off=0))
                s["n"] += 1
                s["on"] += v["on"]["small"]
                s["off"] += v["off"]["small"]
                for w in ("on", "off"):
                    for k, val in v[w].items():
                        x[w][k] = x[w].get(k, 0) + val
    return dict(ev=ev, geo=geo, dg=dg, ref=ref, tasks=tasks, srcs=srcs)


def cmd_table(a):
    seeds = tuple(a.seeds)
    S = collect(a.dir, seeds)
    V = collect_video(a.dir, seeds)
    exp_static = {(sd, c, s, ch) for sd in seeds for c in CONDS for s in SIZES for ch in range(N_PER // CHUNK)}
    exp_video = {(sd, s, ch) for sd in seeds for s in SIZES for ch in range(-(-a.nvideo // VCHUNK))}
    miss_s, miss_v = exp_static - S["tasks"], exp_video - V["tasks"]
    res = dict(seeds=list(seeds), crit={})
    print(f"## 種 {list(seeds)}、saddletag: {sorted(S['srcs'] | V['srcs'])}")
    print(f"塊: 静止画 {len(S['tasks'])}/{len(exp_static)}、動画 {len(V['tasks'])}/{len(exp_video)}"
          f"{'  (足りない塊あり: 判定は不完全)' if miss_s or miss_v else ''}\n")
    n_unit = len(SIZES) * N_PER * len(seeds)
    # ---- 1・2・5 (静止画の評価ごと)
    print(f"### 評価ごとの検出率 % (1 評価 = 条件 × 配置 × 背景、{len(SIZES)} サイズ × {len(seeds)} 種 × {N_PER} 枚 = {n_unit} 枚)\n")
    print("| 評価 | n | 既定 | オン | 1枚 | ArUco | AprilTag | オン−1枚 | 近い不良 既定/オン | 既定の検出がオンで残らず | 別ID 既定/オン | 遠方 既定/オン | 1 | 2 | 5 |")
    print("|" + "---|" * 15)
    c1, c2, c5w, rows = [], [], 0, []
    for cond in CONDS:
        for lay in LAYOUTS:
            for bg in BGS:
                x = S["ev"].get((cond, lay, bg))
                if not x:
                    continue
                c, n = x["c"], x["n"]
                r = {m: pct(c[m + "_ok"], n) for m in ("d", "o", "one", "ar", "ap")}
                j1 = r["o"] >= r["one"] - 3.0 - EPS
                j1b = None
                if (cond, lay, bg) == ("720_0_sharp", "far", "plain"):
                    j1b = r["o"] >= 95.0 - EPS
                j2 = c["o_nearbad"] == 0 and c["kept_fail"] == 0
                j5 = c["o_wrong"] == 0
                c5w += c["o_wrong"]
                c1.append(j1 and (j1b is not False))
                c2.append(j2)
                rows.append(dict(cond=cond, layout=lay, bg=bg, n=n, **r, **c))
                print(f"| {cond} {lay} {bg} | {n} | {r['d']:.1f} | {r['o']:.1f} | {r['one']:.1f} | {r['ar']:.1f} | {r['ap']:.1f} | "
                      f"{r['o'] - r['one']:+.1f} | {c['d_nearbad']}/{c['o_nearbad']} | {c['kept_fail']} | {c['d_wrong']}/{c['o_wrong']} | "
                      f"{c['d_far']}/{c['o_far']} | {'ok' if j1 else 'NG'}{'' if j1b is None else (' 95:ok' if j1b else ' 95:NG')} | "
                      f"{'ok' if j2 else 'NG'} | {'ok' if j5 else 'NG'} |")
    res["evals"] = rows
    print(f"\n評価の数: {len(rows)} (基準は 42)\n")
    print("### サイズ別の検出率 % (16/20/24/28/32 px、種をまとめる): 既定 / オン / 1枚\n")
    print("| 評価 | 16 | 20 | 24 | 28 | 32 |\n|---|---|---|---|---|---|")
    for cond in CONDS:
        for lay in LAYOUTS:
            for bg in BGS:
                x = S["ev"].get((cond, lay, bg))
                if x:
                    cells = [f"{pct(x['sz'][s]['d'], x['sz'][s]['n']):.0f}/{pct(x['sz'][s]['o'], x['sz'][s]['n']):.0f}/"
                             f"{pct(x['sz'][s]['one'], x['sz'][s]['n']):.0f}" if s in x["sz"] else "-" for s in SIZES]
                    print(f"| {cond} {lay} {bg} | " + " | ".join(cells) + " |")
    # ---- 5 陰性
    print("\n### 陰性 (雑然、far の配置、近い SaddleTag + 小さい ArUco / AprilTag / なし): 余分な検出の数\n")
    print("| 条件 | 種類 | 枚数 | オンの余分 | 既定の余分 | 1枚 (近いタグ除く) の既定の検出 | オンの余分のある画像 |\n|---|---|---|---|---|---|---|")
    neg_ok = []
    for cond in CONDS:
        tot = dict(n=0, d=0, o=0, one=0)
        for kind in NEG_KINDS:
            x = S["neg"].get((cond, kind))
            if x:
                print(f"| {cond} | {kind} | {x['n']} | {x['o']} | {x['d']} | {x['one']} | {x['o_img']} |")
                for k in tot:
                    tot[k] += x[k]
        if tot["n"]:
            ok = tot["o"] <= tot["one"]
            neg_ok.append(ok)
            print(f"| {cond} | 合計 | {tot['n']} | {tot['o']} | {tot['d']} | {tot['one']} | {'ok' if ok else 'NG'} |")
    res["neg"] = {f"{k[0]}.{k[1]}": v for k, v in S["neg"].items()}
    # ---- 3 変更前との一致
    print("\n### 3. 既定の出力と変更前の一致 (ID、四隅の配列、順番のハッシュ)\n")
    cmp_s = [(k, v, S["ref"].get(k)) for k, v in S["dg"].items()]
    have = [(k, v, r) for k, v, r in cmp_s if r is not None]
    diff = [(k, v, r) for k, v, r in have if v != r]
    print(f"静止画: 比べた {len(have)} / {len(cmp_s)}、違い {len(diff)}")
    for k, v, r in diff[:10]:
        print("  違い", k, v, r)
    cmp_v = [(k, v, V["ref"].get(k)) for k, v in V["dg"].items()]
    haveV = [(k, v, r) for k, v, r in cmp_v if r is not None]
    diffV = [(k, v, r) for k, v, r in haveV if v != r]
    print(f"動画 (far_tags=False の Tracker と 変更前の木の同じ設定 (far_tags がない木では Tracker())): 比べた {len(haveV)} / {len(cmp_v)}、違い {len(diffV)}")
    for k, v, r in diffV[:10]:
        print("  違い", k, v, r)
    by_cond = {}
    for k, v, r in have:
        by_cond.setdefault(k[1], [0, 0])
        by_cond[k[1]][0] += 1
        by_cond[k[1]][1] += int(v != r)
    print("条件ごと (比べた, 違い):", by_cond)
    c3 = bool(have) and len(have) == len(cmp_s) and not diff
    # ---- 配置の確認
    print("\n### 配置の確認 (小さいタグ・近いタグが画面の外に出ない / 重ならない)\n")
    print("| 条件 配置 | 枚数 | 小さいタグ(余白込み)が画面外 | 近いタグが画面外 | 近いタグどうしが重なる | 小さいタグと近いタグが重なる | 間の最小 px | 間の中央 px |\n|---|---|---|---|---|---|---|---|")
    geo_ok = True
    for (cond, lay), g in sorted(S["geo"].items()):
        geo_ok &= not any(g["bad"])
        print(f"| {cond} {lay} | {g['n']} | {g['bad'][0]} | {g['bad'][1]} | {g['bad'][2]} | {g['bad'][3]} | {min(g['gap']):.1f} | {np.median(g['gap']):.1f} |")
    # ---- 7 動画
    print("\n### 7. Tracker (動画): 背景 × 画質ごと (5 サイズ × 種 × 本数をまとめる)。既定 = Tracker() (far_tags 既定)、off = far_tags=False\n")
    print("| 背景 画質 | 動画数 | 小さいタグ フレーム % 既定 / off | 近いタグ フレーム % 既定 / off | 別ID 既定 / off | 近い周りの余分 既定 / off | 遠方の検出 既定 / off | 全画面検出 既定 / off (1 本あたり) | 小さいタグ サイズ別 % 既定 / off | 判定 |")
    print("|" + "---|" * 10)
    c7 = []
    for bg in BGS:
        for q in VQUALS:
            x = V["ev"].get((bg, q))
            if not x:
                continue
            fr = x["n"] * NFRAMES
            on, off = x["on"], x["off"]
            j = on["small"] >= off["small"] and on["near"] >= off["near"] and on["wrong"] <= off["wrong"] and on["nwrong"] <= off["nwrong"]
            j = j and on["far"] <= off["far"] and on["full"] <= FULL_MAX * off["full"]
            if (bg, q) == ("plain", "sharp"):
                j = j and pct(on["small"], fr) >= 95.0 - EPS
            c7.append(j)
            sz = " ".join(f"{s}:{pct(x['sz'][s]['on'], x['sz'][s]['n'] * NFRAMES):.0f}/{pct(x['sz'][s]['off'], x['sz'][s]['n'] * NFRAMES):.0f}"
                          for s in SIZES if s in x["sz"])
            print(f"| {bg} {q} | {x['n']} | {pct(on['small'], fr):.1f} / {pct(off['small'], fr):.1f} | {pct(on['near'], fr):.1f} / {pct(off['near'], fr):.1f} | "
                  f"{on['wrong']} / {off['wrong']} | {on['nwrong']} / {off['nwrong']} | {on['far']} / {off['far']} | "
                  f"{on['full'] / x['n']:.2f} / {off['full'] / x['n']:.2f} | {sz} | {'ok' if j else 'NG'} |")
    res["video"] = {f"{k[0]}.{k[1]}": v for k, v in V["ev"].items()}
    print(f"\n動画の配置の確認 (動画数 {V['geo'][0]}、フレームの数えそこない): 小さいタグが画面外 {V['geo'][1]}、近いタグが画面外 {V['geo'][2]}、重なる {V['geo'][3]}")
    # ---- #199: 変更前の far_tags=True との比較 (基準 1〜6、8)
    same_v1 = bool(cmp_v) and len(haveV) == len(cmp_v) and not diffV
    for num in a.crit:
        {"199": table_199, "201": table_201}[num](a, S, V, seeds, n_unit, c3, same_v1, res)
    # ---- まとめ
    print("\n### 判定のまとめ\n")
    n1 = len(rows)
    n_vid = len(SIZES) * a.nvideo * len(seeds)
    full_s = not miss_s and n1 == 42 and all(x["n"] == n_unit for x in rows) \
        and all(S["neg"].get((c, k), {}).get("n") == n_unit for c in CONDS for k in NEG_KINDS)
    full_v = not miss_v and len(V["ev"]) == 6 and all(x["n"] == n_vid for x in V["ev"].values())
    same_v = bool(cmp_v) and len(haveV) == len(cmp_v) and not diffV      # 「変更前」を far_tags=False で代えてよい
    out = [
        ("1 小さいタグの検出 (オン >= 1枚 − 3.0 点、かつ 720p 正面 鮮明 無地 far のオン >= 95.0%)", all(c1) and full_s, f"{sum(c1)}/{n1} 評価で合格"),
        ("2 すでに読めているタグ (近いタグがちょうど 1 回ずつ、既定の検出がオンでも同じ)", all(c2) and full_s, f"{sum(c2)}/{n1} 評価で合格"),
        ("3 既定の出力が変更前と完全一致", c3 and full_s, f"比べた {len(have)}/{len(cmp_s)}、違い {len(diff)}"),
        ("5a 別 ID (オン、評価の合計で 0)", c5w == 0 and full_s, f"{c5w} 件"),
        ("5b 陰性 (オンの余分 <= 1枚の既定の検出、条件ごと)", bool(neg_ok) and all(neg_ok) and len(neg_ok) == len(CONDS) and full_s, f"{sum(neg_ok)}/{len(neg_ok)} 条件で合格"),
        ("7 Tracker (小さい・近いタグのフレーム数、別 ID、近い周りと遠方の余分、無地鮮明 95%、全画面検出 <= off の 1.10 倍)", bool(c7) and all(c7) and full_v, f"{sum(c7)}/{len(c7)} 評価で合格"),
        ("7 の「変更前」= far_tags=False の Tracker が、変更前の木の同じ設定 (far_tags がない木では Tracker()) と完全一致", same_v and full_v, f"比べた {len(haveV)}/{len(cmp_v)}、違い {len(diffV)}"),
        ("枚数がそろっている (静止画と陰性は 1 評価 %d 枚、動画は 1 評価 %d 本)" % (n_unit, n_vid), full_s and full_v, f"足りない塊: 静止画 {len(miss_s)}、動画 {len(miss_v)}"),
        ("配置 (画面の外に出ない・重ならない)", geo_ok and full_s and full_v and not any(V["geo"][1:]), ""),
    ]
    res["crit"] = {k: dict(ok=bool(ok), note=note) for k, ok, note in out}
    for k, ok, note in out:
        print(f"- {'合格' if ok else '不合格/未完'}: {k} ({note})")
    if a.write_json:
        json.dump(res, open(a.write_json, "w"), ensure_ascii=False, indent=1, default=float)


EFFECT = {"720_0_sharp": 9.0, "720_45_sharp": 8.0, "720_60_sharp": 6.0, "720_0_blur": 4.0, "720_0_noise": 9.0,
          "1080_0_sharp": 4.5, "1080_45_blur": 3.0}      # 基準 2: 雑然、3 配置の合計の「オン − 変更前」の下限 [点] (#199)
EFFECT_FAR = 87.0                                         # 基準 2: 720p 正面 鮮明 雑然 far のオンの検出率の下限 [%]
VIDEO_GAIN = 8.0                                          # 基準 8: 雑然 鮮明の小さいタグのフレームの増え [点] の下限
# 変更前の `far_tags=True` との比較の基準 (番号は各 issue の基準の番号)。#201 は、効き目の下限、動画の増えの下限、
# 変更前の検出が「同じ順で先頭に」残ること (4) だけが #199 と違う。
CRITS = {
    "199": dict(label="#199", effect=EFFECT, effect_far=EFFECT_FAR, vgain={("busy", "sharp"): VIDEO_GAIN}, ordered=False, need_full=False),
    "201": dict(label="#201",
                effect={"720_0_sharp": 3.0, "720_45_sharp": 7.0, "720_60_sharp": 5.0, "720_0_blur": 6.0, "720_0_noise": 4.0,
                        "1080_0_sharp": 4.5, "1080_45_blur": 3.0},
                effect_far=97.0, vgain={("busy", "blur"): 10.0, ("busy", "sharp"): 3.0, ("busy", "noise"): 3.0}, ordered=True, need_full=True),
}


def table_199(a, S, V, seeds, n_unit, c3, same_v, res):
    """#199 の基準 1〜6 と 8。"""
    return table_crit(CRITS["199"], a, S, V, seeds, n_unit, c3, same_v, res)


def table_201(a, S, V, seeds, n_unit, c3, same_v, res):
    """#201 の基準 1〜6 と 8 (6 の室内写真は photo201.py。7 は speed201.py)。"""
    return table_crit(CRITS["201"], a, S, V, seeds, n_unit, c3, same_v, res)


def table_crit(spec, a, S, V, seeds, n_unit, c3, same_v, res):
    """基準 1〜6 と 8: オン (この木の far_tags=True) を、変更前の木の far_tags=True と同じ画像で比べる。結果は res["crit<番号>"]。"""
    out = {}
    lab, num, ordered = spec["label"], spec["label"][1:], spec["ordered"]
    EFFECT, EFFECT_FAR = spec["effect"], spec["effect_far"]
    kk, k1 = ("rkeep_pre", "kpre") if ordered else ("rkeep_fail", "kfail")
    have_ref = bool(S["rsrcs"])
    print(f"\n### {lab}: オン (far_tags=True) と変更前 (--ref-src の木の far_tags=True) の比較\n")
    print(f"変更前の木: {sorted(S['rsrcs'])}\n")
    ev = S["ev"]
    full = {k: x["c"].get("rf_n", 0) == x["n"] for k, x in ev.items()}
    all_cmp = have_ref and bool(ev) and all(full.values()) and all(x["n"] == x["cmp"] for x in S["one"].values()) and bool(S["one"])
    keep_h = "変更前の検出が同じ順・同じ配列で先頭に残らない" if ordered else "変更前の検出が残らない (配列の一致)"
    print(f"| 評価 | n | 変更前 | オン | オン−変更前 | 失った | 回復 | {keep_h} | (参考) 同じ ID で四隅 0.01 px 超のずれ | 近い不良 変更前/オン | 別ID 変更前/オン |\n|" + "---|" * 11)
    lost_tot, keep_tot, nb_on, wrong_on, loose_tot = 0, 0, 0, 0, 0
    for cond in CONDS:
        for lay in LAYOUTS:
            for bg in BGS:
                x = ev.get((cond, lay, bg))
                if not x:
                    continue
                c, n = x["c"], x["n"]
                lost_tot += c.get("lost", 0)
                keep_tot += c.get(kk, 0)
                loose_tot += c.get("rkeep_loose", 0)
                nb_on += c["o_nearbad"]
                wrong_on += c["o_wrong"]
                print(f"| {cond} {lay} {bg} | {n} | {pct(c.get('rf_ok', 0), n):.1f} | {pct(c['o_ok'], n):.1f} | {pct(c['o_ok'] - c.get('rf_ok', 0), n):+.1f} | "
                      f"{c.get('lost', 0)} | {c.get('gain', 0)} | {c.get(kk, 0)} | {c.get('rkeep_loose', 0)} | {c.get('rf_nearbad', 0)}/{c['o_nearbad']} | {c.get('rf_wrong', 0)}/{c['o_wrong']} |")
    print(f"\n1 枚だけの画像 (far_tags=True。1 評価 = 条件 × 背景、{n_unit} 枚):\n")
    print(f"| 評価 | n | 変更前 | オン | 失った | 回復 | {keep_h} | (参考) 同じ ID で四隅 0.01 px 超のずれ | 別ID オン |\n|" + "---|" * 9)
    one_lost = one_keep = 0
    for (cond, bg), x in sorted(S["one"].items(), key=lambda kv: (list(CONDS).index(kv[0][0]), kv[0][1])):
        one_lost += x["lost"]
        one_keep += x[k1]
        print(f"| {cond} one {bg} | {x['n']} | {pct(x['ref'], x['n']):.1f} | {pct(x['on'], x['n']):.1f} | {x['lost']} | {x['gain']} | {x[k1]} | {x['kloose']} | {x['wrong']} |")
    n_ev, n_one = len(ev), len(S["one"])
    # 基準 1
    out["1"] = (all_cmp and n_ev == 42 and n_one == 14 and lost_tot == 0 and one_lost == 0,
                f"{n_ev} 評価で失った {lost_tot} 枚、1 枚だけの {n_one} 評価で失った {one_lost} 枚 (変更前と比べた評価 {sum(full.values())}/{n_ev})")
    # 基準 2
    print("\n基準 2 (雑然、3 配置の合計): 条件ごとの オン − 変更前 [点]\n")
    print("| 条件 | n | 変更前 | オン | 差 | 下限 | 判定 |\n|---|---|---|---|---|---|---|")
    ok2 = bool(ev)
    for cond, lo in EFFECT.items():
        xs = [ev.get((cond, lay, "busy")) for lay in LAYOUTS]
        if not all(xs):
            ok2 = False
            continue
        n = sum(x["n"] for x in xs)
        ro, oo = sum(x["c"].get("rf_ok", 0) for x in xs), sum(x["c"]["o_ok"] for x in xs)
        j = pct(oo - ro, n) >= lo - EPS and n == 3 * n_unit
        ok2 &= j
        print(f"| {cond} | {n} | {pct(ro, n):.1f} | {pct(oo, n):.1f} | {pct(oo - ro, n):+.1f} | {lo:+.1f} | {'ok' if j else 'NG'} |")
    xf = ev.get(("720_0_sharp", "far", "busy"))
    jf = bool(xf) and pct(xf["c"]["o_ok"], xf["n"]) >= EFFECT_FAR - EPS
    print(f"\n720p 正面 鮮明 雑然 far のオン: {pct(xf['c']['o_ok'], xf['n']) if xf else float('nan'):.1f}% (下限 {EFFECT_FAR}%) {'ok' if jf else 'NG'}")
    out["2"] = (all_cmp and ok2 and jf, f"7 条件の効き目と 720p 正面 鮮明 雑然 far の {EFFECT_FAR}% 以上")
    # 基準 3
    pl = [(k, x) for k, x in ev.items() if k[2] == "plain"]
    bad3 = [k for k, x in pl if x["c"]["o_ok"] < x["c"].get("rf_ok", 0)]
    out["3"] = (all_cmp and len(pl) == 21 and not bad3, f"無地 {len(pl)} 評価のうちオンが変更前を下回る評価 {len(bad3)}" + (f" {bad3[:3]}" if bad3 else ""))
    # 基準 4
    out["4"] = (all_cmp and n_ev == 42 and nb_on == 0 and keep_tot == 0 and one_keep == 0,
                f"近いタグが 1 回ずつでない (オン) {nb_on}、変更前の検出が{'同じ順で先頭に、' if ordered else ''} ID・四隅の配列ごとオンに残らない画像 {keep_tot} (1 枚だけ {one_keep})。"
                f"参考: 同じ ID で四隅が {KEEP_TOL} px 超ずれる画像 {loose_tot} (1 枚だけ {sum(x['kloose'] for x in S['one'].values())})")
    # 基準 5
    out["5"] = (c3 and same_v and all_cmp and n_ev == 42 and len(V["ev"]) == 6, "既定の detect の出力 (全画像) と Tracker(far_tags=False) の出力 (全フレーム) が変更前と一致")
    # 基準 6 (別 ID は、近いタグがある画像と 1 枚だけの画像の両方で 0)
    one_wrong = sum(x["wrong"] for x in S["one"].values())
    print("\n基準 6 (陰性): 条件ごとの余分な検出の数 (オン / 変更前)。種類ごとは参考、判定は条件の合計\n")
    print("| 条件 | ArUco | AprilTag | なし | 合計 | 判定 |\n|---|---|---|---|---|---|")
    ok6 = True
    n_neg = 0
    for cond in CONDS:
        xs = [S["neg"].get((cond, k)) for k in NEG_KINDS]
        if not all(xs):
            ok6 = False
            continue
        n_neg += 1
        to, tr = sum(x["o"] for x in xs), sum(x["ro"] for x in xs)
        j = all(x["rn"] == x["n"] for x in xs) and to <= tr
        ok6 &= j
        print(f"| {cond} | " + " | ".join(f"{x['o']}/{x['ro']}" for x in xs) + f" | {to}/{tr} | {'ok' if j else 'NG'} |")
    out["6"] = (all_cmp and wrong_on == 0 and one_wrong == 0 and ok6 and n_neg == len(CONDS), f"別 ID (オン) {wrong_on} 件、1 枚だけ {one_wrong} 件、陰性 {n_neg} 条件で変更前以下かどうか")
    # 基準 8
    print("\n基準 8 (Tracker の動画): 既定の Tracker() の、変更前 → オン\n")
    print("| 背景 画質 | 本数 | 小さいタグ % 変更前 → オン | 差 | 近いタグ % | 別ID | 近い周りの余分 | 遠方の検出 | 全画面検出 (1 本あたり) | 判定 |\n|" + "---|" * 10)
    ok8, n8, n_vid = True, 0, len(SIZES) * a.nvideo * len(seeds)
    for bg in BGS:
        for q in VQUALS:
            x = V["ev"].get((bg, q))
            if not x:
                ok8 = False
                continue
            fr = x["n"] * NFRAMES
            on, rf = x["on"], x["ref"]
            if x["rn"] != x["n"] or x["n"] != n_vid:
                ok8 = False
            j = (x["rn"] == x["n"] and on["small"] >= rf.get("small", 0) and on["near"] >= rf.get("near", 0) and on["wrong"] <= rf.get("wrong", 0)
                 and on["nwrong"] <= rf.get("nwrong", 0) and on["far"] <= rf.get("far", 0) and on["full"] <= FULL_MAX * rf.get("full", 0) + EPS)
            if (bg, q) in spec["vgain"]:
                j = j and pct(on["small"] - rf.get("small", 0), fr) >= spec["vgain"][(bg, q)] - EPS
            ok8 &= j
            n8 += 1
            print(f"| {bg} {q} | {x['n']} | {pct(rf.get('small', 0), fr):.1f} → {pct(on['small'], fr):.1f} | {pct(on['small'] - rf.get('small', 0), fr):+.1f} | "
                  f"{pct(rf.get('near', 0), fr):.1f} → {pct(on['near'], fr):.1f} | {rf.get('wrong', 0)} → {on['wrong']} | {rf.get('nwrong', 0)} → {on['nwrong']} | "
                  f"{rf.get('far', 0)} → {on['far']} | {rf.get('full', 0) / x['n']:.2f} → {on['full'] / x['n']:.2f} | {'ok' if j else 'NG'} |")
    gain = (f"雑然 鮮明は +{VIDEO_GAIN} 点以上" if spec["label"] == "#199"       # #199 の説明文は元のまま
            else f"下限の増え {', '.join(f'{b} {q} +{g}' for (b, q), g in spec['vgain'].items())} 点以上")
    out["8"] = (ok8 and n8 == 6, f"{n8} 評価 (各 {n_vid} 本)。小さいタグ ≥ 変更前、{gain}、近いタグ ≥、別 ID・余分 ≤、全画面検出 ≤ {FULL_MAX} 倍")
    if spec["need_full"]:      # #201: 枚数・本数がそろっていない評価は、どの基準も合格にしない
        n_vid = len(SIZES) * a.nvideo * len(seeds)
        full_all = (len(ev) == 42 and all(x["n"] == n_unit for x in ev.values()) and len(S["one"]) == 14 and all(x["n"] == n_unit for x in S["one"].values())
                    and all(S["neg"].get((c, k), {}).get("n") == n_unit for c in CONDS for k in NEG_KINDS)
                    and len(V["ev"]) == 6 and all(x["n"] == n_vid for x in V["ev"].values()))
        if not full_all:
            print("\n枚数・本数がそろっていない: 基準 1〜6、8 は合格にしない")
        out = {k: (ok and full_all, note + ("" if full_all else " [枚数・本数が足りない]")) for k, (ok, note) in out.items()}
    print(f"\n### {lab} の基準ごとの判定 (基準 7 は別の道具で測る" + ("。基準 6 の室内写真は photo201.py" if ordered else "") + ")\n")
    for k in ("1", "2", "3", "4", "5", "6", "8"):
        print(f"- 基準 {k}: {'合格' if out[k][0] else '不合格/未完'} ({out[k][1]})")
    res[f"crit{num}"] = {k: dict(ok=bool(v[0]), note=v[1]) for k, v in out.items()}
    return out


# ---------------------------------------------------------------- 画像を書き出して見る
def cmd_dump(a):
    d = Path(a.dir)
    d.mkdir(parents=True, exist_ok=True)
    ed.detectors()
    res, tilt, q = CONDS[a.cond]
    W, H = RES[res]
    for i in a.idx:
        sc = scene(a.seed, res, a.size, tilt, i)
        nz = noise(a.seed, res, a.size, tilt, i)
        for bg in BGS:
            base = small_img(sc, nz, "SaddleTag", bg, q)
            for lay in LAYOUTS:
                pos = layout_pos(lay, sc, W, H)
                a2, _ = with_near(base, nz, q, "SaddleTag", sc, pos)
                g = geometry(sc, pos, W, H)
                ov = cv2.cvtColor(a2, cv2.COLOR_GRAY2BGR)
                qd = sc["corners"]
                quiet = ed.QUIET * sc["S"] / M
                cv2.rectangle(ov, (int(qd[:, 0].min() - quiet), int(qd[:, 1].min() - quiet)), (int(qd[:, 0].max() + quiet), int(qd[:, 1].max() + quiet)), (0, 200, 0), 1)
                for _, x, y in pos:
                    cv2.rectangle(ov, (x, y), (x + PW - 1, y + PW - 1), (0, 0, 255), 1)
                for dd in st.detect(a2, far_tags=True):
                    cv2.polylines(ov, [np.rint(dd.corners).astype(np.int32)], True, (0, 220, 255), 1)
                tag = f"{a.cond}_{lay}_{bg}_{a.size}_{i}"
                cv2.imwrite(str(d / f"{tag}.png"), a2)
                cv2.imwrite(str(d / f"{tag}_ov.png"), ov)
                c = sc["center"].astype(int)
                x0, y0 = max(c[0] - 150, 0), max(c[1] - 100, 0)
                cv2.imwrite(str(d / f"{tag}_zoom.png"), cv2.resize(ov[y0:y0 + 200, x0:x0 + 300], None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
                print(tag, "[小さいタグ画面内, 近い画面内, 近いどうし重ならず, 小さいと近い重ならず, 間 px] =", g)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True, help="出力の置き場 (JSONL を足していく)")
    r.add_argument("--what", nargs="*", default=["static", "video"], choices=["static", "video"])
    r.add_argument("--cond", nargs="*", default=list(CONDS), choices=list(CONDS))
    r.add_argument("--layouts", nargs="*", default=list(LAYOUTS), choices=list(LAYOUTS))
    r.add_argument("--sizes", nargs="*", type=int, default=list(SIZES))
    r.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    r.add_argument("--n", type=int, default=N_PER, help="1 (種, 条件, サイズ) の枚数 (25 の倍数)")
    r.add_argument("--nvideo", type=int, default=NVIDEO, help="1 (種, サイズ) の動画の本数 (背景 2 × 画質 3 を別に数える)")
    r.add_argument("--workers", type=int, default=3)
    r.add_argument("--budget", type=float, default=55, help="この秒数を過ぎたら新しい塊を始めない")
    r.add_argument("--root", default="", help="SPEED_LOCK と HEAVY/ のある所")
    r.add_argument("--tag", default="far-eval")
    r.add_argument("--ref-src", default="", help="変更前の木の src。既定の出力のハッシュを別プロセスで取る")
    r.add_argument("--only-ref", action="store_true", help="変更前の木の分だけ走らせる (--ref-src が要る)")
    r.add_argument("--digest-only", action="store_true", help="既定の出力のハッシュだけ (変更前の木で走らせる子プロセス用)")
    r.add_argument("--expect-src", default="", help="saddletag がこの下から読まれていなければ止める")
    t = sub.add_parser("table")
    t.add_argument("dir")
    t.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    t.add_argument("--nvideo", type=int, default=NVIDEO)
    t.add_argument("--write-json", default="")
    t.add_argument("--crit", nargs="*", default=["199"], choices=["199", "201"], help="変更前の far_tags=True との比較の基準 (#199 / #201)")
    d = sub.add_parser("dump")
    d.add_argument("--dir", required=True)
    d.add_argument("--cond", default="720_0_sharp", choices=list(CONDS))
    d.add_argument("--seed", type=int, default=777)
    d.add_argument("--size", type=int, default=16)
    d.add_argument("--idx", nargs="*", type=int, default=[0])
    a = ap.parse_args()
    if getattr(a, "only_ref", False) and not a.ref_src:
        ap.error("--only-ref には --ref-src が要る")
    assert a.cmd != "run" or a.n % min(CHUNK, a.n) == 0
    {"run": cmd_run, "table": cmd_table, "dump": cmd_dump}[a.cmd](a)


if __name__ == "__main__":
    main()
