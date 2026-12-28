"""余白の外が暗い (明るい) ときに、密な合わせ込みのタグが小さく読まれ、奥行きが遠く出るのを直したか (#246) を、今の main と並べて判定する。

合成画像 (640x480、タグ 1 つ、ノイズ 2、傾き 0〜30 度)。条件は B1〜B6・B9・B11 が使うもの (CONDS) で、乱数ごと・条件ごとに 60 枚 (B3・B4・B9 は 40 枚、B11 は 400 枚)。
同じ画像を main の src と実装後の src で別々の処理で読み (gen)、検出の指紋・四隅・奥行きの誤差・回転の誤差を保存する。sum が 2 つを並べて B1〜B6・B9 を判定する。
B8 (速さ) は time が `detect` 1 枚の時間を測り、sum が読む。

  PYTHONPATH=<main の src>:benchmarks python benchmarks/eval_dark_edge.py gen --label main --seeds 777 --out DIR [--part 0/4] [--groups B1 B5]
  PYTHONPATH=<実装の src>:benchmarks python benchmarks/eval_dark_edge.py gen --label new  --seeds 777 --out DIR [--part 0/4]
  PYTHONPATH=<src>:benchmarks         python benchmarks/eval_dark_edge.py time --label main|new --seeds 777 --out DIR --pass-id 0
  python benchmarks/eval_dark_edge.py sum --seeds 777 778 --out DIR [--skip-time] [--final]

gen は --part I/N (条件を N 組に分けた I 番目) と --groups (B1 B2 B3 B4 B5 B9 B11) で分けて並列に回せる。1 つの乱数・1 つの組で 1 分ほど。
time は 1 スレッドで、ほかに CPU を使う処理がない状態で単独で回す (SPEED_LOCK などは呼ぶ側で置く)。time は必ず main、new、main、new … の順に、3 回ずつ以上 (--pass-id を変える。順が違うと sum が拒否する)。
調整用でない乱数 (TUNING_SEEDS 以外) は --final が要る。sum の --final は FINAL_SEEDS の 3 つ全部がそろい、全条件・全枚数・時間のデータがあるときだけ判定する。
sum の終了コード: 0 = 全部通った、1 = 外れた (表は出す)、2 = データの不備 (乱数・条件・枚数がそろわない、重複、同じ画像でない、src が同じ・混ざっている、
判定する数が 0、--final で時間がない、など)。

#263 で変えた判定（#253 の最終確認は 4 項目が不合格で、例外としてマージした（記録はそのまま）。）:
  B4: 新の |平均| <= max(main の |平均|, 0.25) + 0.03 かつ <= 0.40、90% 点は main 以下（main と同じ偏りなら、0.25 をまたいだだけでは落とさない）。
  B6: 等方 → サドル点は密な読みを失うので不良（等方 → 直線は今までどおり許す）。
"""
import argparse
import hashlib
import pickle
import os
import sys
import time
import zlib
from collections import namedtuple
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import saddletag as st  # noqa: E402

cv2.setNumThreads(1)
TUNING_SEEDS = (777, 778, 246801, 7730011, 7730029)
FINAL_SEEDS = (8850017, 8850041, 8850071)
W, H, SIZE, SS, PPM = 640, 480, 0.05, 3, 16
K = np.array([[600.0, 0, 319.5], [0, 600.0, 239.5], [0, 0, 1]])
NOISE = 2.0
CRIT = dict(B1=0.10, B2=0.30, B3=0.10, B4_mean=0.25, B5_rms_k=1.25, B5_rms_add=0.01, B5_mean_floor=0.05, B5_mean_add=0.03, B4_cap=0.40,
            B6_show=0.6, B6_line=1.0, B11_rot=0.03, B11_mul=1.1, B11_add=1, B10_p90=0.02, B10_bad=0.1, B10_share=0.01, B9_rot=0.8, B8_50=0.7, B8_80=1.2, B8_255=0.3, B8_saddle=0.02)
MIN_PASSES = 3
B11_N = 400       # images per seed and condition of B11 (the others use 40 or 60)
B11_OVER = 5.0    # a rotation error above this many degrees is counted
MIN_N = 10        # a p90 of fewer isotropic tags than this is noise: B9 and B10 print the numbers of such a condition but do not judge it

Cond = namedtuple("Cond", "name margin px blur bg line n groups")


def _name(m, px, blur, bg, line, tag=""):
    return f"m{m:g}_{px}px_b{blur:g}_bg{bg}" + (f"_L{line:g}" if line else "") + tag


def _build():
    cs = []

    def add(m, px, blur, bg, n, *groups, line=0, tag=""):
        cs.append(Cond(_name(m, px, blur, bg, line, tag), float(m), px, blur, str(bg), line, n, groups))
    for m in (1, 2, 3):
        for blur in (0.6, 1.5, 2.25, 3.0):
            for bg in (0, 110, 255):
                g = ["B5"]
                if m == 1 and bg in (0, 110) and blur != 3.0:
                    g.append("B1")
                if m == 1 and bg == 110 and blur == 3.0:
                    g.append("B2")
                add(m, 50, blur, bg, 60, *g)
    for px, blurs in ((20, (0.6, 1.0)), (30, (0.6, 1.0, 1.5))):
        for blur in blurs:
            add(3, px, blur, 110, 60, "B5")
    for blur in (0.6, 1.5):
        for bg in ("half0", "half110", "half0_110", "tex", "stripe", "tags"):
            add(1, 50, blur, bg, 40, "B3")
    for px, blurs in ((20, (0.6, 1.0)), (30, (0.6, 1.0, 1.5)), (40, (0.6, 1.0, 1.5))):
        for blur in blurs:
            add(1, px, blur, 110, 40, "B4")
    for px, blurs in ((20, (0.6, 1.0)), (30, (0.6, 1.0, 1.5))):       # B11: the same as B4, many more images, to count the rare big errors
        for blur in blurs:
            add(1, px, blur, 110, B11_N, "B11", tag="_B11")
    for line in (6, 12):
        for m in (1, 3):
            for bg in (0, 110, 255):
                add(m, 50, 0.8, bg, 40, "B9", line=line)
    return cs


CONDS = _build()
BY_NAME = {c.name: c for c in CONDS}
GROUPS = ("B1", "B2", "B3", "B4", "B5", "B9", "B11")
B3_BLURS = (0.6, 1.5)
B3_BGS = ("half0", "half110", "half0_110", "tex", "stripe", "tags")
# B8: (name, margin, px, blur, bg, the largest allowed increase in ms | fraction)
TIME_CONDS = (("t50", 1, 50, 1.5, "110", "B8_50"), ("t80", 1, 80, 1.5, "110", "B8_80"), ("t255", 1, 50, 1.5, "255", "B8_255"),
              ("tsaddle", 1, 50, 0.0, "110", "B8_saddle"))
TIME_PER = 10


def _fixed_262():
    """#262: both trees have `align_dark`; only the tree before the fix starts the straight-blur search below `MOTION_FROM` on a dark surround only."""
    import inspect
    return "g.dark_on(sigma)" not in inspect.getsource(st._dense)


def stamp():
    """What is under test, saved with every gen / time file: the location, a hash of every source file of the package, and
    whether this tree has the #262 fix (main must not, new must), so that a swapped label is caught by `sum`."""
    import hashlib
    h = hashlib.sha256()
    for f in sorted(Path(st.__file__).parent.rglob("*.py")):
        h.update(f.name.encode() + f.read_bytes())
    return dict(src=st.__file__, hash=h.hexdigest(), dark=hasattr(st._Model, "align_dark") and _fixed_262())


def check_stamps(labels, stamps):
    """`stamps`: {label: set of (src, hash, dark)} of the files of main and new. One tree each, two different trees, and
    the one called new is the one with the #262 fix."""
    for lab in labels:
        if len(stamps[lab]) != 1 or any(None in x for x in stamps[lab]):
            raise DataError(f"{lab} must come from one tree, made by this eval_dark_edge.py ({sorted(map(str, stamps[lab]))})")
    (sm,), (sn,) = stamps["main"], stamps["new"]
    if sm[0] == sn[0] or sm[1] == sn[1]:
        raise DataError("main and new must come from two different trees")
    if sm[2] or not sn[2]:
        raise DataError(f"main must be the tree without the #262 fix and new the one with it (main has it: {sm[2]}, new has it: {sn[2]})")


class DataError(Exception):
    pass


def check_seeds(seeds, final):
    if not seeds:
        raise DataError("--seeds is empty")
    if len(set(seeds)) != len(seeds):
        raise DataError(f"--seeds has a duplicate: {list(seeds)}")
    if not final and any(s not in TUNING_SEEDS for s in seeds):
        raise DataError(f"seeds {sorted(set(seeds) - set(TUNING_SEEDS))} are not tuning seeds {TUNING_SEEDS}: pass --final")


def check_final(seeds, final):
    if final and set(seeds) != set(FINAL_SEEDS):
        raise DataError(f"--final needs exactly {FINAL_SEEDS}, got {sorted(set(seeds))}")


# ------------------------------------------------------------------ the scenes
def rodr(v):
    return cv2.Rodrigues(np.asarray(v, float).reshape(3, 1))[0]


def tag_tex(tid, margin):
    t = st.draw(tid, PPM, 4).astype(np.float32)
    c = int(round((4 - margin) * PPM))
    return t[c:len(t) - c, c:len(t) - c]


def render(tags, R, t, blur, noise, rng, bg, margin):
    """tags: [(id, Rb, tb)] in the board frame; the board has pose R, t. A white margin of `margin` modules around each tag."""
    Ks = K.copy()
    Ks[:2] *= SS
    Ks[0, 2] = SS * K[0, 2] + (SS - 1) / 2
    Ks[1, 2] = SS * K[1, 2] + (SS - 1) / 2
    img = np.full((H * SS, W * SS), bg, np.float32)
    for tid, Rb, tb in sorted(tags, key=lambda g: -(R @ g[2] + t)[2]):
        Rc, tc = R @ Rb, R @ tb + t
        u = SIZE / st.M / PPM
        A = np.array([[u, 0, (0.5 / PPM - margin - st.M / 2) * SIZE / st.M], [0, u, (0.5 / PPM - margin - st.M / 2) * SIZE / st.M], [0, 0, 1]])
        G = Ks @ np.c_[Rc[:, 0], Rc[:, 1], tc] @ A
        c = cv2.perspectiveTransform(np.float64([[[0, 0]], [[PPM, 0]], [[0, PPM]]]), G).reshape(-1, 2)
        mpx = min(np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[2] - c[0]))
        tex = tag_tex(tid, margin)
        mini = PPM / max(mpx, 1e-3)
        if mini > 1.2:
            tex = cv2.GaussianBlur(tex, (0, 0), 0.45 * mini)
        n = tex.shape[0]
        w = cv2.warpPerspective(tex, G, (W * SS, H * SS), flags=cv2.INTER_LINEAR, borderValue=-1)
        m = cv2.warpPerspective(np.ones((n, n), np.float32), G, (W * SS, H * SS), flags=cv2.INTER_LINEAR)
        img = img * (1 - m) + np.where(w < 0, 0, w) * m
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    if blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    img = img * 0.75 + 25
    if noise > 0:
        img = img + rng.normal(0, noise, img.shape)
    return np.clip(img + 0.5, 0, 255).astype(np.uint8)


def look_pose(rng, dist_m, tilt_deg, margin_px):
    az, roll = rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi)
    R = rodr(np.array([np.cos(az), np.sin(az), 0.0]) * np.radians(tilt_deg)) @ rodr([0, 0, roll])
    u, v = rng.uniform(margin_px, W - margin_px), rng.uniform(margin_px, H - margin_px)
    return R, np.linalg.inv(K) @ np.array([u, v, 1.0]) * dist_m


def bg_image(kind, rng, t):
    hh, ww = H * SS, W * SS
    if kind.startswith("half"):
        lo, hi = {"half0": (0, 255), "half110": (110, 255), "half0_110": (0, 110)}[kind]
        c = (K @ t)[:2] / t[2] * SS
        a, off = rng.uniform(0, 2 * np.pi), rng.uniform(-0.3, 0.3) * SS * 50
        yy, xx = np.mgrid[0:hh, 0:ww]
        return np.where((xx - c[0]) * np.cos(a) + (yy - c[1]) * np.sin(a) - off > 0, lo, hi).astype(np.float32)
    if kind == "tex":
        g = cv2.GaussianBlur(rng.normal(0, 1, (hh, ww)).astype(np.float32), (0, 0), 3.0 * SS)
        return np.clip(128 + 70 * g / g.std(), 0, 255).astype(np.float32)
    if kind == "stripe":
        a, per = rng.uniform(0, np.pi), rng.uniform(6, 14) * SS
        yy, xx = np.mgrid[0:hh, 0:ww]
        return np.where(np.sin(2 * np.pi * (xx * np.cos(a) + yy * np.sin(a)) / per + rng.uniform(0, 6)) > 0, 30, 230).astype(np.float32)
    return float(kind)


def scene(cond, seed, i):
    """(tag id, R, t, image) of the `i`-th image of `cond` for `seed`. Everything comes from one generator seeded by the three."""
    rng = np.random.default_rng([seed, zlib.crc32(cond.name.encode()), i])
    tid = int(rng.integers(0, 32))
    R, t = look_pose(rng, 600 * SIZE / cond.px, rng.uniform(0, 30), cond.px * 0.8 + 20)
    if cond.bg == "tags":
        p = SIZE * (st.M + 2 * cond.margin) / st.M
        tags = [((tid + 1 + int(rng.integers(0, len(st.CODES) - 1))) % len(st.CODES), np.eye(3), np.array([a * p, b * p, 0.0]))
                for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)] + [(tid, np.eye(3), np.zeros(3))]
        return tid, R, t, render(tags, R, t, cond.blur, NOISE, rng, 110.0, cond.margin)
    bg = bg_image(cond.bg, rng, t)
    if cond.line:
        img = render([(tid, np.eye(3), np.zeros(3))], R, t, 0.0, 0, rng, bg, cond.margin).astype(np.float32)
        f = cv2.GaussianBlur(st._line_blur(img, float(cond.line), rng.uniform(0, np.pi), 0.3), (0, 0), cond.blur)
        return tid, R, t, np.clip(f + rng.normal(0, NOISE, f.shape) + 0.5, 0, 255).astype(np.uint8)
    return tid, R, t, render([(tid, np.eye(3), np.zeros(3))], R, t, cond.blur, NOISE, rng, bg, cond.margin)


# ------------------------------------------------------------------ gen
def _f(x):
    return None if x is None else float(x)


def fp(d):
    """The fingerprint of a detection: what the gate and the pose of the tag are chosen by (not the corners)."""
    b = None if d.blur is None else tuple(float(v) for v in d.blur)
    return (int(d.id), int(d.hamming), _f(d.score), _f(d.fit), b, _f(d.iso))


def kind_of(d):
    """'saddle' (no dense fit kept), 'line' (the blur was read as a straight line) or 'iso'."""
    if d.fit is None:
        return "saddle"
    return "line" if d.blur is not None and d.blur[1] > 0 else "iso"


def truth_corners(R, t):
    """Where the 4 corners of the tag (outer edge of the black border) are in the image, from the pose of the scene."""
    h = SIZE / 2
    q = (R @ np.array([[-h, -h, 0], [h, -h, 0], [h, h, 0], [-h, h, 0]]).T).T + t
    p = (K @ q.T).T
    return p[:, :2] / p[:, 2:]


def corner_err(corners, gt):
    """The largest distance of the 4 corners from the true ones (the cyclic order is matched)."""
    return min(float(np.linalg.norm(np.roll(gt, r, 0) - corners, axis=1).max()) for r in range(4))


def depth_rot(d, R, t):
    r, tt = d.pose(K, None, SIZE)
    zerr = (float(np.ravel(tt)[2]) - t[2]) / t[2] * 100
    rot = float(np.degrees(np.linalg.norm(cv2.Rodrigues(rodr(r) @ R.T)[0])))
    return zerr, rot


def run_one(cond, seed, i):
    tid, R, t, img = scene(cond, seed, i)
    ds = st.detect(img)
    row = dict(cond=cond.name, seed=seed, i=i, tid=tid, h=hashlib.sha1(img.tobytes()).hexdigest(), gt=truth_corners(R, t),
               dets=sorted(((fp(d), kind_of(d), np.array(d.corners, np.float64), np.array(d.saddles, np.float64)) for d in ds),
                           key=lambda x: repr(x[0])), tag=None)
    mine = [d for d in ds if d.id == tid]
    if len(mine) == 1:
        row["tag"] = (kind_of(mine[0]),) + depth_rot(mine[0], R, t) + (corner_err(mine[0].corners, truth_corners(R, t)),)
    return row


def parts_of(args):
    cs = [c for c in CONDS if not args.groups or set(c.groups) & set(args.groups)]
    if args.cond:
        cs = [c for c in cs if c.name in args.cond]
    i, n = (int(v) for v in args.part.split("/"))
    if not 0 <= i < n:
        raise DataError(f"--part {args.part}: need 0 <= I < N")
    return [c for j, c in enumerate(cs) if j % n == i]


def tag_of(args):
    return "_".join([f"p{args.part.replace('/', 'of')}"] + (["g" + "".join(g[1:] for g in args.groups)] if args.groups else []))


def gen(args):
    check_seeds(args.seeds, args.final)
    cs = parts_of(args)
    if not cs:
        raise DataError("no conditions selected")
    for seed in args.seeds:
        t0, rows = time.time(), []
        for c in cs:
            n = args.per or c.n
            rows += [run_one(c, seed, i) for i in range(n)]
        pickle.dump(dict(label=args.label, seed=seed, **stamp(), n_per=args.per, rows=rows),
                    open(Path(args.out) / f"dark_{args.label}_{seed}_{tag_of(args)}.pkl", "wb"))
        print(args.label, seed, tag_of(args), len(rows), f"{time.time() - t0:.1f}s", flush=True)


# ------------------------------------------------------------------ time
def bend_images(seed, n):
    """n images of a tag on a cylinder-bent sheet (margin 1, black surround, blur 1.5, 50 px), rendered by eval_paper_curve."""
    import eval_camera_still as ec
    import eval_paper_curve as pc
    cond = pc.COND["cyl+0.8@0"] if "cyl+0.8@0" in pc.COND else pc._cond("cyl", 0.8, 0)
    pc.QUIET = 1
    for i in range(n):
        sc, ids, phi0, sign = pc.scene_of(seed, 50, 0, i, pc.W0, pc.H0)
        sc["bg"] = np.zeros_like(sc["bg"])
        geo = pc.geometry(sc, cond, phi0, sign, 10)
        im = pc.render_curved(st.module_matrix(ids["SaddleTag"]), sc, geo["prof"], geo["phi"], None)
        im = cv2.GaussianBlur(im, (0, 0), float(np.sqrt(1.5 ** 2 - 0.49)))
        yield ec.to_u8(im + pc.noise_for(sc["bg"].shape, 50, 0, i, 7, NOISE))


def bend_times(seed):
    """(ms per image, number of detections whose corners were measured on the edge of a bent sheet) of `bend_images`."""
    ms, bent = [], 0
    for img in bend_images(seed, TIME_PER):
        st.detect(img)
        best = 1e9
        for _ in range(3):
            t = time.perf_counter()
            ds = st.detect(img)
            best = min(best, (time.perf_counter() - t) * 1e3)
        ms.append(best)
        bent += sum(not np.array_equal(d.corners, d._plane) for d in ds)
    return ms, bent


def time_pass(args):
    """`detect` of one image, best of 3, for each condition of TIME_CONDS (the same images for every label and pass)."""
    check_seeds(args.seeds, args.final)
    out, kinds, t_start = {}, {}, time.time()
    for name, m, px, blur, bg, _ in TIME_CONDS:
        c = Cond(name, float(m), px, blur, bg, 0, TIME_PER, ())
        ms, dense = [], 0
        for i in range(TIME_PER):
            _, _, _, img = scene(c, args.seeds[0], i)
            st.detect(img)
            best = 1e9
            for _ in range(3):
                t = time.perf_counter()
                ds = st.detect(img)
                best = min(best, (time.perf_counter() - t) * 1e3)
            ms.append(best)
            dense += sum(d.fit is not None for d in ds)
        out[name], kinds[name] = ms, dense
    out["tbend"], kinds["tbend"] = bend_times(args.seeds[0])
    pickle.dump(dict(label=args.label, seed=args.seeds[0], **stamp(), pass_id=args.pass_id, started=t_start, ms=out, dense=kinds),
                open(Path(args.out) / f"dark_time_{args.label}_{args.pass_id}.pkl", "wb"))
    print(args.label, args.pass_id, {k: round(float(np.median(v)), 3) for k, v in out.items()}, flush=True)


# ------------------------------------------------------------------ sum
def load(out, label, seeds):
    """(rows keyed by (cond, seed, i), the set of `saddletag` locations) of the gen files of `label`. A scene made twice is an error."""
    rows, srcs = {}, set()
    for s in seeds:
        fs = sorted(Path(out).glob(f"dark_{label}_{s}_*.pkl"))
        if not fs:
            raise DataError(f"missing dark_{label}_{s}_*.pkl in {out}")
        for fn in fs:
            d = pickle.load(open(fn, "rb"))
            if d.get("label") != label or d.get("seed") != s:
                raise DataError(f"{fn} is not a {label} file of seed {s}")
            srcs.add((d.get("src"), d.get("hash"), d.get("dark")))
            for r in d["rows"]:
                k = (r["cond"], r["seed"], r["i"])
                if r["seed"] != s or r["cond"] not in BY_NAME:
                    raise DataError(f"{fn}: a row of another seed or an unknown condition {k}")
                if k in rows:
                    raise DataError(f"scene {k} of {label} is in the files twice")
                if "gt" not in r or (r["tag"] is not None and len(r["tag"]) != 4):
                    raise DataError(f"{fn}: scene {k} has no true corners (made by an older eval_dark_edge.py)")
                rows[k] = r
    if not rows:
        raise DataError(f"no scenes of {label}")
    return rows, srcs


def check_pair(Rm, Rn, srcm, srcn, seeds, final):
    if set(Rm) != set(Rn):
        raise DataError(f"main and new do not have the same scenes (only main {len(set(Rm) - set(Rn))}, only new {len(set(Rn) - set(Rm))})")
    check_stamps(("main", "new"), {"main": srcm, "new": srcn})
    for k, a in Rm.items():
        if a["h"] != Rn[k]["h"] or a["tid"] != Rn[k]["tid"]:
            raise DataError(f"scene {k} is not the same image in main and new")
    have = {}
    for c, s, i in Rm:
        have.setdefault((c, s), set()).add(i)
    for s in seeds:
        for c in CONDS:
            if (c.name, s) not in have:
                raise DataError(f"no scenes of {c.name} for seed {s}: every condition of every seed is needed")
            got = have[c.name, s]
            if got != set(range(len(got))):
                raise DataError(f"the scenes of {c.name} for seed {s} are not 0..{len(got) - 1}")
            if final and len(got) != c.n:
                raise DataError(f"--final needs {c.n} scenes of {c.name} for seed {s}, got {len(got)}")


def stats(rows):
    """rows of one tree and one condition -> dict of arrays: depth error % and rotation error of the tags read as iso / all."""
    z = [r["tag"] for r in rows if r["tag"] is not None]
    it = np.array([t[1:3] for t in z if t[0] == "iso"], float).reshape(-1, 2)
    al = np.array([t[1:3] for t in z], float).reshape(-1, 2)
    return dict(n_img=len(rows), n=len(al), n_iso=len(it), it=it, al=al)


def mean(x):
    return float(np.mean(x[:, 0])) if len(x) else float("nan")


def rms(x):
    return float(np.sqrt(np.mean(x[:, 0] ** 2))) if len(x) else float("nan")


def p90(x):
    return float(np.percentile(np.abs(x[:, 0]), 90)) if len(x) else float("nan")


def rotmed(x):
    return float(np.median(x[:, 1])) if len(x) else float("nan")


def rotp90(x):
    return float(np.percentile(x[:, 1], 90)) if len(x) else float("nan")


def rotover(x):
    return int((x[:, 1] > B11_OVER).sum())


def b6(Rm, Rn, line_moves=False):
    """B6: every image has the same detections (fingerprints), and the same corners except the dense isotropic ones. For those
    the largest move (corners, saddles) is only reported, and so are the errors from the truth, before and after, of the tags
    that moved more than B6_show (`moved`).
    `line_moves` (#253: a straight blur is aligned with the dark surround too): a detection main read as a line keeps its
    fingerprint and may move its corners by B6_line px; one main read as isotropic may turn into a line (its fingerprint
    changes; `eval_blur_kind.py` counts and reports those) but not into a saddle point (#263: that is counted as a difference); the saddle ones are as before."""
    bad, worst, worst_sad, n_dense_iso, moved = [], 0.0, 0.0, 0, []
    for k in sorted(Rm):
        a, b = Rm[k]["dets"], Rn[k]["dets"]
        if line_moves:
            pairs = _pair_dets(a, b)
            if pairs is None:
                bad.append((k, "fingerprint"))
                continue
        else:
            if [x[0] for x in a] != [x[0] for x in b] or [x[1] for x in a] != [x[1] for x in b]:
                bad.append((k, "fingerprint"))
                continue
            pairs = list(zip(a, b))
        for x, y in pairs:
            if x[1] == "iso" and (y[1] == "iso" or not line_moves):
                n_dense_iso += 1
                mv = float(np.abs(x[2] - y[2]).max())
                worst, worst_sad = max(worst, mv), max(worst_sad, float(np.abs(x[3] - y[3]).max()))
                if mv > CRIT["B6_show"]:
                    moved.append((k, mv, corner_err(x[2], Rm[k]["gt"]), corner_err(y[2], Rm[k]["gt"])))
            elif x[1] == "iso":
                if y[1] == "saddle":      # #263: isotropic -> saddle is a loss of the dense reading, not a move
                    bad.append((k, "iso to saddle"))
                continue
            elif line_moves and x[1] == "line":
                if x[0] != y[0] or y[1] != "line":
                    bad.append((k, "line fingerprint"))
                elif float(np.abs(x[2] - y[2]).max()) > CRIT["B6_line"]:
                    bad.append((k, "line corners moved"))
            elif not (np.array_equal(x[2], y[2]) and np.array_equal(x[3], y[3])):
                bad.append((k, f"{x[1]} corners differ"))
    return bad, worst, worst_sad, n_dense_iso, moved


def _pair_dets(a, b):
    """[(main det, new det)] matched by tag id (and the nearest corners among those of one id), or None when the numbers of
    detections or the ids differ."""
    if sorted(x[0][0] for x in a) != sorted(y[0][0] for y in b):
        return None
    rest, out = list(b), []
    for x in a:
        cand = [y for y in rest if y[0][0] == x[0][0]]
        y = min(cand, key=lambda y: float(np.abs(x[2] - y[2]).max()))
        rest.remove(y)
        out.append((x, y))
    return out


def b10(Rm, Rn, c):
    """B10 of one condition: the corner errors (px, from the truth) of the tags that both trees read as isotropic."""
    ks = sorted(k for k in Rm if k[0] == c.name)
    ok_ = [k for k in ks if Rm[k]["tag"] and Rn[k]["tag"] and Rm[k]["tag"][0] == Rn[k]["tag"][0] == "iso"]
    return np.array([Rm[k]["tag"][3] for k in ok_]), np.array([Rn[k]["tag"][3] for k in ok_])


def judge_b10(Rm, Rn):
    rows = []
    for c in CONDS:
        if not set(c.groups) & {"B1", "B2", "B3", "B4", "B5", "B9"}:
            continue
        eo, en = b10(Rm, Rn, c)
        n = len(eo)
        if not n:
            continue
        p_o, p_n = float(np.percentile(eo, 90)), float(np.percentile(en, 90))
        worse = int((en - eo > CRIT["B10_bad"]).sum())
        lim = int(np.ceil(CRIT["B10_share"] * n - 1e-9))
        ok = p_n <= p_o + CRIT["B10_p90"] and worse <= lim
        rows.append(("B10", c.name, f"p90 {p_o:.3f} (n {n})", f"p90 {p_n:.3f}、{CRIT['B10_bad']} px 超の悪化 {worse} 個 (許す {lim})",
                     f"p90 <= 今 + {CRIT['B10_p90']} px、悪化 <= {CRIT['B10_share'] * 100:.0f}% (切り上げ)", ok or n < MIN_N, p_n - p_o, n >= MIN_N))
    return rows


def judged(r):
    return len(r) < 8 or r[7]


def judge(Rm, Rn, line_moves=False):
    """The rows [(criterion, condition, old, new, limit text, ok)] and the notes about conditions that could not be judged."""
    rows, notes = [], []
    S = {}
    for c in CONDS:
        km = [Rm[(c.name, s, i)] for (n_, s, i) in sorted(Rm) if n_ == c.name]
        kn = [Rn[(c.name, s, i)] for (n_, s, i) in sorted(Rn) if n_ == c.name]
        S[c.name] = (stats(km), stats(kn))
    for c in CONDS:
        o, n = S[c.name]
        for g in c.groups:
            if g == "B1" or g == "B2" or g == "B3":
                lim = CRIT[g]
                if n["n_iso"] == 0 or o["n_iso"] == 0:
                    raise DataError(f"{g} {c.name}: no isotropic tags to judge (main {o['n_iso']}, new {n['n_iso']})")
                rows.append((g, c.name, f"{mean(o['it']):+.3f} (n {o['n_iso']})", f"{mean(n['it']):+.3f} (n {n['n_iso']})",
                             f"|平均| <= {lim:.2f}%", abs(mean(n["it"])) <= lim, abs(mean(n["it"]))))
            elif g == "B4":
                if n["n"] == 0 or o["n"] == 0:
                    raise DataError(f"B4 {c.name}: no detections (main {o['n']}, new {n['n']})")
                lim = max(abs(mean(o["al"])), CRIT["B4_mean"]) + CRIT["B5_mean_add"]      # #263: not above main's own mean (or 0.25) plus a little, and never above the cap
                ok = abs(mean(n["al"])) <= lim and abs(mean(n["al"])) <= CRIT["B4_cap"] and p90(n["al"]) <= p90(o["al"])
                rows.append(("B4", c.name, f"{mean(o['al']):+.3f} p90 {p90(o['al']):.3f} (n {o['n']})", f"{mean(n['al']):+.3f} p90 {p90(n['al']):.3f} (n {n['n']})",
                             f"|平均| <= max(今の |平均|, {CRIT['B4_mean']:.2f}) + {CRIT['B5_mean_add']:.2f}% かつ <= {CRIT['B4_cap']:.2f}%、p90 <= 今", ok, abs(mean(n["al"]))))
            elif g == "B5":
                if o["n_iso"] == 0 and n["n_iso"] == 0:
                    notes.append(f"B5 {c.name}: no isotropic tags in main and new: not judged")
                    continue
                if n["n_iso"] == 0 or o["n_iso"] == 0:
                    rows.append(("B5", c.name, f"n {o['n_iso']}", f"n {n['n_iso']}", "等方と読んだタグが片方だけ 0", False, float("inf")))
                    continue
                ok = (rms(n["it"]) <= CRIT["B5_rms_k"] * rms(o["it"]) + CRIT["B5_rms_add"]
                      and abs(mean(n["it"])) <= max(abs(mean(o["it"])), CRIT["B5_mean_floor"]) + CRIT["B5_mean_add"])
                rows.append(("B5", c.name, f"{mean(o['it']):+.3f} rms {rms(o['it']):.3f} (n {o['n_iso']})", f"{mean(n['it']):+.3f} rms {rms(n['it']):.3f} (n {n['n_iso']})",
                             "rms <= 今 x 1.25 + 0.01、|平均| <= max(今, 0.05) + 0.03", ok, rms(n["it"]) - CRIT["B5_rms_k"] * rms(o["it"])))
            elif g == "B11":
                ns = len({s for (_, s, _) in Rm})
                if min(o["n_iso"], n["n_iso"]) < MIN_N:
                    rows.append(("B11", c.name, f"n {o['n_iso']}", f"n {n['n_iso']}", f"等方 {MIN_N} 個未満: 参考", True, 0.0, False))
                    continue
                lim = int(np.floor(CRIT["B11_mul"] * rotover(o["it"]) + CRIT["B11_add"] * ns + 1e-9))
                ok = rotmed(n["it"]) <= rotmed(o["it"]) + CRIT["B11_rot"] and rotover(n["it"]) <= lim
                rows.append(("B11", c.name, f"中央値 {rotmed(o['it']):.2f}° p90 {rotp90(o['it']):.2f}° {B11_OVER:g}° 超 {rotover(o['it'])} (n {o['n_iso']})",
                             f"中央値 {rotmed(n['it']):.2f}° p90 {rotp90(n['it']):.2f}° {B11_OVER:g}° 超 {rotover(n['it'])} (n {n['n_iso']})",
                             f"回転の中央値 <= 今 + {CRIT['B11_rot']}°、{B11_OVER:g}° 超 <= {lim}", ok, rotmed(n["it"]) - rotmed(o["it"])))
            elif g == "B9":
                if max(o["n_iso"], n["n_iso"]) < MIN_N:       # numbers only
                    rows.append(("B9", c.name, f"p90 {p90(o['it']):.3f} 回転 {rotmed(o['it']):.2f} (n {o['n_iso']})", f"p90 {p90(n['it']):.3f} 回転 {rotmed(n['it']):.2f} (n {n['n_iso']})",
                                 f"等方 {MIN_N} 個未満: 参考", True, 0.0, False))
                    continue
                if n["n_iso"] == 0 or o["n_iso"] == 0:
                    rows.append(("B9", c.name, f"n {o['n_iso']}", f"n {n['n_iso']}", "等方と読んだタグが片方だけ 0", False, float("inf")))
                    continue
                ok = p90(n["it"]) <= p90(o["it"]) and rotmed(n["it"]) <= rotmed(o["it"]) + CRIT["B9_rot"]
                rows.append(("B9", c.name, f"p90 {p90(o['it']):.3f} 回転 {rotmed(o['it']):.2f} (n {o['n_iso']})", f"p90 {p90(n['it']):.3f} 回転 {rotmed(n['it']):.2f} (n {n['n_iso']})",
                             f"p90 <= 今、回転の中央値 <= 今 + {CRIT['B9_rot']}", ok, p90(n["it"]) - p90(o["it"])))
    for c in CONDS:                                   # reference: the rotation error of the conditions of B1 to B5
        if set(c.groups) & {"B1", "B2", "B3", "B4", "B5"}:
            o, n = S[c.name]
            rows.append(("回転", c.name, f"中央値 {rotmed(o['it']):.2f}° p90 {rotp90(o['it']):.2f}° (n {o['n_iso']})",
                         f"中央値 {rotmed(n['it']):.2f}° p90 {rotp90(n['it']):.2f}° (n {n['n_iso']})", "参考", True, 0.0, False))
    if not any(r[0] == "B5" and judged(r) for r in rows):
        raise DataError("B5: nothing could be judged")
    if not any(r[0] == "B11" and judged(r) for r in rows):
        raise DataError("B11: nothing could be judged")
    if not any(r[0] == "B9" and judged(r) for r in rows):
        raise DataError("B9: nothing could be judged")
    r10 = judge_b10(Rm, Rn)
    if not any(r[7] for r in r10):
        raise DataError("B10: nothing could be judged")
    rows += r10
    bad, worst, worst_sad, n_di, moved = b6(Rm, Rn, line_moves)
    if n_di == 0:
        raise DataError("B6: no dense isotropic detections to compare")
    rows.append(("B6", f"画像 {len(Rm)} 枚", "-", f"違い {len(bad)}、等方の四隅の動き最大 {worst:.2f} px (鞍点は最大 {worst_sad:.2f} px、等方 {n_di} 個)",
                 ("直線と読んだタグは指紋が同じで四隅の動きは " + f"{CRIT['B6_line']:g} px 以下、等方 → 直線は許す、等方 → サドル点は不良、鞍点の四隅は動かない" if line_moves
                  else "検出の指紋が同じ、直線ブレ・鞍点の四隅は動かない (動いた量は参考)"), not bad, float(len(bad))))
    notes += [f"B6 参考: {B6_show_fmt(m)}" for m in moved[:30]]
    return rows, notes, bad


def B6_show_fmt(m):
    k, mv, eo, en = m
    return f"{k} 四隅が {mv:.2f} px 動いた、正解との誤差 {eo:.3f} -> {en:.3f} px"


def load_time(out, seeds):
    res = {"main": {}, "new": {}}
    srcs = {"main": set(), "new": set()}
    for lab in res:
        for fn in sorted(Path(out).glob(f"dark_time_{lab}_*.pkl")):
            d = pickle.load(open(fn, "rb"))
            if d["label"] != lab or d["seed"] != seeds[0]:
                raise DataError(f"{fn} is not a {lab} file made with the first seed {seeds[0]}")
            if d["pass_id"] in res[lab]:
                raise DataError(f"pass {d['pass_id']} of {lab} twice")
            res[lab][d["pass_id"]] = d
            srcs[lab].add((d.get("src"), d.get("hash"), d.get("dark")))
    if set(res["main"]) != set(res["new"]) or len(res["main"]) < MIN_PASSES:
        raise DataError(f"the time files need the same passes of main and new, at least {MIN_PASSES} (main {sorted(res['main'])}, new {sorted(res['new'])})")
    check_stamps(("main", "new"), srcs)
    order = [lab for _, lab in sorted((p["started"], lab) for lab in res for p in res[lab].values() if p.get("started") is not None)]
    if len(order) != len(res["main"]) + len(res["new"]) or any(a == b for a, b in zip(order, order[1:])):
        raise DataError(f"the passes of main and new were not run alternately (order of start: {order})")
    return res


def judge_time(T):
    rows = []
    for name, m, px, blur, bg, crit in TIME_CONDS:
        med = {}
        for lab in T:
            v = [float(np.median(p["ms"][name])) for p in T[lab].values()]
            med[lab] = float(np.median(v))
            if not len(v) or not np.isfinite(med[lab]):
                raise DataError(f"no times of {name}")
        if name == "tsaddle":
            dense = sum(p["dense"][name] for lab in T for p in T[lab].values())
            if dense:
                raise DataError(f"{name} is meant to be a saddle-only image but {dense} dense reads were made")
            d = med["new"] / med["main"] - 1
            rows.append(("B8", name, f"{med['main']:.3f} ms", f"{med['new']:.3f} ms ({d * 100:+.1f}%)", f"差 <= {CRIT[crit] * 100:.0f}%", abs(d) <= CRIT[crit], d))
        else:
            d = med["new"] - med["main"]
            rows.append(("B8", name, f"{med['main']:.3f} ms", f"{med['new']:.3f} ms ({d:+.3f})", f"差 <= {CRIT[crit]} ms", d <= CRIT[crit], d))
    if any("tbend" not in p["ms"] for lab in T for p in T[lab].values()):
        raise DataError("the time files have no tbend (made by an older eval_dark_edge.py)")
    med = {lab: float(np.median([float(np.median(p["ms"]["tbend"])) for p in T[lab].values()])) for lab in T}
    bent = {lab: sum(p["dense"]["tbend"] for p in T[lab].values()) for lab in T}
    rows.append(("B8", "tbend (曲がった紙)", f"{med['main']:.3f} ms (曲がり {bent['main']})", f"{med['new']:.3f} ms ({med['new'] - med['main']:+.3f}、曲がり {bent['new']})",
                 "参考", True, med["new"] - med["main"], False))
    return rows


def table(rows):
    out = ["| 基準 | 条件 | 今 | 実装後 | 基準の値 | 合否 |", "|---|---|---|---|---|---|"]
    out += [f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]} | {('合格' if r[5] else '不合格') if judged(r) else '参考'} |" for r in rows]
    return out


def summary(rows):
    out = []
    for g in ("B1", "B2", "B3", "B4", "B5", "B6", "B8", "B9", "B10", "B11"):
        rs = [r for r in rows if r[0] == g and judged(r)]
        if rs:
            w = max(rs, key=lambda r: r[6])
            out.append(f"{g}: {sum(r[5] for r in rs)}/{len(rs)} 合格 (参考だけの条件 {sum(1 for r in rows if r[0] == g) - len(rs)})、最も悪い条件 {w[1]}: {w[3]} ({'合格' if w[5] else '不合格'})")
    return out


def agg(a):
    check_seeds(a.seeds, a.final)
    check_final(a.seeds, a.final)
    if a.final and a.skip_time:
        raise DataError("--final needs the time data (B8)")
    Rm, srcm = load(a.out, "main", a.seeds)
    Rn, srcn = load(a.out, "new", a.seeds)
    check_pair(Rm, Rn, srcm, srcn, a.seeds, a.final)
    rows, notes, bad = judge(Rm, Rn, a.line_moves)
    if not a.skip_time:
        rows += judge_time(load_time(a.out, a.seeds))
    print("\n".join(table(rows) + [""] + summary(rows) + notes + [f"B6 の違い: {b}" for b in bad[:20]]))
    return 0 if all(r[5] for r in rows if judged(r)) else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("gen", "time", "sum"):
        p = sub.add_parser(nm)
        p.add_argument("--seeds", type=int, nargs="+", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--final", action="store_true", help="調整用でない乱数を許す (sum は FINAL_SEEDS の 3 つ全部と、全条件・全枚数・時間が要る)")
        if nm != "sum":
            p.add_argument("--label", choices=("main", "new"), required=True)
        if nm == "gen":
            p.add_argument("--part", default="0/1", help="I/N: 条件を N 組に分けた I 番目")
            p.add_argument("--groups", nargs="+", choices=GROUPS, help="この基準が使う条件だけ")
            p.add_argument("--cond", nargs="+", help="条件の名前 (試験用)")
            p.add_argument("--per", type=int, default=0, help="1 条件あたりの枚数 (試験用。既定は条件ごとの枚数)")
        if nm == "time":
            p.add_argument("--pass-id", type=int, required=True)
        if nm == "sum":
            p.add_argument("--skip-time", action="store_true")
            p.add_argument("--line-moves", action="store_true", help="#253: 直線と読んだタグの四隅は 1.0 px まで動いてよい (指紋は同じ)、等方 → 直線は許す")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "sum":
            return agg(a)
        (gen if a.cmd == "gen" else time_pass)(a)
    except DataError as e:
        print("ERROR:", e, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
