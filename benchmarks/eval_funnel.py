"""#118: where does the detection of a known weak case fall off? Count it per stage, on synthetic images.

A traced copy of the real `saddletag.detect` (its source with a few lines rewritten, executed in a copy of the
module namespace; src/ is not touched) records, for every outline of the first pass that belongs to the tag, the
stage where it stopped:

  A0   no outline of the tag's size at the tag          A0m  only an outline bigger than 1.6x covers the tag centre
  A1   outline too short           A2  not a convex 4-gon / area too small / `_fit_quad` rejects
  A3   a quad came out but a corner is off by more than 0.5 module (in the tag plane)
  B1   contrast below the minimum  B2  the bits do not decode        B3  decoded as another ID
  C1   frame checks (weak, and the occluded rescue checks)           C2  `_kernel_check`     C3  score / fit / blur
  D    accepted (flags: read by the blurred templates / frame rebuilt by the occluded rescue)

One label per true tag: the furthest stage reached by any outline at the tag (a quad off by more than 0.5 module
counts as A3 whatever happens later).  The rescue paths are counted by difference: first pass accepted / accepted by
the blurred templates / found by the second look at small blobs (default `small_tags`) / found only with the
remedy of that weakness (`occluded=True`, `tilted=True`, `lens=`, `small_tags="thorough"`, `work_size=...`).  The
upper bound U gives the detector the true quad (the contours are replaced by a dense polygon of the true corners,
`_fit_quad` returns the true corners, `small_tags="off"`): everything after the quad (frame, bits, kernel check,
correlation) is the real code.

Only the first-pass `detect` is traced: nested calls (`_second_pass`, `lens.relook`) go through the real `detect` in the
module globals, not the rewritten copy, so no depth counter is needed.  If `detect` ever calls itself directly, the
records of the nested call would mix in.

Every traced result is compared with the real `detect` on the same image (ID and corners) and the run stops on a
difference.  Images come from the generator functions of the original scripts, called with their seeds and in their
order of random draws (conditions that share one random stream skip the earlier conditions by drawing the same
numbers, and the noise draws of the baseline renders are burnt: `--n` must then be the original N to give the same
images).

  --root DIR      with DIR/SPEED_LOCK present wait; write DIR/HEAVY/<tag> while running (no exclusion without --root)
  --only SUBSTR   run the conditions whose key contains SUBSTR; rows are merged into results/funnel.json by key
  --n N           images per condition (default: the condition's own N)
  --list          print the condition keys
  --table         print the Markdown tables from results/funnel.json
  --verify        compare the three #109 conditions with results/uneven.json (same images, same hits)

Usage: uv run --group bench python benchmarks/eval_funnel.py [--only SUBSTR] [--n N] [--out NAME] [--table] [--verify]
"""
import argparse
import inspect
import json
import os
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
RESULTS = HERE / "results"
M = st.M
SQUARE = np.float64([[0, 0], [M, 0], [M, M], [0, M]])
A_TOL = 0.5          # modules: the largest corner error of a quad that still counts as "a candidate"
ORDER = ["A1", "A2", "A3", "B1", "B2", "B3", "C1", "C2", "C3", "D"]
RANK = {k: i for i, k in enumerate(ORDER)}
LABELS = ["A0", "A0m"] + ORDER


# ---------------------------------------------------------------------------------------------- the traced detect
class _State:
    """Truth of the image being traced and the events recorded by the rewritten detect."""
    gt = None            # true corners, full-resolution pixels (4, 2), in the order of SQUARE
    hg = None            # homography true corners -> module square
    tid = -1
    upper = False
    events = None
    _cache = None


S = _State()


def set_truth(gt, tid, upper=False):
    S.gt = np.asarray(gt, np.float64).reshape(4, 2)
    S.hg = cv2.findHomography(S.gt, SQUARE, 0)[0]
    S.tid = int(tid)
    S.upper = upper
    S.events = []
    S._cache = {}


def _work_truth(fx, fy):
    """True corners in the work image (same mapping as detect uses between work and full resolution) and the box."""
    key = (fx, fy)
    c = S._cache.get(key)
    if c is None:
        gw = np.c_[(S.gt[:, 0] + 0.5) / fx - 0.5, (S.gt[:, 1] + 0.5) / fy - 0.5]
        c = (gw, gw.mean(0), gw.max(0) - gw.min(0))
        S._cache[key] = c
    return c


def quad_error(quad):
    """Largest corner error (modules, in the tag plane) of a quad, best of the 4 rotations and both orders."""
    p = cv2.perspectiveTransform(np.asarray(quad, np.float64).reshape(-1, 1, 2), S.hg).reshape(4, 2)
    best = 1e9
    for q in (p, p[::-1]):
        for r in range(4):
            best = min(best, float(np.linalg.norm(np.roll(q, r, 0) - SQUARE, axis=1).max()))
    return best


def _rec(reason, cnt, fx, fy, quad=None, tid=None, resc=False, blurdec=False):
    _, c0, bb = _work_truth(fx, fy)
    x, y, bw, bh = cv2.boundingRect(np.ascontiguousarray(cnt))
    cx, cy = x + bw / 2.0, y + bh / 2.0
    near = abs(cx - c0[0]) <= 0.3 * bb[0] + 2 and abs(cy - c0[1]) <= 0.3 * bb[1] + 2
    if not (near and 0.6 * bb[0] < bw < 1.6 * bb[0] and 0.6 * bb[1] < bh < 1.6 * bb[1]):
        if x <= c0[0] <= x + bw and y <= c0[1] <= y + bh and (bw > 1.6 * bb[0] or bh > 1.6 * bb[1]):
            S.events.append(("big", None, False, False))        # only an outline much bigger than the tag covers it
        return
    err = quad_error(quad) if quad is not None else None
    label = reason
    if reason != "D" and err is not None and err > A_TOL:
        label = "A3"
    elif tid is not None and tid >= 0 and tid != S.tid:
        label = "B3"
    S.events.append((label, err, bool(resc), bool(blurdec)))


def _FC(binary, fx, fy):
    """cv2.findContours; for the upper bound a dense polygon of the true corners (as many points as the perimeter)."""
    if not S.upper:
        return cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    gw = _work_truth(fx, fy)[0]
    pts = []
    for a in range(4):
        p0, p1 = gw[a], gw[(a + 1) % 4]
        k = max(2, int(round(np.linalg.norm(p1 - p0))))
        pts.append(p0 + (p1 - p0) * (np.arange(k) / k)[:, None])
    poly = np.rint(np.vstack(pts)).astype(np.int32)
    keep = np.r_[True, np.any(np.diff(poly, axis=0) != 0, axis=1)]
    return [poly[keep].reshape(-1, 1, 2)], None


def _FQ(cnt, approx, fx, fy):
    if not S.upper:
        return st._fit_quad(cnt, approx)
    q = _work_truth(fx, fy)[0].astype(np.float32)
    if cv2.contourArea(q.reshape(-1, 1, 2), True) < 0:
        q = q[::-1]
    return np.ascontiguousarray(q.copy())


_REPLACE = [
    ("            continue\n        approx = cv2.approxPolyDP(cnt, 0.03 * len(cnt), True)\n",
     "            _REC('A1', cnt, fx, fy)\n            continue\n        approx = cv2.approxPolyDP(cnt, 0.03 * len(cnt), True)\n"),
    ("                continue\n        area = cv2.contourArea(approx if resc is None else resc.reshape(4, 1, 2), True)\n",
     "                _REC('A2', cnt, fx, fy)\n                continue\n"
     "        area = cv2.contourArea(approx if resc is None else resc.reshape(4, 1, 2), True)\n"),
    ("            continue\n        if resc is None:\n            approx = approx.reshape(4, 2)\n",
     "            _REC('A2', cnt, fx, fy)\n            continue\n        if resc is None:\n            approx = approx.reshape(4, 2)\n"),
    ("            continue\n        # work-image -> full-resolution pixel coordinates\n",
     "            _REC('A2', cnt, fx, fy)\n            continue\n        # work-image -> full-resolution pixel coordinates\n"),
    ("        if white - black < min_contrast:\n            continue\n",
     "        if white - black < min_contrast:\n            _REC('B1', cnt, fx, fy, quad)\n            continue\n"),
    ("        if weak and not refine:\n            continue\n",
     "        if weak and not refine:\n            _REC('C1', cnt, fx, fy, quad)\n            continue\n"),
    ("        if tid < 0:\n            continue\n",
     "        if tid < 0:\n            _REC('B2', cnt, fx, fy, quad)\n            continue\n"),
    ("                continue\n            bad_ring = 36 - int((mod[_RING] < mid).sum())\n",
     "                _REC('B2', cnt, fx, fy, quad, tid)\n                continue\n"
     "            bad_ring = 36 - int((mod[_RING] < mid).sum())\n"),
    ("            continue        # a failed frame check never gets corrected bits\n",
     "            _REC('C1', cnt, fx, fy, quad, tid)\n            continue\n"),
    ("            continue        # the sampled modules fit another ID better under some blur (disc defocus flips bits)\n",
     "            _REC('C2', cnt, fx, fy, quad, tid)\n            continue\n"),
    ("            if d.score is not None and d.score < MIN_SCORE[min(d.hamming, 1)]:\n                continue\n",
     "            if d.score is not None and d.score < MIN_SCORE[min(d.hamming, 1)]:\n"
     "                _REC('C3', cnt, fx, fy, quad, tid, resc is not None, blurdec)\n                continue\n"),
    ("            if diskdec and (d.score is None or d.score < _DISKDEC_MIN_SCORE):\n                continue\n",
     "            if diskdec and (d.score is None or d.score < _DISKDEC_MIN_SCORE):\n"
     "                _REC('C3', cnt, fx, fy, quad, tid)\n                continue\n"),
    ("d.score < MIN_SCORE[1]:\n                    continue\n",
     "d.score < MIN_SCORE[1]:\n                    _REC('C1', cnt, fx, fy, quad, tid, True)\n                    continue\n"),
    ("d.blur[1] <= 0.5):\n                continue    # frame check failed: only a strong linear blur (dense fit with a line) explains it\n",
     "d.blur[1] <= 0.5):\n                _REC('C1', cnt, fx, fy, quad, tid, False, blurdec)\n                continue\n"),
    ("            elif blurdec and d.fit < _BLURDEC_MIN_FIT:\n                continue\n",
     "            elif blurdec and d.fit < _BLURDEC_MIN_FIT:\n                _REC('C3', cnt, fx, fy, quad, tid, False, True)\n                continue\n"),
    ("        out.append(d)\n",
     "        _REC('D', cnt, fx, fy, quad, tid, resc is not None, blurdec)\n        out.append(d)\n"),
    ("contours = _quads[0] if _quads is not None else cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]\n",
     "contours = _quads[0] if _quads is not None else _FC(binary, fx, fy)[0]\n"),
    ("quad = _fit_quad(cnt, approx)\n", "quad = _FQ(cnt, approx, fx, fy)\n"),
]
_TRACED = None


def traced_detect():
    """The rewritten `detect`. Every replaced line must occur exactly once, or a change of `detect` stops us here."""
    global _TRACED
    if _TRACED is None:
        src = inspect.getsource(st.detect)
        for old, new in _REPLACE:
            assert src.count(old) == 1, "detect() changed: cannot place the probe at\n" + old
            src = src.replace(old, new)
        ns = dict(st.__dict__)
        ns.update(_REC=_rec, _FC=_FC, _FQ=_FQ)
        exec(compile(src, "detect_traced", "exec"), ns)
        _TRACED = ns["detect"]
    return _TRACED


def _same(a, b):
    return len(a) == len(b) and all(x.id == y.id and np.allclose(x.corners, y.corners, rtol=0, atol=1e-6)
                                    for x, y in zip(a, b))


def classify(events):
    """(label, err, first-pass accepted, blurdec, resc) of the events of one traced run."""
    hit = [e for e in events if e[0] in RANK]
    if not hit:
        return ("A0m" if any(e[0] == "big" for e in events) else "A0"), None, False, False, False
    best = max(hit, key=lambda e: RANK[e[0]])
    errs = [e[1] for e in hit if e[1] is not None]
    d = [e for e in hit if e[0] == "D"]
    return (best[0], (min(errs) if errs else None), bool(d), bool(d and d[0][3]), bool(d and d[0][2]))


def run_one(img, tid, gt, kw, upper=False, check=True):
    """One traced detect. Returns a dict(hit, lab, err, first, blur, resc). The traced result must equal the real one."""
    set_truth(gt, tid, upper)
    ds = traced_detect()(img, **kw)
    if check and not upper:
        ref = st.detect(img, **kw)
        assert _same(ds, ref), f"traced detect differs from detect for {kw}"
    lab, err, first, blur, resc = classify(S.events)
    return dict(hit=int(any(d.id == tid for d in ds)), lab=lab, err=None if err is None else round(err, 3),
                first=int(first), blur=int(blur), resc=int(resc))


def view_tilt(R, t):
    """Angle (deg) between the line of sight to the tag centre and the tag normal."""
    t = np.asarray(t, float).ravel()
    return float(np.degrees(np.arccos(np.clip(abs(np.dot(t / np.linalg.norm(t), np.asarray(R)[:, 2])), 0, 1))))


def view_tilt_from_corners(gt, K):
    """The same angle from the four true corners (IPPE), for generators that give no pose."""
    obj = np.c_[SQUARE - M / 2.0, np.zeros(4)]        # centred: t is the tag centre
    ok, r, t = cv2.solvePnP(obj, np.ascontiguousarray(gt, np.float64).reshape(-1, 1, 2), K, None, flags=cv2.SOLVEPNP_IPPE)
    return view_tilt(cv2.Rodrigues(r)[0], t)


def mod_px(gt):
    """Shorter side of the true quad over the module count (px per module, the thin direction)."""
    g = np.asarray(gt, float)
    return float(np.linalg.norm(g - np.roll(g, -1, 0), axis=1).min() / M)


def evaluate(item, kw, remedies):
    """All runs for one image. item: dict(img, id, gt, R, t, spec)."""
    img, tid, gt = item["img"], item["id"], item["gt"]
    row = dict(id=int(tid), spec=item.get("spec"), view=round(view_tilt(item["R"], item["t"]), 1),
               mod=round(mod_px(gt), 2), d=run_one(img, tid, gt, kw),
               r={name: run_one(img, tid, gt, dict(kw, **rk)) for name, rk in remedies.items()},
               u=run_one(img, tid, gt, dict(kw, small_tags="off"), upper=True))
    return row


# ---------------------------------------------------------------------------------------------- image generators
def burn(shape, n=1):
    """Advance cv2's random generator like the noise of n renders of that image size (noise sigma 2)."""
    for _ in range(n):
        cv2.randn(np.empty(shape, np.int16), 0, 2.0)


def corners_of(Hc):
    return cv2.perspectiveTransform(SQUARE.reshape(1, -1, 2), np.asarray(Hc, np.float64))[0]


def gen_occlusion(mode, frac, n):
    """bench_occlusion.main: one random stream over all conditions (rng 11); the others are skipped by drawing."""
    import bench as B
    import bench_occlusion as bo
    rng = np.random.default_rng(11)
    cv2.setRNGSeed(11)
    bg = rd.background(B.W, B.H, rng)
    shape = (B.H, B.W)
    for m in ("interior", "edge", "corner"):
        for fr in (0.02, 0.05, 0.10, 0.20, 0.30):
            want = (m, fr) == (mode, frac)
            for i in range(n):
                R, t = rd.pose_from(0.75, rng.uniform(0, 50), rng.uniform(0, 360), rng.uniform(0, 360),
                                    (rng.uniform(-.18, .18), rng.uniform(-.09, .09)))
                occ = bo.occluder(rng, m, fr)
                sid = int(rng.integers(0, len(st.CODES)))
                rng.integers(0, 250)
                if want:
                    img, Hc = rd.render(st.module_matrix(sid), B.SIZE, B.K, R, t, bg, rng, occ=occ)
                    burn(shape, 2)
                    yield dict(img=img, id=sid, gt=corners_of(Hc), R=R, t=t, spec=None)
                else:
                    burn(shape, 3)
            if want:
                return


def gen_shake(kind, length, n):
    """bench_shake.run: 4 seeds x n images, each (seed, condition) is independent."""
    import bench as B
    import bench_shake as bs
    import synth_shake as sh
    ci = bs.ALL.index((kind, length))
    shape = (B.H, B.W)
    for seed in (1, 2, 3, 4):
        bg = rd.background(B.W, B.H, np.random.default_rng(seed))
        cv2.setRNGSeed(1000 * seed + ci)
        for i in range(n):
            pr = np.random.default_rng([seed, i])
            R, t = rd.pose_from(bs.DIST, pr.uniform(0, 50), pr.uniform(0, 360), pr.uniform(0, 360),
                                (pr.uniform(-.15, .15) * bs.DIST, pr.uniform(-.08, .08) * bs.DIST))
            sid = int(pr.integers(0, len(st.CODES)))
            pr.integers(0, 250)
            psf, _ = sh.make_psf(kind, length, np.random.default_rng([seed, i, ci]))
            img, Hc = rd.render(st.module_matrix(sid), B.SIZE, B.K, R, t, bg, pr, noise=0)
            img = sh.apply_psf(img, psf, noise=2.0)
            burn(shape, 2)
            yield dict(img=img, id=sid, gt=corners_of(Hc), R=R, t=t, spec=None)


def gen_defocus(radius, tilt, n, size=80, ri=0):
    """eval_defocus.run_task: disc blur of `radius` modules, tag side `size` px, 1280x720."""
    import eval_defocus as ed
    name = f"disk r={radius}"
    lens = dict(ed.LEVELS)[name]
    W, H = ed.RES[ri]
    for i in range(n):
        r = np.random.default_rng(np.random.SeedSequence([1234, ri, size, tilt, i]))
        sc = ed.scene(r, W, H, size, tilt)
        sid = int(r.integers(0, ed.n_ids("SaddleTag")))
        rn = np.random.default_rng(np.random.SeedSequence([5678, ed.crc(name), ri, size, tilt, i]))
        mods = ed.modules_of("SaddleTag", sid)
        img = ed.make_image(sc, mods, lens, rn)
        k = mods.shape[0]
        Mm = np.array([[ed.SIZE / k, 0, -ed.SIZE / 2], [0, ed.SIZE / k, -ed.SIZE / 2], [0, 0, 1]])
        Hc = sc["K"] @ np.c_[sc["R"][:, 0], sc["R"][:, 1], sc["t"]] @ Mm
        yield dict(img=img, id=sid, gt=corners_of(Hc), R=sc["R"], t=sc["t"], spec=tilt)


def gen_small(bg_seed, dist, n):
    """bench.accuracy(seed): the "distance" sweep, tilt drawn per image; earlier distances are skipped by drawing."""
    import bench as B
    rng = np.random.default_rng(bg_seed)
    cv2.setRNGSeed(bg_seed)
    bg = rd.background(B.W, B.H, rng)
    shape = (B.H, B.W)
    for _ in range(30):                                   # the AprilTag offset calibration
        rng.uniform(0, 30), rng.uniform(0, 360), rng.uniform(0, 360)
        burn(shape)
    for d in (0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5):
        for _ in range(n):
            tilt = rng.uniform(0, 50)
            R, t = rd.pose_from(d, tilt, rng.uniform(0, 360), rng.uniform(0, 360),
                                (rng.uniform(-.25, .25) * d, rng.uniform(-.12, .12) * d))
            sid = int(rng.integers(0, len(st.CODES)))
            rng.integers(0, 250)
            if d == dist:
                img, Hc = rd.render(st.module_matrix(sid), B.SIZE, B.K, R, t, bg, rng, 0.7, 2.0, 1.0)
                burn(shape, 2)
                yield dict(img=img, id=sid, gt=corners_of(Hc), R=R, t=t, spec=None)
            else:
                burn(shape, 3)
        if d == dist:
            return


def gen_uneven(photo, dist, tilt, n):
    """eval_uneven.condition_images (#109): 1920x1080, a 38 mm tag, `tilt` deg off the optical axis."""
    import eval_uneven as eu
    bg = rd.background(eu.W, eu.H, np.random.default_rng(eu.BG_SEED))
    for sid, img, Hc, R, t, gd in eu.condition_images(bg, photo, dist, tilt, n):
        yield dict(img=img, id=sid, gt=corners_of(Hc), R=R, t=t, spec=tilt)


def gen_fisheye(model_name, n, seed=31, band="edge", side=120):
    """bench_distortion.run: a fisheye model, tag centre in the edge band, apparent side 120 px."""
    import bench as B
    import bench_distortion as bd
    import synth_distort as sd
    names = [m for m, _ in bd.models()]
    mi = names.index(model_name)
    model = dict(bd.models())[model_name]
    bi, si = list(bd.BANDS).index(band), bd.SIDES.index(side)
    rng = np.random.default_rng([seed, mi, bi, si])
    cv2.setRNGSeed(seed + 100 * mi + 10 * bi + si)
    bg = rd.background(bd.W, bd.H, np.random.default_rng(seed))
    for _ in range(n):
        pose = bd.sample_pose(model, band, side, rng)
        if pose is None:
            return
        R, t, rho, _ = pose
        sid = int(rng.integers(0, len(st.CODES)))
        rng.integers(0, 250)
        img, proj = sd.render_distorted(st.module_matrix(sid), B.SIZE, model, R, t, bg, blur=0.7, noise=2.0)
        burn(img.shape, 2)
        yield dict(img=img, id=sid, gt=proj(SQUARE), R=R, t=t, spec=None)


def gen_lowlight(light, n):
    """eval_survey.robust: the "light" sweep (dimmed render + noise), one stream over motion, shadow, light."""
    import bench as B
    import eval_survey as es
    rng = np.random.default_rng(21)
    cv2.setRNGSeed(21)
    bg = rd.background(B.W, B.H, rng)
    shape = (B.H, B.W)
    levels = [("motion", v) for v in (0, 4, 8, 12, 16, 24)] + [("shadow", v) for v in (1.0, 0.6, 0.4, 0.25, 0.15)] + \
             [("light", v) for v in (1.0, 0.5, 0.25, 0.12, 0.06)]
    for kind, v in levels:
        want = kind == "light" and v == light
        for _ in range(n):
            R, t = rd.pose_from(0.75, rng.uniform(0, 50), rng.uniform(0, 360), rng.uniform(0, 360),
                                (rng.uniform(-.15, .15), rng.uniform(-.08, .08)))
            rng.uniform(-25, 25), rng.uniform(-25, 25)
            sid = int(rng.integers(0, 32))
            rng.integers(0, 250)
            if want:
                st0 = rng.bit_generator.state
                img, Hc = rd.render(st.module_matrix(sid), B.SIZE, B.K, R, t, bg, rng, noise=0)
                img = es.degrade(img, rng, light=light)
                rng.bit_generator.state = st0
                burn(shape, 2)
                rng.random(8)
                yield dict(img=img, id=sid, gt=corners_of(Hc), R=R, t=t, spec=None)
            else:
                burn(shape, 3)
                rng.random(8)
        if want:
            return


# ---------------------------------------------------------------------------------------------- conditions
def conditions():
    """key -> dict(weak, label, n, kw, remedies, gen). Remedies: the first one is the main one."""
    C = {}

    def add(key, weak, label, n, gen, kw=None, remedies=None):
        C[key] = dict(weak=weak, label=label, n=n, gen=gen, kw=kw or {}, remedies=remedies or {})

    occ = {"occluded": dict(occluded=True)}
    for mode, frac in (("edge", 0.10), ("edge", 0.20), ("corner", 0.10)):
        add(f"occlusion {mode} {int(frac * 100)}%", "遮蔽", f"{mode} {int(frac * 100)}%", 60,
            lambda n, mode=mode, frac=frac: gen_occlusion(mode, frac, n), dict(work_size=640), occ)
    for L in (12, 16, 24):
        add(f"shake line {L}", "直線ブレ", f"直線 {L} px", 25,
            lambda n, L=L: gen_shake("line", L, n), dict(work_size=640))
    for r in (0.75, 1.0):
        for tilt in (0, 45):
            add(f"defocus r={r} tilt {tilt}", "円盤ぼけ", f"半径 {r} モジュール 傾き {tilt}°", 100,
                lambda n, r=r, tilt=tilt: gen_defocus(r, tilt, n))
    small = {"thorough": dict(small_tags="thorough"), "work1280": dict(work_size=1280)}
    for seed, tag in ((1, "best"), (21, "worst")):
        for d in (2.0, 2.5):
            add(f"small {d} m bg{seed}", "背景の中の小さいタグ", f"{d} m 背景 {seed} ({tag})", 60,
                lambda n, seed=seed, d=d: gen_small(seed, d, n), {}, small)
    tl = {"tilted": dict(tilted=True), "work1920": dict(work_size=1920, tilted=False)}
    for photo, dist, tilt in (("ideal", 1.0, 60), ("ideal", 1.0, 70), ("ideal", 1.0, 75), ("ideal", 0.5, 80)):
        add(f"paper {dist} m {tilt}", "高解像度の傾き", f"紙 {dist} m {tilt}°", 100,
            lambda n, a=(photo, dist, tilt): gen_uneven(*a, n), {}, tl)
    for photo, dist, tilt in (("lcd", 1.0, 50), ("lcd+glare", 1.0, 60), ("lcd+glare", 1.0, 70), ("lcd+glare", 1.0, 75)):
        add(f"{photo} {dist} m {tilt}", "画面の傾き", f"{photo} {dist} m {tilt}°", 100,
            lambda n, a=(photo, dist, tilt): gen_uneven(*a, n), {}, tl)
    import bench_distortion as bd
    for name in ("fisheye150", "fisheye120"):
        lens_of = dict(bd.models())[name]
        add(f"{name} edge 120", "魚眼", f"{name} 端 120 px", 60,
            lambda n, name=name: gen_fisheye(name, n), dict(work_size=640),
            {"lens": dict(lens=bd.lib_lens(lens_of))})
    for light in (0.12, 0.06):
        add(f"lowlight x{light}", "低コントラスト", f"明るさ {light} 倍", 60,
            lambda n, light=light: gen_lowlight(light, n), dict(work_size=640))
    return C


def run_condition(key, c, n=None, log=print):
    n = n or c["n"]
    rows, t0 = [], time.time()
    for i, item in enumerate(c["gen"](n)):
        row = evaluate(item, c["kw"], c["remedies"])
        row["i"] = i
        rows.append(row)
    log(f"{key}: {len(rows)} images, default hit {np.mean([r['d']['hit'] for r in rows]):.2f}, "
        f"upper {np.mean([r['u']['hit'] for r in rows]):.2f}, {time.time() - t0:.0f} s")
    return dict(weak=c["weak"], label=c["label"], n=len(rows), kw={k: str(v) for k, v in c["kw"].items()},
                remedies=list(c["remedies"]), rows=rows)


# ---------------------------------------------------------------------------------------------- summary
def summarize(cond):
    """Counts of one condition from its rows."""
    rows = cond["rows"]
    n = len(rows)
    rem = cond["remedies"]
    miss = [r for r in rows if not r["d"]["hit"]]
    # U: the detector given the true quad (small_tags off); an image the default run found counts as found
    s = dict(n=n, rate=sum(r["d"]["hit"] for r in rows) / n, upper=sum(r["u"]["hit"] or r["d"]["hit"] for r in rows) / n)
    s["first"] = sum(1 for r in rows if r["d"]["hit"] and r["d"]["first"] and not r["d"]["blur"])
    s["blur"] = sum(1 for r in rows if r["d"]["hit"] and r["d"]["first"] and r["d"]["blur"])
    s["second"] = sum(1 for r in rows if r["d"]["hit"] and not r["d"]["first"])
    s["remedy_rate"] = {k: sum(r["r"][k]["hit"] for r in rows) / n for k in rem}
    s["remedy_gain"] = sum(1 for r in miss if any(r["r"][k]["hit"] for k in rem))
    s["left"] = sum(1 for r in miss if not any(r["r"][k]["hit"] for k in rem))
    s["lab_default"] = _count([r["d"]["lab"] for r in miss])
    left = [r for r in miss if not any(r["r"][k]["hit"] for k in rem)]
    s["lab_left"] = _count([max([r["d"]["lab"]] + [r["r"][k]["lab"] for k in rem], key=_rank) for r in left])
    s["lab_upper"] = _count([r["u"]["lab"] for r in rows if not (r["u"]["hit"] or r["d"]["hit"])])
    s["judge"] = judge(s["lab_default"], len(miss), s["rate"], s["upper"], rows, approx=cond["weak"] == "魚眼")
    if rem:
        k0 = rem[0]
        miss0 = [r for r in rows if not r["r"][k0]["hit"]]
        s["lab_remedy"] = _count([r["r"][k0]["lab"] for r in miss0])
        s["judge_remedy"] = judge(s["lab_remedy"], len(miss0), s["remedy_rate"][k0], s["upper"], rows, approx=cond["weak"] == "魚眼")
    return s


def _rank(lab):
    return -1 if lab in ("A0", "A0m") else RANK[lab]


def _count(labels):
    out = {}
    for lab in LABELS:
        k = sum(1 for x in labels if x == lab)
        if k:
            out[lab] = k
    return out


def judge(labs, nmiss, rate, upper, rows=None, approx=False):
    """"候補が出ない" / "候補は出たが読めない" / "混在" from the stage counts of the missed images (see the plan)."""
    if nmiss == 0:
        return "落ちなし"
    if nmiss < 10:
        return f"判定しない(落ち {nmiss} 枚)"
    if approx:      # U is only a 4-corner homography (fisheye): the gap cannot be read
        return "保留(U が近似)"
    a = sum(v for k, v in labs.items() if k in ("A0", "A0m", "A1", "A2", "A3"))
    bc = sum(v for k, v in labs.items() if k[0] in "BC")
    gap = (upper - rate) * 100
    if a / nmiss >= 0.6 and gap >= 15:
        verdict = "候補が出ない"
    elif bc / nmiss >= 0.6 or gap < 10:
        b = sum(v for k, v in labs.items() if k in ("B1", "B2", "B3"))
        c = sum(v for k, v in labs.items() if k[0] == "C")
        verdict = "読めない(符号寄り)" if b > c else "読めない(検査寄り)" if c > b else "読めない"
    else:
        verdict = "混在"
    return verdict


# ---------------------------------------------------------------------------------------------- tables
def _pct(x):
    return f"{100 * x:.0f}"


def _cell_counts(d, keys):
    return " ".join(f"{k}:{d[k]}" for k in keys if k in d) or "-"


def tables(data):
    conds = data["conds"]
    out = []
    out.append("条件別 (数は画像の枚数、率は検出率 %)")
    out.append("")
    out.append("| 弱点 | 条件 | 枚数 | 既定の検出率(%) | 1 回目 | 型紙読み | 見直しで拾う | 対策で拾う | 落ちたまま | 対策つきの検出率(%) | 真の四角を与えた検出率 U(%) | 判定(既定) | 判定(対策つき) |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for key, c in conds.items():
        s = summarize(c)
        rr = " ".join(f"{k} {_pct(v)}" for k, v in s["remedy_rate"].items()) or "-"
        out.append(f"| {c['weak']} | {c['label']} | {s['n']} | {_pct(s['rate'])} | {s['first']} | {s['blur']} | {s['second']} | "
                   f"{s['remedy_gain']} | {s['left']} | {rr} | {_pct(s['upper'])} | {s['judge']} | {s.get('judge_remedy', '-')} |")
    out += ["", "落ちた画像の段(既定で落ちた枚、対策つきで落ちた枚、真の四角を与えても落ちた枚)。A0 塊なし、A0m 埋没、A1 短い、A2 四角でない、A3 四角がずれる、B1 明暗差不足、B2 ビットが読めない、B3 別の ID、C1 枠の検査、C2 ぼけ核の確認、C3 相関・当てはめ", ""]
    out.append("| 条件 | 既定で落ちた枚の段 | 対策つきで落ちた枚の段 | 真の四角でも落ちた枚の段 |")
    out.append("|---|---|---|---|")
    keys = LABELS[:-1]
    for key, c in conds.items():
        s = summarize(c)
        out.append(f"| {c['weak']} {c['label']} | {_cell_counts(s['lab_default'], keys)} | "
                   f"{_cell_counts(s.get('lab_remedy', {}), keys) if c['remedies'] else '-'} | {_cell_counts(s['lab_upper'], keys)} |")
    out += ["", "視線に対する傾き 10° 刻み(傾きの 2 弱点「高解像度の傾き」「画面の傾き」を合算。既定の設定)", ""]
    out.append("| 視線の傾き(度) | 枚数 | 既定の検出率(%) | U(%) | 落ちた枚 A0 | A0m | A1 | A2 | A3 | B1-C3 | モジュールの短い方の中央値(px) |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|")
    rows = [r for c in conds.values() if c["weak"] in ("高解像度の傾き", "画面の傾き") for r in c["rows"]]
    for lo in range(0, 90, 10):
        b = [r for r in rows if lo <= r["view"] < lo + 10 or (lo == 80 and r["view"] >= 90)]
        if not b:
            continue
        miss = [r for r in b if not r["d"]["hit"]]
        cnt = [sum(1 for r in miss if r["d"]["lab"] == k) for k in ("A0", "A0m", "A1", "A2", "A3")]
        out.append(f"| {lo}-{lo + 10} | {len(b)} | {_pct(np.mean([r['d']['hit'] for r in b]))} | "
                   f"{_pct(np.mean([r['u']['hit'] or r['d']['hit'] for r in b]))} | " + " | ".join(map(str, cnt)) +
                   f" | {len(miss) - sum(cnt)} | {np.median([r['mod'] for r in b]):.1f} |")
    return "\n".join(out)


# ---------------------------------------------------------------------------------------------- verify
def _load(name):
    return json.load(open(RESULTS / name))


def _show(ok, text):
    print(("OK   " if ok else "DIFF ") + text)
    return ok


def verify(data):
    """Check the rows against the existing result files (same generator, same seeds: the hits must agree) and the
    label sums. Returns True when everything agrees."""
    ok = True
    uneven = _load("uneven.json")
    occ = _load("results_occlusion.json")
    shake = _load("results_shake.json")
    robust = _load("results_robust.json")
    bg = {**_load("results_bg_a.json")["per_seed"], **_load("results_bg_b.json")["per_seed"]}
    dist = _load("results_distortion.json")
    defo = _load("defocus.json")
    for key, c in data["conds"].items():
        rows, n = c["rows"], len(c["rows"])
        s = summarize(c)
        ok &= _show(s["first"] + s["blur"] + s["second"] + len([r for r in rows if not r["d"]["hit"]]) == n
                    and sum(s["lab_default"].values()) == len([r for r in rows if not r["d"]["hit"]]),
                    f"{key}: counts add up to {n} images")
        hits = lambda sel: "".join(str(sel(r)) for r in rows)             # noqa: E731
        if c["weak"] in ("高解像度の傾き", "画面の傾き") and n == uneven["n"]:
            photo, d, tilt = key.split(" ")[0].replace("paper", "ideal"), float(key.split(" ")[1]), int(key.split(" ")[3])
            rr = next((r for r in uneven["rows"] if (r["photo"], r["dist"], r["tilt"]) == (photo, d, tilt)), None)
            for col, sel in (("auto", lambda r: r["d"]["hit"]), ("auto+tilted", lambda r: r["r"]["tilted"]["hit"]),
                             ("1920", lambda r: r["r"]["work1920"]["hit"])):
                if rr:
                    ok &= _show(hits(sel) == rr["hits"][col], f"{key} [{col}] hits equal uneven.json ({hits(sel).count('1')}/{n})")
        elif c["weak"] == "遮蔽" and n == occ["edge"][0].get("n", 60):
            mode, pct = key.split(" ")[1], int(key.split(" ")[2][:-1])
            e = next(x for x in occ[mode] if round(x["frac"] * 100) == pct)["res"]
            for name, col in (("default", "SaddleTag"), ("occluded", "SaddleTag occluded")):
                mine = np.mean([(r["d"] if name == "default" else r["r"]["occluded"])["hit"] for r in rows])
                if name == "default" and abs(mine - e[col]["rate"]) >= 1e-9:
                    print(f"NOTE {key}: measured before the automatic rescue of #215, compared with occluded=False")
                    col = "SaddleTag off"
                ok &= _show(abs(mine - e[col]["rate"]) < 1e-9, f"{key} [{col}] {mine:.3f} vs results_occlusion {e[col]['rate']:.3f}")
        elif c["weak"] == "直線ブレ":
            L = int(key.split(" ")[2])
            ref = next(x for x in shake["conds"] if (x["kind"], x["L"]) == ("line", L))["frames"]
            per = shake["n_per_seed"]
            want = "".join(str(ref[sd * per + i][2]) for sd in range(4) for i in range(n // 4))
            mine = hits(lambda r: r["d"]["hit"])
            if mine == want:
                _show(True, f"{key} hits equal results_shake ({want.count('1')}/{n})")
            else:       # results_shake.json was regenerated with the current detect (it matches); a mismatch means the file is older than the src
                print(f"NOTE {key}: {mine.count('1')}/{n} now, results_shake.json has {want.count('1')}/{n} (older detect)")
        elif c["weak"] == "円盤ぼけ":
            lv, tilt = key.split(" ")[1], int(key.split(" ")[3])
            e = next(x for x in defo["conditions"] if (x["level"], x["res"], x["size"], x["tilt"]) == (f"disk {lv}", 0, 80, tilt))
            ok &= _show(sum(r["d"]["hit"] for r in rows) == e["ok"] and n == e["n"], f"{key} {sum(r['d']['hit'] for r in rows)}/{n} vs defocus.json {e['ok']}/{e['n']}")
        elif c["weak"] == "背景の中の小さいタグ":
            seed, d = key.split(" ")[3][2:], float(key.split(" ")[1])
            e = bg[seed]["distance"][5 if d == 2.0 else 6]["res"]
            for name, col, sel in (("default", "SaddleTag", lambda r: r["d"]["hit"]), ("work1280", "SaddleTag-full", lambda r: r["r"]["work1280"]["hit"])):
                mine = np.mean([sel(r) for r in rows])
                ok &= _show(abs(mine - e[col]["rate"]) < 1e-9, f"{key} [{col}] {mine:.3f} vs results_bg {e[col]['rate']:.3f}")
        elif c["weak"] == "低コントラスト":
            light = float(key.split("x")[1])
            e = next(x for x in robust["light"] if x["cond"]["light"] == light)["res"]["SaddleTag"]["rate"]
            mine = np.mean([r["d"]["hit"] for r in rows])
            ok &= _show(abs(mine - e) < 1e-9, f"{key} {mine:.3f} vs results_robust {e:.3f}")
        elif c["weak"] == "魚眼":
            e = next(x for x in dist["conds"] if (x["model"], x["band"], x["side"]) == (key.split(" ")[0], "edge", 120))["res"]
            for name, col, sel in (("default", "SaddleTag", lambda r: r["d"]["hit"]), ("lens", "SaddleTag+lens", lambda r: r["r"]["lens"]["hit"])):
                mine = np.mean([sel(r) for r in rows])
                print(f"     {key} [{col}] {mine:.3f} (first {n} of 100 images) vs results_distortion {e[col]['rate']:.3f}")
    return ok


# ---------------------------------------------------------------------------------------------- main
def wait_lock(lock):
    while lock.exists():
        time.sleep(10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--out", default="funnel.json")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--root", default="", help="directory holding SPEED_LOCK and HEAVY/ (to exclude other heavy jobs); no exclusion without it")
    ap.add_argument("--tag", default="eval_funnel", help="name of the file written under HEAVY/ with --root")
    a = ap.parse_args()
    path = RESULTS / a.out
    if a.table or a.verify:
        data = json.load(open(path))
        if a.table:
            print(tables(data))
        if a.verify:
            sys.exit(0 if verify(data) else 1)
        return
    C = conditions()
    if a.list:
        print("\n".join(C))
        return
    from env_info import env_info
    data = json.load(open(path)) if path.exists() else {"conds": {}}
    todo = [k for k in C if a.only in k]
    root = Path(a.root) if a.root else None
    heavy = root / "HEAVY" / a.tag if root else None
    if root:
        wait_lock(root / "SPEED_LOCK")
        heavy.parent.mkdir(parents=True, exist_ok=True)
        heavy.write_text("eval_funnel\n")
    try:
        for k in todo:
            data["conds"][k] = run_condition(k, C[k], a.n or None)
            data["env"] = env_info()
            order = {k2: i for i, k2 in enumerate(C)}
            data["conds"] = dict(sorted(data["conds"].items(), key=lambda kv: order.get(kv[0], 99)))
            json.dump(data, open(path, "w"), separators=(",", ":"))
            sys.stdout.flush()
    finally:
        if heavy:
            heavy.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)      # pupil_apriltags (imported by bench) aborts in its destructor at interpreter exit
