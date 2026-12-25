"""Tags seen in a mirror / through their back (#207): how often are they returned as another ID, and does the check that
drops them cost readings of ordinary tags? Every scene is rendered once and read as it is ("front") and flipped left to
right ("mirror"). Synthetic images only.

usage: PYTHONPATH=src python benchmarks/eval_mirror.py --seed 777 [--n 64] [--jobs 6] [--out x.json]
Compare two versions by running it with the same seed and PYTHONPATH pointing at each of them. results/mirror.json holds
the two --out files (seed 40417) under "before" (src of c40a6ef, release 0.6.0) and "after" (with the check)."""
import argparse
import collections
import json
import multiprocessing as mp

import cv2
import numpy as np

import saddletag as st
from saddletag import render as rd

W, H, F = 640, 480, 700.0
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])
QUAL = {"clean": (0.7, 2), "noise": (0.7, 10), "blur": (1.5, 3), "both": (1.3, 8)}      # Gaussian blur, noise [px, grey]
SETS = {                                       # name: (tag sizes [px], tilts [deg], qualities, detect() options)
    "basic": ((20, 28, 40, 64), (0, 45, 60, 70), tuple(QUAL), {}),
    "defocus": ((32, 48, 80), (0, 50, 65), (0.5, 0.75, 1.0, 1.2), {"strong_blur": True}),    # disc radius [modules]
    "motion": ((32, 48, 80), (0, 50, 65), (1.0, 1.5, 2.0), {"strong_blur": True}),           # streak length [modules]
    "occluded": ((32, 48, 80), (0, 50, 65), (0.15, 0.25, 0.35), {"occluded": True}),         # covered part of the side
    "tracker": ((40,), (50,), (0,), None),     # 20 frames per scene, moving 6 px / frame
}
NFRAME = 20


def disc(r):
    a = int(np.ceil(r)) + 1
    y, x = np.mgrid[-a:a + 1, -a:a + 1]
    k = np.clip(r + 0.5 - np.hypot(x, y), 0, 1)
    return k / k.sum()


def streak(length, th):
    a = int(length / 2) + 2
    k = np.zeros((2 * a + 1, 2 * a + 1))
    for t in np.linspace(-length / 2, length / 2, 200):
        x, y = a + t * np.cos(th), a + t * np.sin(th)
        x0, y0 = int(x), int(y)
        u, v = x - x0, y - y0
        k[y0, x0] += (1 - u) * (1 - v)
        k[y0, x0 + 1] += u * (1 - v)
        k[y0 + 1, x0] += (1 - u) * v
        k[y0 + 1, x0 + 1] += u * v
    return k / k.sum()


def occluder(a, r):
    """A grey bar from the left, a patch inside the tag or a covered corner."""
    x, y = r.uniform(0.1, 0.9 - a, 2)
    g = int(r.integers(20, 230))
    return [(-0.1, y, a, y + 1.5 * a, g), (x, y, x + 1.3 * a, y + a, g), (-0.1, -0.1, a, a, g)][int(r.integers(3))]


def pose(px, tilt, az, roll, c):
    R, t = rd.pose_from(F / px, tilt, az, roll)
    t = t.copy()
    t[:2] = (np.asarray(c) - (W / 2, H / 2)) / px
    return R, t


def frames(seed, name, px, tilt, q, i):
    """[(image, tag centre)] of one scene."""
    r = np.random.default_rng([seed, list(SETS).index(name), px, tilt, int(100 * q) if name != "basic" else list(QUAL).index(q), i])
    cv2.setRNGSeed(int(r.integers(1, 2 ** 31 - 1)))
    mods = st.module_matrix(i % 32)
    az, roll = r.uniform(0, 360, 2)
    bg = rd.background(W, H, r, clutter=i % 2 == 0)
    if name == "tracker":
        cs = [np.array([200.0 + 6 * f, 240.0]) for f in range(NFRAME)]
        return [(rd.render(mods, 1.0, K, *pose(px, tilt, az, roll + f, c), bg, r, blur=0.8, noise=8)[0], c)
                for f, c in enumerate(cs)]
    c = r.uniform((90, 90), (W - 90, H - 90))
    R, t = pose(px, tilt, az, roll, c)
    if name == "basic":
        blur, noise = QUAL[q]
        return [(rd.render(mods, 1.0, K, R, t, bg, r, blur=blur, noise=noise)[0], c)]
    occ = occluder(q, r) if name == "occluded" else None
    img = rd.render(mods, 1.0, K, R, t, bg, r, blur=0.6, noise=0, occ=occ)[0]
    if name != "occluded":
        img = cv2.filter2D(img, -1, disc(q * px / 10) if name == "defocus" else streak(q * px / 10, r.uniform(0, np.pi)))
    n = np.empty(img.shape, np.int16)
    cv2.randn(n, 0, float(r.choice([2, 5, 8])))
    return [(cv2.add(img, n, dtype=cv2.CV_8U), c)]


def work(a):
    w, nw, seed, n = a
    cv2.setNumThreads(1)
    C, j = collections.Counter(), -1
    for name, (sizes, tilts, quals, kw) in SETS.items():
        for px, tilt, q, i in ((p, t, q, i) for p in sizes for t in tilts for q in quals for i in range(n)):
            j += 1
            if j % nw != w:
                continue
            fr = frames(seed, name, px, tilt, q, i)
            for side in ("front", "mirror"):
                trk = st.Tracker() if kw is None else None
                for img, c in fr:
                    if side == "mirror":
                        img, c = cv2.flip(img, 1), np.array([W - 1 - c[0], c[1]])
                    C[name, side, "n"] += 1
                    for d in trk.update(img) if trk else st.detect(img, **kw):
                        near = np.linalg.norm(d.corners.mean(0) - c) < 0.5 * px
                        C[name, side, "away" if not near else "same" if d.id == i % 32 else "other"] += 1
                        if near and d.id != i % 32 and d.hamming == 0:
                            C[name, side, "other_hamming0"] += 1
    return C


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n", type=int, default=64, help="scenes per condition; a multiple of 32 uses every ID equally")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out")
    a = ap.parse_args()
    C = collections.Counter()
    with mp.get_context("spawn").Pool(a.jobs) as pool:
        for c in pool.imap_unordered(work, [(w, 4 * a.jobs, a.seed, a.n) for w in range(4 * a.jobs)]):
            C.update(c)
    res = {name: {side: {k: C[name, side, k] for k in ("n", "same", "other", "other_hamming0", "away")} for side in ("front", "mirror")}
           for name in SETS}
    for name, v in res.items():
        print(f"{name:9s}", v)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(dict(seed=a.seed, n=a.n, sets=res), f, indent=1)


if __name__ == "__main__":
    main()
