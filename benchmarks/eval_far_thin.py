"""Strongly tilted and small tags with detect(far_tags=True) (#210): the reading rate of two versions on the same images.
Synthetic images; --photos adds the frames of a folder without tags (long side 1280 and 1920), which count wrong reads only.

usage: PYTHONPATH=src python benchmarks/eval_far_thin.py --seed 777 [--ref OTHER/src] [--n 100] [--jobs 6] [--photos DIR] [--out x.json]
The version on PYTHONPATH is "after", the one of --ref "before". results/far_thin.json: seed 70901, before = src of 9b93573."""
import argparse
import glob
import importlib.util
import json
import multiprocessing as mp
import os
import sys

import cv2
import eval_camera_still as ec
import eval_multi as em
import eval_uneven as eu
import numpy as np

import saddletag as st
from saddletag import render as rd

SCREEN = [("screen", p, t) for p in eu.PHOTOS for t in eu.TILTS]                       # 1920x1080, 38 mm, 1.0 m
STILL = [("still", s, t, g) for s in (16, 20, 24, 32, 48) for t in (0, 45, 60) for g in (2, 8)]     # 1280x720: size, tilt, noise
NEAR = [("near", s, t, b, q) for s in (16, 20, 24, 32) for t in (0, 45, 60) for b in ("plain", "busy") for q in em.QUAL]
NONE = [("none", b, g) for b in (720, 1080) for g in (2, 8)]                           # no tag


def load(src):
    path = os.path.join(src, "saddletag", "__init__.py")
    spec = importlib.util.spec_from_file_location("st_before", path, submodule_search_locations=[os.path.dirname(path)])
    m = importlib.util.module_from_spec(spec)
    sys.modules["st_before"] = m
    spec.loader.exec_module(m)
    return m


def image(c, i, seed):
    """(image, [ids], centre of the small tag or None) of image i of condition c."""
    key = [seed, (SCREEN + STILL + NEAR + NONE).index(c), i]
    r = np.random.default_rng(key)
    cv2.setRNGSeed(int(r.integers(1, 2 ** 31 - 1)))
    if c[0] == "screen":
        bg = rd.background(eu.W, eu.H, r)
        tid, img = next(eu.condition_images(bg, c[1], 1.0, c[2], 1, seed=key))[:2]
        return img, [tid]
    if c[0] == "near":
        sc, nz = em.scene(seed, 720, c[1], c[2], i), em.noise(seed, 720, c[1], c[2], i)
        img, near = em.with_near(em.small_img(sc, nz, "SaddleTag", c[3], c[4]), nz, c[4], "SaddleTag", sc, em.layout_pos("far", sc, 1280, 720))
        return img, [sc["ids"]["SaddleTag"], near[0][0]]
    w, h = (1920, 1080) if c[1] == 1080 else (1280, 720)
    sc, tid = ec.scene(r, w, h, *((24, 0) if c[0] == "none" else c[1:3])), int(r.integers(0, len(st.CODES)))
    mods = None if c[0] == "none" else st.module_matrix(tid)
    return ec.to_u8(ec.base_image(sc, mods, c[-1], 0, r)), [] if c[0] == "none" else [tid]


def count(m, img, ids):
    """(the small tag is read, reads that are no tag of the image or a second read of one)"""
    got = [d.id for d in m.detect(img, far_tags=True)]
    return int(bool(ids) and ids[0] in got), len(got) - len(set(got) & set(ids))


def work(a):
    c, lo, hi, seed, ref = a
    cv2.setNumThreads(1)
    vs = ([load(ref)] if ref else []) + [st]
    return c, [[count(m, *im) for m in vs] for im in (image(c, i, seed) for i in range(lo, hi))]


def photo(a):
    p, ref = a
    cv2.setNumThreads(1)
    g = cv2.imread(p, 0)
    if g is None:
        return None
    vs = ([load(ref)] if ref else []) + [st]
    ims = [cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for s in (n / max(g.shape) for n in (1280, 1920))]
    return [sum(count(m, im, [])[1] for im in ims) for m in vs]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--ref")
    ap.add_argument("--n", type=int, default=100, help="images per condition")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--photos")
    ap.add_argument("--out")
    a = ap.parse_args()
    names = (["before"] if a.ref else []) + ["after"]
    conds, step = SCREEN + STILL + NEAR + NONE, 10
    rows = {c: [] for c in conds}
    with mp.get_context("spawn").Pool(a.jobs) as pool:
        for c, r in pool.imap_unordered(work, [(c, i, min(i + step, a.n), a.seed, a.ref) for c in conds for i in range(0, a.n, step)]):
            rows[c] += r
        ph = []
        if a.photos:
            fs = sorted(p for p in glob.glob(os.path.join(a.photos, "**", "*"), recursive=True) if p.lower().endswith((".jpg", ".jpeg", ".png")))
            ph = [r for r in pool.imap_unordered(photo, [(p, a.ref) for p in fs], chunksize=4) if r]
    res = {}
    for c in conds:
        v = np.array(rows[c])                                                          # image, version, (read, extra)
        res[" ".join(map(str, c))] = dict(n=len(v), **{k: dict(read=int(v[:, j, 0].sum()), extra=int(v[:, j, 1].sum())) for j, k in enumerate(names)})
        print(" ".join(map(str, c)).ljust(28), *(f"{k} {100 * v[:, j, 0].mean():5.1f} (extra {v[:, j, 1].sum()})" for j, k in enumerate(names)))
    photos = dict(n=len(ph), **{k: int(sum(r[j] for r in ph)) for j, k in enumerate(names)})
    print("photos", photos)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(dict(seed=a.seed, n=a.n, sets=res, photos=photos), f, indent=1)


if __name__ == "__main__":
    main()
