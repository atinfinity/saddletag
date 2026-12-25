"""The automatic extra looks of detect() in a frame where nothing was found (#212): the default against the same call with
strong_blur=False, backlight=False, far_tags=False, on the same images.

    uv run --group bench python benchmarks/eval_auto_look.py SEED N [--photos DIR] [--out OUT.json]

Synthetic images, N per condition; a condition's reading rate counts the images in which the right ID was found, "extra" is
every other detection. DIR (not in the repository): photographs without tags, read at a long side of 1280 and 1920 px.
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

import cv2
import eval_backlight as bl
import eval_camera_still as ec
import eval_far_thin as e
import numpy as np
import synth_shake as sh

import saddletag as st
from saddletag import render as rd

OFF = dict(strong_blur=False, backlight=False, far_tags=False)
MODES = {"off": OFF, "default": {}, "default, strong_blur=False": dict(strong_blur=False)}
SCREEN = [("screen", p, t) for p in e.eu.PHOTOS for t in (60, 70, 75, 80)]      # a tag on a screen, 1.0 m, 1080p
STILL = [("still", s, t, g) for s in (12, 16, 20, 24, 32) for t in (0, 45, 60) for g in (2, 8)]     # size px, tilt, noise
BACK = [("back", lv, s, t, ly) for lv in ("control", "EV-3", "EV-4", "EV-5", "EV-6") for s in (24, 48, 96) for t in (0, 45)
        for ly in bl.LAYOUTS]
BLUR = [("blur", s, n, t) for s in (24, 48, 96) for n in (8, 16, 24) for t in (0, 45)]      # size px, streak px, tilt
NONE = [("none", b, g) for b in (720, 1080) for g in (2, 8)] + [("noback", lv) for lv in ("EV-3", "EV-5")]
ALL = SCREEN + STILL + BACK + BLUR + NONE
# the pooled conditions of the acceptance criteria and the least gain in points
GOALS = {
    "screen, tilt 60 to 80": (9, lambda c: c[0] == "screen"),
    "still, 16 to 24 px": (19, lambda c: c[0] == "still" and c[1] in (16, 20, 24)),
    "backlight EV-3 to EV-5, 48 and 96 px": (21, lambda c: c[0] == "back" and c[1] in ("EV-3", "EV-4", "EV-5") and c[2] >= 48),
    "blur 16 and 24 px, 96 px tag": (10, lambda c: c[0] == "blur" and c[1] == 96 and c[2] >= 16),
}


def image(c, i, seed):
    """(gray, IDs in it) of condition c, image i."""
    r = np.random.default_rng([seed, ALL.index(c), i])
    cv2.setRNGSeed(int(r.integers(1, 2 ** 31 - 1)))
    tid = int(r.integers(0, len(st.CODES)))
    if c[0] == "screen":
        bg = rd.background(1920, 1080, r)
        t, im = next(e.eu.condition_images(bg, c[1], 1.0, c[2], 1, seed=[seed, i, ALL.index(c)]))[:2]
        return im, [t]
    if c[0] == "none":
        return e.image(c, i, seed)
    if c[0] == "still":
        return ec.to_u8(ec.base_image(ec.scene(r, 1280, 720, c[1], c[2]), st.module_matrix(tid), c[3], 0, r)), [tid]
    if c[0] == "back":
        return bl.make_image(bl.scene(r, 1280, 720, c[2], c[3], c[4]), st.module_matrix(tid), bl.LEVEL[c[1]], r), [tid]
    if c[0] == "noback":
        return bl.make_image(bl.scene(r, 1280, 720, 48, 0, bl.LAYOUTS[i % 2]), None, bl.LEVEL[c[1]], r), []
    im = ec.to_u8(ec.base_image(ec.scene(r, 1280, 720, c[1], c[3]), st.module_matrix(tid), 0.01, 0, r))
    return sh.apply_psf(im, sh.make_psf("line", c[2], r)[0], 2.0), [tid]


def count(img, ids):
    """[found, extra] of each mode, and whether the default changed a frame that is read without it."""
    dets = [st.detect(img, **kw) for kw in MODES.values()]
    row = [[int(bool(ids) and any(d.id == ids[0] for d in ds)), len(ds) - len({d.id for d in ds} & set(ids))] for ds in dets]
    key = [[(d.id, d.hamming, d.corners.tobytes()) for d in ds] for ds in dets]
    return row, bool(dets[0]) and key[0] != key[1]


def work(a):
    c, lo, hi, seed = a
    cv2.setNumThreads(1)
    return c, [count(*image(c, i, seed)) for i in range(lo, hi)]


def photo(p):
    cv2.setNumThreads(1)
    g = cv2.imread(str(p), 0)
    return p.name, [count(cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), [])
                    for s in (1280 / max(g.shape), 1920 / max(g.shape))]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("seed", type=int)
    ap.add_argument("n", type=int)
    ap.add_argument("--photos")
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    R = {c: [] for c in ALL}
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for c, r in pool.imap_unordered(work, [(c, i, min(i + 5, a.n), a.seed) for c in ALL for i in range(0, a.n, 5)]):
            R[c] += r
        files = sorted(p for p in Path(a.photos).expanduser().rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")) if a.photos else []
        ph = pool.map(photo, files, 4)
    rows = [dict(cond=list(c), n=len(r), found=np.sum([x[0] for x in r], 0)[:, 0].tolist(),
                 extra=np.sum([x[0] for x in r], 0)[:, 1].tolist(), changed=sum(x[1] for x in r)) for c, r in R.items()]
    goals = {}
    for k, (least, f) in GOALS.items():
        s = [r for r, c in zip(rows, ALL) if f(c)]
        off, on = (100.0 * sum(r["found"][j] for r in s) / sum(r["n"] for r in s) for j in (0, 1))
        more = [round(100.0 * sum(r["found"][j] for r in s) / sum(r["n"] for r in s), 1) for j in range(2, len(MODES))]
        goals[k] = dict(off=round(off, 1), default=round(on, 1), gain=round(on - off, 1), least=least, ok=on - off >= least, others=more)
        print(f"{k:40} {off:5.1f} -> {on:5.1f} %  (+{on - off:.1f}, least +{least})  {more}")
    res = dict(seed=a.seed, n=a.n, modes=list(MODES), images=sum(r["n"] for r in rows), goals=goals,
               lower=[r["cond"] for r in rows if r["found"][1] < r["found"][0]], extra=np.sum([r["extra"] for r in rows], 0).tolist(),
               changed=sum(r["changed"] for r in rows),
               photos=dict(files=len(ph), images=sum(len(x) for _, x in ph),
                           extra=np.sum([y[0] for _, x in ph for y in x], 0)[:, 1].tolist() if ph else [],
                           with_extra=[n for n, x in ph if any(y[0][1][1] for y in x)]), rows=rows)
    print({k: v for k, v in res.items() if k not in ("rows", "goals")})
    if a.out:
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
