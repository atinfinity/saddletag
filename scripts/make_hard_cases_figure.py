"""Render the "hard conditions" figure of docs/user/evaluation.md: 7 conditions, 20 seeded synthetic images each.

    uv run python scripts/make_hard_cases_figure.py [--out docs/saddletag_hard_cases.png]

The FIRST image of each condition is shown (no picking of successful ones); the tile also says
how many of the 20 images were detected with the right ID and corners (mean error < TOL px).
Synthetic images only; nothing here has been checked with a real camera.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import make_readme_figure as base  # noqa: E402

import saddletag as st  # noqa: E402
from saddletag import render as rd  # noqa: E402

W, H, F, K, SIZE, QUANT = base.W, base.H, base.F, base.K, base.SIZE, base.QUANT
SEED = 30
N = 20                  # images per condition
TOL = 3.0               # mean corner error [px] allowed for "correct"
TILE = 300
DIST, BLUR, NOISE = 0.75, 0.7, 2.0
# name shown on the tile, parameters (dist / blur / gain / tilt: None = random 0-50 deg / motion px / occlusion fraction)
CONDITIONS = [
    ("blur sigma 3 px", dict(blur=3.0)),
    ("motion 12 px", dict(motion=12.0)),
    ("gain x1.7", dict(gain=1.7, blur=1.0)),
    ("occluded 20%", dict(occ=0.20)),
    ("2.5 m", dict(dist=2.5)),
    ("tilt 60 deg", dict(tilt=60.0)),
    ("tilt 75, tilted=True", dict(tilt=75.0, tilted=True, los=True)),   # only this one is judged with detect(tilted=True)
]
COLS = 4
THOROUGH = {"2.5 m"}      # conditions whose same 20 images are also counted with small_tags="thorough" (not drawn)
DEFAULT_TOO = {"tilt 75, tilted=True"}   # conditions whose same 20 images are also counted with the default detect() (not drawn)


def motion_blur(img, rng, motion):
    """Linear motion blur of `motion` px in a random direction (same kernel as benchmarks/eval_survey.py)."""
    n = int(np.ceil(motion)) | 1
    ker = np.zeros((n + 2, n + 2), np.float32)
    a = rng.uniform(0, np.pi)
    c = (n + 1) / 2.0
    d = np.array([np.cos(a), np.sin(a)]) * motion / 2
    cv2.line(ker, tuple(np.round((c - d) * 16).astype(int)), tuple(np.round((c + d) * 16).astype(int)),
             1.0, 1, cv2.LINE_AA, 4)
    return cv2.filter2D(img, -1, ker / ker.sum())


def interior_occluder(rng, frac):
    """Rectangle of area `frac` inside the black border, in tag units (as benchmarks/bench_occlusion.py)."""
    asp = rng.uniform(0.5, 2.0)
    w, h = np.sqrt(frac * asp), np.sqrt(frac / asp)
    lo, hi = 0.13, 0.87
    w, h = min(w, hi - lo), min(h, hi - lo)
    x = rng.uniform(lo, hi - w)
    y = rng.uniform(lo, hi - h)
    r = [x, y, x + w, y + h]
    for _ in range(int(rng.integers(0, 4))):
        r = [1 - r[3], r[0], 1 - r[1], r[2]]
    return (*r, int(rng.integers(60, 200)))


def make_image(bg, rng, p):
    """One synthetic image. Returns (gray, tag id, Hc: tag modules -> image px)."""
    dist = p.get("dist", DIST)
    tilt = p["tilt"] if "tilt" in p else rng.uniform(0, 50)
    R, t = rd.pose_from(dist, tilt, rng.uniform(0, 360), rng.uniform(0, 360),
                        (rng.uniform(-.25, .25) * dist, rng.uniform(-.12, .12) * dist))
    if p.get("los"):
        # tilt measured from the line of sight, not the optical axis: with the offset above, an axis tilt of 75 deg
        # can be ~90 deg from the camera ray (edge-on).  Rotate the tilted tag so its normal is `tilt` from the ray.
        d = t / np.linalg.norm(t)
        ax = np.cross([0, 0, 1.0], d)
        ang = np.arctan2(np.linalg.norm(ax), d[2])
        Ra, _ = cv2.Rodrigues(ax / np.linalg.norm(ax) * ang)
        R = Ra @ R
    occ = interior_occluder(rng, p["occ"]) if "occ" in p else None
    tid = int(rng.integers(0, 32))
    motion = p.get("motion", 0.0)
    img, Hc = rd.render(st.module_matrix(tid), SIZE, K, R, t, bg, rng, blur=p.get("blur", BLUR),
                        noise=0 if motion else NOISE, gain=p.get("gain", 1.0), occ=occ)
    if motion:
        img = motion_blur(img, rng, motion)
        n16 = np.empty(img.shape, np.int16)
        cv2.randn(n16, 0, NOISE)
        img = cv2.add(img, n16, dtype=cv2.CV_8U)
    return img, tid, Hc


def judge(img, tid, Hc, tol=TOL, small_tags="auto", tilted=False):
    """(success, detection or None): the right ID, corners within `tol` px on average, and no other ID."""
    dets = st.detect(img, small_tags=small_tags, tilted=True) if tilted else st.detect(img, small_tags=small_tags)
    if any(d.id != tid for d in dets):
        return False, None
    mine = [d for d in dets if d.id == tid]
    if not mine:
        return False, None
    d = mine[0]
    gt = cv2.perspectiveTransform(np.float64([[[0, 0], [st.M, 0], [st.M, st.M], [0, st.M]]]), Hc)[0]
    err = np.linalg.norm(np.asarray(d.corners, float) - gt, axis=1).mean()
    return bool(err < tol), d


def tile(img, det, ok, name, count, Hc=None):
    gray = img
    if det is not None:
        c = det.corners
        side = max(max(np.ptp(c[:, 0]), np.ptp(c[:, 1])) * 1.6, 64)
        cx, cy = c.mean(0)
    elif Hc is not None:                          # nothing found: crop around the true tag position
        gt = cv2.perspectiveTransform(np.float64([[[0, 0], [st.M, 0], [st.M, st.M], [0, st.M]]]), Hc)[0]
        side, (cx, cy) = max(max(np.ptp(gt[:, 0]), np.ptp(gt[:, 1])) * 1.6, 64), gt.mean(0)
    else:
        side, cx, cy = 128, W / 2, H / 2
    side = int(round(side))
    x0 = int(min(max(round(cx) - side // 2, 0), W - side))
    y0 = int(min(max(round(cy) - side // 2, 0), H - side))
    mag = TILE / side
    patch = cv2.resize(cv2.cvtColor(gray[y0:y0 + side, x0:x0 + side], cv2.COLOR_GRAY2BGR),
                       (TILE, TILE), interpolation=cv2.INTER_CUBIC)
    patch = (patch // QUANT * QUANT + QUANT // 2).astype(np.uint8)
    if ok:
        sh = (mag - 1) / (2 * mag)        # cv2.resize maps source pixel p to mag * p + (mag - 1) / 2
        base._draw(patch, det, mag, x0 - sh, y0 - sh, label=False)
    base._text(patch, name, (8, 28), 0.7)
    base._text(patch, f"{count}/{N}" if ok else f"not detected  {count}/{N}", (8, TILE - 10), 0.7)
    return patch


def build(conditions=CONDITIONS):
    rng_bg = np.random.default_rng(SEED)
    bg = rd.background(W, H, rng_bg, clutter=True)
    tiles, stats = [], {}
    for i, (name, p) in enumerate(conditions):
        rng = np.random.default_rng([SEED, i])
        cv2.setRNGSeed(SEED + i)
        count, first, thorough, plain = 0, None, 0, 0
        tilted = p.get("tilted", False)
        for j in range(N):
            img, tid, Hc = make_image(bg, rng, p)
            ok, det = judge(img, tid, Hc, tilted=tilted)
            count += ok
            if name in THOROUGH:
                thorough += judge(img, tid, Hc, small_tags="thorough")[0]
            if name in DEFAULT_TOO:
                plain += judge(img, tid, Hc)[0]
            if j == 0:
                first = (img, det, ok, Hc)
        stats[name] = (count, N, first[2]) + ((thorough,) if name in THOROUGH else (plain,) if name in DEFAULT_TOO else ())
        tiles.append((tile(first[0], first[1], first[2], name, count, first[3]), name))
    return tiles, stats


def main(out_path="docs/saddletag_hard_cases.png", tiles_dir=None):
    tiles, stats = build()
    rows = [np.hstack([t for t, _ in tiles[r:r + COLS]]) for r in range(0, len(tiles), COLS)]
    pad = COLS * TILE - rows[-1].shape[1]
    if pad:
        rows[-1] = np.hstack([rows[-1], np.full((TILE, pad, 3), 255, np.uint8)])    # empty cells are white
    out = np.vstack(rows)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    if tiles_dir:
        Path(tiles_dir).mkdir(parents=True, exist_ok=True)
        for k, (t, name) in enumerate(tiles):
            cv2.imwrite(str(Path(tiles_dir) / f"{k + 1}_{name.replace(' ', '_').replace('%', 'pct')}.png"), t)
    return out_path, stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/saddletag_hard_cases.png")
    ap.add_argument("--tiles-dir", default=None)
    _, s = main(**{"out_path": (a := ap.parse_args()).out, "tiles_dir": a.tiles_dir})
    for k, v in s.items():
        print(f"{k}: {v[0]}/{v[1]} first={'ok' if v[2] else 'FAILED'}"
              + (f"  {'default detect()' if k in DEFAULT_TOO else 'small_tags=thorough'}: {v[3]}/{v[1]}" if len(v) > 3 else ""))
