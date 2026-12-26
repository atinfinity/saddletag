"""Render the "hard conditions" figure of docs/user/evaluation.md: 12 conditions, 20 seeded synthetic images each.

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
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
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
    ("tilt 75 deg", dict(tilt=75.0, los=True)),          # 75 deg from the line of sight, default detect()
    ("disk defocus r=1.0", dict(disk=1.0, tilt=0.0)),   # disk radius in modules (as benchmarks/eval_defocus.py), facing the camera
    ("edge 10%, occluded=True", dict(edge=0.10, kw=dict(occluded=True))),     # one outer edge hidden (bench_occlusion "edge")
    ("motion 24, strong_blur", dict(motion=24.0, kw=dict(strong_blur=True))),
    ("curved, 23 deg", dict(curve="cyl+0.8@0")),          # on a cylinder, tangent 22.9 deg at the tag edge (benchmarks/eval_paper_curve.py), default detect()
    # window behind (benchmarks/eval_backlight.py) plus a simple view outside it, default detect(); shown with a wider crop
    ("window behind, 64x brighter", dict(backlit="EV-6", crop=2.6)),
]
COLS = 4
BENCH_SIZE, BENCH_TILT = 96, 45     # tag side [px] and tilt [deg] of the two conditions drawn by the benchmarks' own renderers
THOROUGH = {"2.5 m"}      # conditions whose same 20 images are also counted with small_tags="thorough" (not drawn)
DEFAULT_TOO = {"edge 10%, occluded=True", "motion 24, strong_blur"}   # also counted without the option (not drawn)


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


def disk_kernel(r):
    """Disk of radius r px, edges averaged on an 8x sub-grid (same kernel as benchmarks/eval_defocus.py)."""
    n = int(np.ceil(r)) + 1
    ax = np.arange(-n * 8, n * 8 + 1) / 8
    yy, xx = np.meshgrid(ax, ax, indexing="ij")
    k = (xx ** 2 + yy ** 2 <= r * r).astype(np.float32)
    k = cv2.resize(k, (2 * n + 1, 2 * n + 1), interpolation=cv2.INTER_AREA)
    return k / k.sum()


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


def edge_occluder(rng, frac):
    """Rectangle of area `frac` centred on the middle part of one outer edge (as benchmarks/bench_occlusion.py)."""
    asp = rng.uniform(0.5, 2.0)
    w, h = np.sqrt(frac * asp), np.sqrt(frac / asp)
    x, y = rng.uniform(0.2, 0.8) - w / 2, -h / 2
    r = [x, y, x + w, y + h]
    for _ in range(int(rng.integers(0, 4))):
        r = [1 - r[3], r[0], 1 - r[1], r[2]]
    return (*r, int(rng.integers(60, 200)))


def _module_h(corners):
    """Homography taking the corners of the module grid to the four image points `corners`."""
    grid = np.float32([[0, 0], [st.M, 0], [st.M, st.M], [0, st.M]])
    return cv2.getPerspectiveTransform(grid, np.float32(corners))


def curved_image(cond, j):
    """Tag on a sheet bent to a cylinder: scene j of benchmarks/eval_paper_curve.py with this script's seed."""
    import eval_paper_curve as pc
    sc, ids, phi0, sign = pc.scene_of(SEED, BENCH_SIZE, BENCH_TILT, j)
    g = pc.geometry(sc, pc.COND[cond], phi0, sign, st.M)
    tid = ids["SaddleTag"]
    img = pc.render_curved(st.module_matrix(tid), sc, g["prof"], g["phi"], g["light"])
    img = pc.ec.to_u8(img + pc.noise_for(img.shape, BENCH_SIZE, BENCH_TILT, j, 0))
    return img, tid, _module_h(g["gt"])


def outside_view(rng, cy):
    """Radiance outside the window relative to the sky (= 1): ground and a row of buildings, slightly out of focus.
    The horizon is below the tag centre (image row `cy`) by 0.2-0.8 of the tag side.
    The values are guesses, not measurements."""
    v = np.ones((H, W), np.float32)
    hz = int(np.clip(cy + rng.uniform(0.2, 0.8) * BENCH_SIZE, 0, H))
    v[hz:] = rng.uniform(0.2, 0.35)
    x = -int(rng.integers(0, 60))
    while x < W:
        w, h = int(rng.integers(50, 130)), int(rng.integers(30, 150))
        wall = rng.uniform(0.25, 0.65)
        cv2.rectangle(v, (x, hz - h), (x + w - 1, hz), wall, -1)
        for wy in range(hz - h + 8, hz - 10, 18):          # windows of the building
            for wx in range(x + 8, x + w - 12, 16):
                cv2.rectangle(v, (wx, wy), (wx + 7, wy + 9), wall * 0.5, -1)
        x += w + int(rng.integers(0, 50))
    return cv2.GaussianBlur(v, (0, 0), 1.5)


def backlit_image(level, rng, rng_view):
    """Paper tag with a window behind it: a scene of benchmarks/eval_backlight.py drawn from `rng`, with
    `outside_view` in the window (the benchmark's own window is almost uniform)."""
    import eval_backlight as eb
    sc = eb.scene(rng, W, H, BENCH_SIZE, BENCH_TILT, "behind")
    tid = int(rng.integers(0, 32))
    view = outside_view(rng_view, sc["corners"][:, 1].mean())
    img = eb.make_image(sc, st.module_matrix(tid), eb.LEVEL[level], rng, view=view)
    return img, tid, _module_h(sc["corners"])


def make_image(bg, rng, p, j=0):
    """Synthetic image number j. Returns (gray, tag id, Hc: tag modules -> image px)."""
    if "curve" in p:
        return curved_image(p["curve"], j)
    if "backlit" in p:
        return backlit_image(p["backlit"], rng, np.random.default_rng([SEED, 1000, j]))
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
    occ = interior_occluder(rng, p["occ"]) if "occ" in p else edge_occluder(rng, p["edge"]) if "edge" in p else None
    tid = int(rng.integers(0, 32))
    motion = p.get("motion", 0.0)
    after = bool(motion or "disk" in p)           # blur applied after rendering: add the noise afterwards
    img, Hc = rd.render(st.module_matrix(tid), SIZE, K, R, t, bg, rng, blur=p.get("blur", BLUR),
                        noise=0 if after else NOISE, gain=p.get("gain", 1.0), occ=occ)
    if motion:
        img = motion_blur(img, rng, motion)
    if "disk" in p:
        # whole image defocused by a disk whose radius is p["disk"] modules of the tag (module size from Hc)
        gt = cv2.perspectiveTransform(np.float64([[[0, 0], [st.M, 0], [st.M, st.M], [0, st.M]]]), Hc)[0]
        mod = np.mean(np.linalg.norm(gt - np.roll(gt, 1, 0), axis=1)) / st.M
        img = cv2.filter2D(img.astype(np.float32), -1, disk_kernel(p["disk"] * mod),
                           borderType=cv2.BORDER_REPLICATE)
        img = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    if after:
        n16 = np.empty(img.shape, np.int16)
        cv2.randn(n16, 0, NOISE)
        img = cv2.add(img, n16, dtype=cv2.CV_8U)
    return img, tid, Hc


def judge(img, tid, Hc, tol=TOL, small_tags="auto", **kw):
    """(success, detection or None): the right ID, corners within `tol` px on average, and no other ID.
    `kw` goes to detect() (e.g. occluded=True)."""
    dets = st.detect(img, small_tags=small_tags, **kw)
    if any(d.id != tid for d in dets):
        return False, None
    mine = [d for d in dets if d.id == tid]
    if not mine:
        return False, None
    d = mine[0]
    gt = cv2.perspectiveTransform(np.float64([[[0, 0], [st.M, 0], [st.M, st.M], [0, st.M]]]), Hc)[0]
    err = np.linalg.norm(np.asarray(d.corners, float) - gt, axis=1).mean()
    return bool(err < tol), d


def tile(img, det, ok, name, count, Hc=None, crop=1.6):
    gray = img
    if det is not None:
        c = det.corners
        side = max(max(np.ptp(c[:, 0]), np.ptp(c[:, 1])) * crop, 64)
        cx, cy = c.mean(0)
    elif Hc is not None:                          # nothing found: crop around the true tag position
        gt = cv2.perspectiveTransform(np.float64([[[0, 0], [st.M, 0], [st.M, st.M], [0, st.M]]]), Hc)[0]
        side, (cx, cy) = max(max(np.ptp(gt[:, 0]), np.ptp(gt[:, 1])) * crop, 64), gt.mean(0)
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
    base._text(patch, f"{count} of {N} OK" if ok else f"not detected  ({count} of {N} OK)", (8, TILE - 10), 0.7)
    return patch


def build(conditions=CONDITIONS):
    rng_bg = np.random.default_rng(SEED)
    bg = rd.background(W, H, rng_bg, clutter=True)
    tiles, stats = [], {}
    for i, (name, p) in enumerate(conditions):
        rng = np.random.default_rng([SEED, i])
        cv2.setRNGSeed(SEED + i)
        count, first, thorough, plain = 0, None, 0, 0
        kw = p.get("kw", {})
        for j in range(N):
            img, tid, Hc = make_image(bg, rng, p, j)
            ok, det = judge(img, tid, Hc, **kw)
            count += ok
            if name in THOROUGH:
                thorough += judge(img, tid, Hc, small_tags="thorough")[0]
            if name in DEFAULT_TOO:
                plain += judge(img, tid, Hc, **dict.fromkeys(p["kw"], False))[0]
            if j == 0:
                first = (img, det, ok, Hc)
        stats[name] = (count, N, first[2]) + ((thorough,) if name in THOROUGH else (plain,) if name in DEFAULT_TOO else ())
        tiles.append((tile(first[0], first[1], first[2], name, count, first[3], p.get("crop", 1.6)), name))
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
              + (f"  {'without the option' if k in DEFAULT_TOO else 'small_tags=thorough'}: {v[3]}/{v[1]}" if len(v) > 3 else ""))
