"""Render the fisheye figure of docs/user/evaluation.md: one synthetic 1280x720 equidistant-fisheye image per row, with
6 tags (centre / middle / edge), detected with lens=None (left) and lens=st.lens.Fisheye(K) (right).

    uv run python scripts/make_fisheye_figure.py [--out docs/saddletag_fisheye.png]

The images come from the same renderer and lens model as benchmarks/bench_distortion.py (synth_distort.py,
blur 0.7, noise 2.0, detect(..., work_size=640)). The FIRST seed of each row is drawn (no picking of
successful ones); the title also gives the counts over N seeds. Synthetic images only; nothing here has been
checked with a real camera. Green: detected tag (ID, corners, saddle points). Red dashed: a tag that
exists in the image at that place but was not detected. Orange: an ID that is not in the image.
A tag counts as right when its ID is right and the mean saddle-point error is under TOL px (stricter than the
benchmarks, which count the ID only).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "benchmarks"))
import make_readme_figure as base  # noqa: E402
import synth_distort as sd  # noqa: E402

import saddletag as st  # noqa: E402
from saddletag import lens as sl  # noqa: E402
from saddletag import render as rd  # noqa: E402

W, H, SIZE, QUANT = base.W, base.H, base.SIZE, base.QUANT
SEED = 40
N = 20                  # seeds per row; the first one is drawn
TOL = 3.0               # mean corner error [px] allowed for "correct"
SIDE = 80               # apparent side of each tag [px]
FOVS = (150, 180)       # horizontal field of view of each row [deg]
# tag centres (x, y) in the image; band = distance from the centre / half diagonal: centre, middle (~0.5), edge (~0.75)
CENTRES = [((640, 360), "centre"), ((330, 560), "middle"), ((960, 170), "middle"),
           ((110, 360), "edge"), ((1180, 300), "edge"), ((1100, 640), "edge")]
SCALE = 0.7            # display scale of each panel
ORANGE, RED = (0, 140, 255), (0, 0, 255)


def fisheye_model(fov):
    """Same model as bench_distortion._fisheye (not imported: that module needs the benchmark-only dependencies)."""
    f = (W / 2) / np.deg2rad(fov / 2)
    return sd.Fisheye(np.array([[f, 0, W / 2 - 0.5], [0, f, H / 2 - 0.5], [0, 0, 1]]))


def make_scene(model, seed):
    """One image with all tags. Returns (gray, [(id, projector)])."""
    rng = np.random.default_rng([SEED, seed])
    cv2.setRNGSeed(SEED + seed)
    img = rd.background(W, H, rng, clutter=True)
    ids = [int(i) for i in rng.choice(len(st.CODES), len(CENTRES), replace=False)]
    tags = []
    for (uv, _), tid in zip(CENTRES, ids):
        for _ in range(1000):
            R, _ = rd.pose_from(1.0, rng.uniform(0, 50), rng.uniform(0, 360), rng.uniform(0, 360))
            t = sd.place_tag(model, SIZE, st.M, uv, R, SIDE)
            if t is not None and sd.in_view(model, SIZE, st.M, R, t, W, H):
                break
        else:
            raise RuntimeError(f"no pose for tag at {uv}")
        img, proj = sd.render_distorted(st.module_matrix(tid), SIZE, model, R, t, img, blur=0.7, noise=0)
        tags.append((tid, proj))
    n = np.empty(img.shape, np.int16)
    cv2.randn(n, 0, 2.0)
    return cv2.add(img, n, dtype=cv2.CV_8U), tags


def judge(dets, tags):
    """Returns (per tag: the matching detection if the ID is right and the saddle points are within TOL px, else None;
    detections with a right ID but an error of TOL px or more; detections with an ID that is not in the image)."""
    res, used = [], set()
    for tid, proj in tags:
        hit = None
        for k, d in enumerate(dets):
            # as the benchmarks: mean distance of the saddle points to the true (distorted) ones
            if d.id == tid and np.linalg.norm(proj(d.obj_modules) - d.saddles, axis=1).mean() < TOL:
                hit = d
                used.add(k)
                break
        res.append(hit)
    ids = {tid for tid, _ in tags}
    off = [d for k, d in enumerate(dets) if k not in used and d.id in ids]      # right ID, but corners off by TOL px or more
    wrong = [d for k, d in enumerate(dets) if k not in used and d.id not in ids]  # an ID that is not in the image
    return res, off, wrong


def outline(proj, n=24):
    """Distorted (curved) outline of the tag's black frame as a closed polyline in image px."""
    s = np.linspace(0, st.M, n, endpoint=False)
    z, e = np.zeros(n), np.full(n, float(st.M))
    return proj(np.r_[np.c_[s, z], np.c_[e, s], np.c_[st.M - s, e], np.c_[z, st.M - s]])


def dashed(canvas, pts, color, dash=6, gap=4):
    seg = np.r_[pts, pts[:1]]
    on, acc = True, 0.0
    cur = [seg[0]]
    for a, b in zip(seg[:-1], seg[1:]):
        length = np.linalg.norm(b - a)
        pos = 0.0
        while pos < length:
            step = min((dash if on else gap) - acc, length - pos)
            pos += step
            acc += step
            p = a + (b - a) * pos / max(length, 1e-9)
            if on:
                cur.append(p)
            if acc >= (dash if on else gap) - 1e-9:
                if on and len(cur) > 1:
                    cv2.polylines(canvas, [np.array([base._pt(q) for q in cur])], False, color, 2, cv2.LINE_AA, base.SH)
                on, acc, cur = not on, 0.0, ([p] if not on else [])
    if on and len(cur) > 1:
        cv2.polylines(canvas, [np.array([base._pt(q) for q in cur])], False, color, 2, cv2.LINE_AA, base.SH)


def frame_with_lens(d, lens):
    """Curved outline of a detected tag's frame: homography from modules to the undistorted saddles, back through the lens."""
    xy = lens.unproject(d.saddles)
    Hm, _ = cv2.findHomography(d.obj_modules.astype(np.float64), xy, 0)
    s = np.linspace(0, st.M, 24, endpoint=False)
    z, e = np.zeros(24), np.full(24, float(st.M))
    m = np.r_[np.c_[s, z], np.c_[e, s], np.c_[st.M - s, e], np.c_[z, st.M - s]]
    q = cv2.perspectiveTransform(m.reshape(-1, 1, 2), Hm).reshape(-1, 2)
    return lens.project(np.c_[q, np.ones(len(q))])


def panel(img, tags, dets, title_fn, lens=None):
    res, off, wrong = judge(dets, tags)
    off_ids = {d.id for d in off}
    canvas = cv2.cvtColor(cv2.resize(img, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    canvas = (canvas // QUANT * QUANT + QUANT // 2).astype(np.uint8)
    for (tid, proj), d in zip(tags, res):
        if d is None:
            pts = outline(proj) * SCALE
            dashed(canvas, pts, RED)
            base._text(canvas, f"ID {tid} " + (f"off > {TOL:g} px" if tid in off_ids else "missed"), (min(int(pts[:, 0].min()), int(W * SCALE) - 130), int(pts[:, 1].min()) - 8), 0.55)
        else:
            if lens is None:
                base._draw(canvas, d, SCALE, 0, 0, label=False, shrink=0.5)
            else:
                cv2.polylines(canvas, [np.array([base._pt(p) for p in frame_with_lens(d, lens) * SCALE])], True,
                              base.GREEN, 2, cv2.LINE_AA, base.SH)
                for q in d.saddles * SCALE:
                    cv2.circle(canvas, base._pt(q), 1 << base.SH, base.MAGENTA, -1, cv2.LINE_AA, base.SH)
            c = d.corners * SCALE
            base._text(canvas, f"ID {d.id}", (int(c[:, 0].min()), int(c[:, 1].min()) - 8), 0.55)
    for d in wrong:
        c = np.asarray(d.corners, float) * SCALE
        cv2.polylines(canvas, [np.array([base._pt(p) for p in c])], True, ORANGE, 2, cv2.LINE_AA, base.SH)
        base._text(canvas, f"wrong ID {d.id}", (int(c[:, 0].min()), int(c[:, 1].min()) - 8), 0.55)
    ok = sum(d is not None for d in res)
    base._text(canvas, title_fn(ok, len(tags)), (10, 30), 0.7)
    return canvas, ok, len(off), len(wrong)


def bands(res_tags):
    out = {}
    for (_, band), ok in zip(CENTRES, res_tags):
        a = out.setdefault(band, [0, 0])
        a[0] += ok
        a[1] += 1
    return out


def run_fov(fov, n=N):
    model = fisheye_model(fov)
    lens = sl.Fisheye(model.K)
    stats = {"none": [0, 0, 0, 0], "lens": [0, 0, 0, 0]}    # right, total, right ID but off by TOL px or more, wrong ID
    per_band = {"none": {}, "lens": {}}
    first = None
    for s in range(n):
        img, tags = make_scene(model, s)
        out = {}
        for key, ln in (("none", None), ("lens", lens)):
            dets = st.detect(img, work_size=640, lens=ln)
            res, off, wrong = judge(dets, tags)
            stats[key][0] += sum(d is not None for d in res)
            stats[key][1] += len(tags)
            stats[key][2] += len(off)
            stats[key][3] += len(wrong)
            for (_, band), d in zip(CENTRES, res):
                a = per_band[key].setdefault(band, [0, 0])
                a[0] += d is not None
                a[1] += 1
            out[key] = dets
        if s == 0:
            first = (img, tags, out)
    return first, stats, per_band


def main(out_path="docs/saddletag_fisheye.png", n=N):
    rows, summary, first_counts = [], {}, {}
    for fov in FOVS:
        lens = sl.Fisheye(fisheye_model(fov).K)
        (img, tags, out), stats, per_band = run_fov(fov, n)
        summary[fov] = (stats, per_band)
        pans = []
        for key, name in (("none", "lens=None"), ("lens", "lens=Fisheye(K)")):
            p, ok, _, _ = panel(img, tags, out[key], lambda ok, nt: f"{fov} deg  {name}   this image {ok}/{nt}   all {n} images {stats[key][0]}/{stats[key][1]}", lens if key == "lens" else None)
            first_counts[(fov, key)] = (ok, len(tags))
            pans.append(p)
        rows.append(np.hstack(pans))
    fig = np.vstack(rows)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), fig, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    return out_path, summary, first_counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/saddletag_fisheye.png")
    ap.add_argument("--n", type=int, default=N)
    a = ap.parse_args()
    p, summ, fc = main(a.out, a.n)
    print("first image:", fc)
    for fov, (stats, pb) in summ.items():
        for k in ("none", "lens"):
            print(f"{fov} deg lens={k}: right {stats[k][0]}/{stats[k][1]}  right ID but off by {TOL:g} px or more {stats[k][2]}  wrong ID {stats[k][3]}  "
                  + "  ".join(f"{b} {v[0]}/{v[1]}" for b, v in pb[k].items()))
    print(p, p.stat().st_size, "bytes")
