"""Render the synthetic video used in the README, track it with `st.Tracker`, and write an animated GIF.

    uv run python scripts/make_readme_video.py [--out docs/saddletag_tracking.gif] [--check-dir DIR]

The detector sees the noisy frames; the GIF shows the same frames *before* the sensor noise is added
(coarsened to QUANT gray levels) so that the file stays small.
Exits non-zero if the IDs found in any frame differ from the expected ones.
With --check-dir, the written GIF is read back and frames 0, 15, 30, 45, 59 (and a 3x crop of the
farthest tag in frame 30) are saved there as PNG for visual inspection.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_readme_figure import QUANT, SIZE, _draw, _text, draw_pose  # noqa: E402

import saddletag as st  # noqa: E402
from saddletag import render as rd  # noqa: E402

W, H = 960, 540
F = 920.0 * W / 1280
K = np.array([[F, 0, W / 2 - .5], [0, F, H / 2 - .5], [0, 0, 1]])
N = 60                          # frames; the motion is periodic in N, so the GIF loops without a seam
DURATION_MS = 50
SEED = 31
NOISE = 2.0
EXPECTED_IDS = {0, 3, 7, 12, 21}
EXPECTED_FULL_FRAMES = 3        # frames 1, 30, 60 (redetect_every=30); the other 57 use the ROI path
MAX_BYTES = 2_500_000
FAR_ID = 7
FAR_DIST = 2.5                  # farthest distance of the tag that swings in depth [m]
FAR_FRAME = N // 2              # ID 7 is farthest here
CHECK_FRAMES = (0, 15, 30, 45, 59)


def poses(i):
    """(id, (dist, tilt, azimuth, roll, offset)) for frame i; poses(N) == poses(0) up to 360 deg in azimuth.

    Each tag swings its tilt between ~6 and ~58 deg (never near the 80 deg limit) with a different phase, while the
    direction it leans toward (azimuth) turns once per loop, so the tags rise and fall toward front, back, left, right.
    """
    a = 2 * np.pi * i / N
    far = 0.5 - 0.5 * np.cos(a)         # 0 at the start of the loop, 1 half way
    return [
        (0, (0.60, 32 - 26 * np.cos(a), 90 + 360.0 * i / N, 12 * np.sin(a), (-0.25 + 0.03 * np.cos(a), -0.02 + 0.06 * np.sin(a)))),
        # ID 7 swings in depth, 0.80 -> FAR_DIST -> 0.80 m, and leans less the farther it is
        (7, (0.80 + (FAR_DIST - 0.80) * far, (32 - 26 * np.cos(a - 2.1)) * (1 - 0.4 * far), 200 - 360.0 * i / N, 10 * np.sin(a + 1), (0.05 * np.sin(2 * a), 0.02 + 0.10 * np.sin(a)))),
        (21, (0.65, 32 - 26 * np.cos(a - 4.2), 310 + 360.0 * i / N, 12 * np.sin(a + 2), (0.25 + 0.05 * np.cos(a), 0.07 * np.sin(2 * a)))),
        # two tags that stay far away, with a modest lean
        (3, (1.75 + 0.10 * np.cos(a), 32 + 8 * np.cos(a + 1), 40 + 360.0 * i / N, 8 * np.sin(a + 3), (-0.95, -0.50))),
        (12, (2.25 + 0.10 * np.sin(a), 34 + 8 * np.sin(a), 250 - 360.0 * i / N, 8 * np.sin(a), (1.05, 0.55))),
    ]


def frame(i, bg):
    """Return the clean (noise-free) frame i and its noisy copy."""
    rng = np.random.default_rng(SEED)
    img = bg
    for tid, args in poses(i):
        R, t = rd.pose_from(*args[:4], offset=args[4])
        img = rd.render(st.module_matrix(tid), SIZE, K, R, t, img, rng, noise=0)[0]
    n = np.empty(img.shape, np.int16)
    cv2.randn(n, 0, NOISE)
    return img, cv2.add(img, n, dtype=cv2.CV_8U)


def overlay(clean, dets):
    out = cv2.cvtColor((clean // QUANT * QUANT + QUANT // 2).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for d in dets:
        _draw(out, d, 1, 0, 0)
        draw_pose(out, d, K, SIZE)
    _text(out, "synthetic", (12, H - 14), 0.6)
    return out


def build_frames():
    bg = rd.background(W, H, np.random.default_rng(SEED))
    trk = st.Tracker()
    frames, ids = [], []
    cv2.setRNGSeed(SEED)
    for i in range(N):
        clean, noisy = frame(i, bg)
        dets = trk.update(noisy)
        ids.append({d.id for d in dets})
        frames.append(overlay(clean, dets))
    bad = [(i, sorted(s)) for i, s in enumerate(ids) if s != EXPECTED_IDS]
    if bad:
        raise SystemExit(f"frames with unexpected IDs (frame, ids): {bad}; expected {sorted(EXPECTED_IDS)}")
    if trk.full_frames != EXPECTED_FULL_FRAMES:
        raise SystemExit(f"full_frames={trk.full_frames}, expected {EXPECTED_FULL_FRAMES}")
    return frames, ids, trk.full_frames


def write_gif(frames, out_path):
    rgb = [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in frames]
    sheet = Image.fromarray(np.concatenate([np.asarray(im) for im in rgb[::4]], axis=0))
    pal = sheet.quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in rgb]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    q[0].save(out_path, save_all=True, append_images=q[1:], duration=DURATION_MS, loop=0,
              optimize=True, disposal=1)
    return out_path.stat().st_size


def check_frames(gif_path, check_dir, frames):
    check_dir = Path(check_dir)
    check_dir.mkdir(parents=True, exist_ok=True)
    errs = []
    with Image.open(gif_path) as im:
        assert im.n_frames == N
        for i in range(N):
            im.seek(i)
            back = cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2BGR)
            errs.append(float(np.abs(back.astype(int) - frames[i].astype(int)).mean()))
            if i in CHECK_FRAMES:
                cv2.imwrite(str(check_dir / f"frame_{i:02d}.png"), back)
            if i == FAR_FRAME:
                first = back
    return errs, first


def main(out_path="docs/saddletag_tracking.gif", check_dir=None):
    frames, ids, full = build_frames()
    size = write_gif(frames, out_path)
    if size > MAX_BYTES:
        raise SystemExit(f"GIF is {size} bytes, limit {MAX_BYTES}")
    stats = {"ids": ids, "full_frames": full, "bytes": size}
    if check_dir is not None:
        errs, first = check_frames(out_path, check_dir, frames)
        stats["max_mean_err"] = max(errs)
        bg = rd.background(W, H, np.random.default_rng(SEED))
        cv2.setRNGSeed(SEED)            # same noise as in build_frames
        for j in range(FAR_FRAME + 1):
            _, noisy = frame(j, bg)
        trk = st.Tracker()
        d = next(d for d in trk.update(noisy) if d.id == FAR_ID)
        c = d.corners.mean(0)
        half = 40
        x0 = min(max(int(round(c[0])) - half, 0), W - 2 * half)
        y0 = min(max(int(round(c[1])) - half, 0), H - 2 * half)
        crop = first[y0:y0 + 2 * half, x0:x0 + 2 * half]
        cv2.imwrite(str(Path(check_dir) / "far_tag_x3.png"),
                    cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
    return Path(out_path), stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/saddletag_tracking.gif")
    ap.add_argument("--check-dir", default=None)
    args = ap.parse_args()
    _, s = main(args.out, args.check_dir)
    print(f"{s['bytes']} bytes, full_frames={s['full_frames']}, max_mean_err={s.get('max_mean_err')}")
