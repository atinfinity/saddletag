"""Render the synthetic scene used in the README figure and overlay the detection results.

    uv run python scripts/make_readme_figure.py [--out docs/saddletag_detection.png]

Exits non-zero if the detected IDs differ from the expected ones.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

import saddletag as st
from saddletag import render as rd

W, H = 1280, 720
F = 920.0
K = np.array([[F, 0, W / 2 - .5], [0, F, H / 2 - .5], [0, 0, 1]])
SIZE = 0.10                     # outer edge of the tag [m]
SEED = 18
# id, distance [m], tilt, azimuth, roll [deg], centre pixel (x, y), lens blur sigma [px]
TAGS = [
    (0, 0.5, 20, 30, 0, (300, 270), 0.7),
    (7, 0.8, 55, 200, 25, (800, 200), 0.7),
    (21, 1.5, 30, 100, -15, (620, 540), 2.0),
]
EXPECTED_IDS = {t[0] for t in TAGS}
INSET_ID = 21
QUANT = 8                       # gray-level step of the displayed background (keeps the PNG small)
SH = 4                          # sub-pixel bits for cv2 drawing
GREEN, MAGENTA, WHITE, BLACK = (0, 220, 0), (255, 0, 255), (255, 255, 255), (0, 0, 0)


def scene():
    rng = np.random.default_rng(SEED)
    img = rd.background(W, H, rng, clutter=True)
    for i, (tid, dist, tilt, azim, roll, (px, py), blur) in enumerate(TAGS):
        off = ((px - K[0, 2]) * dist / F, (py - K[1, 2]) * dist / F)
        R, t = rd.pose_from(dist, tilt, azim, roll, offset=off)
        last = i == len(TAGS) - 1
        img = rd.render(st.module_matrix(tid), SIZE, K, R, t, img, rng, blur=blur,
                        noise=2.0 if last else 0)[0]
    return img


def _pt(p):
    return (int(round(p[0] * (1 << SH))), int(round(p[1] * (1 << SH))))


def _text(img, s, org, scale=0.9):
    for col, th in ((BLACK, 5), (WHITE, 2)):
        cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


SMALL = 0.55                    # below this shrink factor the ID label is smaller and the axis labels are dropped


def _draw(canvas, d, scale, ox, oy, label=True, shrink=1.0):
    """Draw one detection on `canvas`; image coordinates map to canvas by (p - (ox, oy)) * scale.

    `shrink` (<= 1) scales the frame width, saddle dots and ID label for small tags.
    """
    m = lambda p: (np.asarray(p, float) - (ox, oy)) * scale  # noqa: E731
    c = np.array([m(p) for p in d.corners])
    cv2.polylines(canvas, [np.array([_pt(p) for p in c])], True, GREEN, 2 if shrink > 0.5 else 1, cv2.LINE_AA, SH)
    r = max(1, round((3 if scale > 1 else 2) * shrink))
    for p in d.saddles:
        cv2.circle(canvas, _pt(m(p)), r << SH, MAGENTA, -1, cv2.LINE_AA, SH)
    if label:
        _text(canvas, f"ID {d.id}", (int(c[:, 0].min()), int(c[:, 1].min()) - 8), 0.9 if shrink >= SMALL else 0.5)


# axis colours (BGR): x red, y green, z blue, the usual RGB = XYZ convention; the black outline
# separates the green y arrow from the green frame
RED, GREEN_AX, BLUE = (0, 0, 255), (0, 255, 0), (255, 0, 0)
MIN_LABEL_PX = 12               # skip an axis label when the projected axis is shorter than this


def pose_axes_px(K, rvec, tvec, size):
    """Pixel positions (4x2) of the tag centre and the tips of x, y and -z (toward the camera).

    Each axis is size / 2 long. `Detection.pose` returns z pointing into the tag, so the
    tag's front normal is -z.
    """
    L = size / 2
    pts = np.array([[0, 0, 0], [L, 0, 0], [0, L, 0], [0, 0, -L]], float)
    return cv2.projectPoints(pts, rvec, tvec, K, np.zeros(5))[0].reshape(4, 2)


def _arrow(img, a, b, col, th=3, edge=2, head=9.0):
    v = b - a
    n = np.linalg.norm(v)
    if n < 1e-6:
        return
    u = v / n
    h = min(head, 0.6 * n)
    base = b - u * h
    w = np.array([-u[1], u[0]]) * h * 0.5
    tri = np.array([_pt(b), _pt(base + w), _pt(base - w)])
    for c, t, grow in ((BLACK, th + 2 * edge, True), (col, th, False)):
        cv2.line(img, _pt(a), _pt(base), c, t, cv2.LINE_AA, SH)
        if grow:
            cv2.polylines(img, [tri], True, c, 2 * edge, cv2.LINE_AA, SH)
        cv2.fillPoly(img, [tri], c, cv2.LINE_AA, SH)


def _axis_label(img, s, tip, origin, scale=0.6):
    v = tip - origin
    n = np.linalg.norm(v)
    if n < MIN_LABEL_PX:
        return
    (tw, th), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    c = tip + v / n * (max(tw, th) / 2 + 6)
    org = (int(round(c[0] - tw / 2)), int(round(c[1] + th / 2)))
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK, 5, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, WHITE, 2, cv2.LINE_AA)


def draw_pose(img, d, K, size, shrink=1.0):
    """Draw the estimated pose of `d`: x, y and the front normal (-z) as labelled arrows.

    `shrink` (<= 1) scales line widths, arrowheads and the origin dot; below SMALL the axis labels are dropped.
    Returns (rvec, tvec).
    """
    rvec, tvec = d.pose(K, np.zeros(5), size=size)
    o, x, y, n = pose_axes_px(K, rvec, tvec, size)
    axes = ((x, RED, "x"), (y, GREEN_AX, "y"), (n, BLUE, "-z"))
    th, edge, head = max(1, round(3 * shrink)), 1 if shrink < 0.5 else 2, max(4.0, 9.0 * shrink)
    for tip, col, _ in axes:
        _arrow(img, o, tip, col, th=th, edge=edge, head=head)
    r = max(2, round(5 * shrink))
    cv2.circle(img, _pt(o), r << SH, BLACK, -1, cv2.LINE_AA, SH)
    cv2.circle(img, _pt(o), max(1, r - 2) << SH, BLUE, -1, cv2.LINE_AA, SH)
    if shrink >= SMALL:
        for tip, _, s in axes:
            _axis_label(img, s, tip, o)
    return rvec, tvec


def main(out_path="docs/saddletag_detection.png"):
    gray = scene()
    dets = st.detect(gray)
    ids = {d.id for d in dets}
    if ids != EXPECTED_IDS or len(dets) != len(EXPECTED_IDS):
        raise SystemExit(f"detected {sorted(d.id for d in dets)}, expected {sorted(EXPECTED_IDS)}")
    # The detector sees `gray`; the figure shows a coarsened copy so that sensor noise does not bloat the PNG.
    out = cv2.cvtColor((gray // QUANT * QUANT + QUANT // 2).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for d in dets:
        _draw(out, d, 1, 0, 0)
        draw_pose(out, d, K, SIZE)
    # inset: 4x magnification of the small, blurred tag, without axes
    d = next(d for d in dets if d.id == INSET_ID)
    c = d.corners.mean(0)
    half, mag = 40, 4
    x0 = min(max(int(round(c[0])) - half, 0), W - 2 * half)     # keep the crop inside the image
    y0 = min(max(int(round(c[1])) - half, 0), H - 2 * half)
    patch = cv2.resize(cv2.cvtColor(gray[y0:y0 + 2 * half, x0:x0 + 2 * half], cv2.COLOR_GRAY2BGR),
                       None, fx=mag, fy=mag, interpolation=cv2.INTER_CUBIC)
    # cv2.resize maps source pixel p to output pixel mag*(p - x0) + (mag - 1) / 2
    _draw(patch, d, mag, x0 - (mag - 1) / (2 * mag), y0 - (mag - 1) / (2 * mag), label=False)
    ph = patch.shape[0]
    ix, iy = W - ph - 16, H - ph - 16
    cv2.rectangle(out, (ix - 2, iy - 2), (ix + ph + 1, iy + ph + 1), WHITE, 2, cv2.LINE_AA)
    out[iy:iy + ph, ix:ix + ph] = patch
    _text(out, f"ID {INSET_ID} x{mag}", (ix + 8, iy + 28), 0.8)
    # connect the tag to the inset
    cv2.rectangle(out, (x0, y0), (x0 + 2 * half, y0 + 2 * half), WHITE, 1, cv2.LINE_AA)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    return out_path, ids


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/saddletag_detection.png")
    main(ap.parse_args().out)
