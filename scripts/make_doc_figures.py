"""Render the explanatory figures of docs/README.md (top page), docs/dev/algorithm.md, docs/user/usage.md, docs/user/pose.md, docs/user/lens.md,
docs/user/getting-started.md and docs/user/limitations.md into docs/img/.

    uv run python scripts/make_doc_figures.py [--out docs/img] [--only algo_marker_structure decode ...] [--n 20]

Figures of intermediate or final results call the detector itself (saddletag.detect, _measure, _Model,
_blurdec_tables, lens.view / render_view / to_image, the same formulas as Tracker._roi); structure figures are drawn
with OpenCV from module_matrix / saddle_points. All images are synthetic (saddletag.render and
benchmarks/synth_distort.py); nothing here has been checked with a real camera.
The limitations figures (occlusion, line_blur, curved_blur, low_contrast, far_tags, steep_tilt, curved_corners, rolling_shutter,
pose_small, pose_curved, mirror, fake_grid) draw SaddleTag only, with the generators of the matching benchmarks/ scripts.
Unless a figure says so (pose_small, pose_curved, mirror), examples are not picked: every condition uses a fixed base seed and N consecutive sub-seeds, the FIRST
image is drawn, and the count over all N images is written on the tile.
Colours follow the other figures: green = tag frame, magenta = saddle points, red / green / blue = x / y / z.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "benchmarks"))
import make_fisheye_figure as fish  # noqa: E402
import make_hard_cases_figure as hard  # noqa: E402
import make_readme_figure as base  # noqa: E402

import saddletag as st  # noqa: E402
from saddletag import lens as sl  # noqa: E402
from saddletag import render as rd  # noqa: E402

W, H, F, K, SIZE = base.W, base.H, base.F, base.K, base.SIZE
SH = base.SH
GREEN, MAGENTA, WHITE, BLACK = base.GREEN, base.MAGENTA, base.WHITE, base.BLACK
RED, GREEN_AX, BLUE = base.RED, base.GREEN_AX, base.BLUE
CYAN, YELLOW, ORANGE, GRAY = (255, 200, 0), (0, 220, 255), (0, 140, 255), (150, 150, 150)
DARK = (40, 40, 40)
FONT = cv2.FONT_HERSHEY_SIMPLEX
QUANT = base.QUANT
N = 20                 # images per condition in the statistics of the failure figure


# ------------------------------------------------------------------ drawing helpers
def _p(p):
    return base._pt(p)


def put(img, s, org, scale=0.5, col=DARK, th=1, center=False):
    """Plain text (for white diagram backgrounds). `center` centres it horizontally on org."""
    (tw, tht), _ = cv2.getTextSize(s, FONT, scale, th)
    x, y = org
    if center:
        x -= tw // 2
    cv2.putText(img, s, (int(x), int(y)), FONT, scale, col, th, cv2.LINE_AA)
    return tw, tht


def outlined(img, s, org, scale=0.5, col=WHITE):
    for c, t in ((BLACK, 4), (col, 1 if scale < 0.6 else 2)):
        cv2.putText(img, s, (int(org[0]), int(org[1])), FONT, scale, c, t, cv2.LINE_AA)


def titled(img, title, h=34, scale=0.6):
    band = np.full((h, img.shape[1], 3), 255, np.uint8)
    put(band, title, (8, h - 11), scale)
    return np.vstack([band, img])


def caption(img, lines, scale=0.5, h=24):
    """White band(s) under a panel with one line of text each (keeps text off busy image content)."""
    if isinstance(lines, str):
        lines = [lines]
    band = np.full((h * len(lines) + 6, img.shape[1], 3), 255, np.uint8)
    for i, s in enumerate(lines):
        put(band, s, (8, h * (i + 1) - 4), scale)
    return np.vstack([img, band])


def hcat(panels, gap=10):
    h = max(p.shape[0] for p in panels)
    out = []
    for i, p in enumerate(panels):
        if p.shape[0] < h:
            p = np.vstack([p, np.full((h - p.shape[0], p.shape[1], 3), 255, np.uint8)])
        out.append(p)
        if i < len(panels) - 1:
            out.append(np.full((h, gap, 3), 255, np.uint8))
    return np.hstack(out)


def vcat(panels, gap=10):
    w = max(p.shape[1] for p in panels)
    out = []
    for i, p in enumerate(panels):
        if p.shape[1] < w:
            p = np.hstack([p, np.full((p.shape[0], w - p.shape[1], 3), 255, np.uint8)])
        out.append(p)
        if i < len(panels) - 1:
            out.append(np.full((gap, w, 3), 255, np.uint8))
    return np.vstack(out)


def bgr(gray, quant=QUANT):
    """Gray image for display: coarsened so that sensor noise does not bloat the PNG."""
    return cv2.cvtColor((gray // quant * quant + quant // 2).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def zoom(gray, x0, y0, w, h, mag, quant=QUANT):
    """Crop [x0, x0+w) x [y0, y0+h) and enlarge by `mag`; returns (patch, map) with map(p) = canvas position of image px p."""
    patch = cv2.resize(gray[y0:y0 + h, x0:x0 + w], None, fx=mag, fy=mag, interpolation=cv2.INTER_NEAREST if mag >= 6 else cv2.INTER_CUBIC)
    patch = bgr(patch, quant)
    sh = (mag - 1) / (2 * mag) if mag < 6 else -0.5 + 0.5 / mag   # pixel centre convention of each interpolation
    return patch, (lambda p: (np.asarray(p, float) - (x0 - sh, y0 - sh)) * mag)


def poly(img, pts, col, th=2, closed=True):
    cv2.polylines(img, [np.array([_p(q) for q in pts])], closed, col, th, cv2.LINE_AA, SH)


def dot(img, p, r, col, fill=True):
    cv2.circle(img, _p(p), int(r * (1 << SH)), col, -1 if fill else 2, cv2.LINE_AA, SH)


def cross(img, p, r, col, th=2):
    p = np.asarray(p, float)
    cv2.line(img, _p(p - (r, 0)), _p(p + (r, 0)), col, th, cv2.LINE_AA, SH)
    cv2.line(img, _p(p - (0, r)), _p(p + (0, r)), col, th, cv2.LINE_AA, SH)


def arrow(img, a, b, col, th=2, head=10.0):
    base._arrow(img, np.asarray(a, float), np.asarray(b, float), col, th=th, edge=1, head=head)


def dashed(img, pts, col, closed=True):
    pts = np.asarray(pts, float)
    fish.dashed(img, pts if closed else pts, col)


def save(img, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    return path


def corners_of(Hm):
    return cv2.perspectiveTransform(np.float64([[[0, 0], [st.M, 0], [st.M, st.M], [0, st.M]]]), Hm)[0]


def grid_lines(img, Hm, mp, col, th=1, lo=0, hi=None):
    """Module grid lines lo..hi of homography Hm (modules -> image px), drawn through canvas map mp."""
    hi = st.M if hi is None else hi
    for k in range(lo, hi + 1):
        for a, b in (((k, lo), (k, hi)), ((lo, k), (hi, k))):
            s = np.linspace(0, 1, 12)[:, None]
            q = cv2.perspectiveTransform((np.array(a) + s * (np.array(b) - np.array(a))).reshape(-1, 1, 2).astype(np.float64), Hm)
            poly(img, mp(q.reshape(-1, 2)), col, th, closed=False)


def scene_one(tid, dist, tilt, azim, roll, seed, blur=0.7, noise=2.0, off=(0.0, 0.0), occ=None, size=(W, H)):
    rng = np.random.default_rng(seed)
    cv2.setRNGSeed(seed)
    w, h = size
    Kc = np.array([[F, 0, w / 2 - .5], [0, F, h / 2 - .5], [0, 0, 1]])
    bg = rd.background(w, h, rng, clutter=True)
    R, t = rd.pose_from(dist, tilt, azim, roll, offset=off)
    img, Hc = rd.render(st.module_matrix(tid), SIZE, Kc, R, t, bg, rng, blur=blur, noise=noise, occ=occ)
    return img, Hc, Kc


def _one(dets, tid):
    ds = [d for d in dets if d.id == tid]
    if len(ds) != 1:
        raise SystemExit(f"expected one detection of ID {tid}, got {[d.id for d in dets]}")
    return ds[0]


# ------------------------------------------------------------------ 1. marker layout (algorithm.md 1)
def fig_marker_layout():
    tid, P, q = 0, 44, 1
    mm = st.module_matrix(tid)
    S = (st.M + 2 * q) * P
    off = q * P

    def canvas():
        c = np.full((S, S, 3), 255, np.uint8)
        for y in range(st.M):
            for x in range(st.M):
                if mm[y, x] == 0:
                    cv2.rectangle(c, (off + x * P, off + y * P), (off + (x + 1) * P - 1, off + (y + 1) * P - 1), (70, 70, 70), -1)
        for k in range(st.M + 2 * q + 1):       # thin module grid incl. quiet zone
            cv2.line(c, (k * P, 0), (k * P, S), (205, 205, 205), 1)
            cv2.line(c, (0, k * P), (S, k * P), (205, 205, 205), 1)
        return c

    m2c = lambda x, y: (int(round(off + x * P)), int(round(off + y * P)))  # noqa: E731  module coords -> canvas px
    # (a) structure
    a = canvas()
    cv2.rectangle(a, (1, 1), (S - 2, S - 2), (230, 160, 60), 3)                      # quiet zone (outer edge)
    cv2.rectangle(a, m2c(0, 0), m2c(st.M, st.M), GREEN, 3)                         # outer edge of the black border
    cv2.rectangle(a, m2c(1, 1), m2c(st.M - 1, st.M - 1), GREEN, 2)
    bits = st._to_bits(int(st.CODES[tid]))
    for i in range(st.N):
        for j in range(st.N):
            x0, y0 = m2c(1 + 2 * j, 1 + 2 * i)
            cv2.rectangle(a, (x0, y0), (x0 + 2 * P, y0 + 2 * P), ORANGE, 2)
            k = st.N * i + j
            p = int(bits[i, j])
            outlined(a, f"k={k}", (x0 + 5, y0 + 17), 0.45, YELLOW)
            outlined(a, f"p={p}", (x0 + 5, y0 + 2 * P - 8), 0.45, WHITE)
    a = titled(a, "(a) border (green), 4x4 blocks (orange), quiet zone (blue)")
    # (b) saddle points
    b = canvas()
    sp = st.saddle_points(tid)
    for x, y in sp:
        cx, cy = m2c(x, y)
        centre = (x - 2) % 2 == 0 and (y - 2) % 2 == 0
        if centre:
            cv2.circle(b, (cx, cy), 9, MAGENTA, -1, cv2.LINE_AA)
        else:
            cv2.circle(b, (cx, cy), 8, MAGENTA, 3, cv2.LINE_AA)
    o = np.array(m2c(0, 0), float)
    arrow(b, o, o + (2.4 * P, 0), RED, 3)
    arrow(b, o, o + (0, 2.4 * P), GREEN_AX, 3)
    outlined(b, "x", o + (2.4 * P + 4, 16), 0.6, RED)
    outlined(b, "y", o + (6, 2.4 * P + 18), 0.6, GREEN_AX)
    outlined(b, "(0,0)", o + (-40, -8), 0.45)
    outlined(b, "(10,10)", np.array(m2c(st.M, st.M)) + (-30, 22), 0.45)
    b = titled(b, f"(b) saddle points of ID {tid}: {len(sp)} (filled: block centres)")
    # (c) one block and the effect of a 90 degree turn
    c = np.full((S + 34, S, 3), 255, np.uint8)
    Q = 70

    def block(img, x, y, p, label):
        cols = [[p, 1 - p], [1 - p, p]]
        for r in range(2):
            for s in range(2):
                v = 255 if cols[r][s] else 70
                cv2.rectangle(img, (x + s * Q, y + r * Q), (x + (s + 1) * Q - 1, y + (r + 1) * Q - 1), (v, v, v), -1)
        cv2.rectangle(img, (x, y), (x + 2 * Q, y + 2 * Q), ORANGE, 2)
        cv2.circle(img, (x + Q, y + Q), 9, MAGENTA, -1, cv2.LINE_AA)
        for (r, s), n in zip(((0, 0), (0, 1), (1, 0), (1, 1)), ("TL", "TR", "BL", "BR")):
            outlined(img, n, (x + s * Q + 6, y + r * Q + 20), 0.45, YELLOW)
        put(img, label, (x + Q, y + 2 * Q + 24), 0.55, center=True)

    block(c, 40, 40, 1, "bit p = 1")
    block(c, 300, 40, 0, "bit p = 0")
    put(c, "TL = BR = p, TR = BL = 1 - p (1 = white)", (20, 255), 0.5)
    put(c, "v = ((TL + BR) - (TR + BL)) / 2 ;  bit = v > 0", (20, 280), 0.5)
    block(c, 40, 320, 1, "p = 1")
    arrow(c, (205, 390), (275, 390), DARK, 2)
    put(c, "rot 90", (240, 375), 0.45, center=True)
    block(c, 300, 320, 0, "reads p = 0")
    put(c, "a 90 deg turn flips every block: R(B) = 1 - rot90(B, -1)", (20, S - 8), 0.5)
    c = titled(c[:S], "(c) one 2x2 block (bit) and a 90 deg turn")
    return hcat([a, b, c]), {"saddles": len(sp)}


# ------------------------------------------------------------------ 2. candidates (algorithm.md 2)
def fig_candidates():
    gray = base.scene()
    h, w = gray.shape
    f = max(0.5, max(h, w) / 640.0)
    small = cv2.resize(gray, (int(round(w / f)), int(round(h / f))), interpolation=cv2.INTER_AREA)
    fx = w / small.shape[1]
    blk = max(15, (min(small.shape) // 12) | 1)
    # same steps as the bright-image path of detect (the low-contrast branch, kc < 1, is not drawn)
    binary = cv2.adaptiveThreshold(small, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, blk, st.ADAPT_C)
    binary = cv2.bitwise_and(binary, cv2.threshold(cv2.blur(binary, (3, 3)), 255 * 2.5 / 9, 255, cv2.THRESH_BINARY)[1])
    cs, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    long_ = [c for c in cs if len(c) >= 4 * st.M * st.MIN_MODULE_PX]
    quads = []
    for c in long_:
        ap = cv2.approxPolyDP(c, 0.03 * len(c), True)
        if len(ap) != 4 or not cv2.isContourConvex(ap):
            continue
        area = cv2.contourArea(ap, True)
        if abs(area) < 0.5 * (st.M * st.MIN_MODULE_PX) ** 2:
            continue
        ap, cc = ap.reshape(4, 2), c.reshape(-1, 2)
        if area < 0:
            ap, cc = ap[::-1], cc[::-1]
        q = st._fit_quad(cc, ap)
        if q is not None:
            quads.append(q)
    dets = st.detect(gray)
    p1 = titled(bgr(small), f"(1) work image {small.shape[1]}x{small.shape[0]} (f = {f:g})")
    p2 = titled(cv2.cvtColor(255 - binary, cv2.COLOR_GRAY2BGR), "(2) adaptive threshold (dark = 1)")
    p3 = bgr(small)
    p3 = (p3 * 0.45 + 140).astype(np.uint8)
    cv2.drawContours(p3, cs, -1, (170, 170, 170), 1)
    cv2.drawContours(p3, long_, -1, (60, 60, 60), 1)
    for q in quads:
        poly(p3, q, YELLOW, 2)
    p3 = titled(p3, f"(3) {len(cs)} contours, {len(long_)} long enough, {len(quads)} quads (yellow)")
    p4 = bgr(gray)
    for d in dets:
        base._draw(p4, d, 1, 0, 0)
    p4 = cv2.resize(p4, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA)
    p4 = titled(p4, f"(4) decoded and refined: {len(dets)} tags (full resolution)")
    fig = vcat([hcat([p1, p2]), hcat([p3, p4])])
    fig = cv2.resize(fig, None, fx=0.8, fy=0.8, interpolation=cv2.INTER_AREA) // 16 * 16 + 8
    return fig, {"contours": len(cs), "long": len(long_), "quads": len(quads),
                                                    "tags": len(dets), "fx": fx}


# ------------------------------------------------------------------ 3. differential decoding (algorithm.md 3)
DECODE_OCC = (0.30, 0.30, 0.70, 0.50, 125)       # gray rectangle over the inside of the tag (tag units)


def fig_decode():
    tid = 9
    img, Hc, _ = scene_one(tid, 0.45, 25, 60, 15, 3, occ=DECODE_OCC)
    d = _one(st.detect(img), tid)
    Hq = cv2.getPerspectiveTransform(st._SRC_SQ, d.corners.astype(np.float32))      # modules -> px, tag orientation
    Q, MQ = st._Q, st._MQ
    patch = cv2.warpPerspective(img, Hq @ st._CAN, (MQ * Q, MQ * Q), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_REPLICATE)
    modq = patch.reshape(MQ, Q, MQ, Q)[:, 1:3, :, 1:3].astype(np.float32).mean((1, 3))
    mod = modq[1:-1, 1:-1]
    inner = mod[1:-1, 1:-1].reshape(st.N, 2, st.N, 2)
    D = inner[:, 0, :, 0] + inner[:, 1, :, 1]
    A = inner[:, 0, :, 1] + inner[:, 1, :, 0]
    v = (D - A) * 0.5
    white, black = np.maximum(D, A).mean() * 0.5, np.minimum(D, A).mean() * 0.5
    erased = np.abs(v) < st.ERASED_BELOW * (white - black)
    word = st._to_word(v > 0)
    got, k = st._decode(word, erased)
    truth = st._to_bits(int(st.CODES[tid]))
    # (a) image
    c = d.corners
    lo, hi = np.floor(c.min(0)).astype(int) - 25, np.ceil(c.max(0)).astype(int) + 25
    side = int(max(hi - lo))
    mag = 420 / side
    a, mp = zoom(img, lo[0], lo[1], side, side, mag)
    poly(a, mp(c), GREEN, 2)
    a = titled(a, "(a) image (grey box over the tag)")
    # (b) sampled modules
    P = 35
    b = np.full((MQ * P, MQ * P, 3), 255, np.uint8)
    for y in range(MQ):
        for x in range(MQ):
            g = int(modq[y, x])
            cv2.rectangle(b, (x * P, y * P), ((x + 1) * P - 1, (y + 1) * P - 1), (g, g, g), -1)
    for kk in range(MQ + 1):
        cv2.line(b, (kk * P, 0), (kk * P, MQ * P), (120, 120, 120), 1)
        cv2.line(b, (0, kk * P), (MQ * P, kk * P), (120, 120, 120), 1)
    cv2.rectangle(b, (P, P), ((MQ - 1) * P, (MQ - 1) * P), GREEN, 2)
    for i in range(st.N):
        for j in range(st.N):
            x0, y0 = (2 + 2 * j) * P, (2 + 2 * i) * P
            cv2.rectangle(b, (x0, y0), (x0 + 2 * P, y0 + 2 * P), ORANGE, 2)
    b = titled(b, "(b) 12x12 module means (centre 2x2 px)")
    # (c) block values
    Pb = 105
    cc_ = np.full((st.N * Pb, st.N * Pb, 3), 255, np.uint8)
    rng_ = float(white - black)
    for i in range(st.N):
        for j in range(st.N):
            x0, y0 = j * Pb, i * Pb
            t = float(np.clip(v[i, j] / rng_, -1, 1))
            if erased[i, j]:
                col = (200, 200, 200)
            elif t > 0:
                col = (int(255 - 120 * t), int(255 - 40 * t), 255)               # warm: bit 1
            else:
                col = (255, int(255 + 60 * t), int(255 + 160 * t))               # cool: bit 0
            cv2.rectangle(cc_, (x0, y0), (x0 + Pb - 1, y0 + Pb - 1), col, -1)
            cv2.rectangle(cc_, (x0, y0), (x0 + Pb - 1, y0 + Pb - 1), ORANGE, 2)
            put(cc_, "?" if erased[i, j] else str(int(v[i, j] > 0)), (x0 + Pb // 2, y0 + 52), 1.2, DARK, 2, center=True)
            put(cc_, f"v={int(round(float(v[i, j]))):+d}", (x0 + Pb // 2, y0 + 80), 0.5, DARK, 1, center=True)
            if truth is not None and not erased[i, j] and int(v[i, j] > 0) != int(truth[i, j]):
                cv2.rectangle(cc_, (x0 + 3, y0 + 3), (x0 + Pb - 4, y0 + Pb - 4), RED, 3)
            put(cc_, f"k={st.N * i + j}", (x0 + 6, y0 + 18), 0.42, (90, 90, 90))
    cc_ = titled(cc_, "(c) per block v = (D - A) / 2: bit = v > 0, ? = erased")
    e, t_ = int(erased.sum()), None
    if got >= 0:
        er = st._to_word(erased)
        t_ = int(st._POP[(word ^ st._ROTS[got][k]) & (~er & 0xFFFF)])
    fig = hcat([a, b, cc_])
    foot = np.full((60, fig.shape[1], 3), 255, np.uint8)
    put(foot, f"erased e = {e} (|v| < {st.ERASED_BELOW:g} x (white - black) = {st.ERASED_BELOW * rng_:.1f}),  "
              f"readable but wrong t = {t_},  2t + e = {2 * t_ + e if t_ is not None else '-'} < 5  ->  ID {got}  "
              f"(true ID {tid})", (10, 38), 0.6)
    return vcat([fig, foot]), {"id": got, "erased": e, "wrong": t_, "true": tid}


# ------------------------------------------------------------------ 4. saddle window (algorithm.md 4)
def fig_saddle_window():
    tid = 3
    img, Hc, _ = scene_one(tid, 0.55, 35, 20, 10, 5, blur=1.0)
    d0 = _one(st.detect(img, refine=False), tid)          # H from the quad only (no refinement)
    d1 = _one(st.detect(img), tid)
    obj = d0.obj_modules.reshape(-1, 1, 2)
    _, mpx, _ = st._geom(d0.H)
    pred = cv2.perspectiveTransform(obj, d0.H).reshape(-1, 2)
    pts, keep = st._measure(img, d0.H, obj)
    pts = pts.reshape(-1, 2)
    win = int(np.clip(st.WIN_FRAC * mpx, 2, 10))
    truth = cv2.perspectiveTransform(obj, Hc).reshape(-1, 2)
    c = d1.corners
    lo, hi = np.floor(c.min(0)).astype(int) - 12, np.ceil(c.max(0)).astype(int) + 12
    side = int(max(hi - lo))
    mag = 600 / side
    a, mp = zoom(img, lo[0], lo[1], side, side, mag)
    poly(a, mp(d0.corners), GREEN, 2)
    for p, q, ok in zip(pred, pts, keep):
        r = win * mag
        cv2.rectangle(a, _p(mp(p) - r), _p(mp(p) + r), YELLOW, 1, cv2.LINE_AA, SH)
        cross(a, mp(p), 6, CYAN, 2)
        if ok:
            dot(a, mp(q), 4, MAGENTA)
    # pick the saddle whose prediction is farthest from the truth for the close-up
    j = int(np.argmax(np.linalg.norm(pred - truth, axis=1)))
    r = win * mag
    cv2.rectangle(a, _p(mp(pred[j]) - r - 4), _p(mp(pred[j]) + r + 4), ORANGE, 3, cv2.LINE_AA, SH)
    a = titled(a, f"(a) ID {tid}: module {mpx:.1f} px, window half width {win} px ({st.WIN_FRAC} module)")
    # (b) close-up of one window
    cx, cy = np.round(pred[j]).astype(int)
    hw = win + 3
    mag2 = 300 / (2 * hw + 1)
    b, mp2 = zoom(img, cx - hw, cy - hw, 2 * hw + 1, 2 * hw + 1, mag2, quant=4)
    r2 = win * mag2
    cv2.rectangle(b, _p(mp2(pred[j]) - r2), _p(mp2(pred[j]) + r2), YELLOW, 2, cv2.LINE_AA, SH)
    cross(b, mp2(pred[j]), 14, CYAN, 3)
    if keep[j]:
        dot(b, mp2(pts[j]), 8, MAGENTA)
    dot(b, mp2(truth[j]), 4, WHITE)
    dot(b, mp2(truth[j]), 2.5, BLACK)
    e0, e1 = np.linalg.norm(pred[j] - truth[j]), np.linalg.norm(pts[j] - truth[j])
    b = titled(b, f"(b) close-up: {e0:.2f} px -> {e1:.2f} px", scale=0.55)
    leg = np.full((150, b.shape[1], 3), 255, np.uint8)
    cross(leg, (20, 20), 9, CYAN, 3)
    put(leg, "predicted by the quad H", (40, 26), 0.5)
    cv2.rectangle(leg, (11, 42), (29, 60), YELLOW, 2)
    put(leg, "search window", (40, 57), 0.5)
    dot(leg, (20, 82), 7, MAGENTA)
    put(leg, "cornerSubPix result", (40, 88), 0.5)
    dot(leg, (20, 114), 4, WHITE)
    dot(leg, (20, 114), 2.5, BLACK)
    put(leg, "true position (synthetic)", (40, 120), 0.5)
    err0 = np.linalg.norm(pred - truth, axis=1)
    err1 = np.linalg.norm(pts[keep] - truth[keep], axis=1)
    errd = np.linalg.norm(d1.saddles - cv2.perspectiveTransform(d1.obj_modules.reshape(-1, 1, 2), Hc).reshape(-1, 2), axis=1)
    return hcat([a, vcat([b, leg])]), {"pred_med": float(np.median(err0)), "meas_med": float(np.median(err1)),
                                       "final_med": float(np.median(errd)), "kept": int(keep.sum()), "n": len(keep)}


# ------------------------------------------------------------------ 5. dense fit (algorithm.md 5)
def fig_dense_fit():
    tid = 21
    img, Hc, _ = scene_one(tid, 1.5, 30, 100, -15, 7, blur=2.0)
    d = _one(st.detect(img), tid)
    if d.fit is None:
        raise SystemExit("dense fit was not used")
    d0 = _one(st.detect(img, refine=False), tid)
    obj = d0.obj_modules.reshape(-1, 1, 2)
    Hs, _, _ = st._saddle_fit(img, obj, d0.H)                     # where the dense fit starts
    _, mpx, _ = st._geom(Hs)
    m = st._Model(img, tid, d.H, mpx)
    sigma, L, th = d.blur
    tmpl, TS = st._template(tid, 16)

    def model_with(Hm):
        m.sharpf = cv2.warpPerspective(tmpl, m.G @ Hm @ TS, (m.real.shape[1], m.real.shape[0]), flags=cv2.INTER_LINEAR,
                                       borderValue=255).astype(np.float32)
        m._gcache = None
        m.L, m.theta = L, th
        v = m._model(sigma)
        msk = m.mask.astype(bool)
        x, y = v[msk], m.real[msk]
        a_, b_ = np.polyfit(x, y, 1)
        fitv = a_ * v + b_
        res = m.real - fitv
        return m.sharpf.copy(), fitv, res, float(np.sqrt((res[msk] ** 2).mean())), m.score(sigma)

    S0, M0, R0, rms0, sc0 = model_with(Hs)
    S1, M1, R1, rms1, sc1 = model_with(d.H)
    msk = m.mask.astype(bool)
    mag = 300 / max(m.real.shape)

    def show(x, title, res=False):
        if res:
            g = np.clip(128 + 3.0 * x, 0, 255)
            g = np.where(msk, g, 235)
        else:
            g = np.clip(x, 0, 255)
        p = cv2.resize(g.astype(np.uint8), None, fx=mag, fy=mag, interpolation=cv2.INTER_NEAREST)
        p = cv2.cvtColor(p, cv2.COLOR_GRAY2BGR)
        return titled(p, title, scale=0.5)

    im = show(m.real, f"(a) image, module {mpx:.1f} px")
    pa = show(S1, "(b) sharp model S under H")
    pb = show(M1, f"(c) S blurred (sigma {sigma:.2f} px)")
    pc = show(R0, f"(d) residual, saddle H: rms {rms0:.1f}", True)
    pd = show(R1, f"(e) residual, fitted H: rms {rms1:.1f}", True)
    fig = hcat([im, pa, pb, pc, pd], gap=8)
    foot = np.full((40, fig.shape[1], 3), 255, np.uint8)
    put(foot, f"blur estimated from the image: sigma {sigma:.2f} px, line {L:.2f} px.  correlation (score) "
              f"{sc0:.3f} -> {sc1:.3f}.  Residual shown x3 around grey (mask: tag + 1 module).", (8, 26), 0.5)
    return vcat([fig, foot], gap=0), {"sigma": sigma, "rms0": rms0, "rms1": rms1, "sc0": sc0, "sc1": sc1, "fit": d.fit}


# ------------------------------------------------------------------ 6. blur templates (algorithm.md 3)
def fig_blurdec():
    tb = st._blurdec_tables()
    rng = np.random.default_rng([hard.SEED, 99])
    cv2.setRNGSeed(99)
    bg = rd.background(W, H, rng, clutter=True)
    img, tid, Hc = hard.make_image(bg, rng, dict(motion=24.0))
    Q, MQ = st._Q, st._MQ
    rot = 0
    patch = cv2.warpPerspective(img, Hc @ st._CAN, (MQ * Q, MQ * Q), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_REPLICATE)
    modq = patch.reshape(MQ, Q, MQ, Q)[:, 1:3, :, 1:3].astype(np.float32).mean((1, 3))
    o = modq[2:-2, 2:-2].ravel().astype(np.float32)
    o = o - o.mean()
    o /= np.linalg.norm(o) + 1e-9
    C = tb["T"] @ o                                    # (36 kernels, 128 words)
    best_w = C.max(0)
    per_id = np.array([best_w[tb["ids"] == i].max() for i in range(len(st.CODES))])
    got, krot = st._blurdec(modq)
    j = int(best_w.argmax())
    kern = int(C[:, j].argmax())
    a_i, l_i = divmod(kern, len(st._BLURDEC_LENGTHS))
    other = int(np.argsort(per_id)[-2]) if int(per_id.argmax()) == tb["ids"][j] else int(per_id.argmax())
    jo = int(np.flatnonzero(tb["ids"] == other)[best_w[tb["ids"] == other].argmax()])
    ko = int(C[:, jo].argmax())
    # (a) image
    c = corners_of(Hc)
    lo, hi = np.floor(c.min(0)).astype(int) - 30, np.ceil(c.max(0)).astype(int) + 30
    side = int(max(hi - lo))
    a, mp = zoom(img, lo[0], lo[1], side, side, 300 / side)
    dashed(a, mp(c), GREEN)
    a = titled(a, f"(a) motion blur 24 px, ID {tid}", scale=0.5)

    def show8(x, title):
        x = x.reshape(8, 8)
        x = (x - x.min()) / (np.ptp(x) + 1e-9) * 255
        p = cv2.resize(x.astype(np.uint8), (240, 240), interpolation=cv2.INTER_NEAREST)
        p = cv2.cvtColor(p, cv2.COLOR_GRAY2BGR)
        for k in range(0, 9, 2):
            cv2.line(p, (k * 30, 0), (k * 30, 240), ORANGE, 1)
            cv2.line(p, (0, k * 30), (240, k * 30), ORANGE, 1)
        return titled(p, title, scale=0.48)

    b = show8(o, "(b) observed inner 8x8")
    ang = 180 * a_i / st._BLURDEC_ANGLES
    t1 = show8(tb["T"][kern, j], f"(c) ID {tb['ids'][j]}: {ang:.0f} deg, {st._BLURDEC_LENGTHS[l_i]} mod")
    ao, lo_ = divmod(ko, len(st._BLURDEC_LENGTHS))
    t2 = show8(tb["T"][ko, jo], f"(d) ID {other}: {180 * ao / st._BLURDEC_ANGLES:.0f} deg, {st._BLURDEC_LENGTHS[lo_]} mod")
    # (e) bar chart of the best correlation per ID
    bw, bh = 520, 240
    e = np.full((bh, bw, 3), 255, np.uint8)
    x0, y0, y1 = 40, 20, bh - 40
    lo_v = min(0.0, float(per_id.min()))
    yv = lambda v: int(y1 - (v - lo_v) / (1.0 - lo_v) * (y1 - y0))  # noqa: E731
    for i, v in enumerate(per_id):
        x = x0 + i * 14
        col = GREEN if i == tid else ((120, 120, 120) if i != other else ORANGE)
        cv2.rectangle(e, (x, yv(v)), (x + 10, yv(lo_v)), col, -1)
    for v in (0.0, 0.5, 1.0):
        if v >= lo_v:
            cv2.line(e, (x0 - 4, yv(v)), (x0 + 32 * 14, yv(v)), (210, 210, 210), 1)
            put(e, f"{v:.1f}", (4, yv(v) + 5), 0.4)
    put(e, "ID 0 ... 31", (x0 + 150, bh - 18), 0.45)
    m_ = float(per_id.max() - np.sort(per_id)[-2])
    e = titled(e, f"(e) best correlation per ID: margin {m_:.2f} (needs {st._BLURDEC_MARGIN})", scale=0.48)
    fig = hcat([a, b, t1, t2, e], gap=8)
    return fig, {"tid": tid, "got": got, "margin": m_, "best": int(per_id.argmax()), "rot": rot}


def fig_kcheck():
    """Disc defocus (radius 1 module) flips the blocks whose neighbours hold the same bit; the word becomes another ID's,
    but the kernel-template check still ranks the true ID first. Ideal front view, no noise."""
    tid, r = 24, 1.0
    Q = st._BLURDEC_Q
    m = np.pad(st.module_matrix(tid), 1, constant_values=1).astype(np.float32)
    img = cv2.filter2D(np.kron(m, np.ones((Q, Q), np.float32)), -1, st._disk_kernel(r), borderType=cv2.BORDER_REPLICATE)
    modq = img.reshape(12, Q, 12, Q)[:, Q // 4:Q - Q // 4, :, Q // 4:Q - Q // 4].mean((1, 3))
    inner = modq[2:-2, 2:-2].reshape(4, 2, 4, 2)
    v = (inner[:, 0, :, 0] + inner[:, 1, :, 1] - inner[:, 0, :, 1] - inner[:, 1, :, 0]) * 0.5
    bits = np.asarray(st._to_bits(st.CODES[tid])).reshape(4, 4).astype(int)
    read = (v > 0).astype(int)
    got = int(st._LUT_ID[int(st._to_word(v > 0))])
    flipped = read != bits
    cell = 56

    def blocks(b, title, mark=None):
        p = np.full((4 * cell, 4 * cell, 3), 255, np.uint8)
        for i in range(4):
            for j in range(4):
                col = 255 if b[i, j] else 40          # sign of the block's diagonal difference
                cv2.rectangle(p, (j * cell, i * cell), ((j + 1) * cell - 1, (i + 1) * cell - 1), (col, col, col), -1)
                cv2.rectangle(p, (j * cell, i * cell), ((j + 1) * cell - 1, (i + 1) * cell - 1), GRAY, 1)
                if mark is not None and mark[i, j]:
                    cv2.rectangle(p, (j * cell + 3, i * cell + 3), ((j + 1) * cell - 5, (i + 1) * cell - 5), RED, 3)
        return titled(p, title, scale=0.48)

    ideal = cv2.resize(np.clip((m * 185 + 30), 0, 255).astype(np.uint8), None, fx=18, fy=18, interpolation=cv2.INTER_NEAREST)
    blur = cv2.resize(np.clip(modq * 185 + 30, 0, 255).astype(np.uint8), None, fx=18, fy=18, interpolation=cv2.INTER_NEAREST)
    a = titled(bgr(ideal, 1), f"(a) ID {tid}, sharp", scale=0.48)
    b = titled(bgr(blur, 1), f"(b) disc r = {r} module, 12x12", scale=0.48)
    c = blocks(bits, f"(c) true bits (ID {tid})")
    d = blocks(read, f"(d) read bits (red = flipped): ID {got}", flipped)
    tb = st._kcheck_tables()
    o = modq[2:-2, 2:-2].ravel().astype(np.float32)
    o = o - o.mean()
    o /= np.linalg.norm(o) + 1e-9
    per_id = np.array([(tb["T"] @ o).max(0)[tb["ids"] == i].max() for i in range(len(st.CODES))])
    bw, bh = 520, 240
    e = np.full((bh, bw, 3), 255, np.uint8)
    x0, y0, y1 = 40, 20, bh - 40
    lo_v = min(0.0, float(per_id.min()))
    yv = lambda x: int(y1 - (x - lo_v) / (1.0 - lo_v) * (y1 - y0))  # noqa: E731
    for i, x in enumerate(per_id):
        cv2.rectangle(e, (x0 + i * 14, yv(x)), (x0 + i * 14 + 10, yv(lo_v)), GREEN if i == tid else (ORANGE if i == got else (120, 120, 120)), -1)
    for x in (0.0, 0.5, 1.0):
        if x >= lo_v:
            cv2.line(e, (x0 - 4, yv(x)), (x0 + 32 * 14, yv(x)), (210, 210, 210), 1)
            put(e, f"{x:.1f}", (4, yv(x) + 5), 0.4)
    put(e, "ID 0 ... 31", (x0 + 150, bh - 18), 0.45)
    margin = float(per_id[tid] - np.delete(per_id, tid).max())
    e = titled(e, f"(e) best correlation per ID: ID {tid} - others = {margin:+.2f} (needs >= {st._KCHECK_MARGIN})", scale=0.48)
    return hcat([a, b, c, d, e], gap=8), {"tid": tid, "got": got, "flipped": int(flipped.sum()), "margin": margin,
                                           "ok": bool(st._kernel_check(modq, tid)), "got_ok": bool(st._kernel_check(modq, got))}


# ------------------------------------------------------------------ 7. lens= virtual pinhole (algorithm.md 8)
def fig_lens_view():
    model = fish.fisheye_model(150)
    lens = sl.Fisheye(model.K)
    img, tags = fish.make_scene(model, 0)
    idx = 4                                            # the tag at the right edge (1180, 300)
    tid, proj = tags[idx]
    true_c = proj(np.array([[st.M / 2, st.M / 2]]))[0]
    blobs = sl._blobs(img, 640)
    bl = min(blobs, key=lambda b: np.linalg.norm(b[1] - true_c))
    ctr, diag = bl[1], bl[2]
    v = sl.view(lens, ctr, diag)
    crop = sl.render_view(img, lens, v)
    dets = [d for d in st.detect(crop) if d.id == tid]
    Sv = v[2]
    # crop footprint in the original image
    s = np.linspace(0, Sv - 1, 30)
    edge = np.r_[np.c_[s, 0 * s], np.c_[0 * s + Sv - 1, s], np.c_[s[::-1], 0 * s + Sv - 1], np.c_[0 * s, s[::-1]]]
    foot = sl.to_image(lens, v, edge)
    sc = 0.5
    a = bgr(cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA), 16)
    poly(a, foot * sc, CYAN, 2)
    dot(a, ctr * sc, 4, CYAN)
    a = titled(a, "(a) fisheye 150 deg (synthetic): blob centre (dot), area of the view (cyan)", scale=0.5)
    # (u) the whole image undistorted to ONE pinhole camera with the focal length of the fisheye centre
    fo = lens.f
    hx = np.tan(np.deg2rad(70)) * fo
    hy = abs(lens.unproject(np.array([[W / 2 - 0.5, -0.5]]))[0, 1]) * fo        # top edge of the fisheye frame
    Wu, Hu = int(2 * hx), int(2 * hy)
    gu, gv = np.meshgrid(np.arange(Wu, dtype=np.float64), np.arange(Hu, dtype=np.float64))
    rays = np.c_[(gu.ravel() - (Wu - 1) / 2) / fo, (gv.ravel() - (Hu - 1) / 2) / fo, np.ones(gu.size)]
    m = lens.project(rays).reshape(Hu, Wu, 2).astype(np.float32)
    und = cv2.remap(img, m[..., 0], m[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    su = a.shape[1] * 1.0 / Wu
    u = bgr(cv2.resize(und, None, fx=su, fy=su, interpolation=cv2.INTER_AREA), 16)
    to_u = lambda p: ((lens.unproject(p) * fo) + ((Wu - 1) / 2, (Hu - 1) / 2)) * su  # noqa: E731
    poly(u, to_u(fish.outline(proj, 40)), GREEN, 2)
    x0u, y0u = ((Wu - W) / 2) * su, ((Hu - H) / 2) * su
    dashed(u, np.array([[x0u, y0u], [x0u + W * su, y0u], [x0u + W * su, y0u + H * su], [x0u, y0u + H * su]]), ORANGE)
    u = titled(u, f"(b) whole image undistorted to one pinhole (same f, +-70 deg): {Wu}x{Hu} px", scale=0.5)
    u = caption(u, [f"orange: a {W}x{H} output of the same f keeps only the centre;",
                    "the edge tag (green) is stretched, or cut off when the output is smaller"])
    magc = 300 / Sv
    b = bgr(cv2.resize(crop, (300, 300), interpolation=cv2.INTER_CUBIC), 16)
    sh = (magc - 1) / (2 * magc)
    for d in dets:
        base._draw(b, d, magc, -sh, -sh, label=False)
    b = titled(b, f"(c) lens=: view {Sv}x{Sv} px, f {v[1]:.0f} px", scale=0.5)
    # (c) points mapped back, close-up in the original
    back = [sl.to_image(lens, v, d.saddles) for d in dets]
    tc = fish.outline(proj, 40)
    lo, hi = np.floor(tc.min(0)).astype(int) - 10, np.ceil(tc.max(0)).astype(int) + 10
    side = int(max(hi - lo))
    lo = np.minimum(np.maximum(lo, 0), np.array([W, H]) - side)
    c, mp = zoom(img, int(lo[0]), int(lo[1]), side, side, 300 / side, quant=16)
    poly(c, mp(tc), GREEN, 2)
    for q in back:
        for p in q:
            dot(c, mp(p), 3, MAGENTA)
    c = titled(c, f"(d) to_image: ID {tid} back in the image", scale=0.5)
    errs = [float(np.linalg.norm(proj(d.obj_modules) - q, axis=1).mean()) for d, q in zip(dets, back)]
    note = np.full((b.shape[0], 520, 3), 255, np.uint8)
    for i, line in enumerate(["lens= (c, d): instead of one big undistorted image,",
                              "each candidate gets its own small pinhole view",
                              "aimed at it, so the tag is nearly undistorted",
                              "and not stretched. detect() runs on the view and",
                              "to_image() maps the points back to the fisheye",
                              "pixels.", "",
                              "A pinhole image cannot hold 180 deg, and its edges",
                              "grow as tan(angle): at 63 deg (this tag) one degree",
                              f"is {1 / np.cos(np.deg2rad(63)) ** 2:.1f}x as wide as at the centre."]):
        put(note, line, (14, 50 + 26 * i), 0.5)
    fig = vcat([hcat([a, u], gap=8), hcat([b, c, note], gap=8)])
    return fig, {"tid": tid, "found": len(dets), "err": errs, "S": Sv}


# ------------------------------------------------------------------ 8. Detection fields (usage.md)
def fig_detection_fields():
    tid = 5
    img, Hc, Kc = scene_one(tid, 0.45, 35, 210, 25, 11)
    d = _one(st.detect(img), tid)
    c = d.corners
    lo, hi = np.floor(c.min(0)).astype(int) - 60, np.ceil(c.max(0)).astype(int) + 60
    side = int(max(hi - lo))
    mag = 640 / side
    a, mp = zoom(img, lo[0], lo[1], side, side, mag, quant=16)
    grid_lines(a, d.H, mp, (120, 230, 120), 1)
    poly(a, mp(c), GREEN, 3)
    for i, p in enumerate(c):
        dot(a, mp(p), 7, YELLOW)
        q = mp(p) + (mp(p) - mp(c.mean(0))) * 0.14
        outlined(a, f"corners[{i}]", q - (45, -6), 0.6, YELLOW)
    for p in d.saddles:
        dot(a, mp(p), 4, MAGENTA)
    # one saddle point and its module coordinates
    ks = int(np.argmin(np.abs(d.obj_modules - (2, 2)).sum(1)))
    cv2.circle(a, _p(mp(d.saddles[ks])), 14 << SH, CYAN, 3, cv2.LINE_AA, SH)
    om = d.obj_modules[ks]
    o = d.H @ np.array([0, 0, 1.0])
    o = o[:2] / o[2]
    px = d.H @ np.array([2.0, 0, 1.0])
    py = d.H @ np.array([0, 2.0, 1.0])
    arrow(a, mp(o), mp(px[:2] / px[2]), RED, 3)
    arrow(a, mp(o), mp(py[:2] / py[2]), GREEN_AX, 3)
    a = titled(a, "ID 5: corners (yellow), saddles (magenta), module grid through H (light green)")
    panel = np.full((a.shape[0], 380, 3), 255, np.uint8)
    lines = [f"id          {d.id}", f"hamming     {d.hamming}", f"score       {d.score:.3f}",
             f"blur        ({d.blur[0]:.2f}, {d.blur[1]:.2f}, {d.blur[2]:.2f})",
             f"iso         {'None' if d.iso is None else f'{d.iso:.3f}'}",
             f"fit         {'None' if d.fit is None else f'{d.fit:.3f}'}",
             "corners     4 x 2", f"saddles     {len(d.saddles)} x 2", f"obj_modules {len(d.obj_modules)} x 2",
             "H           3 x 3", "", "corners: outer edge of the", "black border, in the tag's", "own order (TL, TR, BR, BL",
             "of the tag, not of the image)", "", f"cyan ring: saddles[{ks}]", f"  <-> obj_modules[{ks}] = ({om[0]:g}, {om[1]:g})",
             "", "red / green arrows:", "module x / y from corners[0]"]
    for i, s in enumerate(lines):
        put(panel, s, (14, 70 + 28 * i), 0.55)
    return hcat([a, panel]), {"n_saddles": len(d.saddles), "score": d.score}


# ------------------------------------------------------------------ 9. coordinate systems (pose.md, getting-started.md)
def _project_iso(P, o, s):
    """Simple oblique drawing of a 3-D point (x right, y down, z away) on a 2-D canvas."""
    P = np.asarray(P, float)
    return o + s * np.array([P[0] + 0.45 * P[2], P[1] - 0.30 * P[2]])


def fig_coords():
    # (a) tag frame on the tag image
    P, q, pad = 40, 1, 36
    t = cv2.cvtColor(st.draw(0, P, q), cv2.COLOR_GRAY2BGR)
    t = (t * 0.55 + 110).astype(np.uint8)
    t = cv2.copyMakeBorder(t, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=WHITE)
    off = q * P + pad
    o = np.array([off, off], float)
    arrow(t, o, o + (2.5 * P, 0), RED, 3)
    arrow(t, o, o + (0, 2.5 * P), GREEN_AX, 3)
    put(t, "module x", o + (2.5 * P + 8, -30), 0.55, RED, 2)
    put(t, "module y", o + (-70, 2.5 * P + 30), 0.55, GREEN_AX, 2)
    put(t, "(0, 0)", o + (-66, -30), 0.5)
    cc = o + st.M * P / 2
    arrow(t, cc, cc + (2.5 * P, 0), RED, 4)
    arrow(t, cc, cc + (0, 2.5 * P), GREEN_AX, 4)
    cv2.circle(t, _p(cc), 14 << SH, BLUE, 3, cv2.LINE_AA, SH)
    cv2.line(t, _p(cc - 9), _p(cc + 9), BLUE, 3, cv2.LINE_AA, SH)
    cv2.line(t, _p(cc + (-9, 9)), _p(cc + (9, -9)), BLUE, 3, cv2.LINE_AA, SH)
    outlined(t, "x", cc + (2.5 * P + 6, 6), 0.7, RED)
    outlined(t, "y", cc + (-6, 2.5 * P + 26), 0.7, GREEN_AX)
    outlined(t, "z (into the tag)", cc + (16, -18), 0.6, (255, 160, 80))
    put(t, "(10, 10)", o + st.M * P + (10, 50), 0.5)
    a = titled(t, "(a) tag: modules (top left) and pose frame (centre)", scale=0.55)
    # (b) camera frame and tvec (oblique sketch)
    S = a.shape[0] - 34
    b = np.full((S, 520, 3), 255, np.uint8)
    oc = np.array([60.0, 330.0])
    sc = 170.0
    pr = lambda P: _project_iso(P, oc, sc)  # noqa: E731
    cam = np.array([[-.18, -.12, .25], [.18, -.12, .25], [.18, .12, .25], [-.18, .12, .25]])
    for p in cam:
        cv2.line(b, _p(pr((0, 0, 0))), _p(pr(p)), (150, 150, 150), 1, cv2.LINE_AA, SH)
    poly(b, np.array([pr(p) for p in cam]), (150, 150, 150), 1)
    arrow(b, pr((0, 0, 0)), pr((.6, 0, 0)), RED, 3)
    arrow(b, pr((0, 0, 0)), pr((0, .6, 0)), GREEN_AX, 3)
    arrow(b, pr((0, 0, 0)), pr((0, 0, .8)), BLUE, 3)
    put(b, "x", pr((.64, 0.04, 0)), 0.6, RED, 2)
    put(b, "y", pr((0.04, .66, 0)), 0.6, GREEN_AX, 2)
    put(b, "z (optical axis)", pr((-0.1, 0, .85)) + (-20, -14), 0.55, BLUE, 2)
    put(b, "camera", pr((0.08, .3, 0)), 0.55)
    tc = np.array([1.3, -0.15, 1.2])
    R = cv2.Rodrigues(np.array([0.0, -0.6, 0.0]))[0]
    half = 0.22
    sq = np.array([tc + R @ np.array([x, y, 0]) for x, y in ((-half, -half), (half, -half), (half, half), (-half, half))])
    poly(b, np.array([pr(p) for p in sq]), GREEN, 3)
    arrow(b, pr((0, 0, 0)), pr(tc), ORANGE, 2)
    put(b, "tvec", (pr(tc * 0.5) + (0, 26)), 0.6, ORANGE, 2)
    arrow(b, pr(tc), pr(tc + R @ np.array([.3, 0, 0])), RED, 3, head=8)
    arrow(b, pr(tc), pr(tc + R @ np.array([0, .3, 0])), GREEN_AX, 3, head=8)
    arrow(b, pr(tc), pr(tc + R @ np.array([0, 0, .3])), BLUE, 3, head=8)
    put(b, "tag (rvec: its axes", pr(sq[0]) + (-50, -40), 0.5)
    put(b, "seen from the camera)", pr(sq[0]) + (-50, -18), 0.5)
    b = titled(b, "(b) camera frame: rvec, tvec give the tag frame", scale=0.55)
    # (c) synthetic image with the pose
    img, Hc, Kc = scene_one(5, 0.75, 30, 45, 10, 1)
    d = _one(st.detect(img), 5)
    c = d.corners
    lo = np.floor(c.mean(0)).astype(int) - 150
    side = 300
    full = bgr(img, 16)
    base._draw(full, d, 1, 0, 0, label=False)
    base.draw_pose(full, d, Kc, SIZE)
    p = full[lo[1]:lo[1] + side, lo[0]:lo[0] + side]
    p = cv2.resize(p, (S, S), interpolation=cv2.INTER_CUBIC)
    grey = (p.max(2).astype(int) - p.min(2)) < 8                 # re-quantize the image, keep the coloured marks
    p[grey] = p[grey] // 16 * 16 + 8
    p = titled(p, "(c) d.pose(): x, y and -z (toward the camera)", scale=0.55)
    return hcat([a, b, p]), {}


# ------------------------------------------------------------------ 10. getting started (getting-started.md)
def fig_getting_started():
    # step 2: tag0.png
    t = cv2.cvtColor(st.draw(0), cv2.COLOR_GRAY2BGR)
    t = cv2.resize(t, (300, 300), interpolation=cv2.INTER_AREA)
    cv2.rectangle(t, (0, 0), (299, 299), (180, 180, 180), 1)
    a = titled(t, "2. tag0.png (480 x 480 px)", scale=0.55)
    # steps 3-4: frame.png exactly as in the document
    Kc = np.array([[F, 0, W / 2 - 0.5], [0, F, H / 2 - 0.5], [0, 0, 1]])
    rng = np.random.default_rng(1)
    bg = rd.background(W, H, rng)
    R, tv = rd.pose_from(0.75, 30, 45, 10)
    img, _ = rd.render(st.module_matrix(5), 0.10, Kc, R, tv, bg, rng)
    dets = st.detect(img)
    d = _one(dets, 5)
    full = bgr(img)
    base._draw(full, d, 1, 0, 0)
    rvec, tvec = base.draw_pose(full, d, Kc, SIZE)
    cx, cy = np.round(d.corners.mean(0)).astype(int)
    x0, y0 = cx - 200, cy - 150
    b = cv2.resize(full[y0:y0 + 300, x0:x0 + 400], (400, 300), interpolation=cv2.INTER_AREA)
    b = caption(titled(b, "3-4. frame.png: ID, corners, saddles, pose", scale=0.55),
                f"tvec = ({tvec[0, 0]:.3f}, {tvec[1, 0]:.3f}, {tvec[2, 0]:.3f}) m", 0.55)
    # step 5: clip.avi as in the document (frames kept in memory, no MJPG compression)
    rng = np.random.default_rng(2)
    bg = rd.background(W, H, rng)
    trk = st.Tracker(K=Kc, dist=np.zeros(5), size=0.10)
    path, fulls, last = [], [], None
    for i in range(30):
        R, tv = rd.pose_from(0.75, 20 + i, 45, 10, offset=(-0.2 + 0.01 * i, 0.0))
        frame, _ = rd.render(st.module_matrix(5), 0.10, Kc, R, tv, bg, rng)
        before = trk.full_frames
        ds = trk.update(frame)
        for dd in ds:
            path.append(dd.corners.mean(0))
            fulls.append(trk.full_frames > before)
            last = (frame, dd)
    frame, dd = last
    full = bgr(frame)
    for p0, p1 in zip(path[:-1], path[1:]):
        cv2.line(full, _p(p0), _p(p1), CYAN, 2, cv2.LINE_AA, SH)
    for p in path:
        dot(full, p, 3, CYAN)
    base._draw(full, dd, 1, 0, 0)
    base.draw_pose(full, dd, Kc, SIZE)
    for p, fl in zip(path, fulls):                                  # on top, so the last one is not under the tag
        if fl:
            dot(full, p, 6, ORANGE)
    xs = np.array(path)
    cx = int(np.clip((xs[:, 0].min() + xs[:, 0].max()) / 2, 300, W - 300))
    cy = int(np.clip(xs[:, 1].mean(), 150, H - 150))
    c = cv2.resize(full[cy - 150:cy + 150, cx - 300:cx + 300], (600, 300), interpolation=cv2.INTER_AREA)
    c = caption(titled(c, "5. clip.avi: Tracker, path of the tag centre over 30 frames", scale=0.55),
                f"{len(path)} frames with a detection, full-frame detections {trk.full_frames} (orange dots)", 0.55)
    return hcat([a, b, c]), {"tvec": tvec.ravel().tolist(), "frames": len(path), "full": trk.full_frames}


# ------------------------------------------------------------------ pose.md: several tags, one pose

def fig_layout_pose(px=18, tilt=20, seed=1):
    """One frame of a 2x3 board of small tags: the pose of every tag on its own, and the one pose of `Layout.pose`."""
    f, size, gap = 600.0, 0.04, 0.01
    K = np.array([[f, 0, 319.5], [0, f, 239.5], [0, 0, 1]])
    lay = st.Layout.grid([[0, 1, 2], [3, 4, 5]], size, gap)
    R = cv2.Rodrigues(np.radians(tilt) * np.array([np.cos(0.9), np.sin(0.9), 0.0]))[0] @ cv2.Rodrigues(np.array([0, 0, 0.25]))[0]
    t = np.array([0.0, 0.0, f * size / px])
    rng = np.random.default_rng(seed)
    img = np.full((480, 640), 235.0)
    for i in lay.ids:
        Rb, tb, _ = lay._tags[i]
        tile = rd.render(st.module_matrix(i), size, K, R @ Rb, R @ tb + t, np.full((480, 640), 235, np.uint8), rng, 0.8, 0.0)[0]
        img = np.minimum(img, tile)
    img = np.clip(img * 0.75 + 25 + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)
    dets = st.detect(img)
    p = lay.pose(dets, K)
    x0, y0, w, h, mag = 260, 193, 120, 94, 5

    def axes(im, rvec, tvec, n):
        P = cv2.projectPoints(np.float64([[0, 0, 0], [n, 0, 0], [0, n, 0], [0, 0, -n]]), rvec, tvec, K, None)[0].reshape(-1, 2)
        P = to(P)
        for q, col in zip(P[1:], ((60, 60, 230), (60, 170, 60), (230, 120, 40))):
            arrow(im, P[0], q, col, 2, 9.0)

    def rot_err(rvec, Rt):
        return float(np.degrees(np.linalg.norm(cv2.Rodrigues(cv2.Rodrigues(rvec)[0] @ Rt.T)[0])))

    left, to = zoom(img, x0, y0, w, h, mag)
    right = left.copy()
    errs = []
    for d in sorted(dets, key=lambda d: d.id):
        r, tv = d.pose(K, None, size)
        axes(left, r, tv, 0.03)
        errs.append(rot_err(r, R @ lay._tags[d.id][0]))
        if errs[-1] > 5:
            cv2.circle(left, _p(to(cv2.projectPoints(np.zeros((1, 3)), r, tv, K, None)[0].ravel())), int(13 * mag * (1 << SH)), (0, 0, 220), 2, cv2.LINE_AA, SH)
    axes(right, p.rvec, p.tvec, 0.05)
    e = rot_err(p.rvec, R)
    bad = sum(x > 5 for x in errs)
    a = caption(titled(left, "each tag on its own: Detection.pose()"), [f"{bad} of {len(errs)} tags is tilted the wrong way (red circle)",
                                                                         f"rotation error: {min(errs):.1f} to {max(errs):.1f} deg"])
    b = caption(titled(right, "all tags together: Layout.pose()"), [f"one pose from {len(p.ids)} tags, at the centre of the board",
                                                                    f"rotation error: {e:.2f} deg"])
    return hcat([a, b]), dict(errs=[round(x, 2) for x in errs], layout=round(e, 3), used=p.ids)


def fig_layout_a4(seed=1):
    """Tags in the four corners of an A4 sheet: the placement in mm, and the pose of the sheet with one tag covered."""
    size, ppm = 40.0, 8
    pos = {0: (-75.0, -118.5), 1: (75.0, -118.5), 2: (-75.0, 118.5), 3: (75.0, 118.5)}
    lay = st.Layout({i: (None, (x, y, 0.0), size) for i, (x, y) in pos.items()})
    sheet = np.full((297 * ppm, 210 * ppm), 255, np.uint8)
    n = int(size * ppm)
    for i, (x, y) in pos.items():
        u, v = int((x + 105 - size / 2) * ppm), int((y + 148.5 - size / 2) * ppm)
        sheet[v:v + n, u:u + n] = cv2.resize(st.module_matrix(i) * np.uint8(255), (n, n), interpolation=cv2.INTER_NEAREST)

    # left: the sheet with its dimensions, 1.6 px per mm
    k, ox, oy = 1.6, 92, 14
    left = np.full((504, 480, 3), 245, np.uint8)
    small = cv2.resize(sheet, (int(210 * k), int(297 * k)), interpolation=cv2.INTER_AREA)
    left[oy:oy + small.shape[0], ox:ox + small.shape[1]] = small[:, :, None]
    cv2.rectangle(left, (ox, oy), (ox + small.shape[1], oy + small.shape[0]), GRAY, 1)
    c = np.array([ox + 105 * k, oy + 148.5 * k])
    arrow(left, c, c + [60, 0], RED, 2, 9.0)
    arrow(left, c, c + [0, 60], GREEN_AX, 2, 9.0)
    put(left, "x", c + [66, 5])
    put(left, "y", c + [-4, 78])
    put(left, "origin (0, 0)", c + [0, -10], 0.45, center=True)
    for i, (x, y) in pos.items():
        q = c + np.array([x, y]) * k
        put(left, f"{i}: ({x:g}, {y:g})", q + [0, 48 if y < 0 else -40], 0.42, center=True)
    x0, ya, yb = 40, c[1] - 118.5 * k, c[1] + 118.5 * k           # distances between the tag centres
    for y in (ya, yb):
        cv2.line(left, (x0 - 8, round(y)), (round(c[0] - 75 * k), round(y)), ORANGE, 1, cv2.LINE_AA)
    arrow(left, (x0, c[1]), (x0, ya), DARK, 1, 7.0)
    arrow(left, (x0, c[1]), (x0, yb), DARK, 1, 7.0)
    cv2.rectangle(left, (8, int(c[1]) - 12), (72, int(c[1]) + 8), (245, 245, 245), -1)
    put(left, "237 mm", (x0, c[1] + 4), 0.45, center=True)
    cv2.line(left, (round(c[0] - 75 * k), round(ya)), (round(c[0] + 75 * k), round(ya)), ORANGE, 1, cv2.LINE_AA)
    put(left, "150 mm", (c[0], ya - 8), 0.45, center=True)

    # right: a synthetic view of it, tag 0 under a gray patch
    Kc = np.array([[620.0, 0, 319.5], [0, 620.0, 251.5], [0, 0, 1]])
    R, t = cv2.Rodrigues(np.array([-0.55, 0.3, 0.12]))[0], np.array([0.0, 0.0, 470.0])
    A = np.array([[1 / ppm, 0, 0.5 / ppm - 105], [0, 1 / ppm, 0.5 / ppm - 148.5], [0, 0, 1.0]])
    Hs = Kc @ np.column_stack([R[:, 0], R[:, 1], t]) @ A
    cov = sheet.copy()
    cov[:int(58 * ppm), :int(58 * ppm)] = 120
    ss = 3                                                        # drawn 3 times as fine, then averaged
    S = np.array([[ss, 0, (ss - 1) / 2], [0, ss, (ss - 1) / 2], [0, 0, 1.0]])
    img = cv2.warpPerspective(cov, S @ Hs, (640 * ss, 504 * ss), flags=cv2.INTER_LINEAR, borderValue=90)
    img = cv2.GaussianBlur(cv2.resize(img, (640, 504), interpolation=cv2.INTER_AREA), (0, 0), 0.6).astype(np.float64)
    img = np.clip(img * 0.85 + 15 + np.random.default_rng(seed).normal(0, 2, img.shape), 0, 255).astype(np.uint8)
    dets = st.detect(img)
    p = lay.pose(dets, Kc)
    right = bgr(img)
    for d in dets:
        poly(right, d.corners, GREEN, 2)
    P = cv2.projectPoints(np.float64([[0, 0, 0], [60, 0, 0], [0, 60, 0], [0, 0, -60]]), p.rvec, p.tvec, Kc, None)[0].reshape(-1, 2)
    for q, col in zip(P[1:], (RED, GREEN_AX, BLUE)):
        arrow(right, P[0], q, col, 2, 10.0)
    e = float(np.degrees(np.linalg.norm(cv2.Rodrigues(cv2.Rodrigues(p.rvec)[0] @ R.T)[0])))
    et = float(np.linalg.norm(p.tvec.ravel() - t))
    a = caption(titled(left, "A4 sheet: tag centres in mm"), ["size = 40 mm (outer edge of the black frame)", "10 mm from the edges of the paper"])
    b = caption(titled(right, "Layout.pose(): the centre of the sheet"), [f"tag 0 is covered; the pose comes from tags {', '.join(map(str, p.ids))}",
                                                                        f"rotation error {e:.3f} deg, position error {et:.3f} mm (synthetic image)"])
    return hcat([a, b]), dict(used=p.ids, rot=round(e, 3), pos=round(et, 3))


# ------------------------------------------------------------------ 11. Tracker ROI (algorithm.md 11)
def fig_tracker_roi():
    Kc = K
    rng = np.random.default_rng(4)
    cv2.setRNGSeed(4)
    bg = rd.background(W, H, rng)
    trk = st.Tracker()
    frames = []
    for i in range(3):
        R, tv = rd.pose_from(0.8, 25 + 3 * i, 45, 10 + 4 * i, offset=(-0.12 + 0.05 * i, 0.02 * i))
        fr, _ = rd.render(st.module_matrix(12), SIZE, Kc, R, tv, bg, rng)
        frames.append(fr)
    outs = [trk.update(fr) for fr in frames[:2]]
    prev = _one(outs[1], 12)
    vel = trk.vel.get(12, 0.0)
    pred = prev.corners + vel                                     # same formula as Tracker._roi
    lo, hi = pred.min(0), pred.max(0)
    side = float((hi - lo).max())
    pad = trk.margin * side + 8
    box = (max(int(lo[0] - pad), 0), max(int(lo[1] - pad), 0), min(int(hi[0] + pad) + 1, W), min(int(hi[1] + pad) + 1, H))
    before = trk.full_frames
    now = _one(trk.update(frames[2]), 12)
    full = bgr(frames[2])
    dashed(full, outs[0][0].corners, GRAY)
    dashed(full, prev.corners, (200, 200, 200))
    poly(full, pred, YELLOW, 2)
    cv2.rectangle(full, box[:2], (box[2] - 1, box[3] - 1), CYAN, 2)
    base._draw(full, now, 1, 0, 0, label=False)
    arrow(full, prev.corners.mean(0), pred.mean(0), ORANGE, 2, head=8)
    allc = np.vstack([outs[0][0].corners, box[:2], box[2:]])
    x0, y0 = np.maximum(allc.min(0).astype(int) - 30, 0)
    x1, y1 = np.minimum(allc.max(0).astype(int) + 30, (W, H))
    a = full[y0:y1, x0:x1]
    a = cv2.resize(a, None, fx=400 / a.shape[0], fy=400 / a.shape[0], interpolation=cv2.INTER_AREA)
    a = titled(a, f"(a) frame n: search area = prediction + {trk.margin} x side + 8 px", scale=0.5)
    a = caption(a, ["dashed: tag in frames n-2, n-1;  yellow: prediction", "cyan: search area;  green: found in frame n"])
    # (b) the crop as detect sees it
    crop = frames[2][box[1]:box[3], box[0]:box[2]]
    f = max(side / 64.0, 0.5)
    ws = max(crop.shape) / f
    work = cv2.resize(crop, (int(round(crop.shape[1] / f)), int(round(crop.shape[0] / f))), interpolation=cv2.INTER_AREA)
    b = cv2.resize(bgr(work), None, fx=300 / max(work.shape), fy=300 / max(work.shape), interpolation=cv2.INTER_NEAREST)
    b = titled(b, f"(b) crop {crop.shape[1]}x{crop.shape[0]} -> {work.shape[1]}x{work.shape[0]}", scale=0.5)
    b = caption(b, ["the crop is shrunk so that the", "tag side is about 64 px"])
    return hcat([a, b]), {"full_before": before, "full_after": trk.full_frames, "ws": ws}


# ------------------------------------------------------------------ 12. failures (limitations.md)
def edge_occluder(rng, frac):
    """As benchmarks/bench_occlusion.py occluder(mode="edge"): centred on the middle part of one outer edge."""
    asp = rng.uniform(0.5, 2.0)
    w, h = np.sqrt(frac * asp), np.sqrt(frac / asp)
    x, y = rng.uniform(0.2, 0.8) - w / 2, -h / 2
    r = [x, y, x + w, y + h]
    for _ in range(int(rng.integers(0, 4))):
        r = [1 - r[3], r[0], 1 - r[1], r[2]]
    return (*r, int(rng.integers(60, 200)))


FAIL_SEED = 50
TILE = 260


def _fail_tile(img, outline_px, det, ok, name, count, n, extra=""):
    c = outline_px
    side = int(round(max(max(np.ptp(c[:, 0]), np.ptp(c[:, 1])) * 1.7, 64)))
    cx, cy = c.mean(0)
    hh, ww = img.shape
    x0 = int(min(max(round(cx) - side // 2, 0), ww - side))
    y0 = int(min(max(round(cy) - side // 2, 0), hh - side))
    p, mp = zoom(img, x0, y0, side, side, TILE / side)
    if ok:
        poly(p, mp(det.corners), GREEN, 2)
        for q in det.saddles:
            dot(p, mp(q), 2, MAGENTA)
    else:
        dashed(p, mp(c), RED)
    p = titled(p, name, h=28, scale=0.55)
    band = np.full((52, TILE, 3), 255, np.uint8)
    put(band, "first image: " + ("found" if ok else "missed"), (6, 20), 0.5, (0, 150, 0) if ok else (0, 0, 220), 1)
    put(band, f"found in {count}/{n}{extra}", (6, 44), 0.5)
    return np.vstack([p, band])


def fig_failures(n=N):
    tiles, stats = [], {}
    # occlusion of one edge, 30 %: same images with occluded=False and the default (automatic)
    rng = np.random.default_rng([FAIL_SEED, 0])
    cv2.setRNGSeed(FAIL_SEED)
    bg = rd.background(W, H, rng, clutter=True)
    cnt = {"off": 0, "default": 0}
    first = None
    for j in range(n):
        R, t = rd.pose_from(0.75, rng.uniform(0, 50), rng.uniform(0, 360), rng.uniform(0, 360),
                            (rng.uniform(-.18, .18), rng.uniform(-.09, .09)))
        occ = edge_occluder(rng, 0.30)
        tid = int(rng.integers(0, len(st.CODES)))
        img, Hc = rd.render(st.module_matrix(tid), SIZE, K, R, t, bg, rng, occ=occ)
        res = {}
        for key, kw in (("off", {"occluded": False}), ("default", {})):
            ds = st.detect(img, **kw)
            mine = [d for d in ds if d.id == tid]
            ok = bool(mine) and np.linalg.norm(mine[0].corners - corners_of(Hc), axis=1).mean() < hard.TOL
            cnt[key] += ok
            res[key] = (ok, mine[0] if mine else None)
        if j == 0:
            first = (img, Hc, res)
    img, Hc, res = first
    for key, name in (("off", "edge 30%, occluded=False"), ("default", "same, default")):
        tiles.append(_fail_tile(img, corners_of(Hc), res[key][1], res[key][0], name, cnt[key], n))
        stats[name] = (cnt[key], n, res[key][0])
    # strong motion blur, small tag in clutter: same generator as make_hard_cases_figure
    for i, (name, p) in enumerate((("motion blur 24 px", dict(motion=24.0)), ("2.5 m (tag ~37 px)", dict(dist=2.5)))):
        rng = np.random.default_rng([FAIL_SEED, 1 + i])
        cv2.setRNGSeed(FAIL_SEED + 1 + i)
        bg = rd.background(W, H, rng, clutter=True)
        count, first = 0, None
        for j in range(n):
            img, tid, Hc = hard.make_image(bg, rng, p)
            ok, det = hard.judge(img, tid, Hc)
            count += ok
            if j == 0:
                first = (img, Hc, det, ok)
        img, Hc, det, ok = first
        tiles.append(_fail_tile(img, corners_of(Hc), det, ok, name, count, n))
        stats[name] = (count, n, ok)
    # fisheye 150 deg, edge tags, default lens=None: the scenes of make_fisheye_figure (seed 0 drawn)
    model = fish.fisheye_model(150)
    count, total, first = 0, 0, None
    for s in range(n):
        img, tags = fish.make_scene(model, s)
        dets = st.detect(img, work_size=640)
        res, _, _ = fish.judge(dets, tags)
        for (uv, band), (tid, proj), d in zip(fish.CENTRES, tags, res):
            if band != "edge":
                continue
            total += 1
            count += d is not None
            if first is None:
                first = (img, fish.outline(proj), d)
    img, out, d = first
    tiles.append(_fail_tile(img, out, d, d is not None, "fisheye 150, edge, lens=None", count, total, " edge tags"))
    stats["fisheye 150 edge"] = (count, total, d is not None)
    return hcat(tiles, gap=6), stats


# ---------------------------------------------------------------- evaluation figures (#113 defocus, #109 screen + glare)
def _outline(Hc, k):
    """Outline of a k x k module tag (modules -> image px) as a 4 x 2 array."""
    return cv2.perspectiveTransform(np.float64([[[0, 0], [k, 0], [k, k], [0, k]]]), Hc)[0]


def _eval_tile(img, outline, found, wrong, title, count, n, nwrong=None, saddles=None, span=1.7, quant=2 * QUANT):
    """Like _fail_tile, but takes the corners directly (also for ArUco) and can say 'wrong ID' for the first image."""
    c = outline
    side = int(round(max(max(np.ptp(c[:, 0]), np.ptp(c[:, 1])) * span, 64)))
    cx, cy = c.mean(0)
    hh, ww = img.shape
    x0 = int(min(max(round(cx) - side // 2, 0), ww - side))
    y0 = int(min(max(round(cy) - side // 2, 0), hh - side))
    p, mp = zoom(img, x0, y0, side, side, TILE / side, quant=quant)
    if found is not None:
        poly(p, mp(found), GREEN, 2)
        for q in saddles if saddles is not None else []:
            dot(p, mp(q), 2, MAGENTA)
    else:
        dashed(p, mp(c), RED)
    p = titled(p, title, h=28, scale=0.55)
    band = np.full((52, TILE, 3), 255, np.uint8)
    if found is not None:
        put(band, "first image: found", (6, 20), 0.5, (0, 150, 0), 1)
    else:
        put(band, "first image: " + ("wrong ID" if wrong else "missed"), (6, 20), 0.5, (0, 0, 220), 1)
    put(band, f"found in {count}/{n}" + (f", wrong ID {nwrong}" if nwrong else ""), (6, 44), 0.5)
    return np.vstack([p, band])


DEFOCUS_RES, DEFOCUS_SIZE, DEFOCUS_TILT = 0, 80, 45       # 1280x720, tag 80 px, 45 deg
DEFOCUS_LEVELS = (("sharp", ("gauss", 0.0), "sharp"), ("disk r=0.5", ("pill", 0.5), "disk r=0.5"),
                  ("disk r=0.75", ("pill", 0.75), "disk r=0.75"), ("disk r=1.0", ("pill", 1.0), "disk r=1.0"))


def fig_defocus(n=N):
    """benchmarks/eval_defocus.py: the same scene (position, pose, background) at four blur levels, SaddleTag and ArUco."""
    import eval_defocus as ed
    W_, H_ = ed.RES[DEFOCUS_RES]
    rows, stats = {m: [] for m in ("SaddleTag", "ArUco")}, {}
    ar = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    prm = cv2.aruco.DetectorParameters()
    prm.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX      # as ed.detectors(), without AprilTag (needs the bench group)
    ar_det = cv2.aruco.ArucoDetector(ar, prm)
    for name, lens, label in DEFOCUS_LEVELS:
        cnt = {m: [0, 0] for m in rows}          # found, wrong ID
        first = {}
        for i in range(n):
            r = np.random.default_rng(np.random.SeedSequence([1234, DEFOCUS_RES, DEFOCUS_SIZE, DEFOCUS_TILT, i]))
            sc = ed.scene(r, W_, H_, DEFOCUS_SIZE, DEFOCUS_TILT)
            ids = {m: int(r.integers(0, ed.n_ids(m))) for m in ed.METHODS}
            rn = np.random.default_rng(np.random.SeedSequence([5678, ed.crc(name), DEFOCUS_RES, DEFOCUS_SIZE, DEFOCUS_TILT, i]))
            for m in rows:
                mods = st.module_matrix(ids[m]) if m == "SaddleTag" else \
                    (cv2.aruco.generateImageMarker(ar, ids[m], 8, borderBits=1) > 127).astype(np.uint8)
                img = ed.make_image(sc, mods, lens, rn)
                found = saddles = None
                ok = wrong = False
                if m == "SaddleTag":
                    for d in st.detect(img):
                        did, near = int(d.id), np.linalg.norm(d.corners.mean(0) - sc["center"])
                        if near < 0.3 * DEFOCUS_SIZE and did == ids[m]:
                            ok, found, saddles = True, d.corners, d.saddles
                        elif near < 0.5 * DEFOCUS_SIZE:
                            wrong = True
                else:
                    cs, aids, _ = ar_det.detectMarkers(img)
                    for c, did in zip(cs, [] if aids is None else aids.ravel()):
                        near = np.linalg.norm(c.reshape(4, 2).mean(0) - sc["center"])
                        if near < 0.3 * DEFOCUS_SIZE and int(did) == ids[m]:
                            ok, found = True, c.reshape(4, 2)
                        elif near < 0.5 * DEFOCUS_SIZE:
                            wrong = True
                cnt[m][0] += ok
                cnt[m][1] += wrong
                if i == 0:
                    k = mods.shape[0]
                    Mm = np.array([[ed.SIZE / k, 0, -ed.SIZE / 2], [0, ed.SIZE / k, -ed.SIZE / 2], [0, 0, 1]])
                    Hc = sc["K"] @ np.c_[sc["R"][:, 0], sc["R"][:, 1], sc["t"]] @ Mm
                    first[m] = (img, _outline(Hc, k), found, wrong, saddles)
        for m in rows:
            img, out, found, wrong, saddles = first[m]
            rows[m].append(_eval_tile(img, out, found, wrong, f"{m}: {label}", cnt[m][0], n, cnt[m][1], saddles))
            stats[f"{m} {label}"] = (cnt[m][0], n, found is not None)
    return vcat([hcat(rows[m], gap=6) for m in rows], gap=6), stats


BACKLIGHT_SIZE, BACKLIGHT_TILT, BACKLIGHT_LAYOUT = 96, 45, 0       # 96 px (0.96 m), 45 deg, window behind the paper
BACKLIGHT_LEVELS = (("control", "no window"), ("EV-4", "EV-4"), ("EV-6", "EV-6"), ("EV-4 g4%", "EV-4, glare 4%"))


def fig_backlight(n=N):
    """benchmarks/eval_backlight.py: a paper tag with a bright window behind it, four levels, same scenes: SaddleTag without the extra looks,
    SaddleTag with the default detect() and ArUco."""
    import eval_backlight as eb
    ar = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    prm = cv2.aruco.DetectorParameters()
    prm.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX      # as ed.detectors(), without AprilTag (needs the bench group)
    ar_det = cv2.aruco.ArucoDetector(ar, prm)
    names = {"SaddleTag": "looks off", eb.DEFAULT: "default"}
    S_, rows, stats = eb.SIZES[1], {m: [] for m in ("SaddleTag", eb.DEFAULT, "ArUco")}, {}
    assert S_ == BACKLIGHT_SIZE
    for name, label in BACKLIGHT_LEVELS:
        level = eb.LEVEL[name]
        cnt = {m: [0, 0] for m in rows}
        first = {}
        for i in range(n):
            r = np.random.default_rng(np.random.SeedSequence([eb.SEEDS["scene"], BACKLIGHT_LAYOUT, BACKLIGHT_SIZE, BACKLIGHT_TILT, i]))
            sc = eb.scene(r, eb.W0, eb.H0, BACKLIGHT_SIZE, BACKLIGHT_TILT, eb.LAYOUTS[BACKLIGHT_LAYOUT])
            ids = {m: int(r.integers(0, eb.ed.n_ids(m))) for m in eb.ed.METHODS}
            ids[eb.DEFAULT] = ids["SaddleTag"]
            rn = eb.level_noise_rng("noise", name, BACKLIGHT_LAYOUT, BACKLIGHT_SIZE, BACKLIGHT_TILT, i)
            for m in rows:
                if m != eb.DEFAULT:                    # the default row reads the SaddleTag row's image
                    mods = st.module_matrix(ids[m]) if m == "SaddleTag" else \
                        (cv2.aruco.generateImageMarker(ar, ids[m], 8, borderBits=1) > 127).astype(np.uint8)
                    img = eb.make_image(sc, mods, level, rn)
                found = saddles = None
                if m in ("SaddleTag", eb.DEFAULT):
                    kw = {} if m == eb.DEFAULT else dict(strong_blur=False, backlight=False, far_tags=False, occluded=False)
                    ds = [(int(d.id), np.asarray(d.corners, float), d) for d in st.detect(img, **kw)]
                else:
                    cs, aids, _ = ar_det.detectMarkers(img)
                    ds = [(int(a), c.reshape(4, 2).astype(float), None) for c, a in zip(cs, [] if aids is None else aids.ravel())]
                c = eb.classify([(a, b) for a, b, _ in ds], ids[m], sc["center"], sc["corners"], BACKLIGHT_SIZE)
                for did, cc, d in ds:
                    if c["ok"] and did == ids[m] and np.linalg.norm(cc.mean(0) - sc["center"]) < 0.3 * BACKLIGHT_SIZE and found is None:
                        found, saddles = cc, (d.saddles if d is not None else None)
                cnt[m][0] += c["ok"]
                cnt[m][1] += c["wrong"]
                if i == 0:
                    first[m] = (img, sc["corners"], found, c["wrong"] and found is None, saddles)
        for m in rows:
            img, out, found, wrong, saddles = first[m]
            rows[m].append(_eval_tile(img, out, found, wrong, f"{names.get(m, m)}: {label}", cnt[m][0], n, cnt[m][1], saddles, span=4.0, quant=4))
            stats[f"{m} {name}"] = (cnt[m][0], n, found is not None)
    return vcat([hcat(rows[m], gap=6) for m in rows], gap=6), stats


UNEVEN_CONDS = (("ideal", 60, "paper, 60 deg"), ("lcd+glare", 60, "screen + glare, 60 deg"),
                ("lcd+glare", 70, "screen + glare, 70 deg"), ("lcd+glare", 75, "screen + glare, 75 deg"))
UNEVEN_DIST = 1.0


def fig_uneven(n=N):
    """benchmarks/eval_uneven.py: tag shown on a screen at 1.0 m (default work_size), SaddleTag and ArUco, same poses."""
    import eval_uneven as eu
    bg = rd.background(eu.W, eu.H, np.random.default_rng(eu.BG_SEED))
    ar = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
    ar_det = cv2.aruco.ArucoDetector(ar, cv2.aruco.DetectorParameters())
    rows, stats = {m: [] for m in ("SaddleTag", "ArUco")}, {}
    for photo, tilt, label in UNEVEN_CONDS:
        cnt = {m: [0, 0] for m in rows}
        first = {}
        for i, (sid, img, Hc, R, t, gd) in enumerate(eu.condition_images(bg, photo, UNEVEN_DIST, tilt, n)):
            brng = np.random.default_rng(int(sid) * 7 + 1)
            aid = int(brng.integers(0, 250))
            im2, H2 = eu.render((cv2.aruco.generateImageMarker(ar, aid, 8, borderBits=1) > 127).astype(np.uint8),
                                R, t, bg, brng, photo, gd, tilt)
            ds = st.detect(img)
            mine = [d for d in ds if d.id == sid]
            cs, aids, _ = ar_det.detectMarkers(im2)
            aids = [] if aids is None else [int(a) for a in aids.ravel()]
            amine = [c.reshape(4, 2) for c, a in zip(cs, aids) if a == aid]
            res = {"SaddleTag": (img, Hc, st.M, mine[0].corners if mine else None, any(d.id != sid for d in ds),
                                 mine[0].saddles if mine else None),
                   "ArUco": (im2, H2, 8, amine[0] if amine else None, any(a != aid for a in aids), None)}
            for m, (im, H_, k, found, wrong, sad) in res.items():
                cnt[m][0] += found is not None
                cnt[m][1] += wrong
                if i == 0:
                    first[m] = (im, _outline(H_, k), found, wrong and found is None, sad)
        for m in rows:
            im, out, found, wrong, sad = first[m]
            rows[m].append(_eval_tile(im, out, found, wrong, f"{m}: {label}", cnt[m][0], n, cnt[m][1], sad))
            stats[f"{m} {label}"] = (cnt[m][0], n, found is not None)
    return vcat([hcat(rows[m], gap=6) for m in rows], gap=6), stats


# ------------------------------------------------------------------ 16-19. figures of the top page (docs/README.md)
C_SADDLE, C_APRIL, C_ARUCO = (190, 60, 190), (200, 130, 20), (30, 130, 230)    # BGR; same in every chart (plus text labels)
METHODS = (("SaddleTag", C_SADDLE), ("AprilTag 3", C_APRIL), ("ArUco", C_ARUCO))
RESULTS = ROOT / "benchmarks" / "results"


def _load_json(name):
    import json
    with open(RESULTS / name) as f:
        return json.load(f)


def fig_pose_points():
    """Same tilted, slightly blurred tag twice: the 4 outer corners (AprilTag / ArUco) vs the saddle points (SaddleTag)."""
    tid = 9
    img, Hc, _ = scene_one(tid, 0.45, 50, 30, 10, 5, blur=1.5)
    c = corners_of(Hc)
    lo, hi = np.floor(c.min(0)).astype(int) - 30, np.ceil(c.max(0)).astype(int) + 30
    side = int(max(hi - lo))
    mag = 480 / side
    sp = cv2.perspectiveTransform(np.asarray(st.saddle_points(tid), np.float64).reshape(-1, 1, 2), Hc).reshape(-1, 2)
    a, mp = zoom(img, lo[0], lo[1], side, side, mag)
    b = a.copy()
    poly(a, mp(c), GREEN, 2)
    for q in mp(c):
        dot(a, q, 9, YELLOW)
        dot(a, q, 9, DARK, fill=False)
    for q in mp(sp):
        dot(b, q, 4.5, MAGENTA)
    a = titled(a, "AprilTag / ArUco: 4 outer corners", scale=0.6)
    b = titled(b, f"SaddleTag: {len(sp)} saddle points inside the tag", scale=0.6)
    fig = hcat([a, b], gap=12)
    fig = caption(fig, "Same synthetic image (tilt 50 deg, blur sigma 1.5 px; not a real camera). Pose = the points marked in each panel.")
    return fig, {"corners": 4, "saddles": len(sp)}


def fig_threshold_free():
    """One 2x2 checker bit under three lightings: a fixed threshold (128) breaks, the sign of the diagonal difference does not."""
    base_px = np.array([[215, 45], [40, 205]], float)             # TL, TR / BL, BR: diagonal bright = bit 1
    cases = (("normal", base_px), ("brightened (+100, clipped)", np.clip(base_px + 100, 0, 255)),
             ("darkened (x0.4)", base_px * 0.4))
    cell, panels, signs = 150, [], []
    for name, v in cases:
        v = np.round(v).astype(int)
        d_, a_ = v[0, 0] + v[1, 1], v[0, 1] + v[1, 0]
        signs.append(int(d_ - a_ > 0))
        tile = np.full((2 * cell, 2 * cell, 3), 255, np.uint8)
        thr = tile.copy()
        for i in range(2):
            for j in range(2):
                g = int(v[i, j])
                cv2.rectangle(tile, (j * cell, i * cell), ((j + 1) * cell - 1, (i + 1) * cell - 1), (g, g, g), -1)
                t = 255 if g >= 128 else 0
                cv2.rectangle(thr, (j * cell, i * cell), ((j + 1) * cell - 1, (i + 1) * cell - 1), (t, t, t), -1)
                put(tile, str(g), (j * cell + cell // 2, i * cell + cell // 2 + 6), 0.6, (0, 0, 0) if g > 128 else (255, 255, 255), 2, center=True)
        for im in (tile, thr):
            cv2.rectangle(im, (0, 0), (2 * cell - 1, 2 * cell - 1), (120, 120, 120), 1)
        p = vcat([titled(tile, name, scale=0.55), titled(thr, "fixed threshold 128", scale=0.55)], gap=4)
        thr_all = len({int(x >= 128) for x in v.ravel()}) == 1
        lines = [f"diagonal: {v[0, 0]}+{v[1, 1]} = {d_}", f"anti-diag.: {v[0, 1]}+{v[1, 0]} = {a_}",
                 f"sign(D - A) = {'+' if d_ > a_ else '-'}  -> bit {int(d_ > a_)}", "threshold: " + ("pattern lost" if thr_all else "pattern kept")]
        band = np.full((4 * 24 + 6, p.shape[1], 3), 255, np.uint8)
        for k, ln in enumerate(lines):
            put(band, ln, (6, 20 + 24 * k), 0.5, RED if k == 3 and thr_all else DARK)
        panels.append(np.vstack([p, band]))
    fig = hcat(panels, gap=14)
    fig = caption(fig, "Bit = 1 when the diagonal pair is brighter than the other pair, so lighting shifts do not flip it. Schematic, synthetic values.")
    return fig, {"bits": signs}


def _legend(width, labels, h=34):
    band = np.full((h, width, 3), 255, np.uint8)
    x = 12
    for name, col in labels:
        cv2.rectangle(band, (x, 8), (x + 22, 26), col, -1)
        tw, _ = put(band, name, (x + 30, 22), 0.5)
        x += 30 + tw + 28
    return band


def fig_error_chart():
    """Translation error [mm] (median, log axis) of the 3 methods; the values come from results.json / results_robust.json."""
    import make_results_table as mrt
    cells = mrt.cells(_load_json("results.json"), _load_json("results_robust.json"))
    keys = ["距離 2.5 m", "ガウスぼけ σ=3 px（距離 0.75 m）", "直線ブレ 12 px（距離 0.75 m）", "白飛び ゲイン 1.7 倍（距離 0.75 m、ぼけ σ=1.0 px）"]
    names = ["distance 2.5 m", "Gaussian blur sigma 3 px (0.75 m)", "line blur 12 px (0.75 m)", "overexposure x1.7 (0.75 m)"]
    vals = {n: cells[k] for n, k in zip(names, keys)}
    W_, x0, x1, lo, hi = 1000, 40, 760, 0.01, 100.0
    bh = 22
    gh = 3 * bh + 2 * 4 + 34
    top = 8
    img = np.full((top + gh * 4 + 40, W_, 3), 255, np.uint8)

    def X(v):
        return int(x0 + (np.log10(v) - np.log10(lo)) / (np.log10(hi) - np.log10(lo)) * (x1 - x0))

    for e in (-2, -1, 0, 1, 2):
        cv2.line(img, (X(10.0 ** e), top), (X(10.0 ** e), top + gh * 4), (225, 225, 225), 1)
        put(img, f"{10.0 ** e:g}", (X(10.0 ** e), top + gh * 4 + 18), 0.45, center=True)
    put(img, "translation error [mm], median, log scale (smaller is better)", (x0, top + gh * 4 + 36), 0.5)
    for gi, n in enumerate(names):
        y = top + gi * gh
        put(img, n, (x0, y + 18), 0.55, DARK, 1)
        for mi, ((m, col), v) in enumerate(zip(METHODS, vals[n])):
            yy = y + 28 + mi * (bh + 4)
            cv2.rectangle(img, (x0, yy), (X(v), yy + bh), col, -1)
            from make_bg_table import fmt
            put(img, f"{m}  {fmt(v)} mm", (X(v) + 8, yy + 16), 0.5)
    fig = vcat([_legend(W_, METHODS), img], gap=0)
    fig = caption(fig, "Synthetic images, not a real camera. Line blur: separate run (seed 21), not comparable with the other rows.", scale=0.45, h=22)
    return fig, {"values": {n: list(v) for n, v in vals.items()}}


def fig_rate_chart():
    """Detection rate [%] in 3 conditions; SaddleTag is the re-read column (occluded=True / lens=...), the others are not re-read."""
    occ, dis = _load_json("results_occlusion.json"), _load_json("results_distortion.json")
    r = [c for c in occ["interior"] if c["frac"] == 0.2][0]["res"]
    e = [c for c in occ["edge"] if c["frac"] == 0.1][0]["res"]
    f = [c for c in dis["conds"] if c["model"] == "fisheye180" and c["band"] == "edge" and c["side"] == 120][0]["res"]
    groups = [("inner 20% covered", [r["SaddleTag occluded"], r["AprilTag"], r["ArUco"]]),
              ("edge 10% covered", [e["SaddleTag occluded"], e["AprilTag"], e["ArUco"]]),
              ("fisheye 180 deg, image edge", [f["SaddleTag+lens"], f["AprilTag"], f["ArUco"]])]
    vals = {n: [round(100 * x["rate"]) for x in g] for n, g in groups}
    W_, Hc_, y0, y1, bw = 1000, 400, 40, 330, 84
    img = np.full((Hc_, W_, 3), 255, np.uint8)
    for p_ in (0, 25, 50, 75, 100):
        y = int(y1 - (y1 - y0) * p_ / 100)
        cv2.line(img, (60, y), (W_ - 20, y), (225, 225, 225), 1)
        put(img, f"{p_}%", (8, y + 5), 0.45)
    gw = (W_ - 80) / 3
    for gi, (n, _) in enumerate(groups):
        cx = 60 + gw * (gi + 0.5)
        for mi, ((m, col), v) in enumerate(zip(METHODS, vals[n])):
            x = int(cx + (mi - 1.5) * (bw + 6))
            y = int(y1 - (y1 - y0) * v / 100)
            cv2.rectangle(img, (x, y), (x + bw, y1), col, -1)
            put(img, f"{v}%", (x + bw // 2, y - 5), 0.55, DARK, 1, center=True)
            put(img, ("SaddleTag*" if mi == 0 else m), (x + bw // 2, y1 + 18), 0.42, center=True)
        put(img, n, (cx, y1 + 40), 0.55, DARK, 1, center=True)
    cv2.line(img, (60, y1), (W_ - 20, y1), DARK, 1)
    fig = vcat([_legend(W_, [("SaddleTag* (re-read on: occluded=True / lens=...)", C_SADDLE), ("AprilTag 3", C_APRIL), ("ArUco", C_ARUCO)]), img], gap=0)
    fig = caption(fig, "* Only SaddleTag is given the re-read; AprilTag 3 and ArUco are not. Synthetic images, not a real camera.", scale=0.45, h=22)
    return fig, {"values": vals}


def fig_pose_cov():
    """Estimated spread of the pose (`pose_cov`) against the real error, 400 synthetic scenes (seed 246801, one of the seeds the constants were fitted on)."""
    import eval_pose_cov as ev
    rows = []
    for i in range(400):
        img, tid, R0, t0, _ = ev.single_scene(246801, i, "single")
        ds = [d for d in st.detect(img) if d.id == tid]
        if len(ds) != 1:
            continue
        d = ds[0]
        c, amb = d.pose_cov(ev.K, None, ev.SIZE)
        s0 = d.poses(ev.K, None, ev.SIZE)[0]
        e = ev.err6(s0[0], s0[1], R0, t0)
        rows.append((np.degrees(np.sqrt(np.trace(c[:3, :3]))), np.degrees(np.linalg.norm(e[:3])),
                     100 * np.sqrt(np.trace(c[3:, 3:])) / np.linalg.norm(t0), 100 * np.linalg.norm(e[3:]) / np.linalg.norm(t0), amb))
    R = np.array(rows, float)
    Wp, Hp, x0, y0, side = 1000, 560, 70, 40, 400
    img = np.full((Hp, Wp, 3), 255, np.uint8)
    inside = {}
    for pi, (name, a, b, lo, hi, unit) in enumerate((("rotation", 0, 1, 0.003, 30.0, "deg"), ("position", 2, 3, 0.0003, 3.0, "% of distance"))):
        ox = x0 + pi * (side + 90)

        def XY(u, v, ox=ox, lo=lo, hi=hi):
            f = lambda q: (np.log10(np.clip(q, lo, hi)) - np.log10(lo)) / (np.log10(hi) - np.log10(lo))
            return int(ox + f(u) * side), int(y0 + side - f(v) * side)
        cv2.rectangle(img, (ox, y0), (ox + side, y0 + side), (200, 200, 200), 1)
        e = int(np.floor(np.log10(lo))) + 1
        while 10.0 ** e < hi:
            xx, yy = XY(10.0 ** e, 10.0 ** e)
            cv2.line(img, (xx, y0), (xx, y0 + side), (232, 232, 232), 1)
            cv2.line(img, (ox, yy), (ox + side, yy), (232, 232, 232), 1)
            put(img, f"{10.0 ** e:g}", (xx, y0 + side + 18), 0.4, center=True)
            put(img, f"{10.0 ** e:g}", (ox - 8, yy + 4), 0.4)
            e += 1
        for k, col, lab in ((1.0, (150, 150, 150), "y = x"), (1.61, ORANGE, "95% range")):
            p0, p1 = XY(lo, lo * k), XY(hi, hi * k)
            cv2.line(img, p0, p1, col, 2, cv2.LINE_AA)
        for r in R:
            cv2.circle(img, XY(r[a], r[b]), 4 if r[4] else 3, (150, 150, 150) if r[4] else (200, 110, 30), 1 if r[4] else -1, cv2.LINE_AA)
        ok = R[R[:, 4] == 0]
        inside[name] = float(np.mean(ok[:, b] <= 1.61 * ok[:, a]))
        put(img, f"{name}: estimated size ({unit}), sqrt of trace", (ox + side // 2, y0 + side + 42), 0.5, center=True)
        put(img, f"real error ({unit})", (ox, y0 - 12), 0.5)
    put(img, "orange line: 95% range of an isotropic 3-D error. blue: not ambiguous, gray ring: ambiguous", (x0, Hp - 54), 0.45)
    img = caption(img, "Synthetic images (seed 246801, 640x480, f=600, tag 20-200 px), not a real camera.", scale=0.45, h=22)
    return img, {"n": len(R), "inside": inside, "ambiguous": int(R[:, 4].sum())}


# ------------------------------------------------------------------ 20. concrete examples of the weaknesses (limitations.md)
LIM_TILE = 300           # tile side of these figures [px]
LIM_SEED = 8100          # base of the seeds of the weakness figures; condition k uses LIM_SEED + k, image j uses cv2.setRNGSeed(that * 100 + j)


def _lim_rng(k):
    return np.random.default_rng([LIM_SEED, k])


def _lim_seed(k, j):
    """Fixes the noise of cv2.randn (rd.render) for image j of condition k, so that a rebuild gives the same image."""
    cv2.setRNGSeed((LIM_SEED + k) * 100 + j)


def _judge_id(dets, tid, Hc=None, tol=None):
    """(found detection or None, another ID seen). With `Hc` and `tol` the corners must also be within `tol` px on average."""
    mine = [d for d in dets if d.id == tid]
    if Hc is not None and tol is not None:
        gt = corners_of(Hc)
        mine = [d for d in mine if np.linalg.norm(d.corners - gt, axis=1).mean() < tol]
    return (mine[0] if mine else None), any(d.id != tid for d in dets)


def _gtile(img, outline, title, found, wrong, count, n, nwrong=None, span=1.7, tile=LIM_TILE, bright=1.0, extra=None,
           note=None, minside=64, quant=2 * QUANT, second=None, lines=None, dash=True):
    """One tile: crop around `outline` (4 x 2), SaddleTag's result drawn (green frame + magenta saddles, or red dashed
    true position), a title band and a band that says what the first image gave and how many of n were found.
    `bright` multiplies the displayed gray values (for dark images; the tile says so in `note`), `extra(p, mp)` draws more,
    `second` is an extra line of the band, `lines` [(text, colour)] replaces the band, `dash=False` draws nothing for a miss."""
    c = np.asarray(outline, float)
    side = int(round(max(max(np.ptp(c[:, 0]), np.ptp(c[:, 1])) * span, minside)))
    cx, cy = c.mean(0)
    hh, ww = img.shape
    side = min(side, hh, ww)
    x0 = int(min(max(round(cx) - side // 2, 0), ww - side))
    y0 = int(min(max(round(cy) - side // 2, 0), hh - side))
    g = np.clip(img.astype(np.float32) * bright, 0, 255).astype(np.uint8) if bright != 1.0 else img
    p, mp = zoom(g, x0, y0, side, side, tile / side, quant=quant)
    if extra is not None:
        extra(p, mp)
    if found is not None:
        poly(p, mp(found.corners), GREEN, 2)
        for q in found.saddles:
            dot(p, mp(q), 2, MAGENTA)
    elif dash:
        dashed(p, mp(c), RED)
    p = titled(p, title, h=28, scale=0.55)
    if lines is None:
        lines = [("first image: " + ("found" if found is not None else "wrong ID" if wrong else "missed"),
                  (0, 150, 0) if found is not None else (0, 0, 220)),
                 (f"found in {count}/{n}" + (f", wrong ID {nwrong}" if nwrong else ""), DARK)]
        if second:
            lines.append((second, DARK))
        if note:
            lines.append((note, DARK))
    band = np.full((6 + 24 * len(lines), p.shape[1], 3), 255, np.uint8)
    for i, (s, col) in enumerate(lines):
        put(band, s, (6, 20 + 24 * i), 0.5, col, 1)
    return np.vstack([p, band])


def _occluder(rng, mode, frac):
    """benchmarks/bench_occlusion.py occluder(): a gray rectangle in tag units, edge / corner / interior."""
    import bench_occlusion as bo
    return bo.occluder(rng, mode, frac)


OCC_CONDS = (("edge 10%", "edge", 0.10), ("edge 20%", "edge", 0.20), ("edge 30%", "edge", 0.30), ("corner 10%", "corner", 0.10))


def fig_occlusion(n=N):
    """The first image of each occlusion condition of benchmarks/bench_occlusion.py, read with the default (occluded=None)
    and with occluded=True; the counts are over the n images of the condition."""
    rows = {"default": [], "occluded=True": []}
    stats = {}
    for k, (name, mode, frac) in enumerate(OCC_CONDS):
        rng = _lim_rng(k)
        bg = rd.background(W, H, rng)
        cnt = {m: 0 for m in rows}
        wr = {m: 0 for m in rows}
        first = None
        for j in range(n):
            R, t = rd.pose_from(0.75, rng.uniform(0, 50), rng.uniform(0, 360), rng.uniform(0, 360),
                                (rng.uniform(-.18, .18), rng.uniform(-.09, .09)))
            occ = _occluder(rng, mode, frac)
            tid = int(rng.integers(0, len(st.CODES)))
            _lim_seed(k, j)
            img, Hc = rd.render(st.module_matrix(tid), SIZE, K, R, t, bg, rng, occ=occ)
            res = {}
            for m, kw in (("default", {}), ("occluded=True", {"occluded": True})):
                d, w = _judge_id(st.detect(img, **kw), tid, Hc, hard.TOL)
                cnt[m] += d is not None
                wr[m] += w
                res[m] = (d, w)
            if j == 0:
                first = (img, Hc, res)
        img, Hc, res = first
        for m in rows:
            rows[m].append(_gtile(img, corners_of(Hc), f"{name}, {m}", res[m][0], res[m][1], cnt[m], n, wr[m]))
            stats[f"{name} {m}"] = (cnt[m], n, res[m][0] is not None)
    return vcat([hcat(rows[m], gap=6) for m in rows], gap=6), stats


def _shake_images(kind, L, k, n):
    """benchmarks/bench_shake.py: image j of (kind, L): pose and ID depend only on (seed, j), the PSF on the condition.
    Yields (img, tid, Hc, R, psf)."""
    import synth_shake as sh
    seed = LIM_SEED + k
    bg = rd.background(W, H, np.random.default_rng(seed))
    for j in range(n):
        pr = np.random.default_rng([seed, j])
        R, t = rd.pose_from(0.75, pr.uniform(0, 50), pr.uniform(0, 360), pr.uniform(0, 360),
                            (pr.uniform(-.15, .15) * 0.75, pr.uniform(-.08, .08) * 0.75))
        tid = int(pr.integers(0, len(st.CODES)))
        psf, _ = sh.make_psf(kind, L, np.random.default_rng([seed, j, 7]))
        _lim_seed(k, j)
        img, Hc = rd.render(st.module_matrix(tid), SIZE, K, R, t, bg, pr, noise=0)
        yield sh.apply_psf(img, psf, noise=2.0), tid, Hc, R, psf


def _rot_err(d, R):
    r, _ = d.pose(K, None, SIZE)
    Re, _ = cv2.Rodrigues(r)
    return float(np.degrees(np.arccos(np.clip((np.trace(Re.T @ R) - 1) / 2, -1, 1))))


def _psf_inset(psf, side=56):
    """Draw function for _gtile: the blur kernel (darker = more weight, square root scale) in the lower left corner of the tile."""
    def draw(p, mp):
        k = cv2.resize((np.sqrt(psf / psf.max()) * 255).astype(np.uint8), (side, side), interpolation=cv2.INTER_NEAREST)
        k = cv2.cvtColor(255 - k // 32 * 32, cv2.COLOR_GRAY2BGR)
        h = p.shape[0]
        p[h - side - 8:h - 8, 8:8 + side] = k
        cv2.rectangle(p, (7, h - side - 9), (8 + side, h - 8), DARK, 1)
    return draw


def _shake_tiles(kind, L, k, n, runs, names=None, rot=False):
    """Tiles of the first image of (kind, L) for each (label, detect options) in `runs`; counts over n images."""
    cnt = {m: 0 for m, _ in runs}
    wr = {m: 0 for m, _ in runs}
    big = {m: 0 for m, _ in runs}
    first = None
    for j, (img, tid, Hc, R, psf) in enumerate(_shake_images(kind, L, k, n)):
        res = {}
        for m, kw in runs:
            d, w = _judge_id(st.detect(img, **kw), tid)
            cnt[m] += d is not None
            wr[m] += w
            e = _rot_err(d, R) if (d is not None and rot) else None
            big[m] += e is not None and e > 5
            res[m] = (d, w, e)
        if j == 0:
            first = (img, Hc, res, psf)
    img, Hc, res, psf = first
    tiles, stats = [], {}
    for m, _ in runs:
        d, w, e = res[m]
        sec = None
        if rot:
            sec = f"rotation > 5 deg: {big[m]}/{n}" + (f" (this: {e:.1f})" if e is not None else "")
        tiles.append(_gtile(img, corners_of(Hc), f"{kind} {L} px, {m}", d, w, cnt[m], n, wr[m],
                            extra=_psf_inset(psf), second=sec))
        stats[f"{kind} {L} {m}"] = (cnt[m], n, d is not None, big[m])
    return tiles, stats


def fig_line_blur(n=N):
    """benchmarks/bench_shake.py, kind "line": 12 px, and 24 px with the four automatic re-looks off and on
    (the default). The two 24 px tiles are the same image. The kernel is drawn in the lower left corner."""
    tiles, stats = [], {}
    for kind, L, runs in (("line", 12, (("default", {}),)),
                          ("line", 24, (("re-looks off", dict(strong_blur=False, backlight=False, far_tags=False, occluded=False)), ("default", {})))):
        t, s = _shake_tiles(kind, L, 10, n, runs)
        tiles += t
        stats.update(s)
    return hcat(tiles, gap=6), stats


def fig_curved_blur(n=N):
    """benchmarks/bench_shake.py, curved or uneven blur of 24 px (dwell, arc90, arc180, walk), default detect(); the number of
    images whose rotation is off by more than 5 deg is written on the tile."""
    tiles, stats = [], {}
    for i, kind in enumerate(("dwell", "arc90", "arc180", "walk")):
        t, s = _shake_tiles(kind, 24, 11, n, (("default", {}),), rot=True)
        tiles += t
        stats.update(s)
    return hcat(tiles, gap=6), stats


STEEP_TILTS = (70, 75, 80)
STEEP_RUNS = (("default", {}), ("tilted=True", {"tilted": True}), ('tilted="steep"', {"tilted": "steep"}))


def fig_steep_tilt(n=N):
    """benchmarks/eval_uneven.py, paper (photo "ideal") at 1.0 m, tilt 70 / 75 / 80 deg: the same images read with the default,
    tilted=True and tilted="steep"."""
    import eval_uneven as eu
    bg = rd.background(eu.W, eu.H, np.random.default_rng(eu.BG_SEED))
    cols, stats = [], {}
    for k, tilt in enumerate(STEEP_TILTS):
        cnt = {m: 0 for m, _ in STEEP_RUNS}
        wr = {m: 0 for m, _ in STEEP_RUNS}
        first = None
        gen = eu.condition_images(bg, "ideal", 1.0, tilt, n)
        for j in range(n):
            _lim_seed(20 + k, j)
            sid, img, Hc, R, t, gd = next(gen)
            res = {}
            for m, kw in STEEP_RUNS:
                d, w = _judge_id(st.detect(img, **kw), sid)
                cnt[m] += d is not None
                wr[m] += w
                res[m] = (d, w)
            if j == 0:
                first = (img, Hc, res)
        img, Hc, res = first
        col = []
        for m, _ in STEEP_RUNS:
            col.append(_gtile(img, corners_of(Hc), f"{tilt} deg, {m}", res[m][0], res[m][1], cnt[m], n, wr[m], span=2.2))
            stats[f"{tilt} {m}"] = (cnt[m], n, res[m][0] is not None)
        cols.append(vcat(col, gap=6))
    return hcat(cols, gap=6), stats


FAR_SIZES = (16, 24, 32)


def fig_far_tags(n=N):
    """benchmarks/eval_multi.py, layout "far" (720p, busy background, tilt 0, sharp): a 100 px tag in one corner and a small tag
    (16 / 24 / 32 px) in the middle part, read with the default and with far_tags=True. Top: the whole frame of the
    24 px condition (first image); below: crops around the small tag."""
    import eval_multi as em
    Wd, Hd = em.RES[720]
    seed = LIM_SEED + 30
    cols, stats, over = [], {}, None
    for size in FAR_SIZES:
        cnt = {"default": 0, "far_tags=True": 0}
        first = None
        for i in range(n):
            sc = em.scene(seed, 720, size, 0, i)
            nz = em.noise(seed, 720, size, 0, i)
            tid = sc["ids"]["SaddleTag"]
            pos = em.layout_pos("far", sc, Wd, Hd)
            a2, bcs = em.with_near(em.small_img(sc, nz, "SaddleTag", "busy", "sharp"), nz, "sharp", "SaddleTag", sc, pos)
            res = {}
            for m, kw in (("default", {}), ("far_tags=True", {"far_tags": True})):
                ds = st.detect(a2, **kw)
                ok = bool(em.score(em.to_dets(ds), tid, sc, size, bcs)[0])
                mine = [d for d in ds if d.id == tid and np.linalg.norm(d.corners.mean(0) - sc["center"]) < 0.5 * size]
                cnt[m] += ok
                res[m] = (mine[0] if (ok and mine) else None, ds)
            if i == 0:
                first = (a2, sc, res)
        a2, sc, res = first
        col = []
        for m in cnt:
            col.append(_gtile(a2, sc["corners"], f"small tag {size} px, {m}", res[m][0], False, cnt[m], n,
                              span=3.2, minside=72, tile=290))
            stats[f"{size} {m}"] = (cnt[m], n, res[m][0] is not None)
        cols.append(vcat(col, gap=6))
        if size == 24:
            over = (a2, sc, res, bcs)
    a2, sc, res, bcs = over
    full = bgr(a2, 2 * QUANT)
    for d in res["default"][1]:
        poly(full, d.corners, GREEN, 2)
    if res["default"][0] is None:
        dashed(full, sc["corners"], RED)
    cv2.circle(full, tuple(int(v) for v in sc["center"]), 36, ORANGE, 2, cv2.LINE_AA)
    full = cv2.resize(full, (3 * 290 + 12, int(round((3 * 290 + 12) * Hd / Wd))), interpolation=cv2.INTER_AREA)
    full = titled(full, "whole frame (24 px condition, first image): green = what the default read, orange circle = the small tag", h=28, scale=0.5)
    return vcat([full, hcat(cols, gap=6)], gap=6), stats


def _robust_images(k, n, light, noise=2.0):
    """benchmarks/eval_survey.py robust(): 0.75 m, tilt 0-50, random ID, noise-free render, then dimming by `light` and noise."""
    seed = LIM_SEED + k
    bg = rd.background(W, H, np.random.default_rng(seed))
    for j in range(n):
        pr = np.random.default_rng([seed, j])
        R, t = rd.pose_from(0.75, pr.uniform(0, 50), pr.uniform(0, 360), pr.uniform(0, 360),
                            (pr.uniform(-.15, .15), pr.uniform(-.08, .08)))
        tid = int(pr.integers(0, len(st.CODES)))
        _lim_seed(k, j)
        img, Hc = rd.render(st.module_matrix(tid), SIZE, K, R, t, bg, pr, noise=0)
        img = cv2.multiply(img, np.full(img.shape, light, np.float32), dtype=cv2.CV_8U)
        n16 = np.empty(img.shape, np.int16)
        cv2.randn(n16, 0, noise)
        yield cv2.add(img, n16, dtype=cv2.CV_8U), tid, Hc


def fig_low_contrast(n=N):
    """Brightness x1.0, x0.06 and x0.025 (benchmarks/eval_survey.py robust()), the same scenes, default detect(). The x0.06 image is shown
    twice: as it is, and brightened for display only, like the x0.025 one (the detector reads the dark image)."""
    tiles, stats = [], {}
    for light in (1.0, 0.06, 0.025):
        cnt = wr = 0
        first = None
        for j, (img, tid, Hc) in enumerate(_robust_images(40, n, light)):
            d, w = _judge_id(st.detect(img), tid, Hc, hard.TOL)
            cnt += d is not None
            wr += w
            if j == 0:
                first = (img, Hc, d, w)
        img, Hc, d, w = first
        stats[f"x{light}"] = (cnt, n, d is not None, int(img.max()))
        views = {1.0: ((1.0, "as it is"),), 0.06: ((1.0, "as it is (very dark)"), (16.0, "same, brightened x16 for display")),
                 0.025: ((40.0, "brightened x40 for display"),)}[light]
        for b, note in views:
            tiles.append(_gtile(img, corners_of(Hc), f"brightness x{light}", d, w, cnt, n, wr, bright=b, note=note, quant=2 if b == 1.0 and light < 1 else (6 if b > 1 else 2) * QUANT))
    return hcat(tiles, gap=6), stats


def _axes_on(Kc, dist, rvec, tvec, length, thin=False):
    """Draw function for _gtile: the tag frame's x (red), y (green), z (blue, into the tag) axes of the pose (rvec, tvec).
    thin=True draws them thin and white with a dark edge (the true pose, under the colours of the estimate)."""
    def draw(p, mp):
        pts = np.float64([[0, 0, 0], [length, 0, 0], [0, length, 0], [0, 0, length]])
        q = mp(cv2.projectPoints(pts, np.asarray(rvec, float), np.asarray(tvec, float), Kc, dist)[0].reshape(-1, 2))
        for col, e in zip((RED, GREEN_AX, BLUE), q[1:]):
            if thin:
                cv2.line(p, _p(q[0]), _p(e), DARK, 3, cv2.LINE_AA, SH)
                cv2.line(p, _p(q[0]), _p(e), WHITE, 1, cv2.LINE_AA, SH)
            else:
                arrow(p, q[0], e, col, th=3, head=9)
    return draw


def _both(*fs):
    def draw(p, mp):
        for f in fs:
            f(p, mp)
    return draw


def _rot_between(r1, r2):
    R1, _ = cv2.Rodrigues(np.asarray(r1, float))
    R2, _ = cv2.Rodrigues(np.asarray(r2, float))
    return float(np.degrees(np.arccos(np.clip((np.trace(R1.T @ R2) - 1) / 2, -1, 1))))


def _pose_row(img, outline, Kc, dist, size, rtrue, ttrue, d, label, tail, span=3.0, tile=290, minside=72):
    """Three tiles of one image: the true pose, the pose() of the detection, and the other of the two solutions of poses()."""
    sols = d.poses(Kc, dist, size)
    rp, tp = d.pose(Kc, dist, size)
    other = min(sols, key=lambda s: -_rot_between(s[0], rp))      # the solution that is not pose() (the one farthest from it)
    length = 0.6 * size
    tiles = []
    for name, (r, t), e in (("true pose", (rtrue, ttrue), None), ("pose()", (rp, tp), _rot_between(rp, rtrue)),
                            ("other solution of poses()", (other[0], other[1]), _rot_between(other[0], rtrue))):
        lines = [(label, DARK), (f"rotation error {e:.1f} deg" if e is not None else "axes: x red, y green, z blue (into the tag)",
                                 (0, 0, 220) if (e is not None and e > 5) else DARK), (tail, DARK)]
        tiles.append(_gtile(img, outline, name, d, False, 0, 0, span=span, minside=minside, tile=tile,
                            extra=_axes_on(Kc, dist, r, t, length), lines=lines))
    return hcat(tiles, gap=6)


def fig_pose_small(n=N):
    """benchmarks/eval_survey.py fmac (640x480, tag 50 mm, 0.5-1.5 m, distortion): among the poses of the Halton set whose module is
    under 2 px and that are detected (n is not used), the first image and the first one where pose() is off by more than 5 deg and the
    other solution is within 5 deg (the two solutions were swapped);
    the three tiles of each are the true pose, pose() and the other IPPE solution."""
    import eval_survey as es
    poses = es.halton_poses(600, seed=0)
    rng = np.random.default_rng(0)
    cases, tot, bad, swapped = {}, 0, 0, 0
    for i, (R, t) in enumerate(poses):
        sid = int(rng.integers(0, len(st.CODES)))
        rng.integers(0, 250)
        gt = es.gt_corners(R, t)
        mod = float(np.mean(np.linalg.norm(gt - np.roll(gt, 1, 0), axis=1)) / st.M)
        if mod >= 2.0:
            continue
        img = es.render_fmac(st.module_matrix(sid), R, t)
        mine = [d for d in st.detect(img, work_size=es.WS) if d.id == sid]
        if not mine:
            continue
        tot += 1
        rp, _ = mine[0].pose(es.FK, es.FD, es.FSIZE)
        e = _rot_between(rp, cv2.Rodrigues(R)[0])
        bad += e > 5
        if "first" not in cases:
            cases["first"] = (img, gt, R, t, mine[0], i, mod, e)
        if e > 5:
            ok = min(_rot_between(r, cv2.Rodrigues(R)[0]) for r, _, _ in mine[0].poses(es.FK, es.FD, es.FSIZE)) <= 5
            swapped += ok
            if ok and "fail" not in cases:
                cases["fail"] = (img, gt, R, t, mine[0], i, mod, e)
    rows = []
    for key, name in (("first", "first image"), ("fail", "first swapped")):
        img, gt, R, t, d, i, mod, e = cases[key]
        rows.append(_pose_row(img, gt, es.FK, es.FD, es.FSIZE, cv2.Rodrigues(R)[0], t, d, f"{name} (#{i}, {mod:.1f} px/mod)",
                              f"error > 5 deg: {bad}/{tot} detected"))
    return vcat(rows, gap=6), {"detected": tot, "bad": bad, "swapped": swapped, "first": cases["first"][5], "fail": cases["fail"][5]}


def _curved_images(cid, size, tilt, k, n, max_scan=None):
    """benchmarks/eval_paper_curve.py: image i of condition `cid` (96 or 48 px, tilt), skipping those with a grazing edge (as the bench).
    Yields (img, tid, sc, geo)."""
    import eval_paper_curve as pc
    seed = pc.SEED_BASE
    got = 0
    for i in range(max_scan or 4 * n):
        sc, ids, phi0, sign = pc.scene_of(seed, size, tilt, i)
        g = pc.geometry(sc, pc.COND[cid], phi0, sign, st.M)
        if g["graz"] > pc.GRAZING_DEG:
            continue
        tid = ids["SaddleTag"]
        noise = pc.noise_for((sc["bg"].shape[0], sc["bg"].shape[1]), size, tilt, i, 0)
        img = pc.ec.to_u8(pc.render_curved(st.module_matrix(tid), sc, g["prof"], g["phi"], g["light"]) + noise)
        yield img, tid, sc, g
        got += 1
        if got >= (max_scan or n):
            return


CURVED_CASES = (("cyl-0.4@0", "concave cylinder 11.4 deg"), ("wave0.02/0.5@0", "wave 14.4 deg"))


def fig_curved_corners(n=N):
    """benchmarks/eval_paper_curve.py, 96 px, tilt 45 deg, noise 2: the true edge of the bent paper (cyan, from the paper's
    shape), the corners of the plane H (orange) and d.corners (green); next to it, 12x zoom of the corner where H is farthest from the edge."""
    import eval_paper_curve as pc
    tiles, stats = [], {}
    for cid, name in CURVED_CASES:
        eh, ec_, first, found = [], [], None, 0
        for img, tid, sc, g in _curved_images(cid, 96, 45, 0, n):
            ds = [d for d in st.detect(img) if d.id == tid and np.linalg.norm(d.corners.mean(0) - g["center"]) < 0.3 * 96]
            if not ds:
                if first is None:
                    first = (img, sc, g, None)
                continue
            d = ds[0]
            found += 1
            eh.append(pc.ec.corner_max_err(corners_of(d.H), g["gt"]))
            ec_.append(pc.ec.corner_max_err(d.corners, g["gt"]))
            if first is None:
                first = (img, sc, g, d)
        img, sc, g, d = first
        t = np.linspace(0, 1, 25)[:, None]
        unit = np.float64([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]])
        edge = np.vstack([unit[i] + t * (unit[i + 1] - unit[i]) for i in range(4)])
        true_edge = pc.project(sc, g["prof"], g["phi"], edge, 1)
        sel = f"found in {found}/{n}"
        med = (f"median: corners {np.median(ec_):.2f}, H {np.median(eh):.2f} px"
               if found else "no corners")

        def extra(p, mp, d=d, te=true_edge):
            poly(p, mp(te), CYAN, 2, closed=False)
            if d is not None:
                poly(p, mp(corners_of(d.H)), ORANGE, 2)

        if d is None:
            lines = [("first image: missed", (0, 0, 220)), (sel, DARK), (med, DARK)]
        else:
            lines = [(f"first: corners {pc.ec.corner_max_err(d.corners, g['gt']):.2f}, H {pc.ec.corner_max_err(corners_of(d.H), g['gt']):.2f} px", DARK),
                     (sel, DARK), (med, DARK)]
        tiles.append(_gtile(img, g["gt"], f"{name}, tilt 45", d, False, 0, n, span=1.5, tile=300, extra=extra, lines=lines, dash=False))
        stats[cid] = (found, n, d is not None, float(np.median(ec_)) if ec_ else None, float(np.median(eh)) if eh else None)
        if d is not None:
            Hc = corners_of(d.H)
            gap = np.linalg.norm(Hc - g["gt"][np.argmin(np.linalg.norm(Hc[:, None] - g["gt"][None], axis=2), axis=1)], axis=1)
            k = int(np.argmax(gap))
            c0 = Hc[k]
            zc = tuple(int(round(v)) for v in c0)
            x0, y0 = max(zc[0] - 12, 0), max(zc[1] - 12, 0)
            gp, mp = zoom(img, x0, y0, 24, 24, 12.5, quant=QUANT)
            poly(gp, mp(true_edge), CYAN, 2, closed=False)
            cross(gp, mp(Hc[k]), 9, ORANGE, 2)
            kk = int(np.argmin(np.linalg.norm(d.corners - Hc[k], axis=1)))
            cross(gp, mp(d.corners[kk]), 9, GREEN, 2)
            gp = titled(gp, "zoom of the corner H is farthest from", h=28, scale=0.5)
            ban = np.full((6 + 24 * 3, gp.shape[1], 3), 255, np.uint8)
            for i, s in enumerate(("cyan: true edge of the paper", "orange: corner of H, green: d.corners",
                                   f"this corner: H is {gap[k]:.2f} px off")):
                put(ban, s, (6, 20 + 24 * i), 0.5, DARK, 1)
            tiles.append(np.vstack([gp, ban]))
    return hcat(tiles, gap=6), stats


def fig_pose_curved(n=N):
    """benchmarks/eval_paper_curve.py, concave cylinder 5.7 deg (cyl-0.2@0), 48 px, tilt 45 deg: the first image and the first image whose
    rotation is off by more than 20 deg (scanned over a fixed 250 images; n is not used); the tiles are the true pose, pose() and the other solution."""
    import eval_paper_curve as pc
    cases, tot, bad = {}, 0, 0
    for img, tid, sc, g in _curved_images("cyl-0.2@0", 48, 45, 0, n, max_scan=250):
        ds = [d for d in st.detect(img) if d.id == tid and np.linalg.norm(d.corners.mean(0) - g["center"]) < 0.3 * 48]
        if not ds:
            continue
        d = ds[0]
        tot += 1
        rp, _ = d.pose(sc["K"], None, pc.SIZE)
        Rt, tt = g["truth"]
        e = _rot_between(rp, cv2.Rodrigues(Rt)[0])
        bad += e > pc.ROT_BIG
        item = (img, g, sc, d, Rt, tt, tot, e)
        cases.setdefault("first", item)
        if e > pc.ROT_BIG:
            cases.setdefault("fail", item)
    rows = []
    for key, name in (("first", "first image"), ("fail", "first with error > 20 deg")):
        img, g, sc, d, Rt, tt, idx, e = cases[key]
        rows.append(_pose_row(img, g["gt"], sc["K"], None, pc.SIZE, cv2.Rodrigues(Rt)[0], tt, d, f"{name} (no. {idx})",
                              f"error > 20 deg: {bad}/{tot} detected", span=2.0, minside=48))
    return vcat(rows, gap=6), {"detected": tot, "bad": bad}


RS_PROCS = (("base", "static"), ("h 36", "pan, D = 36"), ("h 72", "pan, D = 72"))


def fig_rolling_shutter(n=N):
    """benchmarks/eval_rolling_shutter.py: tag 80 px facing the camera (tilt 0), the same scenes static and with a horizontal pan
    (D = 36 / 72 px per readout). The detection is read as it is; the axes drawn thick are pose() from it, thin white axes are the true pose."""
    import eval_rolling_shutter as rs
    tiles, stats = [], {}
    size, tilt, seed = 80, 0, rs.SEED_BASE
    cnt = {p: 0 for p, _ in RS_PROCS}
    rots = {p: [] for p, _ in RS_PROCS}
    first = {}
    for i in range(n):
        sc, ids = rs.make_scene(seed, size, tilt, i)
        tid = ids["SaddleTag"]
        seeds = rs.noise_seeds(size, tilt, 0, i)
        for p, _ in RS_PROCS:
            img, gt, w = rs.render_proc(st.module_matrix(tid), sc, p)
            u8 = rs.noisy(img, rs.SIGMA, seeds["SaddleTag"])
            ds = [d for d in st.detect(u8) if d.id == tid and np.linalg.norm(d.corners.mean(0) - gt.mean(0)) < 0.3 * size]
            e = None
            if ds:
                cnt[p] += 1
                r, _ = ds[0].pose(sc["K"], None, rs.SIZE)
                e = _rot_between(r, cv2.Rodrigues(sc["R"])[0])
                rots[p].append(e)
            if i == 0:
                first[p] = (u8, gt, sc, ds[0] if ds else None, e)
    for p, name in RS_PROCS:
        u8, gt, sc, d, e = first[p]
        r = rots[p]
        lines = [("first image: " + ("found" if d is not None else "missed") + (f", rotation error {e:.1f} deg" if e is not None else ""), DARK),
                 (f"found in {cnt[p]}/{n}", DARK),
                 (f"rotation median {np.median(r):.1f} deg, > 20 deg: {sum(x > 20 for x in r)}/{len(r)}" if r else "no pose", DARK)]
        Rt, tt = sc["R"], sc["t"]
        extra = _both(_axes_on(sc["K"], None, d.pose(sc["K"], None, rs.SIZE)[0],
                               d.pose(sc["K"], None, rs.SIZE)[1], 0.8 * rs.SIZE) if d is not None else (lambda p_, m_: None),
                      _axes_on(sc["K"], None, cv2.Rodrigues(Rt)[0], tt, 0.8 * rs.SIZE, thin=True))
        tiles.append(_gtile(u8, gt, name, d, False, 0, n, span=1.7, tile=300, extra=extra, lines=lines))
        stats[p] = (cnt[p], n, d is not None, float(np.median(r)) if r else None)
    return hcat(tiles, gap=6), stats


def _num_corners(p, mp, d):
    """Number the corners d.corners[0..3] on a white disc, pushed outwards from the centre, so that the order of a mirrored read shows."""
    m = np.asarray([mp(q) for q in d.corners], float)
    cen = m.mean(0)
    for k, a in enumerate(m):
        u = (a - cen) / max(np.linalg.norm(a - cen), 1e-6)
        q = a + 16 * u
        cv2.circle(p, _p(q), 11, WHITE, -1, cv2.LINE_AA, SH)
        cv2.circle(p, _p(q), 11, ORANGE, 2, cv2.LINE_AA, SH)
        put(p, str(k), (int(q[0]) - 5, int(q[1]) + 6), 0.5, DARK, 1)


def fig_mirror(n=N):
    """benchmarks/eval_mirror.py (640x480, 60 px tag, tilt 20 deg, noise 2): ID 23 (left-right symmetric) and ID 0 (one of the 8 words
    that can read as another ID when flipped) as they are (n is not used) and flipped left-right. The tiles are picked by ID class, not by outcome.
    The count reads all 32 IDs once each, flipped."""
    import eval_mirror as em
    seed = 40417
    res = {}
    for i in range(32):
        img, c = em.frames(seed, "basic", 60, 20, "clean", i)[0]
        fl = cv2.flip(img, 1)
        ds = st.detect(fl)
        near = [d for d in ds if np.linalg.norm(d.corners.mean(0) - np.array([img.shape[1] - 1 - c[0], c[1]])) < 30]
        res[i] = (img, c, fl, near[0] if near else None)
    same = sum(r[3] is not None and r[3].id == i for i, r in res.items())
    other = sum(r[3] is not None and r[3].id != i for i, r in res.items())
    none = sum(r[3] is None for r in res.values())
    cnt = f"32 IDs flipped: same {same}, other {other}, none {none}"
    tiles = []
    for i, flip in ((23, False), (23, True), (0, True)):
        img, c, fl, d = res[i]
        im = fl if flip else img
        cc = np.array([img.shape[1] - 1 - c[0], c[1]]) if flip else np.asarray(c, float)
        if not flip:
            ds = [x for x in st.detect(im) if np.linalg.norm(x.corners.mean(0) - cc) < 30]
            d = ds[0] if ds else None
        outline = np.array([cc + (-30, -30), cc + (30, -30), cc + (30, 30), cc + (-30, 30)])
        what = "none" if d is None else (f"ID {d.id}" + ("" if d.id == i else " (other ID)"))
        lines = [(f"ID {i} {'flipped' if flip else 'as it is'}: read as {what}", DARK if d is None or d.id == i else (0, 0, 220)),
                 ("numbers: order of d.corners", DARK), (cnt, DARK)]
        tiles.append(_gtile(im, outline, f"ID {i}, " + ("flipped left-right" if flip else "as it is"), d, False, 0, 1, span=2.4, minside=100,
                            tile=300, lines=lines, dash=False,
                            extra=(lambda p, mp, d=d: _num_corners(p, mp, d)) if d is not None else None))
    return hcat(tiles, gap=6), {"same": same, "other": other, "none": none}


def fig_fake_grid(n=200):
    """benchmarks/eval_survey.py (c): a black-bordered random grid (10x10 and 8x8) rendered like a tag, 0.4-1.5 m, tilt 0-50 deg,
    1280x720, n images each; the first image is drawn and the count of images read as some ID is written."""
    import bench as B
    tiles = []
    stats = {}
    for k, (name, cells, pad) in enumerate((("black-bordered grid 10x10", 8, 1), ("black-bordered grid 8x8", 6, 1))):
        rng = np.random.default_rng(LIM_SEED + 50 + k)
        cv2.setRNGSeed((LIM_SEED + 50 + k) * 100)
        bg = rd.background(1280, 720, rng)
        reads, first = [], None
        for j in range(n):
            mods = np.pad(rng.integers(0, 2, (cells, cells)).astype(np.uint8), pad)
            R, t = rd.pose_from(rng.uniform(0.4, 1.5), rng.uniform(0, 50), rng.uniform(0, 360), rng.uniform(0, 360))
            cv2.setRNGSeed((LIM_SEED + 50 + k) * 1000 + j)
            img, Hc = rd.render(mods, 0.1, B.K, R, t, bg, rng)
            kk = mods.shape[0]
            gt = cv2.perspectiveTransform(np.float64([[[0, 0], [kk, 0], [kk, kk], [0, kk]]]), Hc)[0]
            ds = st.detect(img)
            reads.append(len(ds))
            if first is None:
                first = (img, gt, ds)
        img, gt, ds = first
        c = np.asarray(gt, float).reshape(-1, 2)
        lines = [("first image: " + ("read as ID " + str(ds[0].id) if ds else "read as nothing"), (0, 0, 220) if ds else (0, 150, 0)),
                 (f"read as some ID: {sum(r > 0 for r in reads)}/{n} images", DARK)]
        tiles.append(_gtile(img, c, name, ds[0] if ds else None, False, 0, n, span=1.8, minside=100, tile=300, lines=lines, dash=False))
        stats[name] = (sum(r > 0 for r in reads), n)
    return hcat(tiles, gap=6), stats


FIGURES = {
    "algo_marker_structure": fig_marker_layout,
    "candidates": fig_candidates,
    "decode": fig_decode,
    "blurdec": fig_blurdec,
    "kcheck": fig_kcheck,
    "saddle_window": fig_saddle_window,
    "dense_fit": fig_dense_fit,
    "lens_view": fig_lens_view,
    "layout_pose": fig_layout_pose,
    "layout_a4": fig_layout_a4,
    "tracker_roi": fig_tracker_roi,
    "detection_fields": fig_detection_fields,
    "coords": fig_coords,
    "getting_started": fig_getting_started,
    "failures": fig_failures,
    "defocus": fig_defocus,
    "uneven": fig_uneven,
    "backlight": fig_backlight,
    "occlusion": fig_occlusion,
    "line_blur": fig_line_blur,
    "curved_blur": fig_curved_blur,
    "steep_tilt": fig_steep_tilt,
    "far_tags": fig_far_tags,
    "low_contrast": fig_low_contrast,
    "pose_small": fig_pose_small,
    "curved_corners": fig_curved_corners,
    "pose_curved": fig_pose_curved,
    "rolling_shutter": fig_rolling_shutter,
    "mirror": fig_mirror,
    "fake_grid": fig_fake_grid,
    "pose_points": fig_pose_points,
    "threshold_free": fig_threshold_free,
    "error_chart": fig_error_chart,
    "rate_chart": fig_rate_chart,
    "pose_cov": fig_pose_cov,
}


N_FIGURES = ("failures", "defocus", "uneven", "backlight", "occlusion", "line_blur", "curved_blur", "steep_tilt", "far_tags", "low_contrast", "curved_corners", "rolling_shutter", "mirror")


def main(out_dir="docs/img", only=None, n=N):
    out_dir = Path(out_dir)
    stats = {}
    for name, fn in FIGURES.items():
        if only and name not in only:
            continue
        img, s = fn(n) if name in N_FIGURES else fn()
        path = save(img, out_dir / f"{name}.png")
        stats[name] = (path, img.shape, s)
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", dest="out_dir", default="docs/img")
    ap.add_argument("--only", nargs="*", default=None, choices=list(FIGURES))
    ap.add_argument("--n", type=int, default=N, help="images per condition in the failure figure")
    a = ap.parse_args()
    for name, (p, shape, s) in main(a.out_dir, a.only, a.n).items():
        print(f"{name}: {shape[1]}x{shape[0]}  {p.stat().st_size / 1024:.0f} KB  {s}")
