"""Render the figures of docs/user/markers.md: the parts of a marker, and a preview of a printable sheet.

    uv run python scripts/make_marker_figures.py [--out-dir docs/img]

    marker_anatomy.png   black border, quiet zone, the 4x4 bits (2x2 blocks) and the saddle points of one tag
    marker_sheet.png     page 1 of `saddletag gen 0-11 --size-mm 50 --cut-lines -o sheet.pdf`, rasterised by
                         saddletag.gen.render_sheet (the PDF uses Helvetica; the preview uses OpenCV's font)

The colours exist only in the figure; a printed tag is black and white.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

import saddletag as st
from saddletag import gen

TAG = 5
PPM = 48                 # figure pixels per module
QUIET = 1
PAD = 70                 # space around the tag for the dimension arrows
PANEL = 540              # legend panel on the right
FONT = cv2.FONT_HERSHEY_SIMPLEX

QUIET_TINT = (245, 222, 190)      # BGR, light blue
BORDER_COL = (0, 110, 240)        # orange
BIT_COL = (40, 160, 40)           # green
SADDLE_COL = (200, 0, 200)        # magenta
INK = (40, 40, 40)


def _text(img, s, xy, scale=0.6, col=INK, th=1):
    cv2.putText(img, s, (int(xy[0]), int(xy[1])), FONT, scale, col, th, cv2.LINE_AA)


def _arrow(img, p0, p1, col=INK):
    p0, p1 = tuple(int(v) for v in p0), tuple(int(v) for v in p1)
    cv2.arrowedLine(img, p0, p1, col, 2, cv2.LINE_AA, tipLength=0.04)
    cv2.arrowedLine(img, p1, p0, col, 2, cv2.LINE_AA, tipLength=0.04)


def anatomy():
    k = st.M + 2 * QUIET
    side = k * PPM
    W, H = PAD + side + PAD + PANEL, PAD + side + PAD
    img = np.full((H, W, 3), 255, np.uint8)
    tag = st.draw(TAG, PPM, QUIET)
    roi = img[PAD:PAD + side, PAD:PAD + side]
    roi[:] = cv2.cvtColor(tag, cv2.COLOR_GRAY2BGR)
    # quiet zone: tint the white ring outside the black border
    ring = np.ones((side, side), bool)
    ring[QUIET * PPM:side - QUIET * PPM, QUIET * PPM:side - QUIET * PPM] = False
    roi[ring] = QUIET_TINT
    cv2.rectangle(img, (PAD, PAD), (PAD + side - 1, PAD + side - 1), (150, 150, 150), 1)

    def P(mx, my):                       # module coordinates (origin = outer TL of the black border) -> figure px
        return (int(round(PAD + (QUIET + mx) * PPM)), int(round(PAD + (QUIET + my) * PPM)))

    # black border: outer and inner edge
    cv2.rectangle(img, P(0, 0), P(st.M, st.M), BORDER_COL, 3)
    cv2.rectangle(img, P(1, 1), P(st.M - 1, st.M - 1), BORDER_COL, 2)
    # bits: 4 x 4 blocks of 2 x 2 modules
    for i in range(st.N + 1):
        cv2.line(img, P(1 + 2 * i, 1), P(1 + 2 * i, st.M - 1), BIT_COL, 2)
        cv2.line(img, P(1, 1 + 2 * i), P(st.M - 1, 1 + 2 * i), BIT_COL, 2)
    cv2.rectangle(img, P(1, 1), P(3, 3), BIT_COL, 6)              # one bit highlighted
    # saddle points: filled = 16 block centres (always there), hollow = extra ones where neighbours agree
    for n, (x, y) in enumerate(st.saddle_points(TAG)):
        c = P(x, y)
        if n < st.NBITS:
            cv2.circle(img, c, 9, SADDLE_COL, -1, cv2.LINE_AA)
        else:
            cv2.circle(img, c, 8, SADDLE_COL, 3, cv2.LINE_AA)
    # dimensions
    y = PAD - 30
    _arrow(img, (P(0, 0)[0], y), (P(st.M, 0)[0], y))
    _text(img, "size = outer edge of the black border (10 modules)", (P(0, 0)[0] + 20, y - 10), 0.55)
    x = PAD + side + 22
    _arrow(img, (x, P(0, st.M - 1)[1]), (x, P(0, st.M)[1]))
    _text(img, "1 module", (x + 8, P(0, st.M - 1)[1] + 30), 0.5)
    _arrow(img, (P(0, 0)[0], PAD + side + 25), (PAD, PAD + side + 25))
    _text(img, "quiet zone", (PAD - 10, PAD + side + 55), 0.5)

    # legend
    lx, ly = PAD + side + 140, PAD + 10
    items = [
        (QUIET_TINT, "fill", "quiet zone: white, >= 1 module"),
        (BORDER_COL, "box", "black border: 1 module"),
        (BIT_COL, "box", "bit: a 2x2 block (4x4 = 16 bits)"),
        (SADDLE_COL, "dot", "saddle point at every block centre"),
        (SADDLE_COL, "ring", "extra saddle where neighbours agree"),
    ]
    for col, kind, s in items:
        c = (lx + 14, ly + 14)
        if kind == "fill":
            cv2.rectangle(img, (lx, ly), (lx + 28, ly + 28), col, -1)
            cv2.rectangle(img, (lx, ly), (lx + 28, ly + 28), (150, 150, 150), 1)
        elif kind == "box":
            cv2.rectangle(img, (lx, ly), (lx + 28, ly + 28), col, 3)
        elif kind == "dot":
            cv2.circle(img, c, 9, col, -1, cv2.LINE_AA)
        else:
            cv2.circle(img, c, 8, col, 3, cv2.LINE_AA)
        _text(img, s, (lx + 42, ly + 21), 0.55)
        ly += 46
    _text(img, f"ID {TAG}: {len(st.saddle_points(TAG))} saddle points", (lx, ly + 14), 0.55)

    # inset: bit = 1 and bit = 0
    b = 70
    ly += 60
    for j, (bit, name) in enumerate(((1, "bit = 1"), (0, "bit = 0"))):
        x0 = lx + 20 + j * (2 * b + 60)
        blk = np.array([[bit, 1 - bit], [1 - bit, bit]], np.uint8) * 255
        blk = cv2.cvtColor(np.kron(blk, np.ones((b, b), np.uint8)), cv2.COLOR_GRAY2BGR)
        img[ly:ly + 2 * b, x0:x0 + 2 * b] = blk
        cv2.rectangle(img, (x0, ly), (x0 + 2 * b - 1, ly + 2 * b - 1), BIT_COL, 3)
        cv2.circle(img, (x0 + b, ly + b), 9, SADDLE_COL, -1, cv2.LINE_AA)
        _text(img, name, (x0 + b - 34, ly + 2 * b + 28), 0.6)
    _text(img, "decoded from (TL + BR) - (TR + BL)", (lx, ly + 2 * b + 64), 0.5)
    return img


def sheet_preview(px_per_mm=3.0):
    s = gen.sheet_layout(list(range(12)), 50)
    page = gen.render_sheet(s, px_per_mm, cut_lines=True)[0]
    img = cv2.cvtColor(page, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), (150, 150, 150), 1)   # paper edge
    return img, s


def main(out_dir=Path("docs/img")):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    a = anatomy()
    cv2.imwrite(str(out_dir / "marker_anatomy.png"), a)
    sh, s = sheet_preview()
    cv2.imwrite(str(out_dir / "marker_sheet.png"), sh)
    return a, sh, s


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default="docs/img")
    main(ap.parse_args().out_dir)
