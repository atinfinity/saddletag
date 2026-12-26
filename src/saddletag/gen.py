"""Marker generation: single tags (SVG / PNG) and printable sheets (PDF). numpy + OpenCV + stdlib only.

    saddletag gen 0-9 --size-mm 80 -o sheet.pdf          # A4 sheet(s), black border 80 mm
    saddletag gen 3 -o tag3.svg                          # one tag, SVG in mm
    saddletag gen all --png --px-per-module 40 -o out/   # one PNG per id

A sheet is laid out in millimetres (`sheet_layout`), turned into drawing operations (`sheet_ops`) and
written either as a vector PDF (`sheet_pdf`, built-in Helvetica, nothing embedded) or rasterised
(`render_sheet`, used by the tests and the documentation figures). Under each tag a small label gives
the id and the size; it sits below the quiet zone, never inside it.
"""
import argparse
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import CODES, M, draw, module_matrix, svg

PAPERS = {"a4": (210.0, 297.0), "letter": (215.9, 279.4)}   # portrait width, height [mm]
PT = 72.0 / 25.4          # PDF points per mm
LABEL_GAP = 1.0           # mm between the quiet zone and the label
LABEL_MM = 2.5            # label font size [mm] (about 7 pt)
FOOTER_MM = 12.0          # band at the bottom of the page for the note and the 50 mm scale bar
SCALE_MM = 50.0           # length of the scale bar on each page
CUT_W = 0.2               # width of a cutting line [mm]; it runs along the middle of the gap between cells

# Helvetica advance widths (1/1000 em) of the characters used in labels; others count as 0.6 em
_HELV = {" ": 278, "I": 278, "D": 722, "m": 833, ".": 278, **{str(k): 556 for k in range(10)}}


def text_width(text, size):
    """Approximate width [mm] of `text` in Helvetica at font size `size` [mm]."""
    return sum(_HELV.get(ch, 600) for ch in text) * size / 1000.0


def parse_ids(text):
    """'3', '0-9', '1,4,7-9' or 'all' -> list of ids (order kept). Raises ValueError."""
    n = len(CODES)
    text = text.strip().lower()
    if text == "all":
        return list(range(n))
    out = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            raise ValueError(f"empty item in id list {text!r}")
        lo, sep, hi = part.partition("-")
        if not lo.isdigit() or (sep and not hi.isdigit()):
            raise ValueError(f"bad id {part!r} (use 3, 0-9, 1,4,7-9 or all)")
        a, b = int(lo), int(hi) if sep else int(lo)
        if a > b:
            raise ValueError(f"bad range {part!r}: start is larger than end")
        if b >= n:
            raise ValueError(f"id {b} out of range: ids are 0-{n - 1}")
        out.extend(range(a, b + 1))
    return out


@dataclass
class Sheet:
    """Page layout in mm, origin = top-left of the page, y down."""
    page_w: float
    page_h: float
    size_mm: float            # outer edge of the black border
    quiet: int                # quiet zone [modules]
    margin: float
    gap: float
    cols: int
    rows: int
    x0: float                 # top-left of the first cell
    y0: float
    pages: list = field(default_factory=list)   # per page: [(id, x, y)] = outer top-left of the black border

    @property
    def module(self):
        return self.size_mm / M

    @property
    def total(self):          # tag plus quiet zone
        return self.size_mm * (M + 2 * self.quiet) / M

    @property
    def cell_w(self):
        return self.total

    @property
    def cell_h(self):
        return self.total + LABEL_GAP + LABEL_MM


MARGIN_MM = 7.0          # default page margin
GAP_MM = 2.0             # default space between cells (the quiet zones already separate the tags)


def sheet_layout(ids, size_mm, quiet=1, paper="a4", landscape=False, margin=MARGIN_MM, gap=GAP_MM):
    """Place the tags of `ids` on pages: returns a Sheet (mm). `size_mm`: outer edge of the black border;
    `quiet`: quiet zone in modules (>= 1); `paper`: "a4" or "letter"; `margin`, `gap`: page margin and space
    between cells in mm. Raises ValueError for no ids, an unknown paper, a bad number or a tag that does not fit."""
    if paper not in PAPERS:
        raise ValueError(f"unknown paper {paper!r} (a4 or letter)")
    if not ids:
        raise ValueError("no ids")
    if size_mm <= 0 or quiet < 1 or margin < 0 or gap < 0:
        raise ValueError("size_mm must be > 0, quiet >= 1, margin and gap >= 0")
    w, h = PAPERS[paper]
    if landscape:
        w, h = h, w
    s = Sheet(w, h, float(size_mm), int(quiet), float(margin), float(gap), 0, 0, 0.0, 0.0)
    aw, ah = w - 2 * margin, h - 2 * margin - FOOTER_MM
    s.cols = int(math.floor((aw + gap) / (s.cell_w + gap) + 1e-9))
    s.rows = int(math.floor((ah + gap) / (s.cell_h + gap) + 1e-9))
    if s.cols < 1 or s.rows < 1:
        k = (M + 2 * s.quiet) / M                  # cell edge per mm of black border
        biggest = math.floor(min(aw, ah - LABEL_GAP - LABEL_MM) / k * 10) / 10
        hint = [f"--size-mm {biggest:g} or less" if biggest > 0 else "a smaller --margin-mm"]
        if margin > 0 and s.cell_w <= w and s.cell_h <= h - FOOTER_MM:
            hint.append(f"a smaller --margin-mm (now {margin:g})")
        if s.cell_w <= h - 2 * margin and s.cell_h <= w - 2 * margin - FOOTER_MM:
            hint.append("--landscape" if not landscape else "portrait (drop --landscape)")
        raise ValueError(f"a {size_mm:g} mm tag with its quiet zone and label ({s.cell_w:.1f} x {s.cell_h:.1f} mm) "
                         f"does not fit in the printable area {aw:.1f} x {ah:.1f} mm of {paper}"
                         f"{' landscape' if landscape else ''}: try {' or '.join(hint)}")
    used_w = s.cols * s.cell_w + (s.cols - 1) * gap
    s.x0 = margin + (aw - used_w) / 2          # centred horizontally, top-aligned
    s.y0 = margin
    per = s.cols * s.rows
    q = s.quiet * s.module
    for p in range(0, len(ids), per):
        page = []
        for k, tid in enumerate(ids[p:p + per]):
            r, c = divmod(k, s.cols)
            page.append((tid, s.x0 + c * (s.cell_w + gap) + q, s.y0 + r * (s.cell_h + gap) + q))
        s.pages.append(page)
    return s


def _runs(m):
    """Black modules of a module matrix as horizontal runs (row, col, length)."""
    out = []
    for r in range(m.shape[0]):
        c = 0
        while c < m.shape[1]:
            if m[r, c] == 0:
                c1 = c
                while c1 < m.shape[1] and m[r, c1] == 0:
                    c1 += 1
                out.append((r, c, c1 - c))
                c = c1
            else:
                c += 1
    return out


def label(s, tid):
    """Label under a tag: 'ID 3   80 mm', shortened to 'ID 3' or '3' when it would run into the next column."""
    room = s.cell_w - s.quiet * s.module          # the label starts at the black border, ends inside its cell
    for t in (f"ID {tid}   {s.size_mm:g} mm", f"ID {tid}", f"{tid}"):
        if text_width(t, LABEL_MM) <= room:
            return t
    return f"{tid}"


def sheet_ops(s, cut_lines=False):
    """Drawing operations per page, in mm:
    ("fill", [(x, y, w, h), ...], gray)            one filled path (gray 0 = black, 1 = white)
    ("text", x, y_baseline, size, str, gray)
    ("line", x0, y0, x1, y1, width, gray, dash)    dash = 0 for a solid line
    """
    if cut_lines and s.gap < CUT_W:
        raise ValueError(f"cutting lines need a gap of at least {CUT_W:g} mm, or they would cover the quiet zone")
    u = s.module
    q = s.quiet * u
    out = []
    for i, page in enumerate(s.pages):
        ops, cuts = [], []
        for tid, x, y in page:
            rects = [(x + c * u, y + r * u, n * u, u) for r, c, n in _runs(module_matrix(tid))]
            ops.append(("fill", rects, 0.0))
            ops.append(("text", x, y + s.size_mm + q + LABEL_GAP + LABEL_MM * 0.75, LABEL_MM,
                        label(s, tid), 0.35))
            if cut_lines:
                d = s.gap / 2
                a, b = x - q - d, y - q - d
                c_, e = a + s.cell_w + 2 * d, b + s.cell_h + 2 * d
                # left-to-right / top-to-bottom, so a shared edge of two cells is the same segment
                for seg in ((a, b, c_, b), (a, e, c_, e), (a, b, a, e), (c_, b, c_, e)):
                    seg = tuple(round(v, 6) for v in seg)
                    if seg not in cuts:
                        cuts.append(seg)
        ops += [("line", *seg, CUT_W, 0.55, 1.5) for seg in cuts]
        fy = s.page_h - s.margin - FOOTER_MM
        note = (f"SaddleTag   black border {s.size_mm:g} mm, quiet zone {s.quiet} module ({q:g} mm)   "
                f"print at 100% (no scaling), then measure the black border   page {i + 1}/{len(s.pages)}")
        ops.append(("text", s.margin, fy + 4.5, LABEL_MM, note, 0.35))
        bx, by = s.margin, fy + 8.0
        ops.append(("line", bx, by, bx + SCALE_MM, by, 0.3, 0.0, 0))
        for k in range(int(SCALE_MM / 10) + 1):
            ops.append(("line", bx + 10 * k, by - 1.5, bx + 10 * k, by + 1.5, 0.3, 0.0, 0))
        ops.append(("text", bx + SCALE_MM + 2, by + 1.0, LABEL_MM, f"{SCALE_MM:g} mm", 0.35))
        out.append(ops)
    return out


def _f(v):
    return f"{v:.3f}".rstrip("0").rstrip(".") or "0"


def _pdf_text(t):
    return t.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def sheet_pdf(s, cut_lines=False):
    """Vector PDF (one page per Sheet page) as bytes. Uncompressed, no embedded fonts, deterministic."""
    H = s.page_h
    streams = []
    for ops in sheet_ops(s, cut_lines):
        lines = []
        for op in ops:
            if op[0] == "fill":
                lines.append(f"{_f(op[2])} g")
                lines += [f"{_f(x * PT)} {_f((H - y - h) * PT)} {_f(w * PT)} {_f(h * PT)} re" for x, y, w, h in op[1]]
                lines.append("f")
            elif op[0] == "text":
                _, x, y, size, txt, g = op
                lines.append(f"BT /F1 {_f(size * PT)} Tf {_f(g)} g {_f(x * PT)} {_f((H - y) * PT)} Td "
                             f"({_pdf_text(txt)}) Tj ET")
            else:
                _, x0, y0, x1, y1, w, g, dash = op
                d = f"[{_f(dash * PT)} {_f(dash * PT)}] 0 d" if dash else "[] 0 d"
                lines.append(f"q {_f(w * PT)} w {_f(g)} G {d} {_f(x0 * PT)} {_f((H - y0) * PT)} m "
                             f"{_f(x1 * PT)} {_f((H - y1) * PT)} l S Q")
        streams.append("\n".join(lines).encode("latin-1"))
    n = len(streams)
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
            ("<< /Type /Pages /Kids [" + " ".join(f"{4 + 2 * i} 0 R" for i in range(n))
             + f"] /Count {n} >>").encode(),
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"]
    box = f"[0 0 {_f(s.page_w * PT)} {_f(s.page_h * PT)}]"
    for i, data in enumerate(streams):
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox {box} /Resources << /Font << /F1 3 0 R >> >> "
                    f"/Contents {5 + 2 * i} 0 R >>".encode())
        objs.append(f"<< /Length {len(data)} >>\nstream\n".encode() + data + b"\nendstream")
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offs = []
    for k, o in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{k} 0 obj\n".encode() + o + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offs)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def render_sheet(s, px_per_mm=8.0, cut_lines=False):
    """Rasterise each page (uint8, white 255). Labels use OpenCV's Hershey font, so they only approximate the PDF."""
    k = px_per_mm
    pages = []
    for ops in sheet_ops(s, cut_lines):
        img = np.full((int(round(s.page_h * k)), int(round(s.page_w * k))), 255, np.uint8)
        for op in ops:
            if op[0] == "fill":
                g = int(round(op[2] * 255))
                for x, y, w, h in op[1]:
                    img[int(round(y * k)):int(round((y + h) * k)), int(round(x * k)):int(round((x + w) * k))] = g
            elif op[0] == "text":
                _, x, y, size, txt, g = op
                (_, th), _ = cv2.getTextSize("I", cv2.FONT_HERSHEY_SIMPLEX, 1.0, 1)
                scale = 0.72 * size * k / th                   # cap height ~ 0.72 em
                cv2.putText(img, txt, (int(round(x * k)), int(round(y * k))), cv2.FONT_HERSHEY_SIMPLEX, scale,
                            int(round(g * 255)), max(1, int(round(scale * 1.5))), cv2.LINE_AA)
            else:
                _, x0, y0, x1, y1, w, g, dash = op
                t = max(1, int(round(w * k)))
                p0, p1 = np.array([x0, y0]) * k, np.array([x1, y1]) * k
                L = float(np.linalg.norm(p1 - p0))
                step = dash * k if dash else L
                for a in np.arange(0.0, L, 2 * step if dash else max(L, 1.0)):
                    b = min(a + step, L)
                    q0, q1 = p0 + (p1 - p0) * a / L, p0 + (p1 - p0) * b / L
                    cv2.line(img, tuple(int(round(v)) for v in q0), tuple(int(round(v)) for v in q1),
                             int(round(g * 255)), t)
        pages.append(img)
    return pages


# ---------------------------------------------------------------- command line

def _parser():
    p = argparse.ArgumentParser(
        prog="saddletag gen",
        description="Make SaddleTag markers: one SVG / PNG per tag, or a printable PDF sheet.",
        epilog="examples:  saddletag gen 0-9 --size-mm 80 -o sheet.pdf   |   saddletag gen 3 -o tag3.svg   |   "
               "saddletag gen all --png --px-per-module 40 -o outdir/")
    p.add_argument("ids", help=f"ids: 3, 0-9, 1,4,7-9 or all (0-{len(CODES) - 1})")
    p.add_argument("-o", "--out", required=True,
                   help="*.pdf = printable sheet; *.svg / *.png = one tag; a directory (ending in /, existing, or no suffix) "
                        "= one file per id (SVG, or PNG with --png)")
    p.add_argument("--size-mm", type=float, default=None,
                   help="outer edge of the black border in mm (SVG and PDF; default 100)")
    p.add_argument("--quiet", type=int, default=1, help="white quiet zone around the tag, in modules (>= 1, default 1)")
    p.add_argument("--png", action="store_true", help="write PNG files into the output directory")
    p.add_argument("--px-per-module", type=int, default=None, help="PNG only: pixels per module (default 40)")
    g = p.add_argument_group("sheet (PDF only)")
    g.add_argument("--paper", choices=sorted(PAPERS), default=None, help="paper size (default a4)")
    g.add_argument("--landscape", action="store_true", help="landscape page")
    g.add_argument("--margin-mm", type=float, default=None, help=f"page margin in mm (default {MARGIN_MM:g})")
    g.add_argument("--gap-mm", type=float, default=None, help=f"space between tags in mm (default {GAP_MM:g})")
    g.add_argument("--cut-lines", action="store_true", help="dashed cutting lines around each tag")
    return p


def main(argv=None):
    p = _parser()
    a = p.parse_args(sys.argv[1:] if argv is None else argv)
    try:
        ids = parse_ids(a.ids)
    except ValueError as e:
        p.error(str(e))
    if a.quiet < 1:
        p.error("--quiet must be at least 1 module")
    if a.size_mm is not None and not (a.size_mm > 0 and math.isfinite(a.size_mm)):
        p.error("--size-mm must be a positive number")
    if a.px_per_module is not None and a.px_per_module < 1:
        p.error("--px-per-module must be at least 1")
    for name in ("margin_mm", "gap_mm"):
        v = getattr(a, name)
        if v is not None and not (v >= 0 and math.isfinite(v)):
            p.error(f"--{name.replace('_', '-')} must be >= 0")

    if a.cut_lines and a.gap_mm is not None and a.gap_mm < CUT_W:
        p.error(f"--cut-lines needs --gap-mm of at least {CUT_W:g} (the line runs in the gap, not in the quiet zone)")

    out = a.out
    ext = Path(out).suffix.lower()
    is_dir = out.endswith(("/", os.sep)) or Path(out).is_dir() or ext == ""
    if is_dir and Path(out).exists() and not Path(out).is_dir():
        p.error(f"{out} exists and is not a directory")
    kind = "dir" if is_dir else {".pdf": "pdf", ".svg": "svg", ".png": "png"}.get(ext)
    if kind is None:
        p.error(f"unknown output type {ext!r}: use .pdf, .svg, .png or a directory")
    png = a.png or kind == "png"
    if a.png and kind in ("pdf", "svg"):
        p.error(f"--png cannot be used with a {ext} file")
    sheet_opts = [o for o, v in (("--paper", a.paper), ("--landscape", a.landscape or None),
                                 ("--margin-mm", a.margin_mm), ("--gap-mm", a.gap_mm),
                                 ("--cut-lines", a.cut_lines or None)) if v is not None]
    if sheet_opts and kind != "pdf":
        p.error(f"{', '.join(sheet_opts)}: only for a PDF sheet (-o *.pdf)")
    if a.px_per_module is not None and not png:
        p.error("--px-per-module is only for PNG")
    if a.size_mm is not None and png:
        p.error("--size-mm has no meaning for PNG (pixels have no size): use --px-per-module")
    if kind in ("svg", "png") and len(ids) != 1:
        p.error(f"{len(ids)} ids into one {ext} file: give one id, a directory, or a .pdf sheet")
    size = 100.0 if a.size_mm is None else a.size_mm
    ppm = 40 if a.px_per_module is None else a.px_per_module

    if kind == "pdf":
        try:
            s = sheet_layout(ids, size, a.quiet, a.paper or "a4", a.landscape,
                             MARGIN_MM if a.margin_mm is None else a.margin_mm, GAP_MM if a.gap_mm is None else a.gap_mm)
        except ValueError as e:
            p.error(str(e))
        try:
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            Path(out).write_bytes(sheet_pdf(s, a.cut_lines))
        except OSError as e:
            p.error(f"cannot write {out}: {e.strerror or e}")
        print(f"wrote {out}: {len(ids)} tags on {len(s.pages)} page(s), {a.paper or 'a4'}"
              f"{' landscape' if a.landscape else ''}, {s.cols}x{s.rows} per page, black border {size:g} mm, "
              f"quiet zone {a.quiet} module ({a.quiet * size / M:g} mm)")
        return 0

    def write(tid, path):
        if png:
            if not cv2.imwrite(str(path), draw(tid, ppm, a.quiet)):
                raise OSError(f"OpenCV could not write {path}")
        else:
            Path(path).write_text(svg(tid, size, a.quiet))

    try:
        if kind == "dir":
            d = Path(out)
            d.mkdir(parents=True, exist_ok=True)
            for tid in ids:
                write(tid, d / (f"saddletag_id{tid:02d}.png" if png else f"saddletag_id{tid:02d}_{size:g}mm.svg"))
        else:
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            write(ids[0], out)
    except OSError as e:
        p.error(f"cannot write {out}: {e.strerror or e}")
    if kind == "dir":
        what = f"{(M + 2 * a.quiet) * ppm} px PNG" if png else f"SVG, black border {size:g} mm"
        print(f"wrote {len(ids)} file(s) to {out.rstrip('/' + os.sep)}/ ({what})")
    else:
        what = f"{(M + 2 * a.quiet) * ppm} px" if png else f"black border {size:g} mm"
        print(f"wrote {out} (id {ids[0]}, {what}, quiet zone {a.quiet} module)")
    return 0
