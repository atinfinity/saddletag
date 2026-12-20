"""Field-test sheet: SaddleTag, AprilTag (tag36h11) and ArUco (DICT_6X6_250, as in the benchmarks) side by side, one
row per system, every tag with the same outer edge of its black border.

    uv run python fieldtest/sheet.py -o fieldtest/out/sheet                     # A4 landscape, 40 mm, 4 tags each
    uv run python fieldtest/sheet.py -o out/tablet --page-mm 247 174 --size-mm 35 --px-per-mm 10

Writes sheet.pdf (vector, real mm: print at 100 %), sheet.png (for a tablet screen) and sheet.json (the layout:
tag positions in mm, read by score.py to check the relative positions of the tags). The white quiet zone around
each tag is `quiet` modules of AprilTag / ArUco (black border / 8), which is more than one SaddleTag module
(border / 10); the label with system, ID and size sits below the quiet zone, never inside it.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import NAMES, SYSTEMS, tag_modules  # noqa: E402
import saddletag as st  # noqa: E402
from saddletag import gen  # noqa: E402

LABEL_GAP, LABEL_MM, FOOTER_MM, SCALE_MM = gen.LABEL_GAP, gen.LABEL_MM, gen.FOOTER_MM, gen.SCALE_MM
SHORT = {"saddletag": "SaddleTag", "apriltag": "AprilTag 36h11", "aruco": "ArUco 6X6_250"}


def layout(size_mm=40.0, per_system=4, paper="a4", landscape=True, page_mm=None, quiet=1.0, gap_mm=4.0,
           margin_mm=10.0):
    """Layout in mm (origin top-left of the page, y down). Returns a dict; tags[i] has system, id,
    x_mm / y_mm (outer top-left corner of the black border) and center_mm."""
    if page_mm is not None:
        w, h = map(float, page_mm)
    else:
        if paper not in gen.PAPERS:
            raise ValueError(f"unknown paper {paper!r} (a4 or letter)")
        w, h = gen.PAPERS[paper]
        if landscape:
            w, h = h, w
    if per_system > len(st.CODES):
        raise ValueError(f"--per-system {per_system}: SaddleTag has only {len(st.CODES)} IDs (0-{len(st.CODES) - 1})")
    if not (size_mm > 0 and per_system >= 1 and quiet >= 1 and gap_mm >= 0 and margin_mm >= 0):
        raise ValueError("size_mm > 0, per_system >= 1, quiet >= 1 (modules), gap_mm and margin_mm >= 0")
    q = quiet * size_mm / 8.0
    cw, ch = size_mm + 2 * q, size_mm + 2 * q + LABEL_GAP + LABEL_MM
    aw, ah = w - 2 * margin_mm, h - 2 * margin_mm - FOOTER_MM
    uw = per_system * cw + (per_system - 1) * gap_mm
    uh = len(SYSTEMS) * ch + (len(SYSTEMS) - 1) * gap_mm
    if uw > aw + 1e-9 or uh > ah + 1e-9:
        k = 1 + 2 * quiet / 8.0
        biggest = min((aw - (per_system - 1) * gap_mm) / per_system,
                      (ah - (len(SYSTEMS) - 1) * gap_mm) / len(SYSTEMS) - LABEL_GAP - LABEL_MM) / k
        raise ValueError(f"{len(SYSTEMS)} x {per_system} tags of {size_mm:g} mm ({uw:.1f} x {uh:.1f} mm) do not fit "
                         f"in {aw:.1f} x {ah:.1f} mm: use --size-mm {math.floor(biggest * 10) / 10:g} or less, "
                         f"fewer tags or a larger page")
    x0, y0 = margin_mm + (aw - uw) / 2, margin_mm + (ah - uh) / 2
    tags = []
    for r, s in enumerate(SYSTEMS):
        for c in range(per_system):
            x, y = x0 + c * (cw + gap_mm) + q, y0 + r * (ch + gap_mm) + q
            tags.append({"system": s, "id": c, "x_mm": round(x, 4), "y_mm": round(y, 4),
                         "center_mm": [round(x + size_mm / 2, 4), round(y + size_mm / 2, 4)]})
    return {"version": 1, "page_mm": [w, h], "size_mm": float(size_mm), "quiet_mm": q, "margin_mm": margin_mm,
            "aruco_dict": "DICT_6X6_250", "apriltag_family": "tag36h11", "tags": tags}


def load_layout(path=None):
    """sheet.json written by this script, or the default layout when path is None."""
    return layout() if path is None else json.loads(Path(path).read_text())


def label(lay, t):
    """'AprilTag 36h11  ID 2  40 mm', shortened when it would not fit under the tag and its quiet zone."""
    room = lay["size_mm"] + lay["quiet_mm"]
    s = lay["size_mm"]
    name = SHORT[t["system"]]
    for txt in (f"{name}  ID {t['id']}  {s:g} mm", f"{name.split()[0]} ID {t['id']} {s:g} mm",
                f"{name.split()[0]} ID {t['id']}", f"ID {t['id']}"):
        if gen.text_width(txt, LABEL_MM) <= room:
            return txt
    return f"{t['id']}"


def text_width(txt, size):
    """Width [mm] of `txt` at font size `size` [mm]: the wider of the PDF's Helvetica and the PNG's Hershey font."""
    (w1, _), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 1)
    (_, th), _ = cv2.getTextSize("I", cv2.FONT_HERSHEY_SIMPLEX, 1.0, 1)
    return max(gen.text_width(txt, size), w1 * 0.72 * size / th)    # same scale as render()


def note(lay):
    """Note above the scale bar, shortened until it fits between the page margins (e.g. on a tablet screen)."""
    s, q = lay["size_mm"], lay["quiet_mm"]
    room = lay["page_mm"][0] - 2 * lay["margin_mm"]
    dims = f"black border {s:g} mm, quiet zone {q:g} mm"
    for txt in (f"fieldtest sheet   {', '.join(NAMES[k] for k in SYSTEMS)}   {dims}   "
                f"print at 100% (no scaling), then measure the black border",
                f"fieldtest sheet   {dims}   print at 100% (no scaling), then measure the black border",
                f"{dims}   print at 100%, then measure the black border",
                f"{dims}   measure the black border",
                dims, f"border {s:g} mm, quiet {q:g} mm"):
        if text_width(txt, LABEL_MM) <= room:
            return txt
    return f"{s:g} mm"


def ops(lay):
    """Drawing operations in mm, in the format of saddletag.gen.sheet_ops (one page)."""
    s, q = lay["size_mm"], lay["quiet_mm"]
    out = []
    for t in lay["tags"]:
        m = tag_modules(t["system"], t["id"])
        u = s / m.shape[0]
        x, y = t["x_mm"], t["y_mm"]
        out.append(("fill", [(x + c * u, y + r * u, n * u, u) for r, c, n in gen._runs(m)], 0.0))
        out.append(("text", x, y + s + q + LABEL_GAP + LABEL_MM * 0.75, LABEL_MM, label(lay, t), 0.35))
    w, h = lay["page_mm"]
    mg = lay["margin_mm"]
    fy = h - mg - FOOTER_MM
    out.append(("text", mg, fy + 4.5, LABEL_MM, note(lay), 0.35))
    bx, by = mg, fy + 8.0
    out.append(("line", bx, by, bx + SCALE_MM, by, 0.3, 0.0, 0))
    for k in range(int(SCALE_MM / 10) + 1):
        out.append(("line", bx + 10 * k, by - 1.5, bx + 10 * k, by + 1.5, 0.3, 0.0, 0))
    out.append(("text", bx + SCALE_MM + 2, by + 1.0, LABEL_MM, f"{SCALE_MM:g} mm", 0.35))
    return out


def pdf(lay):
    """One-page vector PDF as bytes (built-in Helvetica, uncompressed, deterministic), like saddletag gen."""
    f, PT = gen._f, gen.PT
    w, H = lay["page_mm"]
    lines = []
    for op in ops(lay):
        if op[0] == "fill":
            lines.append(f"{f(op[2])} g")
            lines += [f"{f(x * PT)} {f((H - y - hh) * PT)} {f(ww * PT)} {f(hh * PT)} re" for x, y, ww, hh in op[1]]
            lines.append("f")
        elif op[0] == "text":
            _, x, y, size, txt, g = op
            lines.append(f"BT /F1 {f(size * PT)} Tf {f(g)} g {f(x * PT)} {f((H - y) * PT)} Td "
                         f"({gen._pdf_text(txt)}) Tj ET")
        else:
            _, x0, y0, x1, y1, lw, g, _dash = op
            lines.append(f"q {f(lw * PT)} w {f(g)} G [] 0 d {f(x0 * PT)} {f((H - y0) * PT)} m "
                         f"{f(x1 * PT)} {f((H - y1) * PT)} l S Q")
    data = "\n".join(lines).encode("latin-1")
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [4 0 R] /Count 1 >>",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {f(w * PT)} {f(H * PT)}] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents 5 0 R >>".encode(),
            f"<< /Length {len(data)} >>\nstream\n".encode() + data + b"\nendstream"]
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


def render(lay, px_per_mm=8.0):
    """Rasterise the page (uint8 gray, white 255). Labels use OpenCV's Hershey font."""
    k = px_per_mm
    w, h = lay["page_mm"]
    img = np.full((int(round(h * k)), int(round(w * k))), 255, np.uint8)
    for op in ops(lay):
        if op[0] == "fill":
            g = int(round(op[2] * 255))
            for x, y, ww, hh in op[1]:
                img[int(round(y * k)):int(round((y + hh) * k)), int(round(x * k)):int(round((x + ww) * k))] = g
        elif op[0] == "text":
            _, x, y, size, txt, g = op
            (_, th), _ = cv2.getTextSize("I", cv2.FONT_HERSHEY_SIMPLEX, 1.0, 1)
            sc = 0.72 * size * k / th
            cv2.putText(img, txt, (int(round(x * k)), int(round(y * k))), cv2.FONT_HERSHEY_SIMPLEX, sc,
                        int(round(g * 255)), max(1, int(round(sc * 1.5))), cv2.LINE_AA)
        else:
            _, x0, y0, x1, y1, lw, g, _dash = op
            cv2.line(img, (int(round(x0 * k)), int(round(y0 * k))), (int(round(x1 * k)), int(round(y1 * k))),
                     int(round(g * 255)), max(1, int(round(lw * k))))
    return img


def main(argv=None):
    p = argparse.ArgumentParser(description="Field-test sheet with SaddleTag, AprilTag 36h11 and ArUco 6X6_250.")
    p.add_argument("-o", "--out", required=True, help="output folder (sheet.pdf, sheet.png, sheet.json)")
    p.add_argument("--size-mm", type=float, default=40.0, help="outer edge of every black border [mm] (default 40)")
    p.add_argument("--per-system", type=int, default=4, help="tags per system, IDs 0.. (default 4)")
    p.add_argument("--paper", choices=sorted(gen.PAPERS), default="a4")
    p.add_argument("--portrait", action="store_true", help="portrait page (default landscape)")
    p.add_argument("--page-mm", type=float, nargs=2, metavar=("W", "H"), help="page size in mm (e.g. a tablet screen)")
    p.add_argument("--quiet", type=float, default=1.0, help="quiet zone in AprilTag / ArUco modules (>= 1)")
    p.add_argument("--gap-mm", type=float, default=4.0, help="space between the quiet zones [mm]")
    p.add_argument("--margin-mm", type=float, default=10.0, help="page margin [mm]")
    p.add_argument("--px-per-mm", type=float, default=8.0, help="PNG resolution (default 8 px/mm)")
    a = p.parse_args(argv)
    try:
        lay = layout(a.size_mm, a.per_system, a.paper, not a.portrait, a.page_mm, a.quiet, a.gap_mm, a.margin_mm)
    except ValueError as e:
        p.error(str(e))
    lay["png_px_per_mm"] = a.px_per_mm
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sheet.pdf").write_bytes(pdf(lay))
    cv2.imwrite(str(out / "sheet.png"), render(lay, a.px_per_mm))
    (out / "sheet.json").write_text(json.dumps(lay, indent=1))
    w, h = lay["page_mm"]
    print(f"wrote {out}/sheet.pdf, sheet.png ({a.px_per_mm:g} px/mm), sheet.json: {len(lay['tags'])} tags, "
          f"black border {a.size_mm:g} mm, quiet zone {lay['quiet_mm']:g} mm, page {w:g} x {h:g} mm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
