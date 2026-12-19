"""Marker generation (saddletag gen): files decode to the right id, sheet dimensions in mm, argument errors."""
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pytest

import saddletag as st
from saddletag import gen
from saddletag.__main__ import main

ROOT = Path(__file__).resolve().parents[1]


def _ids(img):
    """Ids found with the image placed on a gray surface, as in a photo. A bare st.draw() image with a
    1-module quiet zone touching the image edge is often not detected, which is about the image edge, not the tag."""
    return sorted(d.id for d in st.detect(cv2.copyMakeBorder(img, 32, 32, 32, 32, cv2.BORDER_CONSTANT, value=128)))


def _svg_raster(text, px_per_mm=8.0):
    """Rasterise the SVG written by st.svg (a white page plus black <rect>s, user units = mm)."""
    w = float(re.search(r'viewBox="0 0 ([\d.]+) ', text).group(1))
    n = int(round(w * px_per_mm))
    img = np.full((n, n), 255, np.uint8)
    for x, y, rw, rh in re.findall(r'<rect x="([\d.]+)" y="([\d.]+)" width="([\d.]+)" height="([\d.]+)"/>', text):
        x0, y0 = round(float(x) * px_per_mm), round(float(y) * px_per_mm)
        img[y0:round((float(y) + float(rh)) * px_per_mm), x0:round((float(x) + float(rw)) * px_per_mm)] = 0
    return img


def _pdf_pages(data):
    """Parse the uncompressed PDF of gen.sheet_pdf: [(width_mm, height_mm, [tag rect lists], [texts], [lines])]."""
    text = data.decode("latin-1")
    boxes = re.findall(r"/MediaBox \[0 0 ([\d.]+) ([\d.]+)\]", text)
    streams = re.findall(r"stream\n(.*?)\nendstream", text, re.S)
    assert len(boxes) == len(streams)
    pages = []
    for (bw, bh), s in zip(boxes, streams):
        H = float(bh) / gen.PT
        tags = [[tuple(float(v) / gen.PT for v in r) for r in re.findall(r"([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+) re", blk)]
                for blk in re.findall(r"\n0 g\n(.*?)\nf", "\n" + s, re.S)]
        tags = [[(x, H - y - h, w, h) for x, y, w, h in t] for t in tags]      # -> mm from the top-left
        texts = [(float(sz) / gen.PT, float(x) / gen.PT, H - float(y) / gen.PT, t)
                 for sz, x, y, t in re.findall(r"BT /F1 ([\d.]+) Tf [\d.]+ g ([\d.]+) ([\d.]+) Td \((.*?)\) Tj ET", s)]
        lines = [tuple(float(v) / gen.PT for v in m)
                 for m in re.findall(r"([\d.]+) ([\d.]+) m ([\d.]+) ([\d.]+) l S", s)]
        pages.append((float(bw) / gen.PT, H, tags, texts, lines))
    return pages


def _pdf_raster(page, px_per_mm=6.0):
    """Black rects as drawn; each label as a dark box over its text extent; lines as 1 px strokes."""
    w, h, tags, texts, lines = page
    k = px_per_mm
    img = np.full((round(h * k), round(w * k)), 255, np.uint8)
    for t in tags:
        for x, y, rw, rh in t:
            img[round(y * k):round((y + rh) * k), round(x * k):round((x + rw) * k)] = 0
    for size, x, y, s in texts:
        img[round((y - 0.75 * size) * k):round(y * k), round(x * k):round((x + 0.55 * size * len(s)) * k)] = 90
    for x0, y0, x1, y1 in lines:
        cv2.line(img, (round(x0 * k), round((h - y0) * k)), (round(x1 * k), round((h - y1) * k)), 140, 1)
    return img


# ------------------------------------------------------------------ ids

@pytest.mark.parametrize("text, ids", [("3", [3]), ("0-3", [0, 1, 2, 3]), ("1,4,7-9", [1, 4, 7, 8, 9]),
                                       (" 31 ", [31]), ("all", list(range(32)))])
def test_parse_ids(text, ids):
    assert gen.parse_ids(text) == ids


@pytest.mark.parametrize("text", ["", "32", "5-3", "-1", "1,,2", "a", "1-", "0-40", "1.5"])
def test_parse_ids_rejects(text):
    with pytest.raises(ValueError):
        gen.parse_ids(text)


# ------------------------------------------------------------------ files decode

def test_svg_file_decodes(tmp_path, capsys):
    out = tmp_path / "tag3.svg"
    assert main(["gen", "3", "-o", str(out)]) == 0
    text = out.read_text()
    assert text == st.svg(3, 100.0, 1)
    assert 'width="120.0mm"' in text                       # 100 mm border + 1 module (10 mm) each side
    img = _svg_raster(text)
    assert img.shape == (960, 960)
    assert _ids(img) == [3]


def test_svg_quiet_2(tmp_path):
    out = tmp_path / "t.svg"
    assert main(["gen", "7", "--size-mm", "50", "--quiet", "2", "-o", str(out)]) == 0
    text = out.read_text()
    assert 'width="70.0mm"' in text                        # 50 mm + 2 x 2 modules of 5 mm
    assert _ids(_svg_raster(text, 10.0)) == [7]


def test_png_directory_all_ids(tmp_path):
    d = tmp_path / "outdir"
    assert main(["gen", "all", "--png", "--px-per-module", "12", "-o", str(d) + "/"]) == 0
    files = sorted(d.glob("*.png"))
    assert len(files) == 32
    for tid, f in enumerate(files):
        assert f.name == f"saddletag_id{tid:02d}.png"
        img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        assert img.shape == (12 * 12, 12 * 12)
        assert _ids(img) == [tid], f.name


def test_svg_directory(tmp_path):
    assert main(["gen", "1,5", "--size-mm", "80", "-o", str(tmp_path / "svgs")]) == 0
    assert sorted(p.name for p in (tmp_path / "svgs").iterdir()) == ["saddletag_id01_80mm.svg",
                                                                      "saddletag_id05_80mm.svg"]


def test_single_png(tmp_path):
    out = tmp_path / "t.png"
    assert main(["gen", "9", "-o", str(out)]) == 0
    img = cv2.imread(str(out), cv2.IMREAD_GRAYSCALE)
    assert np.array_equal(img, st.draw(9))
    assert _ids(img) == [9]


# ------------------------------------------------------------------ images as they come out of st.draw()

def _all_found(make):
    return [i for i in range(32) if [d.id for d in st.detect(make(i))] != [i]] == []


@pytest.mark.parametrize("ppm", [12, 40])
def test_white_padding_is_enough(ppm):
    """White around the tag (as on paper or a screen) is enough once the image edge is far from the tag."""
    assert _all_found(lambda i: cv2.copyMakeBorder(st.draw(i, ppm, 1), 32, 32, 32, 32,
                                                   cv2.BORDER_CONSTANT, value=255))


@pytest.mark.parametrize("ppm", [12, 40])
def test_bare_draw_quiet_1(ppm):
    """st.draw() passed as is, the image edge right after the 1-module quiet zone (#84: was 0/32 and 9/32)."""
    assert _all_found(lambda i: st.draw(i, ppm, 1))


def _exact_small(i, ppm):
    return cv2.copyMakeBorder(st.draw(i, ppm, 1), 32, 32, 32, 32, cv2.BORDER_CONSTANT, value=255)


@pytest.mark.parametrize("ppm", [4, 5, 6])
def test_exact_levels_small(ppm):
    """Exact 0/255 without any blur at 6 px/module or less (#84: was 0/32)."""
    assert _all_found(lambda i: _exact_small(i, ppm))


M_PX = 10   # modules across a tag


def _corner_error(d, o, ppm):
    truth = np.array([[o, o], [o + M_PX * ppm, o], [o + M_PX * ppm, o + M_PX * ppm], [o, o + M_PX * ppm]]) - 0.5
    return min(np.abs(np.roll(d.corners, k, 0) - truth).max() for k in range(4))


@pytest.mark.parametrize("ppm", [3, 5, 8, 10, 16, 24, 40])
@pytest.mark.parametrize("pad", [0, 32])
def test_exact_images_module_sizes(ppm, pad):
    """Exact 0/255 images from st.draw(), as is (pad 0) or with white around: every ID, sharp corners, no blur reported."""
    for i in range(0, 32, 3):
        img = cv2.copyMakeBorder(st.draw(i, ppm, 1), pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
        dets = st.detect(img)
        assert [d.id for d in dets] == [i], (i, ppm, pad)
        assert _corner_error(dets[0], pad + ppm, ppm) < 0.1, (i, ppm, pad)
        assert dets[0].blur is None or dets[0].blur[1] == 0.0, (i, ppm, pad)


@pytest.mark.parametrize("ppm", [4, 5, 6])
def test_small_with_blur_or_levels(ppm):
    """A slight blur, or black 30 / white 215 instead of 0 / 255 (the work-arounds before #84)."""
    assert _all_found(lambda i: cv2.GaussianBlur(_exact_small(i, ppm), (0, 0), 0.7))
    assert _all_found(lambda i: (_exact_small(i, ppm).astype(np.float32) * (185 / 255) + 30).astype(np.uint8))


# ------------------------------------------------------------------ sheets

@pytest.mark.parametrize("paper, landscape, w, h", [("a4", False, 210.0, 297.0), ("a4", True, 297.0, 210.0),
                                                    ("letter", False, 215.9, 279.4), ("letter", True, 279.4, 215.9)])
def test_sheet_pdf_dimensions(tmp_path, paper, landscape, w, h):
    out = tmp_path / "s.pdf"
    args = ["gen", "0-9", "--size-mm", "80", "--paper", paper, "-o", str(out)] + (["--landscape"] if landscape else [])
    assert main(args) == 0
    data = out.read_bytes()
    assert data.startswith(b"%PDF-1.4") and data.rstrip().endswith(b"%%EOF")
    _check_xref(data)
    pages = _pdf_pages(data)
    s = gen.sheet_layout(list(range(10)), 80, 1, paper, landscape)
    assert len(pages) == len(s.pages) and sum(len(p) for p in s.pages) == 10
    seen = []
    for page, lay in zip(pages, s.pages):
        pw, ph, tags, texts, _ = page
        assert pw == pytest.approx(w, abs=0.01) and ph == pytest.approx(h, abs=0.01)
        assert len(tags) == len(lay)
        for rects, (tid, x, y) in zip(tags, lay):
            r = np.array(rects)
            x0, y0 = r[:, 0].min(), r[:, 1].min()
            x1, y1 = (r[:, 0] + r[:, 2]).max(), (r[:, 1] + r[:, 3]).max()
            assert x1 - x0 == pytest.approx(80.0, abs=0.01) and y1 - y0 == pytest.approx(80.0, abs=0.01)
            assert (x0, y0) == (pytest.approx(x, abs=0.01), pytest.approx(y, abs=0.01))
            # the quiet zone (8 mm) stays inside the page margin, and no label enters it
            assert x0 - 8 >= gen.MARGIN_MM - 1e-6 and x1 + 8 <= pw - gen.MARGIN_MM + 1e-6
            label = [t for t in texts if t[3].startswith(f"ID {tid} ")]
            assert len(label) == 1
            size, lx, ly, txt = label[0]
            assert txt == f"ID {tid}   80 mm"
            assert ly - size > y1 + 8                     # top of the text is below the quiet zone
            seen.append(tid)
        assert any("black border 80 mm" in t[3] for t in texts)
    assert seen == list(range(10))


def _check_xref(data):
    """startxref points at the xref table, every entry at its "k 0 obj", and /Length matches each stream."""
    xref = int(re.search(rb"startxref\n(\d+)\n%%EOF", data).group(1))
    assert data[xref:xref + 5] == b"xref\n"
    n = int(re.match(rb"xref\n0 (\d+)\n", data[xref:]).group(1))
    entries = re.findall(rb"(\d{10}) (\d{5}) ([nf]) ?\n", data[xref:])[:n]
    assert len(entries) == n and entries[0][2] == b"f"
    for k, (off, _, kind) in enumerate(entries[1:], 1):
        assert kind == b"n" and data[int(off):].startswith(b"%d 0 obj" % k)
    assert re.search(rb"/Size %d\b" % n, data[xref:])
    streams = re.findall(rb"/Length (\d+) >>\nstream\n(.*?)\nendstream", data, re.S)
    assert streams and all(int(length) == len(body) for length, body in streams)


def test_sheet_labels_fit():
    """Labels never run into the next column: shortened for small tags."""
    for size in (8, 10, 12, 15, 20, 50):
        s = gen.sheet_layout(list(range(20, 32)), size, gap=0)
        for tid, _, _ in s.pages[0]:
            assert gen.text_width(gen.label(s, tid), gen.LABEL_MM) <= s.cell_w - s.module + 1e-9
    assert gen.label(gen.sheet_layout([31], 10), 31) == "ID 31"
    assert gen.label(gen.sheet_layout([31], 80), 31) == "ID 31   80 mm"


def test_cut_lines_stay_out_of_the_quiet_zone():
    s = gen.sheet_layout([0, 1], 50, gap=0)
    with pytest.raises(ValueError, match="gap"):
        gen.sheet_ops(s, cut_lines=True)
    s = gen.sheet_layout([0, 1], 50, gap=gen.CUT_W)
    q = s.module
    lines = [o for o in gen.sheet_ops(s, cut_lines=True)[0] if o[0] == "line" and o[7]]
    for tid, x, y in s.pages[0]:
        x0, y0, x1, y1 = x - q, y - q, x + s.size_mm + q, y + s.size_mm + q      # quiet zone, outer edge
        for _, a, b, c, d, w, _, _ in lines:
            if a == c:      # vertical: its half width must stay outside [x0, x1] where it overlaps in y
                assert a + w / 2 <= x0 + 1e-9 or a - w / 2 >= x1 - 1e-9 or max(b, d) <= y0 or min(b, d) >= y1
            else:
                assert b + w / 2 <= y0 + 1e-9 or b - w / 2 >= y1 - 1e-9 or max(a, c) <= x0 or min(a, c) >= x1


def test_sheet_pagination():
    s = gen.sheet_layout(list(range(10)), 80)              # A4 portrait: 2 x 2 tags of 80 mm
    assert (s.cols, s.rows) == (2, 2) and [len(p) for p in s.pages] == [4, 4, 2]
    s = gen.sheet_layout(list(range(32)), 50)
    assert (s.cols, s.rows) == (3, 4) and [len(p) for p in s.pages] == [12, 12, 8]
    s = gen.sheet_layout([0, 1], 150, landscape=True)
    assert len(s.pages) == 2
    with pytest.raises(ValueError, match="does not fit"):
        gen.sheet_layout([0], 300)


def test_sheet_cells_do_not_overlap():
    s = gen.sheet_layout(list(range(12)), 50, quiet=2, gap=0)
    q = 2 * s.module
    boxes = [(x - q, y - q, x - q + s.cell_w, y - q + s.cell_h) for _, x, y in s.pages[0]]
    for i, a in enumerate(boxes):
        assert a[0] >= s.margin - 1e-9 and a[2] <= s.page_w - s.margin + 1e-9
        assert a[3] <= s.page_h - s.margin - gen.FOOTER_MM + 1e-9
        for b in boxes[i + 1:]:
            assert a[2] <= b[0] + 1e-9 or b[2] <= a[0] + 1e-9 or a[3] <= b[1] + 1e-9 or b[3] <= a[1] + 1e-9


def test_sheet_pdf_decodes(tmp_path):
    """The rectangles of the PDF, with labels drawn as dark boxes and cut lines, decode to the right ids."""
    out = tmp_path / "s.pdf"
    assert main(["gen", "0-11", "--size-mm", "50", "--cut-lines", "-o", str(out)]) == 0
    pages = _pdf_pages(out.read_bytes())
    assert len(pages) == 1 and len(pages[0][4]) > 12        # cut lines present
    assert _ids(_pdf_raster(pages[0])) == list(range(12))


def test_render_sheet_decodes():
    s = gen.sheet_layout([4, 17, 30], 40, paper="letter")
    (img,) = gen.render_sheet(s, 5.0, cut_lines=True)
    assert img.shape == (round(279.4 * 5), round(215.9 * 5))
    assert _ids(img) == [4, 17, 30]


# ------------------------------------------------------------------ command line

@pytest.mark.parametrize("args", [
    ["40", "-o", "x.pdf"], ["5-3", "-o", "x.pdf"], ["0-5", "-o", "x.svg"], ["0-1", "-o", "x.png"],
    ["1", "--quiet", "0", "-o", "x.pdf"], ["1", "--quiet", "-1", "-o", "x.svg"],
    ["1", "--size-mm", "0", "-o", "x.pdf"], ["1", "--size-mm", "nan", "-o", "x.pdf"],
    ["1", "--size-mm", "300", "-o", "x.pdf"], ["1", "--png", "-o", "x.pdf"], ["1", "--png", "-o", "x.svg"],
    ["1", "--size-mm", "10", "-o", "x.png"], ["1", "--px-per-module", "0", "-o", "x.png"],
    ["1", "--px-per-module", "10", "-o", "x.svg"], ["1", "--paper", "a4", "-o", "x.svg"],
    ["1", "--cut-lines", "-o", "d/"], ["1", "--paper", "a3", "-o", "x.pdf"], ["1", "-o", "x.jpg"],
    ["1", "--margin-mm", "-1", "-o", "x.pdf"], ["1"],
    ["0-3", "--cut-lines", "--gap-mm", "0.1", "-o", "x.pdf"],
])
def test_cli_rejects(tmp_path, monkeypatch, args):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as e:
        main(["gen"] + args)
    assert e.value.code == 2
    assert not any(tmp_path.iterdir())                       # nothing written


def test_cli_output_errors(tmp_path, capsys):
    """An existing file used as a directory, or a place that cannot be written: a message, exit code 2."""
    f = tmp_path / "notadir"
    f.write_text("x")
    for out in (str(f), str(f) + "/", str(f / "x.pdf"), str(f / "x.svg")):
        with pytest.raises(SystemExit) as e:
            main(["gen", "1", "-o", out])
        assert e.value.code == 2
    assert f.read_text() == "x"
    assert "Traceback" not in capsys.readouterr().err


def test_detect_cli_unchanged(tmp_path, capsys):
    path = tmp_path / "frame.png"
    cv2.imwrite(str(path), cv2.copyMakeBorder(st.draw(6), 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255))
    assert main([str(path)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("SaddleTag: 4x4 blocks, 10x10 modules, 32 ids")
    assert len(out) == 2 and out[1].startswith("6 [[")


# ------------------------------------------------------------------ display page

def test_display_page_patterns():
    """docs/display/index.html embeds the module matrices; they must match the library."""
    html = (ROOT / "docs" / "display" / "index.html").read_text()
    tags = json.loads(re.search(r"const TAGS=(\[.*?\]);", html).group(1))
    assert len(tags) == len(st.CODES)
    for i, t in enumerate(tags):
        assert t == "".join(map(str, st.module_matrix(i).ravel())), i
    assert "http://" not in html and "https://" not in html  # no network access
