"""fieldtest/sheet.py: the three systems side by side, same black border, layout in mm (numpy + cv2 only)."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fieldtest"))
import common  # noqa: E402
import sheet  # noqa: E402


def test_layout_same_border_and_quiet_zone():
    lay = sheet.layout(size_mm=40, per_system=4)
    assert len(lay["tags"]) == 12
    assert {t["system"] for t in lay["tags"]} == set(common.SYSTEMS)
    w, h = lay["page_mm"]
    q = lay["quiet_mm"]
    assert q == pytest.approx(40 / 8)             # one AprilTag / ArUco module, more than one SaddleTag module
    boxes = [(t["x_mm"] - q, t["y_mm"] - q, t["x_mm"] + 40 + q, t["y_mm"] + 40 + q) for t in lay["tags"]]
    for x0, y0, x1, y1 in boxes:                    # on the page, inside the margin
        assert x0 >= lay["margin_mm"] - 1e-9 and y0 >= lay["margin_mm"] - 1e-9
        assert x1 <= w - lay["margin_mm"] + 1e-9 and y1 <= h - lay["margin_mm"] - sheet.FOOTER_MM + 1e-9
    for i, a in enumerate(boxes):                   # quiet zones (and labels) never overlap
        for b in boxes[i + 1:]:
            assert a[2] <= b[0] or b[2] <= a[0] or a[3] + sheet.LABEL_GAP + sheet.LABEL_MM <= b[1] \
                or b[3] + sheet.LABEL_GAP + sheet.LABEL_MM <= a[1]


def test_layout_too_big_says_what_fits():
    with pytest.raises(ValueError, match="size-mm"):
        sheet.layout(size_mm=80, per_system=4)


def test_more_tags_than_saddletag_ids():
    with pytest.raises(ValueError, match="only 32 IDs"):
        sheet.layout(size_mm=5, per_system=33, page_mm=(2000, 300))


def test_png_detects_every_tag_where_the_layout_says():
    lay = sheet.layout(size_mm=40, per_system=3)
    k = 4.0
    img = sheet.render(lay, k)
    det = common.Detectors(apriltag=False)
    found = {(d["system"], d["id"]): d["center"] for d in det.detect(img)}
    for t in lay["tags"]:
        if t["system"] == "apriltag":
            continue
        c = found[(t["system"], t["id"])]
        assert np.abs(c / k - np.array(t["center_mm"])).max() < 0.5      # mm
    for d in det.detect(img):
        assert any(t["system"] == d["system"] and t["id"] == d["id"] for t in lay["tags"])


def test_apriltag_on_png():
    pytest.importorskip("pupil_apriltags")
    lay = sheet.layout(size_mm=40, per_system=3)
    img = sheet.render(lay, 4.0)
    ids = sorted(d["id"] for d in common.Detectors().detect(img) if d["system"] == "apriltag")
    assert ids == [0, 1, 2]


def test_cli_writes_pdf_png_json(tmp_path):
    assert sheet.main(["-o", str(tmp_path), "--size-mm", "30", "--per-system", "2", "--px-per-mm", "3"]) == 0
    pdf = (tmp_path / "sheet.pdf").read_bytes()
    assert pdf.startswith(b"%PDF-1.4") and pdf.rstrip().endswith(b"%%EOF")
    pt = 72 / 25.4
    assert f"/MediaBox [0 0 {297 * pt:.3f}".rstrip("0").encode() in pdf    # A4 landscape, real mm
    assert b"AprilTag ID 0 30 mm" in pdf                  # shortened to fit under a 30 mm tag
    lay = sheet.layout(size_mm=40)
    assert [sheet.label(lay, t) for t in lay["tags"][::4]] == [
        "SaddleTag  ID 0  40 mm", "AprilTag 36h11  ID 0  40 mm", "ArUco 6X6_250  ID 0  40 mm"]
    lay = json.loads((tmp_path / "sheet.json").read_text())
    assert lay["size_mm"] == 30 and len(lay["tags"]) == 6
    png = cv2.imread(str(tmp_path / "sheet.png"), cv2.IMREAD_GRAYSCALE)
    assert png.shape == (round(210 * 3), round(297 * 3))


@pytest.mark.parametrize("page_mm,size_mm,margin_mm", [
    (None, 40, 10),                    # A4 landscape: the whole note
    ((115.94, 176.55), 38, 3),         # iPad mini (6th gen.) portrait: shortened
    ((60, 100), 15, 3),                # very narrow: just the dimensions
])
def test_note_fits_between_the_margins(page_mm, size_mm, margin_mm):
    lay = sheet.layout(size_mm=size_mm, per_system=4 if page_mm is None else 1, page_mm=page_mm,
                       margin_mm=margin_mm, gap_mm=2)
    note = sheet.note(lay)
    assert sheet.text_width(note, sheet.LABEL_MM) <= lay["page_mm"][0] - 2 * margin_mm
    assert f"black border {size_mm:g} mm" in note
    assert ("fieldtest sheet" in note) == (page_mm is None)
