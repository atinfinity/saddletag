"""Wrong decodes that match the 16 bits by chance (#11): the border and quiet zone of a fake agree
with the model, so the whole-pattern score alone lets some through; the inner modules do not."""
import cv2
import numpy as np

import saddletag as st
from saddletag import render as rd

W, H = 1280, 720
K = np.array([[920.0, 0, W / 2 - .5], [0, 920.0, H / 2 - .5], [0, 0, 1]])
_GRID10 = """0000000000 0101111100 0110101100 0011010000 0110111100
0011110100 0110101100 0110111010 0110001000 0000000000"""
_APRIL15 = "00000000 00111010 00110010 00010100 00001100 00010010 00010100 00000000"


def _modules(rows):
    return np.array([[int(c) for c in r] for r in rows.split()], np.uint8)


def _render(modules, pose, seed, occ=None):
    cv2.setRNGSeed(seed)
    bg = np.full((H, W), 128, np.uint8)
    return rd.render(modules, 0.1, K, *rd.pose_from(*pose), bg, np.random.default_rng(seed), occ=occ)[0]


def test_random_grid_not_detected():
    img = _render(_modules(_GRID10), (1.0, 20, 30, 40), 0)
    assert st.detect(img) == []


def test_apriltag_not_detected():
    img = _render(_modules(_APRIL15), (1.0, 0, 30, 40), 1)
    assert st.detect(img) == []


def test_fakes_pass_without_inner_limit(monkeypatch):
    """The two images above are caught by MIN_INNER only (otherwise this test gives no evidence)."""
    monkeypatch.setattr(st, "MIN_INNER", 0)
    assert [d.id for d in st.detect(_render(_modules(_GRID10), (1.0, 20, 30, 40), 0))] == [28]
    assert [d.id for d in st.detect(_render(_modules(_APRIL15), (1.0, 0, 30, 40), 1))] == [28]


def test_occluded_tag_still_detected():
    occ = (0.28, 0.28, 0.72, 0.72, 100)          # about 20 % of the tag, inside the black border
    dets = st.detect(_render(st.module_matrix(5), (0.75, 20, 30, 10), 0, occ=occ))
    assert [d.id for d in dets] == [5]
    assert dets[0].inner >= st.MIN_INNER
