"""#118: the traced detect of benchmarks/eval_funnel.py gives the same result as the real detect, and the stage labels
are what the definitions say (small synthetic images only)."""
import importlib.util
import inspect
import pathlib

import cv2
import numpy as np
import pytest

import saddletag as st
from saddletag import render as rd

_spec = importlib.util.spec_from_file_location(
    "eval_funnel", pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "eval_funnel.py")
ef = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ef)

K = np.array([[600.0, 0, 319.5], [0, 600.0, 239.5], [0, 0, 1]])
TID = 5


def _scene(occ=None, tilt=20, bg=None, size=0.1, dist=0.5):
    bg = np.full((480, 640), 120, np.uint8) if bg is None else bg
    cv2.setRNGSeed(0)       # the noise of render() comes from OpenCV's global generator
    R, t = rd.pose_from(dist, tilt, 30, 10)
    img, Hc = rd.render(st.module_matrix(TID), size, K, R, t, bg, np.random.default_rng(0), occ=occ)
    return img, ef.corners_of(Hc), R, t


def test_traced_equals_real():
    """run_one asserts that IDs and corners are identical to detect(); also with the options that change the path."""
    rng = np.random.default_rng(3)
    clutter = rd.background(640, 480, rng)
    for tilt, bg, occ in ((0, None, None), (50, clutter, None), (30, clutter, [0.3, -0.02, 0.8, 0.12, 235])):
        img, gt, _, _ = _scene(occ=occ, tilt=tilt, bg=bg)
        for kw in ({}, dict(small_tags="off"), dict(occluded=True), dict(tilted=True), dict(small_tags="thorough")):
            ef.run_one(img, TID, gt, kw)


def test_every_probe_is_placed_once():
    ef.traced_detect()
    src = inspect.getsource(st.detect)
    for old, _ in ef._REPLACE:
        assert src.count(old) == 1


def test_blank_image_is_no_blob():
    _, gt, _, _ = _scene()
    r = ef.run_one(np.full((480, 640), 120, np.uint8), TID, gt, {})
    assert (r["hit"], r["lab"]) == (0, "A0")


def test_front_view_is_accepted_at_first_pass():
    img, gt, _, _ = _scene(tilt=0)
    r = ef.run_one(img, TID, gt, {})
    assert (r["hit"], r["lab"], r["first"], r["blur"], r["resc"]) == (1, "D", 1, 0, 0)
    assert r["err"] < ef.A_TOL


def test_true_quad_reaches_decoding_and_hidden_frame_stops_at_c1():
    img, gt, _, _ = _scene()
    assert ef.run_one(img, TID, gt, {}, upper=True)["lab"] == "D"
    # the black frame hidden along most of one edge: the real outline shrinks (the quad is off, A3), but with the true
    # quad the frame check is what fails (without the rescue of #215, which reads it under some noise)
    hidden, gt, _, _ = _scene(occ=[0.3, -0.02, 0.8, 0.12, 235])
    assert ef.run_one(hidden, TID, gt, dict(occluded=False))["lab"] == "A3"
    up = ef.run_one(hidden, TID, gt, dict(occluded=False), upper=True)
    assert (up["hit"], up["lab"]) == (0, "C1")


def test_occluded_rescue_is_flagged():
    img, gt, _, _ = _scene(occ=[0.0, -0.02, 0.2, 0.12, 235])
    r = ef.run_one(img, TID, gt, dict(occluded=True))
    assert r["hit"] == 1
    if r["resc"]:                       # the rebuilt frame is a rescue, not a first-pass accept
        assert r["lab"] == "D"


def test_wrong_id_is_b3():
    img, gt, _, _ = _scene(tilt=0)
    r = ef.run_one(img, TID + 1, gt, {})        # asked for another ID than the one drawn
    assert (r["hit"], r["lab"]) == (0, "B3")


def test_quad_error_in_modules():
    ef.set_truth(ef.SQUARE * 5 + [100, 80], TID)
    q = (ef.SQUARE * 5 + [100, 80]).astype(np.float32)
    assert ef.quad_error(q) < 1e-6
    assert ef.quad_error(np.roll(q, 1, 0)) < 1e-6          # another start corner is the same quad
    assert ef.quad_error(q + 2.5) == pytest.approx(np.hypot(0.5, 0.5), abs=1e-3)      # 2.5 px = 0.5 module


def test_view_tilt():
    assert ef.view_tilt(np.eye(3), [0, 0, 1]) == pytest.approx(0)
    assert ef.view_tilt(np.eye(3), [1, 0, 1]) == pytest.approx(45)           # tag centre off axis, tag facing the axis
    R, _ = cv2.Rodrigues(np.array([0, np.deg2rad(60), 0.0]))
    assert ef.view_tilt(R, [0, 0, 1]) == pytest.approx(60)
    # the tilt seen from the tag centre, from the pose and from the four corners (IPPE), agree
    _, gt, R, t = _scene(tilt=40)
    assert ef.view_tilt_from_corners(gt, K) == pytest.approx(ef.view_tilt(R, t), abs=0.5)


def test_mod_px():
    assert ef.mod_px(ef.SQUARE * 4) == pytest.approx(4.0)


def test_judge_rules():
    assert ef.judge({}, 0, 1.0, 1.0).startswith("落ちなし")
    assert ef.judge({"A0": 20, "A2": 10}, 30, 0.7, 0.95).startswith("候補が出ない")
    assert ef.judge({"A2": 30}, 30, 0.7, 0.75).startswith("読めない")          # U is close: a perfect quad would not help
    assert ef.judge({"C1": 20, "A2": 10}, 30, 0.7, 0.95) == "読めない(検査寄り)"
    assert ef.judge({"B2": 20, "A2": 10}, 30, 0.7, 0.95) == "読めない(符号寄り)"
    assert ef.judge({"A2": 15, "C1": 10, "B1": 5}, 30, 0.7, 0.9) == "混在"
    assert ef.judge({"A2": 3}, 3, 0.9, 1.0).startswith("判定しない")
    assert ef.judge({"A2": 30}, 30, 0.7, 0.7, approx=True) == "保留(U が近似)"


def test_tables_have_no_pipe_in_cells():
    rows = [dict(id=1, spec=None, view=70.0, mod=2.0, i=0,
                 d=dict(hit=0, lab="A2", err=None, first=0, blur=0, resc=0), r={},
                 u=dict(hit=1, lab="D", err=0.0, first=1, blur=0, resc=0))]
    data = {"conds": {"x": dict(weak="高解像度の傾き", label="紙 1.0 m 70°", n=1, kw={}, remedies=[], rows=rows)}}
    blocks, cur = [], []
    for ln in ef.tables(data).splitlines() + [""]:
        if ln.startswith("|"):
            cur.append(ln)
        elif cur:
            blocks.append(cur)
            cur = []
    assert len(blocks) == 3
    for b in blocks:
        assert len({ln.count("|") for ln in b}) == 1          # every row has the header's column count
