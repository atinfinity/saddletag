import importlib.util
from pathlib import Path

import cv2
import numpy as np


def test_readme_figure_script(tmp_path):
    path = Path(__file__).resolve().parents[1] / "scripts" / "make_readme_figure.py"
    spec = importlib.util.spec_from_file_location("make_readme_figure", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "fig.png"
    _, ids = mod.main(out)
    assert ids == {0, 7, 21}
    img = cv2.imread(str(out))
    assert img.shape == (720, 1280, 3)


def _load():
    path = Path(__file__).resolve().parents[1] / "scripts" / "make_readme_figure.py"
    spec = importlib.util.spec_from_file_location("make_readme_figure", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _detections(mod):
    import saddletag as st
    return {d.id: d for d in st.detect(mod.scene())}


def test_normal_points_to_camera():
    mod = _load()
    for tid, d in _detections(mod).items():
        rvec, tvec = d.pose(mod.K, np.zeros(5), size=mod.SIZE)
        R = cv2.Rodrigues(rvec)[0]
        depth_origin = tvec.reshape(3)[2]
        depth_tip = (R @ [0, 0, -mod.SIZE / 2] + tvec.reshape(3))[2]
        assert depth_tip < depth_origin, tid


def test_id0_normal_toward_lower_left():
    mod = _load()
    d = _detections(mod)[0]
    rvec, tvec = d.pose(mod.K, np.zeros(5), size=mod.SIZE)
    o, _, _, n = mod.pose_axes_px(mod.K, rvec, tvec, mod.SIZE)
    assert n[0] < o[0] and n[1] > o[1]


def test_axes_colours_drawn():
    mod = _load()
    img = np.zeros((720, 1280, 3), np.uint8)
    for d in _detections(mod).values():
        mod.draw_pose(img, d, mod.K, mod.SIZE)
    for col in (mod.VERMILLION, mod.YELLOW, mod.SKY):
        assert (img == col).all(axis=2).sum() > 20


def test_label_skipped_below_min_length():
    mod = _load()
    o = np.array([100.0, 100.0])
    for length, drawn in ((mod.MIN_LABEL_PX - 0.1, False), (mod.MIN_LABEL_PX, True)):
        img = np.zeros((200, 200, 3), np.uint8)
        mod._axis_label(img, "x", o + [length, 0], o)
        assert bool(img.any()) == drawn, length


def test_pose_axes_match_ground_truth():
    from saddletag import render as rd
    mod = _load()
    for tid, dist, tilt, azim, roll, (px, py), _ in mod.TAGS:
        off = ((px - mod.K[0, 2]) * dist / mod.F, (py - mod.K[1, 2]) * dist / mod.F)
        R, t = rd.pose_from(dist, tilt, azim, roll, offset=off)
        L = mod.SIZE / 2
        truth = cv2.projectPoints(np.array([[0, 0, 0], [L, 0, 0], [0, L, 0], [0, 0, -L]], float),
                                  cv2.Rodrigues(R)[0], t, mod.K, np.zeros(5))[0].reshape(4, 2)
        d = _detections(mod)[tid]
        rvec, tvec = d.pose(mod.K, np.zeros(5), size=mod.SIZE)
        est = mod.pose_axes_px(mod.K, rvec, tvec, mod.SIZE)
        for k in (1, 2, 3):
            a, b = truth[k] - truth[0], est[k] - est[0]
            cos = a @ b / np.linalg.norm(a) / np.linalg.norm(b)
            assert cos > np.cos(np.deg2rad(5)), (tid, k)
