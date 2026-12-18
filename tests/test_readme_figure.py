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
