"""_Model.set_line_base: 線のブレを 1 回だけ作って使い回した _model(s) は、毎回作り直した値と近い。"""
import cv2
import numpy as np
import pytest

import saddletag as st
from saddletag import render as rd

W, H, F = 1280, 720, 920.0
K = np.array([[F, 0, W / 2 - 0.5], [0, F, H / 2 - 0.5], [0, 0, 1]])


def _model(clipped=False):
    rng = np.random.default_rng(1)
    R, t = rd.pose_from(0.75, 20, 40, 10)
    img, _ = rd.render(st.module_matrix(5), 0.1, K, R, t, np.full((H, W), 128, np.uint8), rng, noise=0)
    if clipped:
        img = cv2.convertScaleAbs(img, alpha=1.8, beta=40)
    d = st.detect(img)
    assert d
    c = d[0].corners.reshape(4, 2)
    mpx = float(np.linalg.norm(c[1] - c[0])) / 6.0
    Hh = cv2.getPerspectiveTransform(st._SRC_SQ.astype(np.float32), c.astype(np.float32))
    m = st._Model(img, 5, Hh.astype(np.float64), mpx, 1.0)
    assert m.ok
    return m, mpx


@pytest.mark.parametrize("clipped", [False, True])
@pytest.mark.parametrize("L,theta", [(4.0, 0.0), (12.0, 0.7), (12.0, 2.4)])
@pytest.mark.parametrize("factor", [1.0, 1.1, 1.25])
def test_reuse_matches_rebuild(L, theta, factor, clipped):
    m, _ = _model(clipped)
    m.L, m.theta = L, theta
    sb = 1.2
    ref = m._model(sb * factor).copy()
    m.set_line_base(sb)
    assert m._lbase is not None
    out = m._model(sb * factor)
    assert np.abs(out - ref).max() < 3.0                  # 0..255 scale
    assert np.abs(out - ref).mean() < (1.0 if clipped else 0.3)   # clipped: the gain/offset fit shifts a little


def test_reuse_not_used_for_other_line_or_finer_sigma():
    m, _ = _model()
    m.L, m.theta = 12.0, 0.5
    m.set_line_base(1.2)
    base = m._lbase[3]
    assert m._model(1.2) is base                           # s == sb: the base itself
    assert np.array_equal(m._model(1.0), _rebuilt(m, 1.0))   # finer than the base: rebuilt
    assert np.array_equal(m._model(1.5, 8.0), _rebuilt(m, 1.5, 8.0))   # other L: rebuilt


def _rebuilt(m, s, L=None):
    lb, m._lbase = m._lbase, None
    try:
        return m._model(s, L)
    finally:
        m._lbase = lb
