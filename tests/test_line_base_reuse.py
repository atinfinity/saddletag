"""_Model.set_line_base: 線のブレを 1 回だけ作って使い回した _model(s) は、毎回作り直した値と近い。"""
import cv2
import numpy as np
import pytest
import sys
from pathlib import Path

import saddletag as st
from saddletag import render as rd

sys.path.insert(0, str(Path(__file__).parent))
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


def _rebuilt(m, s, L=None, theta=None):
    lb, m._lbase = m._lbase, None
    try:
        return m._model(s, L, theta)
    finally:
        m._lbase = lb


def test_theta_only_difference_rebuilds():
    m, _ = _model()
    m.L, m.theta = 12.0, 0.5
    m.set_line_base(1.2)
    assert np.array_equal(m._model(1.5, None, 0.9), _rebuilt(m, 1.5, None, 0.9))


def test_short_line_has_no_base():
    m, _ = _model()
    m.L, m.theta = 0.4, 0.5
    m.set_line_base(1.2)
    assert m._lbase is None


def test_base_is_read_only():
    m, _ = _model()
    m.L, m.theta = 12.0, 0.5
    m.set_line_base(1.2)
    assert not m._lbase[3].flags.writeable


def _frame():
    from test_strong_motion_blur import _blurred
    return _blurred(5, 0, 0, 0, 20, L=12.0)


def test_failed_second_round_falls_back_to_fine_first_round(monkeypatch):
    """P1 の粗い 1 回目の後で 2 回目の align が失敗しても、元の大きさでの 1 回目の結果に戻る。"""
    img, _ = _frame()
    ref = st.detect(img)
    assert [d.id for d in ref] == [5] and ref[0].blur[1] > 0.5
    calls = {"n": 0, "fine": 0}
    real_align, real_fine = st._Model.align, st._dense_fine_first

    def align(self, s, dof=8):
        calls["n"] += 1
        return None if calls["n"] == 2 else real_align(self, s, dof)

    def fine(*a):
        calls["fine"] += 1
        return real_fine(*a)

    monkeypatch.setattr(st._Model, "align", align)
    monkeypatch.setattr(st, "_dense_fine_first", fine)
    out = st.detect(img)
    assert calls["fine"] == 1
    assert [d.id for d in out] == [5]
    assert np.abs(out[0].corners - ref[0].corners).max() < 0.3
