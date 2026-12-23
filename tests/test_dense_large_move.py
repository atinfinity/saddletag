"""強いブレでは、模様全体の合わせ込みがサドル点の読みから大きく動いても採る(#178)。"""
import cv2
import numpy as np
import pytest

import saddletag as st
from saddletag import render as rd

W, H = 1280, 720
K = np.array([[920.0, 0, W / 2 - 0.5], [0, 920.0, H / 2 - 0.5], [0, 0, 1]])
SQUARE = np.float64([[[0, 0], [st.M, 0], [st.M, st.M], [0, st.M]]])


def _blurred(tid, z, tilt, azim, roll, length, angle, seed=0):
    """直線ブレ(px)を掛けた合成画像と、モジュール → 画素の真のホモグラフィ。"""
    rng = np.random.default_rng(seed)
    cv2.setRNGSeed(seed)
    R, t = rd.pose_from(z, tilt, azim, roll)
    img, Hc = rd.render(st.module_matrix(tid), 0.1, K, R, t, np.full((H, W), 128, np.uint8), rng, noise=0)
    n = int(np.ceil(length)) | 1
    ker = np.zeros((n + 2, n + 2), np.float32)
    c, d = (n + 1) / 2.0, np.array([np.cos(angle), np.sin(angle)]) * length / 2
    cv2.line(ker, tuple(np.round((c - d) * 16).astype(int)), tuple(np.round((c + d) * 16).astype(int)),
             1.0, 1, cv2.LINE_AA, 4)
    img = cv2.filter2D(img, -1, ker / ker.sum())
    noise = np.empty(img.shape, np.int16)
    cv2.randn(noise, 0, 2.0)
    return cv2.add(img, noise, dtype=cv2.CV_8U), Hc


def _corners(Hm):
    return cv2.perspectiveTransform(SQUARE, np.asarray(Hm, float))[0]


def _rms(a, b):
    return float(np.sqrt(((a - b) ** 2).sum(1).mean()))


def _steep(seed):
    rng = np.random.default_rng(seed)
    tid = int(rng.integers(len(st.CODES)))
    img, Hc = _blurred(tid, 0.6, 66, rng.uniform(0, 360), rng.uniform(0, 360), 12, rng.uniform(0, np.pi), seed)
    return tid, img, Hc


@pytest.mark.parametrize("seed", [42, 82, 244])
def test_steep_blurred_corners_follow_the_dense_fit(seed):
    """傾き 66°・12 px のブレ。#178 の前は、正しい合わせ込みを捨てて四隅が 16 px 以上ずれた。
    シードは、±2 のノイズを足した 200 枚でも結果が変わらないものを選んだ(境目の画像は OpenCV の版や OS で結果が変わる)。"""
    tid, img, Hc = _steep(seed)
    dets = st.detect(img)
    assert [d.id for d in dets] == [tid]
    assert _rms(dets[0].corners, _corners(Hc)) < 3.0


def _moved(Hm, modules, mpx):
    """1 つの隅を、対角線の外向きに modules モジュールだけずらしたホモグラフィ。"""
    c = _corners(Hm)
    out = c.copy()
    out[1] += (c[1] - c[3]) / np.linalg.norm(c[1] - c[3]) * modules * mpx
    return cv2.getPerspectiveTransform(SQUARE[0].astype(np.float32), out.astype(np.float32))


def _candidate(tid, Hm):
    d = st.Detection()
    d.id, d.H, d.hamming = tid, Hm, 0
    d.obj_modules = st._SADDLES[tid]
    d.blur = d.score = d.iso = d.fit = None
    return d


def _run_refine(monkeypatch, img, tid, start, saddle_fit):
    """start の H から _refine を通す。saddle_fit は _saddle_fit の代わりに返す H(None なら呼ばれてはいけない)。"""
    def fake(gray, obj, Hm):
        assert saddle_fit is not None, "合わせ込みの結果を捨ててサドル点に戻った"
        return saddle_fit, cv2.perspectiveTransform(obj, saddle_fit).astype(np.float32), np.ones(len(obj), bool)
    monkeypatch.setattr(st, "_saddle_fit", fake)
    d = _candidate(tid, start)
    st._refine(img, d)
    return d


def _assert_dense_result(d, tid, Hc, moved):
    assert _rms(_corners(moved), _corners(Hc)) > 1.0 and d.fit is not None
    assert _rms(_corners(d.H), _corners(Hc)) < 1.0
    # 四隅とサドル点は同じ合わせ込みの写像(サドル点は 1 つも落とさない)
    assert len(d.saddles) == len(d.obj_modules) == len(st._SADDLES[tid])
    np.testing.assert_allclose(d.saddles, cv2.perspectiveTransform(d.obj_modules.reshape(-1, 1, 2), d.H).reshape(-1, 2))


@pytest.mark.parametrize("modules", [3.0, 4.0])
def test_dense_fit_is_kept_however_far_the_saddles_were(monkeypatch, modules):
    tid = 5
    img, Hc = _blurred(tid, 0.8, 30, 40, 20, 12, 0.6)
    moved = _moved(Hc, modules, st._geom(Hc)[1])
    d = _run_refine(monkeypatch, img, tid, Hc, moved)
    _assert_dense_result(d, tid, Hc, moved)


def test_small_tag_dense_fit_is_kept_however_far_the_quad_was(monkeypatch):
    """1 モジュールが 3 px 未満のタグは、サドル点を読まずに四角形から合わせ込む。"""
    tid = 5
    img, Hc = _blurred(tid, 3.3, 10, 40, 20, 3, 0.6)
    mpx = st._geom(Hc)[1]
    moved = _moved(Hc, 4.0, mpx)
    assert st._geom(moved)[1] < st.SKIP_SADDLE_MPX and mpx > 2.0
    d = _run_refine(monkeypatch, img, tid, moved, None)
    _assert_dense_result(d, tid, Hc, moved)


def test_poor_dense_fit_still_falls_back_to_the_saddles(monkeypatch):
    """相関が DENSE_MIN_FIT に届かない合わせ込みは、これまでどおり使わない。"""
    tid = 5
    img, Hc = _blurred(tid, 0.8, 30, 40, 20, 12, 0.6)
    monkeypatch.setattr(st, "DENSE_MIN_FIT", 1.01)
    moved = _moved(Hc, 1.5, st._geom(Hc)[1])
    d = _run_refine(monkeypatch, img, tid, Hc, moved)
    assert d.fit is None
    np.testing.assert_allclose(d.H, moved)
