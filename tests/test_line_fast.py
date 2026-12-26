"""#230: 直線ブレの処理を速くする書き換え。ブレの表と一致度は元の式と一致し、曲がり測定の早い諦めは、最初の合わせの残差の下限で決める。"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

import saddletag as st
from saddletag import _curved as cu

sys.path.insert(0, str(Path(__file__).parent))
from test_curved_sheet import _err, _scene, _tag  # noqa: E402
from test_line_base_reuse import _model  # noqa: E402


def _reference_taps(length, theta, presmooth):
    """The taps as they were summed before the rewrite (numpy over all the samples, corner by corner)."""
    if length <= 7.0:
        m = 4 * int(np.ceil(length)) + 1
    else:
        m = int(np.ceil(length / float(np.clip(2.0 * presmooth, 1.0, 4.0)))) + 1
    o = (np.arange(m) + 0.5) / m * length - length / 2.0
    x, y = o * np.cos(theta), o * np.sin(theta)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    taps = {}
    for ox, oy, wgt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        for a, b, c in zip((y0 + oy).tolist(), (x0 + ox).tolist(), wgt.tolist()):
            if c > 1e-9:
                taps[(a, b)] = taps.get((a, b), 0.0) + c
    total = sum(taps.values())
    return {k: c / total for k, c in taps.items()}


@pytest.mark.parametrize("length", [1.5, 4.0, 7.0, 7.5, 12.0, 24.0, 31.7])
@pytest.mark.parametrize("theta", [0.0, 0.4, np.pi / 4, 1.57, 2.4, 3.1])
@pytest.mark.parametrize("presmooth", [0.5, 2.0])
def test_line_kernel_taps_match_the_vectorised_sum(length, theta, presmooth):
    st._line_kernel.cache_clear()
    got = {(a, b): c for a, b, c in st._line_kernel(length, theta, presmooth)[2]}
    ref = _reference_taps(length, theta, presmooth)
    assert list(got) == list(ref)                    # the order too: the float32 sum over the taps depends on it
    assert all(abs(got[k] - ref[k]) < 1e-12 for k in ref)


@pytest.mark.parametrize("clipped", [False, True])
def test_score_matches_the_masked_std_formula(clipped):
    m, _ = _model(clipped)
    for L, theta, s in ((0.0, 0.0, 1.0), (8.0, 0.7, 1.2), (14.0, 2.4, 1.6)):
        v = m._model(s, L, theta)
        _, sd = cv2.meanStdDev(v, mask=m.mask)
        ref = float((v.ravel() @ m.r0) / (m.rn * float(sd[0, 0]) * np.sqrt(m.n) + 1e-6))
        assert m.score(s, L, theta) == pytest.approx(ref, rel=1e-4)
    assert m.n == int(m.mask.astype(bool).sum())


@pytest.mark.parametrize("amp", [0.3, 0.6, 1.0, 3.0])
def test_score_of_a_nearly_flat_model_matches_the_masked_std_formula(monkeypatch, amp):
    m, _ = _model(False)
    v = (240 + amp * np.random.default_rng(3).standard_normal(m.sharpf.shape)).astype(np.float32)
    monkeypatch.setattr(m, "_model", lambda *a: v)
    sd = float(cv2.meanStdDev(v, mask=m.mask)[1][0, 0])
    ref = 0.0 if sd < st.MODEL_MIN_STD else float((v.ravel() @ m.r0) / (m.rn * sd * np.sqrt(m.n) + 1e-6))
    assert (ref == 0.0) == (amp < 0.5)
    assert m.score(1.0) == pytest.approx(ref, rel=1e-4, abs=1e-9)


@pytest.fixture(scope="module")
def sheet():
    img, tid, geo, _ = _scene(96, 0, "cyl-0.8@0", 0)
    d = _tag(st.detect(img), tid, geo, 96)
    assert _err(d, geo) < 0.3
    return img, d, geo


def _corners_counting(monkeypatch, img, d):
    calls = []
    real = cu._strip_offsets
    monkeypatch.setattr(cu, "_strip_offsets", lambda *a, **k: calls.append(1) or real(*a, **k))
    return cu.corners(img, d.H, d._meas[0], d._meas[1]), len(calls)


@pytest.mark.parametrize("theta", [0.3, 1.2, 2.2])
def test_blurred_tag_gives_up_at_the_first_edge_measurement(monkeypatch, sheet, theta):
    img, d, _ = sheet
    c, n = _corners_counting(monkeypatch, st._line_blur(img, 24.0, theta), d)
    assert c is None and n == 1


@pytest.mark.parametrize("theta", [0.3, 1.2, 2.2])
def test_bent_sheet_under_a_line_blur_keeps_its_corners(monkeypatch, sheet, theta):
    img, d, geo = sheet
    c, n = _corners_counting(monkeypatch, st._line_blur(img, 8.0, theta), d)
    assert c is not None and n > 1
    assert np.abs(c - geo["gt"]).max() < 0.5 < np.abs(np.asarray(d._plane) - geo["gt"]).max()


def test_early_give_up_is_a_lower_bound_of_the_edge_fit():
    """What no quartic displacement explains of the offsets is a lower bound of the residual of the cubic and the quartic fit
    (also with some places not seen)."""
    rng = np.random.default_rng(5)
    for i in range(60):
        s = 10 ** rng.uniform(-3, 0)
        eo = cu._NE[4] @ rng.normal(0, .02, cu._NE[4].shape[1]) + rng.normal(0, s, len(cu._NE[4]))
        ok = np.ones(len(eo), bool) if i % 2 else rng.random(len(eo)) > 0.15
        Q = cu._NQ4 if ok.all() else np.linalg.qr(cu._NQ4[ok])[0]
        low = np.sqrt(np.mean((eo[ok] - Q @ (Q.T @ eo[ok])) ** 2))
        for deg in (3, 4):
            assert cu._fit(deg, eo, ok)[1] >= low * (1 - 1e-9)
