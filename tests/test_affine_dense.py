"""#182: 小さいタグで合わせ込みの当てはまりが悪いとき、アフィン（6 自由度）でもう一度合わせる。
崩れた模様（ビットレート不足の H.264）は 8 自由度の射影成分に過適合して四隅が数 px ずれる。
使う条件（小さい、出発点がほぼアフィン、fit が低い）以外では結果が変わらない。"""
import cv2
import numpy as np
import pytest

import saddletag as st
from saddletag import render as rd

W, H = 1280, 720
SQUARE = np.float64([[[0, 0], [st.M, 0], [st.M, st.M], [0, st.M]]])


def _frame(seed, side=32.0, tilt=5.0, blur=1.6, f=920.0):
    rng = np.random.default_rng(seed)
    cv2.setRNGSeed(seed)
    tid = int(rng.integers(len(st.CODES)))
    K = np.array([[f, 0, W / 2 - 0.5], [0, f, H / 2 - 0.5], [0, 0, 1]])
    R, t = rd.pose_from(f * 0.1 / side, tilt, rng.uniform(0, 360), rng.uniform(0, 360))
    img, Hc = rd.render(st.module_matrix(tid), 0.1, K, R, t, np.full((H, W), 128, np.uint8), rng, blur=blur, noise=2.0)
    return tid, img, cv2.perspectiveTransform(SQUARE, Hc)[0]


def _spy(monkeypatch):
    calls = []
    real = st._dense_fit

    def fit(gray, d, H, mpx, dof=8):
        out = real(gray, d, H, mpx, dof)
        calls.append(dof)
        return out

    monkeypatch.setattr(st, "_dense_fit", fit)
    return calls


def _detect(img, tid, below):
    old = st.AFFINE_FIT_BELOW
    st.AFFINE_FIT_BELOW = below
    try:
        ds = [d for d in st.detect(img) if d.id == tid]
    finally:
        st.AFFINE_FIT_BELOW = old
    assert len(ds) == 1
    return ds[0]


def _err(d, truth):
    return float(np.linalg.norm(d.corners - truth, axis=1).max())


def test_ic_align_six_dof_stays_affine_and_default_is_projective():
    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur(rng.integers(0, 255, (60, 60)).astype(np.float32), (0, 0), 2.0)
    mask = np.ones((60, 60), bool)
    mask[:6] = mask[-6:] = False
    mask[:, :6] = mask[:, -6:] = False
    A = np.array([[1.03, 0.02, 0.8], [-0.01, 0.98, -0.6], [0, 0, 1.0]])
    real = cv2.warpPerspective(base, np.linalg.inv(A), (60, 60), flags=cv2.INTER_LINEAR)
    A = np.linalg.inv(A)                           # real(P x) ~ base(x)
    P = st._ic_align(base, real, mask, dof=6)
    assert P[2, 0] == 0 and P[2, 1] == 0
    assert np.abs(P - A).max() < 0.1
    P8 = st._ic_align(base, real, mask)
    assert np.abs(P8 - A).max() < 0.1          # default: all eight, as before
    assert P8[2, 0] != 0 or P8[2, 1] != 0


def test_flatten_returns_the_affine_part_and_how_far_the_pose_is_from_it():
    obj = np.float64([[x, y] for x in range(0, 12, 2) for y in range(0, 12, 2)])
    A = np.array([[5.0, 1.0, 100.0], [-1.0, 5.0, 50.0], [0, 0, 1]])
    Hf, off = st._flatten(A, obj)
    assert np.allclose(Hf, A) and off < 1e-9
    P = A.copy()
    P[2, :2] = [0.004, -0.003]
    Hf, off = st._flatten(P, obj)
    assert Hf[2].tolist() == [0, 0, 1] and off > 0.3


def test_small_poorly_fitted_tag_gets_a_second_affine_pass(monkeypatch):
    tid, img, truth = _frame(1)
    base = _detect(img, tid, 0.0)
    calls = _spy(monkeypatch)
    d = _detect(img, tid, 1.01)                  # force: the fit of the synthetic tag is too good for the gate
    assert calls == [8, 6]
    assert _err(d, truth) < 0.3
    assert d.fit >= base.fit - 1e-9 and d.score >= base.score - 1e-9      # the checks after it see the better of the two


@pytest.mark.parametrize("kw", [
    dict(side=60.0, blur=0.8),                   # large: the affine approximation is not good enough
    dict(tilt=60.0, f=120.0, blur=0.8),          # strong perspective (a very wide view): the start is visibly projective
])
def test_no_affine_pass_where_it_does_not_apply(monkeypatch, kw):
    tid, img, _ = _frame(2, **kw)
    ref = _detect(img, tid, 0.0)
    calls = _spy(monkeypatch)
    d = _detect(img, tid, 1.01)
    assert 6 not in calls
    assert np.array_equal(d.corners, ref.corners) and d.fit == ref.fit and d.score == ref.score


def test_good_fit_is_left_alone_by_default(monkeypatch):
    tid, img, _ = _frame(3)
    calls = _spy(monkeypatch)
    d = _detect(img, tid, st.AFFINE_FIT_BELOW)
    assert d.fit >= st.AFFINE_FIT_BELOW and calls == [8]

