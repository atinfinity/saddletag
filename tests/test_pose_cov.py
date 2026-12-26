"""#229: Detection.pose_cov, Tracker.pose_cov and LayoutPose.cov (synthetic; about ten seconds)."""
import importlib.util
import pathlib
import sys

import cv2
import numpy as np
import pytest

import saddletag as st
from saddletag import _cov

_B = pathlib.Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(_B))
_spec = importlib.util.spec_from_file_location("eval_pose_cov", _B / "eval_pose_cov.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)
sys.path.remove(str(_B))

K, SIZE = ev.K, ev.SIZE
I3, Z3 = np.eye(3), np.zeros(3)


def rodr(v):
    return cv2.Rodrigues(np.asarray(v, float).reshape(3, 1))[0]


def scene(px, tilt, blur=0.6, noise=2, bg=110.0, seed=0, tid=5, roll=0.4):
    """One tag of `px` px per side tilted by `tilt` degrees; returns (image, R0, t0)."""
    rng = np.random.default_rng(seed)
    R0 = rodr(np.array([np.cos(roll), np.sin(roll), 0.0]) * np.radians(tilt)) @ rodr([0, 0, 0.3])
    t0 = np.linalg.inv(K) @ np.array([300.0, 250.0, 1.0]) * (ev.L.F * SIZE / px)
    return ev.L.render([(tid, I3, Z3, SIZE)], R0, t0, blur, noise, rng, bg), R0, t0


def detect_one(*a, **k):
    img, R0, t0 = scene(*a, **k)
    d, = [d for d in st.detect(img) if d.id == k.get("tid", 5)]
    return d, R0, t0


def fake(pose_r, pose_t, tid=5, noise=0.0, seed=0):
    """A hand-built Detection (no `_meas`, no blur) whose saddles are the projection of the pose plus noise."""
    d = st.Detection()
    d.id, d.obj_modules = tid, st._SADDLES[tid].copy()
    obj = np.c_[(d.obj_modules - st.M / 2) * (SIZE / st.M), np.zeros(len(d.obj_modules))]
    p = cv2.projectPoints(obj, np.asarray(pose_r, float), np.asarray(pose_t, float), K, None)[0].reshape(-1, 2)
    d.saddles = p + np.random.default_rng(seed).normal(0, noise, p.shape)
    src = np.float32([[0, 0], [st.M, 0], [st.M, st.M], [0, st.M]])
    c = cv2.projectPoints(np.c_[(src - st.M / 2) * (SIZE / st.M), np.zeros(4)], np.asarray(pose_r, float),
                          np.asarray(pose_t, float), K, None)[0].reshape(-1, 2)
    d.corners = c
    d.H = cv2.getPerspectiveTransform(src, c.astype(np.float32)).astype(np.float64)
    d.hamming, d.blur, d.score = 0, None, 1.0
    return d


def test_shape_symmetric_positive_definite_and_units():
    d, R0, t0 = detect_one(130, 30)
    cov, amb = d.pose_cov(K, None, SIZE)
    assert cov.shape == (6, 6) and cov.dtype == np.float64 and isinstance(amb, bool)
    assert np.array_equal(cov, cov.T)
    assert np.linalg.eigvalsh(cov).min() > 0
    big, _ = d.pose_cov(K, None, SIZE * 1000)           # the same tag in mm
    assert np.allclose(big[:3, :3], cov[:3, :3], rtol=1e-6)
    assert np.allclose(big[3:, 3:], cov[3:, 3:] * 1e6, rtol=1e-6)
    assert np.allclose(big[:3, 3:], cov[:3, 3:] * 1e3, rtol=1e-6)


def test_matches_the_numerical_derivative_of_the_fit():
    """Moving every point by `delta` (px) moves the fitted pose by (J^T J)^-1 J^T delta, the rotation applied from the left."""
    r, t = np.array([0.4, -0.3, 0.2]), np.array([0.02, -0.01, 0.6])
    d = fake(r, t)
    sol0 = d.poses(K, None, SIZE)[0]
    obj = np.c_[(d.obj_modules - st.M / 2) * (SIZE / st.M), np.zeros(len(d.obj_modules))]
    J, _ = _cov._jac(obj, sol0[0], sol0[1], K, None)
    delta = np.random.default_rng(1).normal(0, 1e-3, 2 * len(obj))
    d2 = fake(r, t)
    d2.saddles = d.saddles + delta.reshape(-1, 2)
    sol1 = d2.poses(K, None, SIZE)[0]
    got = _cov._err6(sol1[0], sol1[1], rodr(sol0[0]), sol0[1])
    want = np.linalg.solve(J.T @ J, J.T @ delta)
    assert np.allclose(got, want, rtol=0.02, atol=1e-8 + 0.02 * np.abs(want).max())


def test_spread_of_repeated_noise_matches_cov_of_a_sharp_tag():
    errs, cov = [], []
    for k in range(70):
        img, R0, t0 = scene(200, 30, blur=0.6, noise=5, seed=100 + k)
        ds = [d for d in st.detect(img) if d.id == 5]
        if len(ds) != 1 or not _cov._is_measured(ds[0]):
            continue
        d = ds[0]
        c, amb = d.pose_cov(K, None, SIZE)
        s = d.poses(K, None, SIZE)[0]
        errs.append(_cov._err6(s[0], s[1], R0, t0))
        cov.append(np.diag(c))
    assert len(errs) >= 30
    ratio = np.sqrt(np.mean(np.square(errs), 0) / np.mean(cov, 0))
    assert (ratio > 0.5).all() and (ratio < 2.0).all(), ratio


def test_measured_and_dense_fit_are_told_apart():
    r, t = np.array([0.4, -0.3, 0.2]), np.array([0.02, -0.01, 0.6])
    d = fake(r, t, noise=0.02)
    assert not _cov._is_measured(d)                      # hand-built: no `_meas`
    c_h, _ = d.pose_cov(K, None, SIZE)
    d._meas = (d.obj_modules, d.saddles.copy())
    assert _cov._is_measured(d)
    c_m, _ = d.pose_cov(K, None, SIZE)
    assert not np.allclose(c_h, c_m)
    d._meas = (d.obj_modules, d.saddles + 0.01)          # `_meas` that is not the saddles
    assert not _cov._is_measured(d)
    d._meas = None
    assert not _cov._is_measured(d)
    # a hand-built Detection without the slot at all
    d2 = fake(r, t)
    assert np.isfinite(d2.pose_cov(K, None, SIZE)[0]).all()


def test_ambiguous():
    d, _, _ = detect_one(200, 0, seed=3)
    assert d.pose_cov(K, None, SIZE)[1] is False
    d, _, _ = detect_one(55, 20, seed=4)
    assert d.pose_cov(K, None, SIZE)[1] is False
    d, _, _ = detect_one(24, 20, blur=1.5, noise=5, seed=0)        # a small blurred tag: the tilt is not decided
    assert d.pose_cov(K, None, SIZE)[1] is True


def test_pose_calls_are_not_changed_and_nothing_is_modified():
    d, _, _ = detect_one(55, 40, seed=7)
    before = (d.pose(K, None, SIZE), d.poses(K, None, SIZE), d.saddles.copy(), d.H.copy(), d.corners.copy())
    d.pose_cov(K, None, SIZE)
    r, t = d.pose(K, None, SIZE)
    assert np.array_equal(r, before[0][0]) and np.array_equal(t, before[0][1])
    for a, b in zip(d.poses(K, None, SIZE), before[1]):
        assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert np.array_equal(d.saddles, before[2]) and np.array_equal(d.H, before[3]) and np.array_equal(d.corners, before[4])


def test_distortion_is_accepted():
    r, t = np.array([0.4, -0.3, 0.2]), np.array([0.02, -0.01, 0.6])
    d = fake(r, t, noise=0.02)
    dist = np.array([-0.2, 0.05, 0, 0, 0.0])
    cov, _ = d.pose_cov(K, dist, SIZE)
    assert np.linalg.eigvalsh(cov).min() > 0


# ---------------------------------------------------------------- Tracker
def frames(n, px=80, shift=0.0, seed=0):
    out = []
    for k in range(n):
        rng = np.random.default_rng(seed + k)
        R0 = rodr([0.3, 0.2, 0.1])
        t0 = np.linalg.inv(K) @ np.array([300.0 + shift * k, 250.0, 1.0]) * (ev.L.F * SIZE / px)
        out.append(ev.L.render([(5, I3, Z3, SIZE)], R0, t0, 0.8, 2, rng, 110.0))
    return out


def test_tracker_cov_equals_detection_cov_when_the_solution_is_the_same():
    same = 0
    for seed in range(3):
        trk = st.Tracker(K=K, size=SIZE)
        for img in frames(6, seed=10 * seed):
            for d in trk.update(img):
                r, t = trk.pose(d)
                c, amb = trk.pose_cov(d)
                assert c.shape == (6, 6) and np.array_equal(c, c.T) and np.linalg.eigvalsh(c).min() > 0
                if np.array_equal(r, d.pose(K, None, SIZE)[0]):
                    c0, a0 = d.pose_cov(K, None, SIZE)
                    assert np.allclose(c, c0, rtol=1e-9, atol=0) and amb == a0
                    same += 1
    assert same >= 10


def test_tracker_cov_with_rolling_shutter_on_a_moving_tag():
    trk = st.Tracker(K=K, size=SIZE, rolling_shutter=1.0)
    n = 0
    for img in frames(8, px=60, shift=6.0):
        for d in trk.update(img):
            c, amb = trk.pose_cov(d)
            assert np.array_equal(c, c.T) and np.linalg.eigvalsh(c).min() > 0 and isinstance(amb, bool)
            n += 1
    assert n >= 5


def test_tracker_cov_errors():
    img = frames(1)[0]
    trk = st.Tracker()
    d, = trk.update(img)
    with pytest.raises(ValueError):
        trk.pose_cov(d)
    trk = st.Tracker(K=K, size=SIZE)
    d, = trk.update(img)
    trk.update(img)                                       # `d` is from the update before
    with pytest.raises(ValueError):
        trk.pose_cov(d)


# ---------------------------------------------------------------- Layout
def test_layout_cov_of_one_tag_is_the_tag_cov_in_the_layout_frame():
    d, R0, t0 = detect_one(130, 25, seed=2)
    lay = st.Layout({5: (None, (0, 0, 0), SIZE)})
    p = lay.pose([d], K)
    c, amb = d.pose_cov(K, None, SIZE)
    assert np.allclose(p.cov, c) and p.ambiguous == amb
    lay2 = st.Layout({5: ([0.1, 0.2, 0.3], (0.03, -0.02, 0.01), SIZE)})
    p2 = lay2.pose([d], K)
    Rc = cv2.Rodrigues(d.pose(K, None, SIZE)[0])[0] @ lay2._tags[5][0].T
    assert np.allclose(p2.cov, _cov.to_layout_frame(c, Rc, lay2._tags[5][1]))
    # the shift of the layout origin is the shift of the tag plus the lever of the rotation error
    assert np.linalg.eigvalsh(p2.cov).min() > 0


def test_layout_cov_of_several_tags():
    lay = st.Layout.grid([[0, 1], [2, 3]], 0.04, 0.25)
    R0, t0 = rodr([0.3, -0.2, 0.1]), np.array([0.01, 0.0, 0.5])
    tags = [(i,) + lay._tags[i][:2] + (0.04,) for i in lay.ids]
    img = ev.L.render(tags, R0, t0, 0.8, 2, np.random.default_rng(5), 110.0)
    dets = st.detect(img)
    p = lay.pose(dets, K)
    assert len(p.ids) >= 3
    assert p.cov.shape == (6, 6) and np.array_equal(p.cov, p.cov.T) and np.linalg.eigvalsh(p.cov).min() > 0
    assert p.ambiguous is False
    # several tags know the pose better than one of them does
    one = lay.pose([d for d in dets if d.id == p.ids[0]], K)
    assert np.trace(p.cov[:3, :3]) < np.trace(one.cov[:3, :3])


# ---------------------------------------------------------------- the scale of the sigmas
def test_sigmas_follow_blur_and_size():
    r, t = np.array([0.1, -0.1, 0.0]), np.array([0.0, 0.0, 0.5])
    d = fake(r, t)
    a = _cov._sigmas(d, 0.0, 30)
    d.blur = (2.0, 0.0, 0.0)
    b = _cov._sigmas(d, 0.0, 30)
    assert all(y > x for x, y in zip(a, b))
    d._weak = True
    c = _cov._sigmas(d, 0.0, 30)
    assert all(y > x for x, y in zip(b, c))
