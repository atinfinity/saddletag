"""#229: Detection.pose_cov, Tracker.pose_cov and LayoutPose.cov (synthetic; about ten seconds)."""
import copy
import importlib.util
import pathlib
import pickle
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


@pytest.mark.parametrize("seed,i", [(777, 2864), (9920003, 2832), (778, 311)])
def test_swapped_tilt_inside_a_wide_covariance_is_still_flagged(seed, i):
    """#257: small blurred tags whose covariance is so wide that it contains the other solution (20-36 degrees away) returned
    the wrong tilt without a flag. These scenes are from the tuning seeds of eval_pose_cov (single, 20-24 px, blur 1.5)."""
    cv2.setRNGSeed((seed * 100003 + i) % 2147483647)
    img, tid, R0, t0, row = ev.single_scene(seed, i, "single")
    d, = [d for d in st.detect(img) if d.id == tid]
    sols = d.poses(K, None, SIZE)
    rot = [np.degrees(np.linalg.norm(ev.err6(s[0], s[1], R0, t0)[:3])) for s in sols]
    assert len(sols) == 2 and rot[0] > 5 > rot[1]                # the first solution has the wrong tilt
    cov, amb = d.pose_cov(K, None, SIZE)
    e = _cov._err6(sols[1][0], sols[1][1], _cov._rot(sols[0][0]), sols[0][1])
    assert e @ np.linalg.solve(cov, e) < _cov.CHI2_95            # inside the 95% range, so the old test did not flag it
    assert amb is True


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


def _stretch_ratio(d, q):
    """(stretch sigma) / (stretch sigma without the step) of a dense fit whose blur makes s / m = `q`."""
    m = float(_cov._geom(d.H)[1])
    d.blur = (q * m, 0.0, 0.0)
    assert q * m >= _cov.BLUR_MIN
    ss = _cov._sigmas(d, 0.0, 30)[2]
    return ss / (_cov.STRETCH_COEF * (q * m) ** _cov.STRETCH_S / m ** _cov.STRETCH_M)


def test_stretch_step_ends_and_continuity():
    d = fake(np.array([0.1, -0.1, 0.0]), np.array([0.0, 0.0, 0.3]))
    lo, q0, q1 = _cov.STEP_LO, _cov.STEP_Q0, _cov.STEP_Q1
    assert _stretch_ratio(d, q0 * 0.5) == pytest.approx(lo)          # small q: lo times
    assert _stretch_ratio(d, q0) == pytest.approx(lo)
    assert _stretch_ratio(d, q1) == pytest.approx(1.0)               # large q: unchanged
    assert _stretch_ratio(d, q1 * 2) == pytest.approx(1.0)
    mid = _stretch_ratio(d, (q0 + q1) / 2)
    assert mid == pytest.approx((1 + lo) / 2) and lo < mid < 1
    qs = np.linspace(q0 - 0.05, q1 + 0.05, 400)
    f = np.array([_cov.stretch_step(q) for q in qs])
    assert np.all(np.diff(f) >= -1e-12) and np.abs(np.diff(f)).max() < 0.01      # monotone, no jump at the edges


def test_stretch_step_only_for_dense_fit_with_blur():
    d = fake(np.array([0.1, -0.1, 0.0]), np.array([0.0, 0.0, 0.3]))
    m = float(_cov._geom(d.H)[1])
    # a large q (blur 3 modules): unchanged
    d.blur = (3.0 * m, 0.0, 0.0)
    ss_big = _cov._sigmas(d, 0.0, 30)[2]
    assert ss_big == pytest.approx(_cov.STRETCH_COEF * (3.0 * m) ** _cov.STRETCH_S / m ** _cov.STRETCH_M)
    # no blur (the 0.6 default): unchanged
    d.blur = None
    s = _cov.BLUR_NONE
    assert _cov._sigmas(d, 0.0, 30)[2] == pytest.approx(_cov.STRETCH_COEF * s ** _cov.STRETCH_S / m ** _cov.STRETCH_M)
    # a weak fit: unchanged (6.5 / 2.5 times the common errors only)
    d.blur = (0.4 * m, 0.0, 0.0)
    d._weak = True
    assert _cov._sigmas(d, 0.0, 30)[2] == pytest.approx(
        _cov.WEAK_COMMON * _cov.STRETCH_COEF * (0.4 * m) ** _cov.STRETCH_S / m ** _cov.STRETCH_M)
    # a straight-blur fit (blur length from `STEP_LINE`): unchanged; a shorter one: stepped
    d.blur, d._weak = (0.0, _cov.STEP_LINE, 0.0), False
    sl = max(float(np.hypot(0.0, _cov.STEP_LINE / np.sqrt(12.0))), _cov.BLUR_MIN)
    assert sl / m < _cov.STEP_Q0
    assert _cov._sigmas(d, 0.0, 30)[2] == pytest.approx(_cov.STRETCH_COEF * sl ** _cov.STRETCH_S / m ** _cov.STRETCH_M)
    d.blur = (0.0, _cov.STEP_LINE - 0.1, 0.0)
    assert _cov._sigmas(d, 0.0, 30)[2] < _cov.STRETCH_COEF * sl ** _cov.STRETCH_S / m ** _cov.STRETCH_M
    # points measured one by one: the fixed values
    d2 = measured(np.array([0.1, -0.1, 0.0]), np.array([0.0, 0.0, 0.3]), 0.05, np.random.default_rng(0))
    assert _cov._sigmas(d2, 0.0, 30)[1:] == (_cov.MEAS_SHIFT, _cov.MEAS_STRETCH)


# ---------------------------------------------------------------- known noise: the size of cov (#229 review)
def measured(pose_r, pose_t, sig, rng, tid=5):
    """A hand-built measured Detection: the saddles are the projection plus noise of `sig` px per coordinate."""
    d = fake(pose_r, pose_t, tid)
    d.saddles = d.saddles + rng.normal(0, sig, d.saddles.shape)
    d._meas = (d.obj_modules, d.saddles.copy())
    return d


def test_spread_of_a_measured_detection_with_known_noise_matches_cov():
    r, t = np.array([0.4, -0.3, 0.2]), np.array([0.0, 0.0, 0.25])
    rng = np.random.default_rng(246801)
    for sig in (0.05, 0.2):
        errs, covs = [], []
        for _ in range(300):
            d = measured(r, t, sig, rng)
            c, _ = d.pose_cov(K, None, SIZE)
            s = d.poses(K, None, SIZE)[0]
            errs.append(_cov._err6(s[0], s[1], rodr(r), t))
            covs.append(c)
        ratio = np.sqrt(np.var(errs, 0) / np.diag(np.mean(covs, 0)))
        assert (ratio > 0.85).all() and (ratio < 1.15).all(), (sig, ratio)


def test_spread_of_a_layout_with_known_noise_matches_cov():
    lay = st.Layout.grid([[0, 1], [2, 3]], 0.04, 0.25)
    R0, t0 = rodr([0.3, -0.2, 0.1]), np.array([0.01, 0.0, 0.5])
    rv0 = cv2.Rodrigues(R0)[0].ravel()
    rng = np.random.default_rng(778)
    errs, covs = [], []
    for _ in range(300):
        dets = []
        for tid in lay.ids:
            Rb, tb, size = lay._tags[tid]
            d = fake(np.zeros(3), np.ones(3))
            d.id, d.obj_modules = tid, st._SADDLES[tid].copy()
            X = np.c_[(d.obj_modules - st.M / 2) * (size / st.M), np.zeros(len(d.obj_modules))] @ Rb.T + tb
            p = cv2.projectPoints(X, rv0, t0, K, None)[0].reshape(-1, 2)
            d.saddles = p + rng.normal(0, 0.2, p.shape)
            d._meas = (d.obj_modules, d.saddles.copy())
            d.H = cv2.getPerspectiveTransform(np.float32([[0, 0], [st.M, 0], [st.M, st.M], [0, st.M]]),
                                              cv2.projectPoints(np.c_[(np.float32([[0, 0], [st.M, 0], [st.M, st.M], [0, st.M]])
                                                                      - st.M / 2) * (size / st.M), np.zeros(4)] @ Rb.T + tb,
                                                                rv0, t0, K, None)[0].reshape(-1, 2).astype(np.float32)).astype(np.float64)
            dets.append(d)
        p = lay.pose(dets, K)
        errs.append(np.r_[cv2.Rodrigues(rodr(p.rvec) @ R0.T)[0].ravel(), p.tvec.ravel() - t0])
        covs.append(p.cov)
    ratio = np.sqrt(np.var(errs, 0) / np.diag(np.mean(covs, 0)))
    assert (ratio > 0.85).all() and (ratio < 1.15).all(), ratio


def test_sigma_of_a_coordinate_is_the_rms_over_root_two():
    d = fake(np.array([0.4, -0.3, 0.2]), np.array([0.0, 0.0, 0.25]))
    d._meas = (d.obj_modules, d.saddles.copy())
    n = len(d.saddles)
    si = _cov._sigmas(d, 0.3, n)[0]
    assert si == pytest.approx(0.3 * np.sqrt(n / (2 * n - 6)))        # rms of the 2-D error: one coordinate is rms/sqrt(2)


# ---------------------------------------------------------------- independent checks of the conventions
def test_jacobian_is_of_a_rotation_from_the_left_independent_check():
    r, t = np.array([0.4, -0.3, 0.2]), np.array([0.02, -0.01, 0.3])
    pts = st._SADDLES[5].astype(float)
    X = np.c_[(pts - st.M / 2) * (SIZE / st.M), np.zeros(len(pts))]
    J = _cov._jac(X, r.reshape(3, 1), t.reshape(3, 1), K, None)[0]
    R = rodr(r)
    eps = 1e-6
    for i in range(6):
        e = np.zeros(6)
        e[i] = eps
        if i < 3:                                    # R' = exp(e)R by Rodrigues of the left factor, composed by hand
            Rn, tn = rodr(e[:3]) @ R, t
        else:
            Rn, tn = R, t + e[3:]
        pn = cv2.projectPoints(X, cv2.Rodrigues(Rn)[0], tn, K, None)[0].reshape(-1, 2)
        p0 = cv2.projectPoints(X, r, t, K, None)[0].reshape(-1, 2)
        assert np.allclose(((pn - p0) / eps).ravel(), J[:, i], rtol=1e-3, atol=1e-3 * np.abs(J).max())


def test_to_layout_frame_independent_check():
    Rt, tt = rodr([0.3, -0.5, 0.2]), np.array([0.03, -0.02, 0.4])        # the tag pose
    Rb, tb = rodr([0.2, 0.4, -0.1]), np.array([0.05, 0.02, -0.01])       # the tag in the layout
    to_layout = lambda R, t: (R @ Rb.T, t - R @ Rb.T @ tb)               # layout pose: x_cam = Rc x_layout + tl
    Rc0, tl0 = to_layout(Rt, tt)
    eps = 1e-4
    A = np.zeros((6, 6))
    for i in range(6):
        e = np.zeros(6)
        e[i] = eps
        R1, t1 = (rodr(e[:3]) @ Rt, tt + e[3:])
        Rc1, tl1 = to_layout(R1, t1)
        A[:, i] = np.r_[cv2.Rodrigues(Rc1 @ Rc0.T)[0].ravel(), tl1 - tl0] / eps
    C = np.diag([1e-6, 2e-6, 3e-6, 4e-6, 5e-6, 6e-6])
    C[0, 4] = C[4, 0] = 1e-7
    assert np.allclose(_cov.to_layout_frame(C, Rc0, tb), A @ C @ A.T, rtol=2e-3, atol=1e-10)


# ---------------------------------------------------------------- the details of the review
def test_curved_sheet_read_is_not_a_measured_detection():
    d = fake(np.array([0.4, -0.3, 0.2]), np.array([0.0, 0.0, 0.25]))
    d._meas = (d.obj_modules, d.saddles.copy())
    assert _cov._is_measured(d)
    d._plane = d.corners.copy()                       # what the curved-sheet read sets, and it has no blur
    assert not _cov._is_measured(d)
    d.iso = 0.85                                     # a measured tag (it has iso) with the sheet's plane corners stays measured
    assert _cov._is_measured(d)


def test_pose_cov_with_no_solution_is_nan():
    d = fake(np.array([0.4, -0.3, 0.2]), np.array([0.0, 0.0, 0.25]))
    c, amb = _cov.pose_cov(d, K, None, SIZE, [])
    assert c.shape == (6, 6) and np.isnan(c).all() and amb is False


def test_layout_of_one_tag_runs_poses_once(monkeypatch):
    d, _, _ = detect_one(130, 25, seed=2)
    lay = st.Layout({5: (None, (0, 0, 0), SIZE)})
    calls = []
    orig = st.Detection._poses_ev        # #231: `Layout` reads `poses()` and the cylinder fit through `_poses_ev`
    monkeypatch.setattr(st.Detection, "_poses_ev", lambda self, *a: calls.append(1) or orig(self, *a))
    lay.pose([d], K)
    assert len(calls) == 1


def test_layout_of_several_tags_has_no_stretch_step(monkeypatch):
    lay = st.Layout.grid([[0, 1], [2, 3]], 0.04, 0.25)
    R0, t0 = rodr([0.3, -0.2, 0.1]), np.array([0.01, 0.0, 0.5])
    tags = [(i,) + lay._tags[i][:2] + (0.04,) for i in lay.ids]
    img = ev.L.render(tags, R0, t0, 0.8, 2, np.random.default_rng(5), 110.0)
    dets = st.detect(img)
    p = lay.pose(dets, K)
    assert len(p.ids) >= 3
    d = next(d for d in dets if d.id == p.ids[0])
    assert float(_cov._geom(d.H)[1]) > 0 and 0.8 / float(_cov._geom(d.H)[1]) < _cov.STEP_Q0   # the step would apply to one tag
    one = d.pose_cov(K, None, SIZE)[0]
    monkeypatch.setattr(_cov, "STEP_LO", 1.0)
    assert not np.allclose(one, d.pose_cov(K, None, SIZE)[0])        # a single tag does depend on it
    assert np.array_equal(p.cov, lay.pose(dets, K).cov)              # several tags do not


def test_dense_reading_that_fits_poorly_but_agrees_with_the_saddles_is_used():
    """A small tag blurred by 1.5 px on a dark surround (30): the dense model fits it with a correlation under 0.85, but the
    saddles read from the blurred image are all pulled towards the centre (about 0.5 px, the same for all). That bias
    is common to the points, so the residual of the saddle pose does not show it and the position error was about 40
    times the estimate (#256). The dense reading, which agrees with the saddle pose to within a module, is used instead."""
    cv2.setRNGSeed((777 * 100003 + 24) % 2147483647)
    img, tid, R0, t0, _ = ev.single_scene(777, 24, "single")
    d, = [d for d in st.detect(img) if d.id == tid]
    assert d.blur is not None and not _cov._is_measured(d)
    sols = d.poses(K, None, SIZE)
    cov, _ = d.pose_cov(K, None, SIZE)
    e = ev.err6(sols[0][0], sols[0][1], R0, t0)
    z = np.abs(e / np.sqrt(np.diag(cov)))
    assert z.max() < 5.0, z
    assert abs(e[5]) / t0[2] < 0.02


def test_near_pose_check():
    H = np.array([[6.0, 0.5, 100.0], [-0.5, 6.0, 80.0], [0, 0, 1]])
    mpx = 6.0
    assert st._near(H, H.copy(), mpx)
    Hs = H.copy()
    Hs[:2, 2] += 0.5 * mpx
    assert st._near(H, Hs, mpx)                      # half a module off
    Hs[:2, 2] += 1.0 * mpx
    assert not st._near(H, Hs, mpx)                  # a module and a half off
    Hs = H.copy()
    Hs[:2, :2] *= 1.3                                # 30% bigger
    assert not st._near(H, Hs, mpx)


def _bent_scene(spec, size, tilt, seed, i):
    """A sheet of `spec` seen at `size` px (the scene `eval_bend_pose` renders): (image, tag id, K, true R, true t)."""
    import eval_bend_pose as B
    import eval_camera_still as ec
    import eval_defocus as ed
    import eval_paper_curve as pc
    cond = B.cond_of(pc, spec)
    sc, ids, phi0, sign = pc.scene_of(seed, size, tilt, i)
    g = pc.geometry(sc, cond, phi0, sign, 10)
    tid = ids["SaddleTag"]
    cv2.setRNGSeed((seed * 1000 + i) % 2147483647)
    im = pc.render_curved(ed.modules_of("SaddleTag", tid), sc, g["prof"], g["phi"], g["light"])
    cv2.setRNGSeed((seed * 1000 + i) % 2147483647)
    return ec.to_u8(im + pc.noise_for(sc["bg"].shape, size, tilt, i, 0)), tid, np.array(sc["K"], float), g


@pytest.fixture
def bench_path():
    sys.path.insert(0, str(_B))
    yield
    sys.path.remove(str(_B))


def test_poor_dense_reading_is_not_rescued_for_a_detection_that_failed_the_frame_check(bench_path):
    """The rescue of #256 is for detections that passed the frame check. A bent sheet (wave 0.02/0.5, 96 px, 45 degrees)
    whose frame check fails has a dense fit of 0.84: it must stay undetected, as before."""
    img, tid, Km, g = _bent_scene("wave0.02/0.5@45", 96, 45, 246801, 9)
    assert tid not in [d.id for d in st.detect(img)]


def test_poor_dense_reading_is_not_rescued_where_straight_and_isotropic_blur_are_both_read(bench_path):
    """Two readings (a straight blur and an isotropic one) are made of a sheet that is bent a little: the rescue of #256
    does not apply to them. One sheet (wave 0.02/0.5) was not detected before and stays so; on a cylinder (-0.8) the
    pose with the bend measured had 1.3 degrees of rotation error, and a rescued reading gave 97 degrees with no flag."""
    img, tid, Km, g = _bent_scene("wave0.02/0.5@0", 96, 45, 777, 3)
    assert tid not in [d.id for d in st.detect(img)]
    img, tid, Km, g = _bent_scene("cyl-0.8@45", 96, 45, 778, 11)
    d, = [d for d in st.detect(img) if d.id == tid]
    r, t = d.pose(Km, None, ev.SIZE)[:2]
    e = cv2.Rodrigues(np.array(g["truth"][0], float) @ cv2.Rodrigues(np.asarray(r, float).reshape(3, 1))[0].T)[0].ravel()
    assert np.degrees(np.linalg.norm(e)) < 5.0


def _second_solution_at(d, deg, k=0):
    """`sols` of `d` whose other solution is the first one turned by `deg` degrees about the camera x axis, with the same rms."""
    sols = d.poses(K, None, SIZE)
    r, t, rms = sols[k]
    r2 = cv2.Rodrigues(rodr([np.radians(deg), 0, 0]) @ _cov._rot(r))[0].ravel()
    out = [sols[k], (r2, t, rms)]
    return out if k == 0 else out[::-1]


@pytest.mark.parametrize("deg,flagged", [(2.9, False), (3.1, True)])
def test_rotation_rule_has_its_edge_at_three_degrees_inside_the_range(monkeypatch, deg, flagged):
    """#257: with the 95% range out of the way (it contains the other solution), only the rotation decides:
    not at 2.9 degrees, but at 3.1."""
    d, _, _ = detect_one(55, 20, seed=4)
    monkeypatch.setattr(_cov, "CHI2_95", 1e12)
    for k in (0, 1):                                      # also for the second solution (the k = 1 path of Tracker.pose_cov)
        sols = _second_solution_at(d, deg, k)
        assert _cov.pose_cov(d, K, None, SIZE, sols, k)[1] is flagged


def test_other_solution_inside_the_range_and_close_in_rotation_is_not_flagged():
    d, _, _ = detect_one(55, 20, seed=4)
    sols = _second_solution_at(d, 0.02)
    assert _cov.pose_cov(d, K, None, SIZE, sols, 0)[1] is False


def test_tracker_cov_flag_is_the_same_for_the_second_solution():
    img = scene(24, 20, blur=1.5, noise=5, seed=0)[0]
    trk = st.Tracker(K=K, size=SIZE)
    d, = trk.update(img)
    e, sols, k, _ = trk._cov_src[id(d)]
    assert len(sols) == 2
    flags = [_cov.pose_cov(e, K, None, SIZE, sols, kk)[1] for kk in (0, 1)]
    assert flags == [True, True]
    assert trk.pose_cov(d)[1] is True


def _shaded_scene(seed, i):
    """A 24 to 80 px tag with a shadow edge across it (the 0.5 to 0.75 darker side, edge as wide as the blur): (image, tag id, R0, t0)."""
    erf = pytest.importorskip("scipy.special").erf
    rng = np.random.default_rng([seed, i, 256])
    px = float(rng.choice((24, 30, 40, 55, 80)))
    tilt = float(rng.choice(ev.TILT))
    blur, noise, bg = float(rng.choice(ev.BLUR)), float(rng.choice(ev.NOISE)), float(rng.choice(ev.BG))
    tid, R0, t0 = ev._draw(rng, px, tilt, blur, noise, bg)
    img = ev.L.render([(tid, I3, Z3, SIZE)], R0, t0, blur, 0.0, rng, bg).astype(np.float64)
    c = K @ t0
    c = c[:2] / c[2]
    a = rng.uniform(0, 2 * np.pi)
    n = np.array([np.cos(a), np.sin(a)])
    off = rng.uniform(-0.3, 0.3) * px
    f = rng.uniform(0.5, 0.75)
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    w = 0.5 * (1 + erf(((xx - c[0]) * n[0] + (yy - c[1]) * n[1] - off) / max(blur, 0.5) / np.sqrt(2)))
    img = np.clip(img * (1 - w * (1 - f)) + rng.normal(0, noise, img.shape) + 0.5, 0, 255).astype(np.uint8)
    return img, tid, R0, t0


def test_shadow_edge_across_a_small_tag_is_not_rescued():
    """A 30 px tag with a shadow edge across it (seed 778, scene 165): the dense fit (0.7 to 0.85) swaps the two solutions,
    and the rescue of #256 took it (0.4 degrees of rotation error before, 52 degrees with no flag after). It is not taken."""
    cv2.setRNGSeed((778 * 100003 + 165) % 2147483647)
    img, tid, R0, t0 = _shaded_scene(778, 165)
    d, = [d for d in st.detect(img) if d.id == tid]
    assert d.blur is None                                           # the saddles are kept
    sols = d.poses(K, None, SIZE)
    assert np.degrees(np.linalg.norm(ev.err6(sols[0][0], sols[0][1], R0, t0)[:3])) < 5.0


def _grid_pair(k, eps=0.0, mpx=6.0):
    """The saddle pose H and a dense pose H1 that spreads the tag out by `k` (of the distance to the centre) and bends it by `eps`."""
    c = st.M / 2
    H = np.array([[mpx, 0, 100.0 - mpx * c], [0, mpx, 80.0 - mpx * c], [0, 0, 1.0]])
    S = np.array([[1 + k, 0, -k * c], [0, 1 + k, -k * c], [eps, 0, 1.0]])
    return H, H @ S, mpx


def _grow_rest(H, H1, mpx):
    a = cv2.perspectiveTransform(st._NEAR_GRID, H).reshape(-1, 2)
    b = cv2.perspectiveTransform(st._NEAR_GRID, H1).reshape(-1, 2)
    df, dq = (b - a) / mpx, (a - a.mean(0)) / mpx
    n2 = (dq ** 2).sum()
    e = df - df.mean(0)
    X = np.c_[dq, np.ones(len(dq))]
    rest = df - X @ np.linalg.lstsq(X, df, rcond=None)[0]
    return float((e * dq).sum() / n2 * np.sqrt(n2 / len(dq))), float(np.sqrt((rest ** 2).sum(1).mean()))


def test_blur_shift_conditions_each_at_their_edge():
    assert (st.NEAR_BLUR, st.NEAR_GROW, st.NEAR_WARP) == (0.25, 0.15, 0.08)
    H, H1, mpx = _grid_pair(0.1)
    grow, rest = _grow_rest(H, H1, mpx)
    assert grow > 0.15 and rest < 1e-6
    assert st._blur_shift(H, H1, mpx, 0.26 * mpx)
    assert not st._blur_shift(H, H1, mpx, 0.24 * mpx)               # the blur is too small
    for want, k in ((True, 0.15 / grow * 0.1 * 1.05), (False, 0.15 / grow * 0.1 * 0.95)):
        H, H1, mpx = _grid_pair(k)
        assert st._blur_shift(H, H1, mpx, 0.5 * mpx) == want          # the spread, either side of 0.15
    lo, hi = 0.0, 0.05
    for _ in range(50):                                             # the bend at which what is left over is 0.08
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _grow_rest(*_grid_pair(0.1, mid))[1] < 0.08 else (lo, mid)
    for want, eps in ((True, lo * 0.99), (False, hi * 1.01)):
        H, H1, mpx = _grid_pair(0.1, eps)
        assert st._blur_shift(H, H1, mpx, 0.5 * mpx) == want          # what is left over, either side of 0.08
    H, H1, mpx = _grid_pair(-0.1)
    assert not st._blur_shift(H, H1, mpx, 0.5 * mpx)                  # a shrink is not blur


def _single_all(seed, i):
    """The detections of the tag of a scene of `eval_pose_cov` (one tag, 20 to 130 px), the true R and t."""
    cv2.setRNGSeed((seed * 100003 + i) % 2147483647)
    img, tid, R0, t0, _ = ev.single_scene(seed, i, "single")
    return [d for d in st.detect(img) if d.id == tid], R0, t0


def _single(seed, i):
    """A scene of `eval_pose_cov`: (detection of the tag, true R, true t)."""
    ds, R0, t0 = _single_all(seed, i)
    d, = ds
    return d, R0, t0


def _rot_err(r, R0):
    return np.degrees(np.linalg.norm(cv2.Rodrigues(R0 @ rodr(r).T)[0]))


def test_poor_dense_reading_is_also_taken_where_the_straight_search_is_dropped():
    """A 30 px tag, blur 1.5 px, on a dark surround: the search for a straight blur runs only because the surround is dark
    (#253) and does not win, and the reading falls back to the isotropic one. The rescue of #256 applies to that reading
    too: the dense reading (fit below 0.85) is the one that is used (seed 777, scene 24)."""
    d, R0, t0 = _single(777, 24)
    assert d.fit is not None and d.fit < st.DENSE_MIN_FIT and d.blur is not None
    assert _rot_err(d.pose(K, None, SIZE)[0], R0) < 5.0


def test_flag_for_a_rescued_reading_of_a_small_tag_follows_the_saddle_reading():
    """Modules under 3 px: the dense reading was taken by `near` and its two solutions are tied in the fit, while the first
    solution of the saddle reading is the other one. The two readings disagree on the tilt: `ambiguous` is True because
    of that comparison alone (seed 9940005, scene 1735: 24 px, tilt 60)."""
    d, R0, t0 = _single(9940005, 1735)
    assert d.fit is not None and d.fit < st.DENSE_MIN_FIT
    assert isinstance(d._resc, tuple)                              # the saddle reading is kept for the comparison
    assert d.pose_cov(K, None, SIZE)[1] is True
    saved, d._resc = d._resc, None
    try:
        assert d.pose_cov(K, None, SIZE)[1] is False               # without the comparison the test sees nothing
    finally:
        d._resc = saved


def test_a_detection_that_was_not_rescued_has_no_saddle_reading_to_compare():
    d, R0, t0 = detect_one(130, 30)
    assert d._resc is None
    d, R0, t0 = _single(9940005, 152)                              # rescued
    assert isinstance(d._resc, tuple)
    del d._resc                                                    # an old pickle has no such slot: `getattr` everywhere
    assert d.pose_cov(K, None, SIZE)[1] in (True, False)


def _tracked(vote, frames=2, tilt=30):
    """A Tracker that has seen a clear 130 px tag `frames` times, with `_vote_step` returning the window `vote` on the last frame."""
    img, R0, t0 = scene(130, tilt)
    trk = st.Tracker(K=K, size=SIZE)
    for _ in range(frames - 1):
        trk.update(img)
    real = st._vote_step

    def step(prev, hist, rvecs, rms, ev=False):
        k, prev, _ = real(prev, hist, rvecs, rms, ev)
        return k, prev, list(vote)
    st._vote_step = step
    try:
        d, = trk.update(img)
    finally:
        st._vote_step = real
    return trk, d


def _feed(trk, d, value, apart):
    """One more frame of the ID of `d`: the vote window gets `value` (the vote of the frame) and `_cov.apart` answers `apart` for this
    frame's two solutions. The memory is `trk._mem[d.id]`: (previous solutions, window values, whether each was apart)."""
    real_step, real_apart = st._vote_step, _cov.apart

    def step(prev, hist, rvecs, rms, ev=False):
        k, prev, _ = real_step(prev, hist, rvecs, rms, ev)
        return k, prev, (list(hist) + [value])[-5:]
    st._vote_step, _cov.apart = step, lambda sols: apart
    try:
        trk.tracks = [d]
        trk._update_poses([d])
    finally:
        st._vote_step, _cov.apart = real_step, real_apart
    return trk._cov_src[id(d)][3]


def _window(trk, d):
    return list(trk._mem[d.id][1]), list(trk._mem[d.id][2])


def _fresh():
    trk, d = _tracked([-1.0], frames=1)                           # a clear 130 px tag tilted by 30 degrees: two solutions apart in rotation
    trk._mem.clear()
    return trk, d


def test_tracker_flag_when_the_vote_window_is_split():
    """The frames of the window that saw the two solutions apart do not all favour the same branch: flagged (scene 777:1569 of the
    #256 check: the vote swung to the wrong branch and nothing flagged it). A tag that is clear in this frame is flagged all the same."""
    trk, d = _fresh()
    assert [_feed(trk, d, v, True) for v in (-1.0, -0.5, 2.5)] == [False, False, True]
    e, sols, k, split = trk._cov_src[id(d)]
    assert _cov.pose_cov(e, K, None, SIZE, sols, k)[1] is False    # this frame alone is clear
    assert trk.pose_cov(d)[1] is True


def test_tracker_window_split_ignores_the_sign_of_frames_whose_two_solutions_were_not_apart():
    """A nearly frontal frame has two almost equal solutions and a vote value of about 1e-4 of either sign: noise, not a vote for a
    branch (seed 777, scene 31 and 94 with a little motion: a frontal first frame, then a tilt of 20 degrees and more, were flagged)."""
    trk, d = _fresh()
    assert [_feed(trk, d, v, a) for v, a in ((1e-4, False), (-8.0, True), (-8.5, True))] == [False, False, False]
    trk, d = _fresh()
    assert [_feed(trk, d, v, a) for v, a in ((-8.0, True), (1e-4, False), (-8.5, True))] == [False, False, False]
    trk, d = _fresh()
    assert [_feed(trk, d, v, a) for v, a in ((-8.0, True), (-8.5, True), (2.5, False))] == [False, False, False]   # this frame is not apart: it has no say, and no flag for its own sign
    trk, d = _fresh()
    assert [_feed(trk, d, v, a) for v, a in ((-8.0, True), (2.5, True), (-0.1, False))] == [False, True, False]     # the flag is for the frame being clear and apart now: this one is not apart


def test_tracker_window_split_keeps_value_and_apartness_together():
    """Each value of the window has its record of apartness, in the same tuple: added, cut when the window is full, and dropped together."""
    trk, d = _fresh()
    flags = [_feed(trk, d, v, a) for v, a in ((2.5, True), (-1.0, True), (-1.0, False), (-1.0, True), (-1.0, True))]
    assert flags == [False, True, False, True, True]
    assert _window(trk, d) == ([2.5, -1.0, -1.0, -1.0, -1.0], [True, True, False, True, True])
    assert _feed(trk, d, -1.0, True) is False                      # the 2.5 left the window with its record: the rest agrees
    assert _window(trk, d) == ([-1.0] * 5, [True, False, True, True, True])
    assert len(trk._mem[d.id]) == 3
    trk.tracks = []
    trk._update_poses([])                                          # the tag is gone for a frame: both are dropped
    assert trk._mem == {}
    assert _feed(trk, d, 2.5, True) is False
    assert _window(trk, d) == ([2.5], [True])                      # and begun again, one value with one record
    e = copy.copy(d)
    trk.tracks = [d, e]
    trk._update_poses([d, e])                                      # the same ID twice in one frame: no memory
    assert d.id not in trk._mem
    assert _feed(trk, d, -1.0, True) is False
    assert _window(trk, d) == ([-1.0], [True])


def test_tracker_window_split_survives_copy_and_pickle_and_reads_an_old_pickle():
    """A Tracker has no `reset`. A copy or a pickle keeps the values with their records and goes on the same way. A Tracker pickled
    before this record (a 2-item memory) has the values without it: they are not counted as apart, so an old window gives no flag
    of its own (what is lost is a flag for at most 4 frames; counting them would put back the flag for the noise sign of a frontal frame)."""
    trk, d = _fresh()
    for v in (2.5, -1.0):
        _feed(trk, d, v, True)
    for other in (copy.deepcopy(trk), pickle.loads(pickle.dumps(trk))):
        assert _window(other, d) == _window(trk, d) == ([2.5, -1.0], [True, True])
        assert other._mem[d.id][2] is not trk._mem[d.id][2]
        assert _feed(other, d, -1.0, True) is True
        assert _window(other, d)[1] == [True, True, True]
    assert _window(trk, d) == ([2.5, -1.0], [True, True])          # the other one did not move this one
    old = pickle.loads(pickle.dumps(trk))
    prev, hist, _ = old._mem[d.id]
    old._mem[d.id] = (prev, hist)                                  # the memory of a Tracker pickled before the record
    assert _feed(old, d, -1.0, True) is False                      # the old values 2.5 and -1.0 are not counted
    assert _window(old, d) == ([2.5, -1.0, -1.0], [False, False, True])
    assert _feed(old, d, 2.5, True) is True                        # frames seen from now on count
    old._mem[d.id] = (prev, hist)
    assert old.pose_cov(d)[1] in (True, False)


def _moving_single(seed, i, f):
    """Frame `f` of scene (seed, i) of `eval_pose_cov`'s trkgm: the `single` scene of the tool, the same tag redrawn with new noise, moved by 2 px,
    0.5 degrees of roll, 0.4 % of scale and 0.4 degrees of tilt per frame (the sign of each from the scene's own random numbers)."""
    cv2.setRNGSeed((seed * 100003 + i) % 2147483647)
    rng = np.random.default_rng([seed, i])
    px = float(rng.choice(ev.PX))
    tilt = float(rng.choice(ev.TILT))
    blur, noise, bg = float(rng.choice(ev.BLUR)), float(rng.choice(ev.NOISE)), float(rng.choice(ev.BG))
    tid, R0, t0 = ev._draw(rng, px, tilt, blur, noise, bg)
    if f:
        rng = np.random.default_rng([seed, i, 258, f])
        r = np.random.default_rng([seed, i, 259])
        ang, ph, sg = r.uniform(0, 2 * np.pi), r.uniform(0, 2 * np.pi), r.choice([-1.0, 1.0], 3)
        R0 = R0 @ rodr(np.array([np.cos(ph), np.sin(ph), 0.0]) * np.radians(0.4 * sg[0] * f)) @ rodr([0, 0, np.radians(0.5 * sg[1] * f)])
        c = K @ t0
        uv = c[:2] / c[2] + f * 2.0 * np.array([np.cos(ang), np.sin(ang)])
        t0 = np.linalg.inv(K) @ np.r_[uv, 1.0] * (t0[2] * (1 + 0.004 * sg[2] * f))
    return ev.L.render([(tid, I3, Z3, SIZE)], R0, t0, blur, noise, rng, bg), tid, R0, t0


@pytest.mark.parametrize("seed,i,frames", [(777, 31, (4,)), (777, 94, (2, 3, 4))])
def test_a_clear_tag_that_starts_frontal_and_moves_is_not_flagged_by_the_window(seed, i, frames):
    """Scenes of the #256 check with a little hand motion: the first frames are nearly frontal (two equal solutions), then the tilt
    appears and the second solution is 100 times worse in rms (the tag is read right, to 0.3 degrees). The window was flagged here."""
    trk = st.Tracker(K=K, size=SIZE)
    for f in range(5):
        img, tid, R0, t0 = _moving_single(seed, i, f)
        d, = [d for d in trk.update(img) if d.id == tid]
        if f in frames:
            e, sols, k, split = trk._cov_src[id(d)]
            assert _cov.apart(sols) and split is False
            assert max(s[2] for s in sols) > 4 * min(s[2] for s in sols)
            assert _rot_err(trk.pose(d)[0], R0) < 1.0
            assert trk.pose_cov(d)[1] is False


def test_the_window_flag_of_scene_777_1569_stays():
    """The tag of 777:1569 (30 px, dark surround) is read on the wrong branch by the vote from the third frame on; nothing but the window flags it."""
    cv2.setRNGSeed((777 * 100003 + 1569) % 2147483647)
    img, tid, R0, t0, _ = ev.single_scene(777, 1569, "tgt")
    trk = st.Tracker(K=K, size=SIZE)
    for f in range(5):
        d, = [d for d in trk.update(img) if d.id == tid]
        e, sols, k, split = trk._cov_src[id(d)]
        assert trk.pose_cov(d)[1] is True
        assert split is (f >= 2)
        assert all(trk._mem[d.id][2])


def test_tracker_flag_is_not_added_when_the_vote_window_agrees():
    for vote in ([-1.0], [-1.0, -0.5, -2.0], [0.5, 1.0, 2.5, 0.1, 0.2], [0.0, 0.0]):
        trk, d = _tracked(vote)
        e, sols, k, split = trk._cov_src[id(d)]
        assert split is False, vote
        assert trk.pose_cov(d)[1] == _cov.pose_cov(e, K, None, SIZE, sols, k)[1]
    img, R0, t0 = scene(130, 30)
    trk = st.Tracker(K=K, size=SIZE)
    for _ in range(4):                                             # the same image: the window agrees by itself
        d, = trk.update(img)
        assert trk.pose_cov(d)[1] is False


def test_tracker_pose_cov_of_an_old_pickle_without_the_window_item():
    trk, d = _tracked([-1.0, 2.0])
    e, sols, k, split = trk._cov_src[id(d)]
    trk._cov_src[id(d)] = (e, sols, k)                             # a Tracker pickled before the window was checked
    assert trk.pose_cov(d)[1] == _cov.pose_cov(e, K, None, SIZE, sols, k)[1]


def test_flag_for_a_rescued_reading_of_a_larger_tag_follows_the_saddle_reading(monkeypatch):
    """The same as for a small tag, with modules of 3 px or more (a 40 px tag with a shadow edge, seed 777, scene 17). Its two
    solutions are 0.005 degrees apart (the tag is nearly frontal), so there is no tilt to disagree on: no flag, whichever solution
    of the saddle reading is first. Only where the solutions are apart (`_cov.apart` made True here) does the order of the saddle
    reading's first solution decide, here by a difference of 0.003 degrees in the angle from it to the two solutions. `apart` is replaced because no scene drawn so
    far (about 1000 with a shadow) has a tag of this size with two solutions apart and a flag from this comparison."""
    cv2.setRNGSeed((777 * 100003 + 17) % 2147483647)
    img, tid, R0, t0 = _shaded_scene(777, 17)
    d, = [d for d in st.detect(img) if d.id == tid]
    assert st._geom(d.H)[1] >= st.SKIP_SADDLE_MPX
    assert d.fit is not None and d.fit < st.DENSE_MIN_FIT and isinstance(d._resc, tuple)
    sols = d.poses(K, None, SIZE)
    assert not _cov.apart(sols)
    assert d.pose_cov(K, None, SIZE)[1] is False
    monkeypatch.setattr(_cov, "apart", lambda sols: True)
    assert d.pose_cov(K, None, SIZE)[1] is True
    saved, d._resc = d._resc, None
    try:
        assert d.pose_cov(K, None, SIZE)[1] is False
    finally:
        d._resc = saved


def _rescued_shade(seed, i):
    cv2.setRNGSeed((seed * 100003 + i) % 2147483647)
    img, tid, R0, t0 = _shaded_scene(seed, i)
    d, = [d for d in st.detect(img) if d.id == tid]
    assert d.fit is not None and d.fit < st.DENSE_MIN_FIT and isinstance(d._resc, tuple)
    return d


def test_flag_of_the_saddle_reading_is_kept_when_the_two_solutions_of_the_rescued_reading_are_not_apart():
    """Seed 246801, scene 2503 (24 px, tilt 20, shadow edge): the saddle reading is flagged by its own test and its first solution
    has 1.3 degrees of error. The dense reading that replaced it has two solutions 0.01 degrees apart (9.5 degrees of error
    in both), so the comparison of the order has nothing to compare and the flag used to be dropped."""
    d = _rescued_shade(246801, 2503)
    assert not _cov.apart(d.poses(K, None, SIZE))
    t = d._resc_det()
    assert t is not None and t._resc is None                       # the saddle reading is a plain detection: it is not read again
    assert _cov.apart(t.poses(K, None, SIZE)) and t.pose_cov(K, None, SIZE)[1] is True
    assert d.pose_cov(K, None, SIZE)[1] is True
    saved, d._resc = d._resc, None
    try:
        assert d.pose_cov(K, None, SIZE)[1] is False               # without the saddle reading there is nothing to take the flag from
    finally:
        d._resc = saved


def test_no_flag_when_the_saddle_reading_of_a_rescued_reading_is_not_flagged():
    """Seed 777, scene 17: the two solutions are 0.005 degrees apart, and the saddle reading is not flagged either."""
    d = _rescued_shade(777, 17)
    t = d._resc_det()
    assert t.pose_cov(K, None, SIZE)[1] is False
    assert d.pose_cov(K, None, SIZE)[1] is False


def test_no_flag_from_the_saddle_reading_when_the_two_solutions_of_the_rescued_reading_are_apart():
    """Seed 9920021, scene 3851: the saddle reading is flagged, but the two solutions of the rescued reading are apart in rotation,
    so the comparison of the order decides alone and the flag is not taken over (the narrow rule, #256)."""
    d = _rescued_shade(9920021, 3851)
    assert _cov.apart(d.poses(K, None, SIZE))
    assert d._resc_det().pose_cov(K, None, SIZE)[1] is True
    assert d.pose_cov(K, None, SIZE)[1] is False


def _rescued_by_hand(tilt, tilt_saddle):
    """A hand-built rescued detection of the tilt `tilt` (degrees) whose saddle reading is a clean one of the tilt `tilt_saddle`.
    Without noise, a tilt of 0 has two solutions that are not apart in rotation, and a tilt of 5 has two that are."""
    d = fake([np.radians(tilt), 0.0, 0.0], [0.0, 0.0, 0.6])
    s = fake([np.radians(tilt_saddle), 0.0, 0.0], [0.0, 0.0, 0.6])
    d.iso, d.fit = None, 0.7
    d._resc = (s.obj_modules.copy(), s.saddles.copy(), s.H.copy(), True)
    return d


def _saddle_flagged(monkeypatch):
    """The saddle reading is judged flagged (a temporary detection has no `_resc`); the detection itself is judged as it is."""
    real = _cov.pose_cov

    def pose_cov(d, K, dist, size, sols, k=0):
        C, amb = real(d, K, dist, size, sols, k)
        return C, (True if getattr(d, "_resc", None) is None else amb)
    monkeypatch.setattr(_cov, "pose_cov", pose_cov)


def test_hand_built_rescue_takes_the_flag_of_the_saddle_reading(monkeypatch):
    d = _rescued_by_hand(0, 5)
    assert not _cov.apart(d.poses(K, None, SIZE)) and _cov.apart(d._resc_det().poses(K, None, SIZE))
    assert d.pose_cov(K, None, SIZE)[1] is False                    # the saddle reading is not flagged: nothing to take
    _saddle_flagged(monkeypatch)
    assert d.pose_cov(K, None, SIZE)[1] is True


def test_hand_built_rescue_does_not_take_the_flag_when_its_own_two_solutions_are_apart(monkeypatch):
    d = _rescued_by_hand(5, 5)
    assert _cov.apart(d.poses(K, None, SIZE)) and _cov.apart(d._resc_det().poses(K, None, SIZE))
    _saddle_flagged(monkeypatch)
    assert d.pose_cov(K, None, SIZE)[1] is False


def test_hand_built_rescue_does_not_take_the_flag_when_the_saddle_reading_has_no_two_apart_solutions(monkeypatch):
    d = _rescued_by_hand(0, 0)
    assert not _cov.apart(d.poses(K, None, SIZE)) and not _cov.apart(d._resc_det().poses(K, None, SIZE))
    _saddle_flagged(monkeypatch)
    assert d.pose_cov(K, None, SIZE)[1] is False


def test_hand_built_detection_without_a_rescue_has_no_saddle_reading():
    d = fake([0.0, 0.0, 0.0], [0.0, 0.0, 0.6])
    d._resc = None
    assert d._resc_det() is None and d._resc_first(K, None, SIZE) is None
    assert d.pose_cov(K, None, SIZE)[1] is False


def test_saddle_reading_is_built_once_when_the_two_solutions_of_the_rescue_are_apart(monkeypatch):
    """The comparison of the order builds it once; the take-over is not tried at all (it would build it again for nothing)."""
    d = _rescued_by_hand(5, 5)
    calls = []
    real = st.Detection._resc_det
    monkeypatch.setattr(st.Detection, "_resc_det", lambda self: calls.append(1) or real(self))
    d.pose_cov(K, None, SIZE)
    assert len(calls) == 1


def test_saddle_reading_has_the_same_pixels_and_camera_as_the_detection():
    """The saddle reading is in the pixels of `saddles`, so the same `K` and `dist` serve both, and it is not read again."""
    d = _rescued_shade(246801, 2503)
    t = d._resc_det()
    assert np.allclose(t.saddles, d._resc[1]) and np.allclose(t.H, d._resc[2]) and t.id == d.id
    assert d._resc_first(K, None, SIZE) is not None
    assert np.allclose(d._resc_first(K, None, SIZE), t.poses(K, None, SIZE)[0][0])
    assert _resc_det_of_a_plain_detection_is_none()


def _resc_det_of_a_plain_detection_is_none():
    d, R0, t0 = detect_one(130, 30)
    return d._resc_det() is None


def test_two_solutions_that_are_not_apart_in_rotation_give_no_flag_from_the_comparison_or_the_window():
    """A clear, nearly frontal tag has two almost equal solutions: which is first is noise (single 777 and 778, 5 frames, only
    the noise changed: 7 % of the frames from the third on were flagged by this alone). Not flagged when they are within
    `AMB_ROT_DEG`, flagged when they are apart (a tag tilted 30 degrees)."""
    img, R0, t0 = scene(130, 0)
    d, = [d for d in st.detect(img) if d.id == 5]
    sols = d.poses(K, None, SIZE)
    assert not _cov.apart(sols) and _cov.apart([(np.zeros(3),), (np.array([0.1, 0.0, 0.0]),)])
    trk, d = _tracked([-1.0, 1.0], tilt=0)                          # a split window, but nothing to be split about
    assert trk._cov_src[id(d)][3] is False
    e, sols, k, _ = trk._cov_src[id(d)]
    assert trk.pose_cov(d)[1] == _cov.pose_cov(e, K, None, SIZE, sols, k)[1]



# --- the saddle reading `_resc` of a rescued detection goes where `saddles` goes (#256): points and H, in each place that moves a detection

def _with_resc():
    """A hand-built detection with a saddle reading equal to its own saddles and H."""
    d = fake(rodr([0.5, 0.2, 0.0]), [0.0, 0.0, 0.6])
    d._resc = (d.obj_modules.copy(), d.saddles.copy(), d.H.copy(), True)
    return d


def _resc_agrees(d):
    mod, pts, H, measured = d._resc
    assert measured is True
    assert np.allclose(pts, d.saddles, atol=1e-6)                                    # the same pixels as the saddles
    assert np.allclose(cv2.perspectiveTransform(mod.reshape(-1, 1, 2), H).reshape(-1, 2), pts, atol=1e-3)   # and its H maps to them


def test_resc_is_moved_with_the_crop_shift():
    d = _with_resc()
    before = d._resc[1].copy()
    st._shift(d, 130, 70)
    assert np.allclose(d._resc[1], before + (130, 70))
    _resc_agrees(d)


def test_resc_is_moved_with_the_lens_view():
    from saddletag import lens as sl
    lens = sl.Brown(np.array([[800.0, 0, 320], [0, 800.0, 240], [0, 0, 1]]), [-0.1, 0.01, 0, 0, 0])
    v = sl.view(lens, (350.0, 260.0), 200.0)
    d = _with_resc()
    before = d._resc[1].copy()
    sad, cor = sl.to_image(lens, v, d.saddles), sl.to_image(lens, v, d.corners)
    assert sl._back(lens, v, d, sad, cor)
    assert not np.allclose(d._resc[1], before, atol=1.0)                              # it did move
    _resc_agrees(d)


def test_resc_is_moved_with_the_stretched_look(monkeypatch):
    from saddletag import _stretch
    d = _with_resc()
    d.corners = d.corners.copy()
    before = d._resc[1].copy()
    monkeypatch.setattr(_stretch, "places", lambda *a, **k: [(1.0, np.array([150.0, 120.0]), np.eye(2), np.array([60.0, 20.0]))])
    out = _stretch.look(np.full((300, 300), 128, np.uint8), lambda crop, **k: [d], 1.0, [], 4, (0.5,), 0.0, 0.0, 0.0)
    assert out == [d]
    assert not np.allclose(d._resc[1], before, atol=1.0)
    _resc_agrees(d)


def test_resc_is_corrected_for_the_rolling_shutter_like_the_saddles():
    d = _with_resc()
    prev = np.array([[1, 0, -6.0], [0, 1, 0], [0, 0, 1]]) @ d.H                      # the tag moved 6 px to the right in a frame
    e = st._rs_corrected(d, [(prev, 1.0)], 0.8, 480)
    assert e is not d and not np.allclose(e.saddles, d.saddles)
    assert np.allclose(e._resc[1], e.saddles, atol=1e-6)                             # moved with them, the same way
    assert np.allclose(d._resc[1], d.saddles)                                        # `d` itself is not changed


@pytest.mark.parametrize("seed, i", [(9940005, 1735), (777, 24)])      # the plain way, and the way back from the search for a straight blur (#253)
def test_poor_dense_reading_is_not_rescued_for_a_detection_whose_frame_check_failed(monkeypatch, seed, i):
    """`near` is for a detection that passed the frame check (`_weak` False). The same scene with `_weak` True when `_refine` runs
    (as if the frame check had failed) keeps no dense reading."""
    d, R0, t0 = _single(seed, i)
    assert d.fit is not None and isinstance(d._resc, tuple)        # as it is: rescued
    real = st._refine

    def weak(gray, d):
        d._weak = True
        return real(gray, d)
    monkeypatch.setattr(st, "_refine", weak)
    ds, _, _ = _single_all(seed, i)
    assert all(not (x.fit is not None and x.fit < st.DENSE_MIN_FIT) for x in ds)


def test_each_condition_of_the_blur_shift_counts_on_a_real_scene(monkeypatch):
    """The shadow edge of seed 778, scene 165 is turned away by the blur size (0.209 modules, under `NEAR_BLUR`) and by nothing
    else: with that condition lowered it is taken (the dense fit 0.83), and then `NEAR_WARP` (the remainder after an affine
    fit, 0.06 modules) and `NEAR_GROW` each turn it away again when they are made strict. The edges of each condition are
    checked on artificial grids above; this is the same on an image."""
    def rescued(**kw):
        with monkeypatch.context() as m:
            for k, v in kw.items():
                m.setattr(st, k, v)
            cv2.setRNGSeed((778 * 100003 + 165) % 2147483647)
            img, tid, R0, t0 = _shaded_scene(778, 165)
            d, = [d for d in st.detect(img) if d.id == tid]
            return isinstance(d._resc, tuple)
    assert not rescued()
    assert rescued(NEAR_BLUR=0.15)
    assert not rescued(NEAR_BLUR=0.15, NEAR_WARP=0.03)
    assert not rescued(NEAR_BLUR=0.15, NEAR_GROW=0.5)
