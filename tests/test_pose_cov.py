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


def _second_solution_at(d, deg, k=0):
    """`sols` of `d` whose other solution is the first one turned by `deg` degrees about the camera x axis, with the same rms."""
    sols = d.poses(K, None, SIZE)
    r, t, rms = sols[k]
    r2 = cv2.Rodrigues(rodr([np.radians(deg), 0, 0]) @ _cov._rot(r))[0].ravel()
    out = [sols[k], (r2, t, rms)]
    return out if k == 0 else out[::-1]


@pytest.mark.parametrize("deg,flagged", [(2.9, False), (3.1, True)])
def test_rotation_rule_has_its_edge_at_three_degrees_inside_the_range(monkeypatch, deg, flagged):
    """#257: with the 95% range out of the way (it contains the other solution), only the rotation decides; exactly
    `AMB_ROT_DEG` is not enough (more than 3 degrees)."""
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
    e, sols, k = trk._cov_src[id(d)]
    assert len(sols) == 2
    flags = [_cov.pose_cov(e, K, None, SIZE, sols, kk)[1] for kk in (0, 1)]
    assert flags == [True, True]
    assert trk.pose_cov(d)[1] is True
