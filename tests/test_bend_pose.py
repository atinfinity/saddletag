"""#231: `Detection.pose()` of a sheet seen to be bent is the pose of a cylinder fitted to its measured saddles.

Everything else (a flat tag, a tag whose bend was not seen, `poses()` values, `pose_cov`, `detect`) is as before. The tags
here are made from points (`pc.project`, no rendering), with `_plane` set apart from `corners` where the sheet "was seen bent".
"""
import copy
import importlib.util
import pathlib
import pickle
import shutil
import sys

import cv2
import numpy as np
import pytest

import saddletag as st
from saddletag import _bend
from test_pose_curved import SIZE, _make, _old_pose, _rot

_B = pathlib.Path(__file__).resolve().parents[1] / "benchmarks"
_spec = importlib.util.spec_from_file_location("eval_bend_pose", _B / "eval_bend_pose.py")


def _bent(seed, size, tilt, cid, i, sigma=0.05):
    d, Km, Rt = _make(seed, size, tilt, cid, i, sigma)
    d._plane = d.corners + 0.7           # the dense fit moved the corners away from the plane's
    return d, Km, Rt


def _used(d, Km, dist=None):
    b = []
    d._poses_ev(Km, dist, SIZE, b)
    return bool(b)


@pytest.fixture
def no_fit(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("the cylinder fit ran")
    monkeypatch.setattr(_bend, "fit", boom)


# ---- the solver ---------------------------------------------------------------------------------------------------

def _scene(phi=0.6, k=1.2, size=0.1, noise=0.0, seed=0):
    """A Detection of the module grid on a cylinder (side `size`) seen from a tilted camera, and the true values."""
    tid = 16
    mod = st._SADDLES[tid]
    R0 = cv2.Rodrigues(np.array([0.5, -0.35, 0.1]))[0]
    T0 = np.array([0.3, 0.15, size * 9.0])
    Km = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])
    P = _bend.surf_d(((mod - 5) / 10)[None], np.array([phi]), np.array([k]), size, False)[0]
    q = P @ R0.T + T0
    pts = np.c_[Km[0, 0] * q[:, 0] / q[:, 2] + Km[0, 2], Km[1, 1] * q[:, 1] / q[:, 2] + Km[1, 2]]
    pts = pts + np.random.default_rng(seed).normal(0, noise, pts.shape)
    return tid, mod, pts, Km, R0, T0


def _det(tid, mod, pts, hom_pts=None):
    Hm = cv2.findHomography(mod, pts, 0)[0]
    d = st.Detection()
    d.id, d.obj_modules, d.H = tid, mod, Hm
    d.saddles = cv2.perspectiveTransform(mod.reshape(-1, 1, 2), Hm).reshape(-1, 2)
    d.corners = cv2.perspectiveTransform(st._SRC_SQ.reshape(-1, 1, 2).astype(np.float64), Hm).reshape(4, 2)
    d.hamming, d.blur, d.score, d.iso, d.fit, d._weak = 0, None, None, None, None, False
    d._meas = (mod.copy(), pts.copy())
    d._plane = d.corners + 0.7
    return d


def test_known_cylinder_is_recovered():
    size = 0.1
    for phi, k in ((0.6, 1.2), (-1.1, -0.9), (2.4, 0.7)):
        tid, mod, pts, Km, R0, T0 = _scene(phi, k, size)
        d = _det(tid, mod, pts)
        r, t = d.pose(Km, None, size)
        P0 = np.c_[(_bend._G - 5) * size / 10, np.zeros(len(_bend._G))]
        Q = _bend.surf_d(((_bend._G - 5) / 10)[None], np.array([phi]), np.array([k]), size, False)[0]
        Rexp = R0 @ _bend.kabsch_batch(P0, Q[None])[0]
        assert np.degrees(np.arccos(np.clip((np.trace(cv2.Rodrigues(r)[0].T @ Rexp) - 1) / 2, -1, 1))) < 0.05
        assert np.linalg.norm(np.ravel(t) - T0) / np.linalg.norm(T0) < 1e-3       # the tag centre on the surface
        sols = d.poses(Km, None, size)
        rms, Rf, T, kk, _ = _bend.fit(mod, pts, Km, size, sols, st._curved_fit, st.M)
        assert abs(abs(kk[int(rms[1] < rms[0])]) - abs(k)) < 1e-3 and rms.min() < 1e-6


def test_the_analytic_derivatives_match_central_differences():
    rng = np.random.default_rng(231)
    B, N, size = 3, 20, 0.1
    x = rng.uniform(-.5, .5, (B, N, 2))
    R = _bend.rodrigues(rng.normal(0, .4, (B, 3)))
    T = np.c_[rng.normal(0, .01, (B, 2)), rng.uniform(.6, 1, B)]
    phi, k = rng.uniform(-3, 3, B), np.array([0.8, -1.3, 0.004])          # one with |k s| < 0.01 (the series)
    p = rng.uniform(300, 700, (B, 2, N))
    Km = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])
    _, J = _bend.resjac(R, T, phi, k, x, p, Km, size)
    e = 1e-6
    for col in range(8):
        dx = np.zeros((B, 8))
        dx[:, col] = e
        def f(s):
            Rn = _bend.rodrigues(s * dx[:, :3]) @ R
            return _bend.resjac(Rn, T + s * dx[:, 3:6], phi + s * dx[:, 6], k + s * dx[:, 7], x, p, Km, size, False)[0]
        num = (f(1) - f(-1)) / (2 * e)
        assert np.allclose(num, J[:, :, col], rtol=1e-4, atol=1e-3 * np.abs(J[:, :, col]).max()), col


def test_points_with_distortion_give_the_same_pose_as_undistorted_points(monkeypatch):
    mp = monkeypatch
    size = 0.1
    tid, mod, pts, Km, R0, T0 = _scene(0.6, 1.2, size)
    dist = np.array([-0.5, 0.3, 0, 0, 0.0])
    nrm = cv2.undistortPoints(pts.reshape(-1, 1, 2), Km, None).reshape(-1, 2)
    pd = cv2.projectPoints(np.c_[nrm, np.ones(len(nrm))], np.zeros(3), np.zeros(3), Km, dist)[0].reshape(-1, 2)
    d0 = _det(tid, mod, pts)
    d1 = _det(tid, mod, pd)
    # `saddles` of the distorted one: the plane fit in the undistorted image, as the dense fit does with `dist`
    d1.saddles = d0.saddles.copy()
    d1.H, d1.corners, d1._plane = d0.H, d0.corners, d0._plane
    r0, t0 = d0.pose(Km, None, size)
    r1, t1 = d1.pose(Km, dist, size)
    assert _used(d1, Km, dist)
    assert _rot(r0, cv2.Rodrigues(r1)[0]) < 0.05
    assert np.linalg.norm(t0 - t1) / np.linalg.norm(t0) < 1e-3
    # the fit gets the undistorted points (they differ by many pixels from the measured ones)
    got = []
    real = _bend.fit
    mp.setattr(_bend, "fit", lambda m, pix, *a, **k: got.append(pix) or real(m, pix, *a, **k))
    d1.pose(Km, dist, size)
    assert np.abs(pd - pts).max() > 5 and np.abs(got[0] - pts).max() < 0.05


def test_ten_times_the_size_scales_only_tvec():
    tid, mod, pts, Km, R0, T0 = _scene(0.6, 1.2, 0.1)
    d = _det(tid, mod, pts)
    r1, t1 = d.pose(Km, None, 0.1)
    r2, t2 = d.pose(Km, None, 1.0)
    assert _used(d, Km)
    assert _rot(r1, cv2.Rodrigues(r2)[0]) < 1e-4
    assert np.allclose(t2, 10 * t1, rtol=1e-5)


# ---- a bent sheet: the order and the values -------------------------------------------------------------------------

def test_oblique_cylinder_pose_fixes_reversals_and_the_nearer_solution_is_first():
    fixed = used = 0
    for i in range(25):
        d, Km, Rt = _bent(777, 48, 45, "cyl-0.8@45", i)
        b = []
        out, _ = d._poses_ev(Km, None, SIZE, b)
        if not b:
            continue
        used += 1
        r, t = d.pose(Km, None, SIZE)
        assert np.array_equal(r, b[0][0]) and np.array_equal(t, b[0][1])
        ps = d.poses(Km, None, SIZE)
        Rp = cv2.Rodrigues(np.asarray(r, float))[0]
        near = [_rot(s[0], Rp) for s in ps]
        assert near[0] <= near[1]                                  # the plane solution nearer to the surface pose is first
        r0 = _old_pose(d, Km)[0]
        fixed += _rot(r0, Rt) > 20 >= _rot(r, Rt)
        assert _rot(r, Rt) <= max(_rot(r0, Rt), 20)
    assert used >= 15 and fixed >= 2


def test_poses_has_the_same_two_plane_solutions_as_before():
    for i in range(10):
        d, Km, Rt = _bent(777, 48, 45, "cyl-0.8@45", i)
        e = _make(777, 48, 45, "cyl-0.8@45", i)[0]                # the same tag, bend not seen
        a = {tuple(np.round(np.ravel(s[0]), 12)) for s in d.poses(Km, None, SIZE)}
        b = {tuple(np.round(np.ravel(s[0]), 12)) for s in e.poses(Km, None, SIZE)}
        assert a == b


# ---- when the fit is not used ---------------------------------------------------------------------------------------

def test_unconfirmed_or_flat_tags_never_run_the_fit_and_keep_the_plane_pose(no_fit):
    for size, tilt in ((48, 0), (96, 45)):
        for i in range(4):
            d, Km, Rt = _make(777, size, tilt, "cyl-0.8@45", i)             # _plane is None: bend not seen
            assert np.array_equal(d.pose(Km, None, SIZE)[0], d.poses(Km, None, SIZE)[0][0])
            d._plane = d.corners.copy()                                     # the corners are the plane's
            d.pose(Km, None, SIZE), d.poses(Km, None, SIZE), d.pose_cov(Km, None, SIZE)
            d, Km, Rt = _bent(777, size, tilt, "none", i)
            d._plane = None
            d.pose(Km, None, SIZE)
            d, Km, Rt = _bent(777, size, tilt, "cyl-0.8@45", i)
            d._meas = (d._meas[0][:11], d._meas[1][:11])                    # fewer than 12 saddles
            d.pose(Km, None, SIZE), d.poses(Km, None, SIZE)
            d._meas = None
            d.pose(Km, None, SIZE)


def test_a_detection_without_the_private_fields_does_not_crash():
    d, Km, Rt = _bent(777, 48, 45, "cyl-0.8@45", 0)
    for f in ("_meas", "_plane", "_remeas"):
        try:
            delattr(d, f)                      # an old pickle / a hand-built one has no such slot value
        except AttributeError:
            pass
    r, t = d.pose(Km, None, SIZE)
    assert np.isfinite(r).all() and np.isfinite(t).all()
    assert len(d.poses(Km, None, SIZE)) == 2
    e = st.Detection()
    e.id, e.obj_modules, e.H = d.id, d.obj_modules, d.H
    e.saddles, e.corners = d.saddles, d.corners
    assert np.array_equal(e.pose(Km, None, SIZE)[0], d.pose(Km, None, SIZE)[0])
    d2 = pickle.loads(pickle.dumps(_bent(777, 48, 45, "cyl-0.8@45", 1)[0]))
    d2.pose(Km, None, SIZE)


def test_the_fit_stores_nothing_in_the_detection():
    d, Km, _ = _bent(777, 96, 0, "cyl-0.8@0", 0)
    before = {f: getattr(d, f, None) for f in st.Detection.__slots__}
    d.pose(Km, None, SIZE), d.poses(Km, None, SIZE), d.pose_cov(Km, None, SIZE)
    after = {f: getattr(d, f, None) for f in st.Detection.__slots__}
    assert before.keys() == after.keys()
    assert all(np.array_equal(before[f], after[f]) for f in before if not isinstance(before[f], tuple)) and \
        all(np.array_equal(before[f][0], after[f][0]) for f in before if isinstance(before[f], tuple))


def test_the_rms_gate_keeps_a_noisy_fit_out():
    n_default = n_open = 0
    for i in range(25):
        d, Km, _ = _bent(777, 96, 0, "cyl-0.8@0", i, sigma=0.2)
        n_default += _used(d, Km)
        old = st._BEND_RMS
        st._BEND_RMS = 1.0
        try:
            n_open += _used(d, Km)
        finally:
            st._BEND_RMS = old
    assert n_default <= 8 and n_open >= n_default + 4


def test_the_ratio_gate_keeps_a_gentle_bend_out():
    n_default = n_open = 0
    for i in range(25):
        d, Km, _ = _bent(777, 48, 0, "cyl+0.2@0", i)
        n_default += _used(d, Km)
        old = st._BEND_RATIO
        st._BEND_RATIO = 0.0
        try:
            n_open += _used(d, Km)
        finally:
            st._BEND_RATIO = old
    assert n_default <= 3 and n_open >= 20


# ---- pose_cov, Layout ----------------------------------------------------------------------------------------------

def test_pose_cov_and_layout_run_the_fit_once(monkeypatch):
    d, Km, Rt = next((x for x in (_bent(777, 96, 0, "cyl-0.8@0", i) for i in range(10)) if _used(x[0], x[1])))
    n = []
    real = _bend.fit
    monkeypatch.setattr(_bend, "fit", lambda *a, **k: n.append(1) or real(*a, **k))
    d.pose_cov(Km, None, SIZE)
    assert len(n) == 1
    n.clear()
    lay = st.Layout({d.id: (None, (0, 0, 0), SIZE)})
    lp = lay.pose([d], Km)
    assert len(n) == 1
    # rms and cov are the plane's: the same as of the first plane solution, not of the cylinder's pose
    ps = d.poses(Km, None, SIZE)
    obj = np.c_[(d.obj_modules - st.M / 2.0) * (SIZE / st.M), np.zeros(len(d.obj_modules))]
    p = cv2.projectPoints(obj, ps[0][0], ps[0][1], Km, None)[0].reshape(-1, 2)
    assert abs(lp.rms - float(np.sqrt(((p - d.saddles) ** 2).sum(1).mean()))) < 1e-9
    r, t = d.pose(Km, None, SIZE)
    assert np.allclose(lp.rvec, np.asarray(r, float).reshape(3, 1), atol=1e-12)
    assert lp.cov.shape == (6, 6) and np.isfinite(lp.cov).all()
    # `cov` is the plane solution's, moved to the layout frame with that solution's rotation
    from saddletag import layout as lo
    tb = (0.05, 0.02, 0.0)
    lp2 = st.Layout({d.id: (None, tb, SIZE)}).pose([d], Km)
    cov0 = d.pose_cov(Km, None, SIZE)[0]
    Rplane = cv2.Rodrigues(np.asarray(ps[0][0], float))[0]
    assert np.allclose(lp2.cov, lo.to_layout_frame(cov0, Rplane, np.array(tb)), rtol=1e-9, atol=0)


def _used_tag(size=96, cid="cyl-0.8@0", tilt=0):
    return next(x for x in (_bent(777, size, tilt, cid, i) for i in range(12)) if _used(x[0], x[1]))


def test_pose_cov_of_a_used_tag_is_that_of_the_first_plane_solution_of_poses():
    from saddletag import _cov
    for size, cid, tilt in ((96, "cyl-0.8@0", 0), (48, "cyl-0.8@45", 45)):
        d, Km, _ = _used_tag(size, cid, tilt)
        cov, amb = d.pose_cov(Km, None, SIZE)
        c2, a2 = _cov.pose_cov(d, Km, None, SIZE, d.poses(Km, None, SIZE))
        assert np.array_equal(cov, c2) and amb is a2


def _flipped_order_tag(monkeypatch):
    """A used tag whose first plane solution differs from main's (`_BEND_RMS` 0), made so by what `_pick` says."""
    for i in range(12):
        d, Km, _ = _bent(777, 48, 45, "cyl-0.8@45", i)
        if not _used(d, Km):
            continue
        for v in (0, 1):
            monkeypatch.setattr(st.Detection, "_pick", lambda self, *a, v=v: v)
            sols = d._poses_ev(Km, None, SIZE)[0]
            with monkeypatch.context() as m:
                m.setattr(st, "_BEND_RMS", 0.0)
                main = d._poses_ev(Km, None, SIZE)[0]
            if not np.array_equal(main[0][0], sols[0][0]):
                assert np.array_equal(main[1][0], sols[0][0])
                return d, Km, sols, main
    raise AssertionError("no tag with the other order")


def test_pose_cov_and_layout_of_a_tag_with_the_order_unlike_main_are_those_of_the_nearer_plane_solution(monkeypatch):
    from saddletag import _cov
    from saddletag import layout as lo
    d, Km, sols, main = _flipped_order_tag(monkeypatch)
    cov, amb = d.pose_cov(Km, None, SIZE)
    c1, a1 = _cov.pose_cov(d, Km, None, SIZE, main, 1)           # main's list, the solution that is `poses()[0]` now
    assert np.array_equal(cov, c1) and amb is a1
    c0, _ = _cov.pose_cov(d, Km, None, SIZE, main, 0)
    assert not np.allclose(cov, c0)                              # and not the solution main's order puts first
    tb = (0.05, 0.02, 0.0)
    lp = st.Layout({d.id: (None, tb, SIZE)}).pose([d], Km)
    assert lp.rms == main[1][2] and lp.ambiguous is a1
    Rp = cv2.Rodrigues(np.asarray(sols[0][0], float))[0]
    assert np.allclose(lp.cov, lo.to_layout_frame(c1, Rp, np.array(tb)), rtol=1e-9, atol=0)


def _tracker_vote_one(monkeypatch):
    d, Km, _ = _used_tag()
    monkeypatch.setattr(st, "_vote_step", lambda prev, hist, rv, rms, ev=False: (1, [rv[0], rv[1]], [0.0]))
    trk = st.Tracker(K=Km, dist=None, size=SIZE)
    trk.tracks = [d]
    trk._update_poses([d])
    return trk, d, Km


def test_tracker_pose_cov_of_a_surface_pose_is_around_the_first_plane_solution_whatever_the_vote_says(monkeypatch):
    trk, d, Km = _tracker_vote_one(monkeypatch)
    assert np.array_equal(trk.pose(d)[0], d.pose(Km, None, SIZE)[0])        # the surface pose goes before the vote
    cov, amb = trk.pose_cov(d)
    c0, a0 = d.pose_cov(Km, None, SIZE)
    assert np.array_equal(cov, c0) and amb is a0


def test_the_same_id_twice_in_a_frame_still_gets_the_surface_pose():
    d, Km, _ = next(x for x in (_bent(777, 96, 0, "cyl-0.8@0", i) for i in range(10)) if _used(x[0], x[1]))
    e = st.Detection()
    for f in st.Detection.__slots__:
        if hasattr(d, f):
            setattr(e, f, getattr(d, f))
    trk = st.Tracker(K=Km, dist=None, size=SIZE)
    trk._update_poses([d, e])
    for x in (d, e):
        assert np.array_equal(trk._pose[id(x)][0], d.pose(Km, None, SIZE)[0])


# ---- Tracker --------------------------------------------------------------------------------------------------------

def _tracker_case():
    from test_tracker_curved_vote import _frames, _mine
    for i in range(8):
        imgs, Km, center, size = _frames(i, 3, cid="cyl-0.8@45", tilt=45)
        trk = st.Tracker(K=Km, dist=None, size=SIZE)
        try:
            d = _mine(trk, imgs[0], center, size)
        except AssertionError:
            continue
        if _used(d, Km):
            return imgs, Km, center, size
    raise AssertionError("no rendered tag uses the fit")


def test_tracker_first_frame_is_pose_and_the_surface_pose_goes_before_the_vote(monkeypatch):
    from test_tracker_curved_vote import _mine
    imgs, Km, center, size = _tracker_case()
    real = st._vote_step

    def flipped(*a, **k):
        kk, prev, hist = real(*a, **k)
        return 1 - kk, prev, hist
    monkeypatch.setattr(st, "_vote_step", flipped)
    trk = st.Tracker(K=Km, dist=None, size=SIZE)
    for n, img in enumerate(imgs):
        d = _mine(trk, img, center, size)
        r, t = trk.pose(d)
        if _used(d, Km):
            r0, t0 = d.pose(Km, None, SIZE)
            assert np.array_equal(r, r0) and np.array_equal(t, t0), n


def test_tracker_with_rolling_shutter_correction_runs():
    from test_tracker_curved_vote import _mine
    imgs, Km, center, size = _tracker_case()
    trk = st.Tracker(K=Km, dist=None, size=SIZE, rolling_shutter=0.3)
    for img in imgs:
        d = _mine(trk, img, center, size)
        r, t = trk.pose(d)
        assert np.isfinite(r).all() and np.isfinite(t).all()
        cov, _ = trk.pose_cov(d)
        assert cov.shape == (6, 6)


# ---- the measurement script ----------------------------------------------------------------------------------------

def _ev():
    sys.path.insert(0, str(_B))
    try:
        m = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(m)
    finally:
        sys.path.remove(str(_B))
    return m


def test_the_script_exits_with_2_on_missing_empty_or_wrong_data(tmp_path):
    ev = _ev()
    assert ev.main(["agg", "--seeds", "777", "--out", str(tmp_path), "--skip-time"]) == 2           # missing
    assert ev.main(["agg", "--seeds", "694871", "--out", str(tmp_path), "--skip-time"]) == 2        # not a tuning seed
    for size in ev.SIZES:
        for tilt in ev.TILTS:
            for lab in ("main", "new"):
                meta = dict(label=lab, seed=777, size=size, tilt=tilt)
                pickle.dump(dict(meta=meta, rows=[]), open(tmp_path / f"gen_{lab}_777_{size}_{tilt}.pkl", "wb"))
    assert ev.main(["agg", "--seeds", "777", "--out", str(tmp_path), "--skip-time"]) == 2           # empty
    pickle.dump(dict(meta=dict(label="main", seed=778, size=48, tilt=0), rows=[]),
                open(tmp_path / "gen_main_778_48_0.pkl", "wb"))
    assert ev.main(["agg", "--seeds", "777", "--out", str(tmp_path), "--skip-time"]) == 2           # another seed mixed in


def test_final_needs_both_final_seeds_and_the_time_passes_come_from_the_trees_gen_used(tmp_path):
    ev = _ev()
    f0, f1 = map(str, ev.FINAL_SEEDS)
    assert ev.main(["agg", "--seeds", f0, "--out", str(tmp_path), "--skip-time", "--final"]) == 2     # one of the two
    assert ev.main(["agg", "--seeds", f0, "777", "--out", str(tmp_path), "--skip-time", "--final"]) == 2
    assert ev.main(["agg", "--seeds", f0, f1, "--out", str(tmp_path), "--skip-time", "--final"]) == 2   # both, but no data (nothing is run)
    for lab, src in (("main", "/m/src"), ("new", "/n/src")):
        for size in ev.SIZES:
            for tilt in ev.TILTS:
                meta = dict(label=lab, seed=777, size=size, tilt=tilt, src=src)
                pickle.dump(dict(meta=meta, rows=[]), open(tmp_path / f"gen_{lab}_777_{size}_{tilt}.pkl", "wb"))
        for n in range(3):
            pickle.dump(dict(label=lab, seeds=[777], src=src, ms={("k",): 1.0}), open(tmp_path / f"time_{lab}_{n}.pkl", "wb"))
    T = ev.load_time(tmp_path, [777], False)
    assert set(T) == {"main", "new"}
    pickle.dump(dict(label="new", seeds=[777], src="/m/src", ms={("k",): 1.0}), open(tmp_path / "time_new_1.pkl", "wb"))
    with pytest.raises(ev.DataError):
        ev.load_time(tmp_path, [777], False)                      # a pass of `new` run with main's tree


def _jm():
    spec = importlib.util.spec_from_file_location("eval_bend_jump", _B / "eval_bend_jump.py")
    sys.path.insert(0, str(_B))
    try:
        jm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(jm)
    finally:
        sys.path.remove(str(_B))
    return jm


def _jump_files(jm, out, seed=777, label_src=(("main", "/m/src"), ("new", "/n/src")), cfgs=None, frames=4, scenes=2, jumps=None):
    """Writes small `jump_*` files by hand: every scene has `frames` frames, whose rotation moves by `jumps[label]` degrees at the 2nd frame."""
    cfgs = range(len(jm.CFG)) if cfgs is None else cfgs
    jumps = jumps or dict(main=3.0, new=0.0)
    for lab, src in label_src:
        rows = []
        for j in cfgs:
            spec, size, tilt = jm.CFG[j]
            for i in range(scenes):
                seq = []
                for f in range(frames):
                    a = np.radians(jumps[lab] if f >= 1 else 0.0)
                    R = cv2.Rodrigues(np.array([0.0, 0.0, a]))[0]
                    seq.append(dict(used=f >= 1, ra=R, ta=np.ones(3), rb=R, tb=np.ones(3)))
                rows.append(dict(spec=spec, size=size, tilt=tilt, i=i, Rt=np.eye(3), seq=seq))
        pickle.dump(dict(seed=seed, label=lab, src=src, scenes=scenes, frames=frames, rows=rows), open(pathlib.Path(out) / f"jump_{lab}_{seed}.pkl", "wb"))


def test_the_jump_script_takes_tuning_seeds_only_and_summarizes(tmp_path, capsys, monkeypatch):
    jm = _jm()
    assert jm.main(["gen", "--label", "new", "--seeds", "204983", "--out", str(tmp_path)]) == 2
    assert jm.main(["sum", "--seeds", "777", "--out", str(tmp_path)]) == 2                    # no data
    cfg = [str(j) for j in jm.A10_CFG + jm.A11_CFG]
    for lab, src in (("main", "/m/st.py"), ("new", "/n/st.py")):                              # one tree stands for both labels here
        monkeypatch.setattr(jm.st, "__file__", src)
        assert jm.main(["gen", "--label", lab, "--seeds", "777", "--scenes", "1", "--frames", "3", "--cfg", *cfg, "--out", str(tmp_path)]) == 0
    assert jm.main(["sum", "--seeds", "777", "--out", str(tmp_path)]) in (0, 1)
    out = capsys.readouterr().out
    assert "全体" in out and "| A10 |" in out and "| A11 |" in out


def test_the_jump_script_needs_final_for_the_final_seeds_and_both_of_them(tmp_path):
    jm = _jm()
    f0, f1 = map(str, jm.FINAL_SEEDS)
    assert jm.main(["gen", "--label", "new", "--seeds", f0, "--out", str(tmp_path)]) == 2      # refused without --final
    assert jm.main(["sum", "--seeds", f0, f1, "--out", str(tmp_path)]) == 2
    assert jm.main(["sum", "--seeds", f0, "--final", "--out", str(tmp_path)]) == 2             # one of the two
    assert jm.main(["sum", "--seeds", f0, "777", "--final", "--out", str(tmp_path)]) == 2
    assert jm.main(["sum", "--seeds", f0, f1, "--final", "--out", str(tmp_path)]) == 2         # both, but no data (nothing is run)


def test_jump_sum_final_needs_the_full_number_of_scenes_and_frames(tmp_path):
    jm = _jm()
    n = len(jm.CFG)
    for kw, code in ((dict(), 0), (dict(scenes=jm.SCENES - 1), 2), (dict(frames=jm.FRAMES - 1), 2), (dict(cfgs=range(n - 1)), 2), (dict(cfgs=[j for j in range(n) if j != 6]), 2)):
        for s in jm.FINAL_SEEDS:
            _jump_files(jm, tmp_path, seed=s, **{**dict(scenes=jm.SCENES, frames=jm.FRAMES), **kw})
        assert jm.main(["sum", "--seeds", *map(str, jm.FINAL_SEEDS), "--final", "--out", str(tmp_path)]) == code, kw


def test_jump_sum_judges_a_clean_pair_and_rejects_every_broken_one(tmp_path, capsys):
    jm = _jm()
    _jump_files(jm, tmp_path)
    assert jm.main(["sum", "--seeds", "777", "--out", str(tmp_path)]) == 0                    # 3 degree jumps of main are gone in new
    assert "合格" in capsys.readouterr().out
    _jump_files(jm, tmp_path, jumps=dict(main=3.0, new=3.0))
    assert jm.main(["sum", "--seeds", "777", "--out", str(tmp_path)]) == 1                    # no better than main: not passed, but judged
    # a setting of A11 missing from new
    _jump_files(jm, tmp_path, label_src=(("main", "/m/src"),))
    _jump_files(jm, tmp_path, label_src=(("new", "/n/src"),), cfgs=jm.A10_CFG)
    assert jm.main(["sum", "--seeds", "777", "--out", str(tmp_path)]) == 2
    # a setting of A11 missing from both
    _jump_files(jm, tmp_path, cfgs=jm.A10_CFG)
    assert jm.main(["sum", "--seeds", "777", "--out", str(tmp_path)]) == 2
    # new has fewer frames, then fewer scenes
    _jump_files(jm, tmp_path, label_src=(("main", "/m/src"),))
    _jump_files(jm, tmp_path, label_src=(("new", "/n/src"),), frames=3)
    assert jm.main(["sum", "--seeds", "777", "--out", str(tmp_path)]) == 2
    _jump_files(jm, tmp_path, label_src=(("new", "/n/src"),), scenes=1)
    assert jm.main(["sum", "--seeds", "777", "--out", str(tmp_path)]) == 2
    # the same tree for both
    _jump_files(jm, tmp_path, label_src=(("main", "/m/src"), ("new", "/m/src")))
    assert jm.main(["sum", "--seeds", "777", "--out", str(tmp_path)]) == 2
    # the same scenes twice (a whole-range file and a `--cfg` file)
    _jump_files(jm, tmp_path)
    shutil.copy(tmp_path / "jump_new_777.pkl", tmp_path / "jump_new_777_c45.pkl")
    assert jm.main(["sum", "--seeds", "777", "--out", str(tmp_path)]) == 2


def test_jump_sum_cannot_judge_when_main_has_no_pairs_and_notes_when_main_has_no_jumps(tmp_path, capsys):
    jm = _jm()
    _jump_files(jm, tmp_path, frames=1)                                                       # no pair of frames at all
    assert jm.main(["sum", "--seeds", "777", "--out", str(tmp_path)]) == 2
    _jump_files(jm, tmp_path, jumps=dict(main=0.0, new=0.0))                                   # main has no jump over 1 degree
    capsys.readouterr()
    assert jm.main(["sum", "--seeds", "777", "--out", str(tmp_path)]) == 0
    assert "0.8.0 が 0 なので" in capsys.readouterr().out
    _jump_files(jm, tmp_path, jumps=dict(main=0.0, new=3.0))
    assert jm.main(["sum", "--seeds", "777", "--out", str(tmp_path)]) == 1


def test_the_still_script_gens_both_sets_and_judges_a1_to_a9(tmp_path, capsys):
    ev = _ev()
    for lab in ("main", "new"):                                    # one tree stands for both labels: only the shape of the output is looked at
        for st_set in ("std", "extra"):
            assert ev.main(["gen", "--label", lab, "--seeds", "777", "--per", "2", "--set", st_set, "--out", str(tmp_path)]) == 0
    capsys.readouterr()
    assert ev.main(["agg", "--seeds", "777", "--out", str(tmp_path), "--skip-time", "--extra"]) in (0, 1)
    out = capsys.readouterr().out
    for a in ("A1", "A2", "A3", "A4", "A6", "C2 (A5)", "C4 (A5)", "C11 (A5)", "C5 (A7)", "C5d (A7)", "C10 (A7)", "C14 (A8)", "C8 (A9)", "C9 (A9)"):
        assert f"| {a} |" in out, a
    assert ev.main(["agg", "--seeds", "777", "--out", str(tmp_path), "--skip-time"]) in (0, 1)       # the standard set alone
    assert "| A3 |" not in capsys.readouterr().out
    f0, f1 = map(str, ev.FINAL_SEEDS)                                # --final: --extra and the time passes are a must
    assert ev.main(["agg", "--seeds", f0, f1, "--final", "--out", str(tmp_path), "--skip-time", "--extra"]) == 2
    assert ev.main(["agg", "--seeds", f0, f1, "--final", "--out", str(tmp_path), "--extra"]) == 2       # no data, but also no time passes
    assert ev.main(["agg", "--seeds", f0, f1, "--final", "--out", str(tmp_path)]) == 2


def test_the_exit_code_of_the_still_script_is_decided_by_the_rows_of_a1_to_a9_only(tmp_path, capsys, monkeypatch):
    ev = _ev()
    for lab in ("main", "new"):
        assert ev.main(["gen", "--label", lab, "--seeds", "777", "--per", "2", "--out", str(tmp_path)]) == 0
    real = ev.judge
    for fail_a in (False, True):
        def judge(*a, fail_a=fail_a, **k):
            res, info = real(*a, **k)
            res = [(n, c, m, x, (n != "A1" or not fail_a) if ev.is_a(n) else False) for n, c, m, x, ok in res]     # every C row fails
            return res, info
        monkeypatch.setattr(ev, "judge", judge)
        capsys.readouterr()
        code = ev.main(["agg", "--seeds", "777", "--out", str(tmp_path), "--skip-time"])
        out = capsys.readouterr().out
        assert code == (1 if fail_a else 0)
        assert "参考: " in out and "| A1 |" in out



# ---- a waving sheet is not a cylinder ---------------------------------------------------------------------------------

def test_corners_of_the_waving_sheet_read_do_not_count_as_a_bend():
    n = used = 0
    for i in range(25):
        d, Km, _ = _bent(777, 48, 0, "wave0.02/1@0", i)
        n += _used(d, Km)                                           # plane corners moved by a smooth read: the fit may run
        d._plane = d._plane.view(st._WavePlane)
        used += _used(d, Km)
    assert n >= 3 and used == 0


def test_detect_marks_the_plane_of_a_waving_sheet_and_the_fit_is_not_used(monkeypatch):
    sys.path.insert(0, str(_B))
    try:
        spec = importlib.util.spec_from_file_location("eval_curved_wave", _B / "eval_curved_wave.py")
        ew = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ew)
    finally:
        sys.path.remove(str(_B))

    def boom(*a, **k):
        raise AssertionError("the cylinder fit ran on a waving sheet")
    monkeypatch.setattr(_bend, "fit", boom)
    marked = 0
    for i in range(8):
        img, geo, tid = ew.make_image(777, ("wave0.02/0.5@45", "", 96, 0), i)
        for d in st.detect(img):
            if d.id == tid and np.linalg.norm(np.asarray(d.corners).mean(0) - geo["center"]) < 0.3 * 96:
                marked += isinstance(d._plane, st._WavePlane)
                d.pose(Km_of(geo), None, SIZE)
    assert marked >= 5


def test_the_mark_of_a_waving_sheet_stays_when_a_lens_maps_the_crop_back():
    d, Km, _ = _bent(777, 48, 0, "wave0.02/1@0", 0)
    lens = st.lens.Brown(Km, [-0.1, 0.01, 0, 0])
    v = st.lens.view(lens, d.corners.mean(0), 80.)
    plain = np.asarray(d._plane)
    for kind in (np.ndarray, st._WavePlane):
        e = copy.copy(d)
        e._plane = plain.view(kind)
        assert st.lens._back(lens, v, e, st.lens.to_image(lens, v, d.saddles), st.lens.to_image(lens, v, d.corners))
        assert type(e._plane) is kind
        assert np.allclose(e._plane, st.lens.to_image(lens, v, plain))


def Km_of(geo):
    return np.array([[800.0, 0, 640], [0, 800.0, 360], [0, 0, 1]])


def test_a_blurred_flat_tag_squeezed_to_a_rhombus_does_not_use_the_surface_pose():
    sys.path.insert(0, str(_B))
    try:
        spec = importlib.util.spec_from_file_location("eval_curved_wave", _B / "eval_curved_wave.py")
        ew = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ew)
    finally:
        sys.path.remove(str(_B))
    cv2.setRNGSeed(1)
    for i in (280, 281, 282):
        img, geo, tid = ew.make_image(246801, ("flat", "blur1", 96, 45), i)
        for d in st.detect(img):
            if d.id == tid and np.linalg.norm(np.asarray(d.corners).mean(0) - geo["center"]) < 0.3 * 96:
                Km = np.array([[800.0, 0, 640], [0, 800.0, 360], [0, 0, 1]])
                assert not _used(d, Km)
                assert np.array_equal(d.pose(Km, None, SIZE)[0], d.poses(Km, None, SIZE)[0][0])


# ---- a sheet whose curvature changes along the bend is not a cylinder (#245) --------------------------------------------

_GX, _GW = np.polynomial.legendre.leggauss(64)


def _varying(x, phi, k, k1, k2, size):
    """Points (B, N, 3) of the sheet whose angle along the bend is k s + k1 s^2 / 2 + k2 s^3 / 3 (lengths kept), by a fine quadrature."""
    ex, ey = np.cos(phi)[:, None], np.sin(phi)[:, None]
    s = x[..., 0] * ex + x[..., 1] * ey
    v = -x[..., 0] * ey + x[..., 1] * ex
    t = s[..., None] * (_GX + 1) / 2
    th = k * t + k1 * t ** 2 / 2 + k2 * t ** 3 / 3
    X = (np.cos(th) * _GW).sum(-1) * s / 2
    Z = (np.sin(th) * _GW).sum(-1) * s / 2
    return np.stack([X * ex - v * ey, X * ey + v * ex, Z], -1) * size


def _project(P, R, T, Km):
    q = P @ R.T + T
    return np.c_[Km[0, 0] * q[:, 0] / q[:, 2] + Km[0, 2], Km[1, 1] * q[:, 1] / q[:, 2] + Km[1, 2]]


def _wavy_scene(k, k1, k2, phi=0.6, size=0.1, noise=0.0, seed=0, tid=16):
    mod = st._SADDLES[tid]
    R0 = cv2.Rodrigues(np.array([0.5, -0.35, 0.1]))[0]
    T0 = np.array([0.3, 0.15, size * 9.0])
    Km = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])
    P = _varying(((mod - 5) / 10)[None], np.array([phi]), k, k1, k2, size)[0]
    pts = _project(P, R0, T0, Km) + np.random.default_rng(seed).normal(0, noise, (len(mod), 2))
    return tid, mod, pts, Km


def test_the_two_shape_columns_match_central_differences_of_a_sheet_with_changing_curvature():
    rng = np.random.default_rng(245)
    B, size = 3, 0.1
    m = st._SADDLES[16]
    x = np.broadcast_to((m - 5) / 10, (B,) + m.shape)
    R = _bend.rodrigues(rng.normal(0, .4, (B, 3)))
    T = np.c_[rng.normal(0, .01, (B, 2)), rng.uniform(.6, 1, B)]
    phi, k = rng.uniform(-3, 3, B), np.array([0.8, -1.3, 0.5])
    Km = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])
    p = np.stack([np.stack([_project(_varying(x[b:b + 1], phi[b:b + 1], k[b], 0, 0, size)[0], R[b], T[b], Km)[:, c]
                            for c in (0, 1)]) for b in range(B)]) + rng.normal(0, 1.0, (B, 2, len(m)))
    for b in range(B):
        r, J = _bend.shape_jac(R[b:b + 1], T[b:b + 1], phi[b:b + 1], k[b:b + 1], m, p[b].T, Km, size)
        r8, J8 = _bend.resjac(R[b:b + 1], T[b:b + 1], phi[b:b + 1], k[b:b + 1], x[b:b + 1], p[b][None], Km, size)
        assert J.shape == (1, 2 * len(m), 10) and np.array_equal(J[..., :8], J8) and np.array_equal(r, r8)
        e = 1e-5
        for col, kw in ((8, "k1"), (9, "k2")):
            def f(s):
                a = dict(k1=0.0, k2=0.0)
                a[kw] = s
                P = _varying(x[b:b + 1], phi[b:b + 1], k[b], a["k1"], a["k2"], size)[0]
                u = _project(P, R[b], T[b], Km)
                return np.stack([u[:, 0] - p[b][0], u[:, 1] - p[b][1]], -1).reshape(-1)
            num = (f(e) - f(-e)) / (2 * e)
            assert np.allclose(num, J[0, :, col], rtol=1e-3, atol=1e-3 * np.abs(J[0, :, col]).max()), (b, col)


def test_q_is_one_for_a_cylinder_and_large_for_a_sheet_whose_curvature_changes():
    size = 0.1
    qc, qw = [], []
    for seed in range(8):
        for k1, k2, out in ((0.0, 0.0, qc), (0.0, 8.0, qw)):
            tid, mod, pts, Km = _wavy_scene(0.6, k1, k2, noise=0.05, seed=seed)
            d = _det(tid, mod, pts)
            sols = d.poses(Km, None, size)
            rms, Rf, T, kk, q = _bend.fit(mod, pts, Km, size, sols, st._curved_fit, st.M)
            out.append(q)
    assert np.median(qc) < 1.05 and np.mean(np.array(qc) < 1.10) >= 0.85
    assert min(qw) > 1.10
    tid, mod, pts, Km = _wavy_scene(0.6, 0.0, 0.0)
    d = _det(tid, mod, pts)
    assert _bend.fit(mod, pts, Km, size, d.poses(Km, None, size), st._curved_fit, st.M)[4] < 1.0001      # no residual: q = 1


def test_a_sheet_whose_curvature_changes_gets_the_plane_pose_and_only_the_shape_test_does_it(monkeypatch):
    for k2 in (6.0, 8.0, 10.0, 14.0):
        tid, mod, pts, Km = _wavy_scene(0.5, 0.0, k2, noise=0.0, seed=0)
        d = _det(tid, mod, pts)
        monkeypatch.setattr(st, "_BEND_SHAPE", 1e9)
        if _used(d, Km):
            break
    else:
        raise AssertionError("no scene passes the rms and ratio tests without the shape test")
    cyl = d.pose(Km, None, 0.1)
    monkeypatch.setattr(st, "_BEND_SHAPE", 1.10)
    assert not _used(d, Km)
    pose, poses, cov = d.pose(Km, None, 0.1), d.poses(Km, None, 0.1), d.pose_cov(Km, None, 0.1)
    assert not np.array_equal(pose[0], cyl[0])
    monkeypatch.setattr(st, "_BEND_RMS", 0.0)                          # the plane's value: the cylinder is never tried
    plane = d.pose(Km, None, 0.1), d.poses(Km, None, 0.1), d.pose_cov(Km, None, 0.1)
    assert all(np.array_equal(a, b) for a, b in zip(pose, plane[0]))
    assert all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2] for a, b in zip(poses, plane[1]))
    assert np.array_equal(cov[0], plane[2][0]) and cov[1] == plane[2][1]


# ---- Tracker: the median of the last frames of an ID decides ---------------------------------------------------------

@pytest.fixture
def scripted_q(monkeypatch):
    """The cylinder tag of `_scene` with the `q` of every fit set by `cur["q"]`, and a Tracker that has seen no frame."""
    cur = dict(q=1.0, n=0)
    real = _bend.fit

    def fit(*a, **k):
        cur["n"] += 1
        return real(*a, **k)[:4] + (cur["q"],)
    monkeypatch.setattr(_bend, "fit", fit)
    tid, mod, pts, Km, R0, T0 = _scene(0.6, 1.2, 0.1)
    d = _det(tid, mod, pts)
    trk = st.Tracker(K=Km, dist=None, size=0.1)
    return cur, d, Km, trk


def _step(trk, cur, d, q):
    cur["q"] = q
    trk.tracks = [d]
    trk._update_poses([d])
    return trk.pose(d)


def test_tracker_first_frame_of_an_id_is_d_pose_even_when_q_is_high(scripted_q):
    cur, d, Km, trk = scripted_q
    for q in (1.0, 1.5):
        trk = st.Tracker(K=Km, dist=None, size=0.1)
        cur["q"] = q
        r, t = _step(trk, cur, d, q)
        r0, t0 = d.pose(Km, None, 0.1)
        assert np.array_equal(r, r0) and np.array_equal(t, t0)
        assert (q == 1.0) == _used(d, Km)


def test_tracker_ignores_one_outlier_frame_but_follows_a_lasting_change(scripted_q):
    cur, d, Km, trk = scripted_q
    cyl = _step(trk, cur, d, 1.0)
    assert _used(d, Km)
    got = [np.array_equal(_step(trk, cur, d, q)[0], cyl[0]) for q in (1.0, 1.5, 1.0, 1.0)]
    assert got == [True, True, True, True]                      # the frame with q = 1.5 alone does not switch it off
    got = [np.array_equal(_step(trk, cur, d, q)[0], cyl[0]) for q in (1.5, 1.5, 1.5)]
    assert got == [True, False, False]                          # the median of the last 5: 1.0 1.0 1.5 1.5 1.5 -> 1.5
    assert trk._shape[d.id] == [1.0, 1.0, 1.5, 1.5, 1.5]        # only the last `_BEND_SHAPE_N`
    back = [np.array_equal(_step(trk, cur, d, q)[0], cyl[0]) for q in (1.0, 1.0, 1.0)]
    assert back == [False, False, True]


def test_tracker_forgets_an_id_that_is_gone_and_the_same_id_twice(scripted_q):
    cur, d, Km, trk = scripted_q
    for q in (1.0, 1.0, 1.0):
        _step(trk, cur, d, q)
    assert len(trk._shape[d.id]) == 3
    trk.tracks = []
    trk._update_poses([])
    assert trk._shape == {}
    cyl = _step(trk, cur, d, 1.0)
    assert not np.array_equal(_step(trk, cur, d, 1.5)[0], cyl[0])         # the old values are gone: the median of 1.0, 1.5 is 1.25
    assert trk._shape[d.id] == [1.0, 1.5]
    e = copy.copy(d)
    cur["q"] = 1.5
    trk.tracks = [d, e]
    trk._update_poses([d, e])
    assert d.id not in trk._shape and d.id not in trk._mem               # no memory for an ID that is there twice
    plane = trk.pose(d)
    assert np.array_equal(plane[0], trk.pose(e)[0]) and not np.array_equal(plane[0], cyl[0])
    cur["q"] = 1.0
    trk.tracks = [d]
    trk._update_poses([d])
    assert trk._shape[d.id] == [1.0]                                     # begun again


def test_two_tags_of_one_id_ignore_the_memory_and_are_judged_by_their_own_q(scripted_q):
    cur, d, Km, trk = scripted_q
    for q in (1.0, 1.0, 1.0):
        _step(trk, cur, d, q)
    cyl = trk.pose(d)
    e = copy.copy(d)
    cur["q"] = 1.5                                  # the memory says "cylinder" (median 1.0), the frame says "not a cylinder"
    trk.tracks = [d, e]
    trk._update_poses([d, e])
    for x in (d, e):
        r, t = trk.pose(x)
        r0, t0 = x.pose(Km, None, 0.1)
        assert np.array_equal(r, r0) and np.array_equal(t, t0)      # the same as `d.pose()`, which judges by this frame's q alone
        assert not np.array_equal(r, cyl[0])
    assert d.id not in trk._shape


def test_tracker_does_not_remember_a_frame_where_no_bend_was_seen(scripted_q):
    cur, d, Km, trk = scripted_q
    _step(trk, cur, d, 1.0)
    plane = d._plane
    d._plane = None                                                     # no bend seen in this frame: the fit does not run
    n = cur["n"]
    _step(trk, cur, d, 1.5)
    assert cur["n"] == n and trk._shape[d.id] == [1.0]
    d._plane = plane
    _step(trk, cur, d, 1.0)
    assert trk._shape[d.id] == [1.0, 1.0]


def test_asking_the_tracker_twice_does_not_move_its_memory(scripted_q):
    cur, d, Km, trk = scripted_q
    for q in (1.0, 1.0, 1.5):
        _step(trk, cur, d, q)
    n, mem = cur["n"], copy.deepcopy(trk._shape)
    a, b = trk.pose(d), trk.pose(d)
    c1, c2 = trk.pose_cov(d), trk.pose_cov(d)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and np.array_equal(c1[0], c2[0])
    assert cur["n"] == n and trk._shape == mem                          # no fit, no new value
    assert not np.array_equal(a[0], _step(trk, cur, d, 1.5)[0])          # one more frame does move it (1.0 1.0 1.5 1.5)


def test_tracker_with_shape_memory_copies_and_pickles(scripted_q):
    cur, d, Km, trk = scripted_q
    for q in (1.0, 1.5):
        _step(trk, cur, d, q)
    for other in (copy.deepcopy(trk), pickle.loads(pickle.dumps(trk))):
        assert other._shape == trk._shape and other._shape is not trk._shape
    old = pickle.loads(pickle.dumps(trk))
    del old._shape                                                      # a Tracker pickled before #245
    old.tracks = [d]
    old._update_poses([d])
    assert old._shape[d.id] == [1.5]
