"""#231: `Detection.pose()` of a sheet seen to be bent is the pose of a cylinder fitted to its measured saddles.

Everything else (a flat tag, a tag whose bend was not seen, `poses()` values, `pose_cov`, `detect`) is as before. The tags
here are made from points (`pc.project`, no rendering), with `_plane` set apart from `corners` where the sheet "was seen bent".
"""
import copy
import importlib.util
import pathlib
import pickle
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
        rms, Rf, T, kk = _bend.fit(mod, pts, Km, size, sols, st._curved_fit, st.M)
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
    assert ev.main(["agg", "--seeds", "204983", "--out", str(tmp_path), "--skip-time", "--final"]) == 2     # one of the two
    assert ev.main(["agg", "--seeds", "204983", "777", "--out", str(tmp_path), "--skip-time", "--final"]) == 2
    assert ev.main(["agg", "--seeds", "204983", "371029", "--out", str(tmp_path), "--skip-time", "--final"]) == 2   # both, but no data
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


def test_the_jump_script_takes_tuning_seeds_only_and_summarizes(tmp_path, capsys):
    spec = importlib.util.spec_from_file_location("eval_bend_jump", _B / "eval_bend_jump.py")
    sys.path.insert(0, str(_B))
    try:
        jm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(jm)
    finally:
        sys.path.remove(str(_B))
    assert jm.main(["gen", "--seeds", "204983", "--out", str(tmp_path)]) == 2
    assert jm.main(["sum", "--seeds", "777", "--out", str(tmp_path)]) == 2                    # no data
    assert jm.main(["gen", "--seeds", "777", "--scenes", "1", "--frames", "3", "--out", str(tmp_path)]) == 0
    assert jm.main(["sum", "--seeds", "777", "--out", str(tmp_path)]) == 0
    assert "全体" in capsys.readouterr().out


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
