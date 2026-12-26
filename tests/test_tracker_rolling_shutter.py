"""#223: Tracker(rolling_shutter=...) corrects pose() for a camera that reads the image row by row.

Synthetic frames come from benchmarks/eval_rs_correct.py (a 1280 x 720 frame with a 160 px tag, panned 72 px per readout)."""
import functools
import importlib.util
import pathlib

import numpy as np
import pytest

import saddletag as st

_B = pathlib.Path(__file__).resolve().parents[1] / "benchmarks"
_spec = importlib.util.spec_from_file_location("eval_rs_correct", _B / "eval_rs_correct.py")
er = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(er)
rs, ed = er.rs, er.ed
SIZE = er.SIZE
SEED = 20231


@functools.lru_cache(maxsize=None)
def _seq(mo, frames, size=160, tilt=0, i=0):
    """(images, K, tag id, truth pose at the last frame) of `mo` at the frames `frames`."""
    sc, ids = rs.make_scene(SEED, size, tilt, i)
    tid = ids["SaddleTag"]
    mod = ed.modules_of("SaddleTag", tid)
    rng = np.random.default_rng([SEED, size, tilt, i])
    S = er.Scene(sc, mo, rng.uniform(0, 2 * np.pi))
    imgs = [rs.noisy(S.render(mod, f), er.SIGMA, int(rng.integers(1, 2 ** 31 - 1))) for f in frames]
    return tuple(imgs), sc["K"], tid, S.truth(frames[-1])


def _tag(ds, tid):
    g = [d for d in ds if d.id == tid]
    return g[0] if g else None


def _feed(tr, imgs, tid, dts=None):
    """Poses (rvec, tvec) of the tag after each image (None where it was not found)."""
    out = []
    for k, img in enumerate(imgs):
        ds = tr.update(img) if dts is None else tr.update(img, dts[k])
        d = _tag(ds, tid)
        out.append(None if d is None else tr.pose(d))
    return out


def _rot_err(pose, truth):
    return rs.pose_diff(er.to_pose(pose), truth)[0]


def _rot_between(a, b):
    return rs.pose_diff(er.to_pose(a), er.to_pose(b))[0]


# ---- 1. checks
@pytest.mark.parametrize("bad", [True, "1", float("nan"), float("inf"), 1.5, -1.5, [0.5]])
def test_bad_ratio_is_rejected(bad):
    K = np.eye(3)
    with pytest.raises(ValueError):
        st.Tracker(K=K, size=SIZE, rolling_shutter=bad)


def test_ratio_needs_K_and_size():
    with pytest.raises(ValueError):
        st.Tracker(rolling_shutter=0.5)
    with pytest.raises(ValueError):
        st.Tracker(K=np.eye(3), rolling_shutter=0.5)
    st.Tracker(rolling_shutter=0)
    st.Tracker(rolling_shutter=None)
    st.Tracker(K=np.eye(3), size=SIZE, rolling_shutter=-1)
    st.Tracker(K=np.eye(3), size=SIZE, rolling_shutter=1)


@pytest.mark.parametrize("bad", [0, -1.0, float("nan"), float("inf"), True, "1"])
@pytest.mark.parametrize("r", [None, 0, 1.0])
def test_bad_dt_is_rejected(bad, r):
    tr = st.Tracker(K=np.eye(3), size=SIZE, rolling_shutter=r)
    with pytest.raises(ValueError):
        tr.update(np.zeros((64, 64), np.uint8), bad)
    assert tr.n == 0         # nothing was done


# ---- 2. off by default
def test_off_is_the_old_path_and_leaves_the_detections_alone(monkeypatch):
    imgs, K, tid, _ = _seq("h72", (-3, -2, -1, 0))
    a = st.Tracker(K=K, size=SIZE)
    b = st.Tracker(K=K, size=SIZE, rolling_shutter=None)
    z = st.Tracker(K=K, size=SIZE, rolling_shutter=0)
    on = st.Tracker(K=K, size=SIZE, rolling_shutter=1.0)
    calls = []
    real = st._rs_corrected
    monkeypatch.setattr(st, "_rs_corrected", lambda *x: calls.append(1) or real(*x))
    for img in imgs:
        da, db, dz, do = a.update(img), b.update(img), z.update(img), on.update(img)
        assert er.same_detections(da, db) and er.same_detections(da, dz) and er.same_detections(da, do)
        pa = [a.pose(d) for d in da]
        for t, ds in ((b, db), (z, dz)):
            for p, d in zip(pa, ds):
                q = t.pose(d)
                assert np.array_equal(p[0], q[0]) and np.array_equal(p[1], q[1])
    assert len(calls) == 3          # the tracker that was asked to correct: frames 2, 3 and 4 only; the others never


# ---- 3. it works, 4. it does no harm
def test_moving_tag_pose_error_falls_to_a_fifth():
    imgs, K, tid, truth = _seq("h72", (-3, -2, -1, 0))
    plain = _feed(st.Tracker(K=K, size=SIZE), imgs, tid)[-1]
    fixed = _feed(st.Tracker(K=K, size=SIZE, rolling_shutter=1.0), imgs, tid)[-1]
    assert plain is not None and fixed is not None
    assert _rot_err(plain, truth) > 5.0
    assert _rot_err(fixed, truth) < _rot_err(plain, truth) / 5


def test_still_tag_is_not_changed():
    imgs, K, tid, truth = _seq("static", (-3, -2, -1, 0))
    plain = _feed(st.Tracker(K=K, size=SIZE), imgs, tid)
    fixed = _feed(st.Tracker(K=K, size=SIZE, rolling_shutter=1.0), imgs, tid)
    assert all(p is not None for p in plain)
    for p, f in zip(plain, fixed):
        assert _rot_between(p, f) < 0.05


# ---- 5. history
def test_history_first_frame_lost_frame_and_double_id():
    imgs, K, tid, _ = _seq("h72", (-3, -2, -1, 0))
    tr = st.Tracker(K=K, size=SIZE, rolling_shutter=1.0)
    d = _tag(tr.update(imgs[0]), tid)
    assert d is not None
    p, q = tr.pose(d), d.pose(K, None, SIZE)
    assert np.array_equal(p[0], q[0]) and np.array_equal(p[1], q[1])        # first frame: not corrected
    tr.update(imgs[1])
    assert len(tr._rs[tid]) == 2
    tr.update(np.full_like(imgs[0], 128))                                    # the tag is missing from one update(): history is gone
    assert tid not in tr._rs and tid not in tr._mem
    plain = st.Tracker(K=K, size=SIZE)
    plain.update(imgs[0]), plain.update(imgs[1]), plain.update(np.full_like(imgs[0], 128))
    d1, d2 = _tag(tr.update(imgs[2]), tid), _tag(plain.update(imgs[2]), tid)
    assert d1 is not None and d2 is not None
    assert np.array_equal(tr.pose(d1)[0], plain.pose(d2)[0]) and np.array_equal(tr.pose(d1)[1], plain.pose(d2)[1])

    # the same ID twice in one frame: not corrected, history dropped
    tr = st.Tracker(K=K, size=SIZE, rolling_shutter=1.0, redetect_every=1)
    tr.update(imgs[0]), tr.update(imgs[1])
    img = imgs[2]
    assert _tag(tr.update(img), tid) is not None and tid in tr._rs
    two = imgs[3].copy()
    d3 = _tag(st.detect(imgs[3]), tid)
    assert d3 is not None
    cx, cy = (int(v) for v in d3.corners.mean(0))
    crop = imgs[3][max(cy - 110, 0):cy + 110, max(cx - 110, 0):cx + 110]
    xs = 150 if cx > 640 else 900
    two[300:300 + crop.shape[0], xs:xs + crop.shape[1]] = crop
    out = tr.update(two)
    same = [d for d in out if d.id == tid]
    assert len(same) == 2
    for d in same:
        p, q = tr.pose(d), d.pose(K, None, SIZE)
        assert np.allclose(p[0], q[0], atol=1e-9) and np.allclose(p[1], q[1], atol=1e-9)
    assert tid not in tr._rs


# ---- 6. dt
def test_dt_after_a_dropped_frame():
    imgs, K, tid, truth = _seq("h72", (-6, -5, -4, -3, -2, -1, 0))
    full = _feed(st.Tracker(K=K, size=SIZE, rolling_shutter=1.0), imgs, tid)[-1]
    skip = imgs[0::2]
    two = _feed(st.Tracker(K=K, size=SIZE, rolling_shutter=1.0), skip, tid, dts=[1.0, 2.0, 2.0, 2.0])[-1]
    bad = _feed(st.Tracker(K=K, size=SIZE, rolling_shutter=1.0), skip, tid)[-1]
    assert full is not None and two is not None and bad is not None
    assert _rot_between(full, two) < 0.3
    assert _rot_err(two, truth) < 0.5
    assert _rot_err(bad, truth) > 1.0           # without dt the velocity is taken twice as large: it overshoots


def test_dt_is_passed_the_right_way_round(monkeypatch):
    imgs, K, tid, _ = _seq("static", (0,))
    tr = st.Tracker(K=K, size=SIZE, rolling_shutter=0.5)
    seen = []
    real = st._rs_corrected
    monkeypatch.setattr(st, "_rs_corrected", lambda d, hist, r, h: seen.append([x[1] for x in hist]) or real(d, hist, r, h))
    for dt in (1.0, 2.0, 3.0, 0.5, 4.0):
        tr.update(imgs[0], dt)
    # frame 2: only the gap to frame 1 (2.0). Later: [gap to the last frame, gap between the last two]
    assert seen == [[2.0], [3.0, 2.0], [0.5, 3.0], [4.0, 0.5]]


# ---- 7. dist, curved, negative ratio
def test_dist_curved_and_negative_ratio():
    imgs, K, tid, truth = _seq("h72", (-3, -2, -1, 0))
    plain = _rot_err(_feed(st.Tracker(K=K, size=SIZE), imgs, tid)[-1], truth)
    for kw in (dict(dist=np.zeros(5)), dict(curved=True), dict(curved=False)):
        fixed = _feed(st.Tracker(K=K, size=SIZE, rolling_shutter=1.0, **kw), imgs, tid)[-1]
        assert fixed is not None and _rot_err(fixed, truth) < plain / 3, kw
    imgs, K, tid, truth = _seq("h72 r-1", (-3, -2, -1, 0))
    plain = _rot_err(_feed(st.Tracker(K=K, size=SIZE), imgs, tid)[-1], truth)
    fixed = _rot_err(_feed(st.Tracker(K=K, size=SIZE, rolling_shutter=-1.0), imgs, tid)[-1], truth)
    assert plain > 5.0 and fixed < plain / 5


# ---- 8. the detections are not touched
def test_correction_works_on_a_copy():
    imgs, K, tid, _ = _seq("h72", (-3, -2, -1, 0))
    tr = st.Tracker(K=K, size=SIZE)
    ds = [_tag(tr.update(img), tid) for img in imgs]
    assert all(d is not None for d in ds)
    d = ds[-1]
    before = (d.saddles.copy(), d.H.copy(), d.corners.copy(), [(m[0].copy(), m[1].copy()) for m in (getattr(d, "_meas", None), getattr(d, "_remeas", None)) if m is not None])
    hist = [(ds[-2].H, 1.0), (ds[-3].H, 1.0)]
    e = st._rs_corrected(d, hist, 1.0, 720)
    assert e is not d and e.H is d.H
    assert np.abs(e.saddles - d.saddles).max() > 1.0                                   # it did move something
    assert np.array_equal(d.saddles, before[0]) and np.array_equal(d.H, before[1]) and np.array_equal(d.corners, before[2])
    after = [m for m in (getattr(d, "_meas", None), getattr(d, "_remeas", None)) if m is not None]
    assert len(after) == len(before[3])
    for (m0, p0), (m1, p1) in zip(before[3], after):
        assert np.array_equal(m0, m1) and np.array_equal(p0, p1)
    for a in ("_meas", "_remeas"):
        m, q = getattr(d, a, None), getattr(e, a, None)
        if m is not None:
            assert q is not m and np.array_equal(q[0], m[0]) and not np.array_equal(q[1], m[1])


# ---- 9. the velocity
def _affine_H(s, c, V, T, r, h):
    """Homography (affine) of a plane whose points move as P(m, t) = s m + c + V t, read at T + r y / h (y = the row they appear in)."""
    q = r * V[1] / h
    a, b = s / (1 - q), (c[1] + V[1] * T) / (1 - q)
    return np.array([[s, V[0] * r * a / h, c[0] + V[0] * T + V[0] * r * b / h], [0, a, b], [0, 0, 1.0]])


MODS = np.array([[3.0, 4.0], [20.0, 9.0], [11.0, 25.0], [30.0, 31.0]])


@pytest.mark.parametrize("r", [0.0, 0.7, -0.5])
@pytest.mark.parametrize("dts", [(1.0, 1.0), (2.0, 1.0), (1.0, 3.0), (0.5, 2.5)])
def test_velocity_of_a_steady_motion_with_uneven_gaps(r, dts):
    h, V = 720.0, np.array([37.0, -21.0])
    d1, d2 = dts                                   # d1: now - previous, d2: previous - the one before
    T = [0.0, -d1, -d1 - d2]
    Hs = [_affine_H(3.0, (100.0, 300.0), V, t, r, h) for t in T]
    v = st._rs_velocity(Hs[0], [(Hs[1], d1), (Hs[2], d2)], r, h, MODS)
    assert np.allclose(v, V, atol=1e-9)
    assert np.allclose(st._rs_velocity(Hs[0], [(Hs[1], d1)], r, h, MODS), V, atol=1e-9)


@pytest.mark.parametrize("dts", [(1.0, 1.0), (2.0, 1.0), (1.0, 3.0), (0.5, 2.5)])
def test_velocity_of_a_steady_acceleration(dts):
    """No row delay (r = 0): P(t) = p + V0 t + A t^2 / 2, the velocity at t = 0 is V0. v is divided by the gap now - previous,
    u by the gap previous - the one before."""
    d1, d2 = dts
    V0, A = np.array([30.0, -10.0]), np.array([6.0, 4.0])

    def Hat(t):
        sh = V0 * t + A * t * t / 2
        return np.array([[2.0, 0, 50 + sh[0]], [0, 2.0, 80 + sh[1]], [0, 0, 1.0]])
    v = st._rs_velocity(Hat(0.0), [(Hat(-d1), d1), (Hat(-d1 - d2), d2)], 0.0, 720.0, MODS)
    assert np.allclose(v, V0, atol=1e-9)
    # one gap only: the mean velocity over it (the velocity half a gap ago)
    v1 = st._rs_velocity(Hat(0.0), [(Hat(-d1), d1)], 0.0, 720.0, MODS)
    assert np.allclose(v1, V0 - A * d1 / 2, atol=1e-9)
    # swapped gaps would be wrong when they differ
    if d1 != d2:
        w = st._rs_velocity(Hat(0.0), [(Hat(-d1), d2), (Hat(-d1 - d2), d1)], 0.0, 720.0, MODS)
        assert not np.allclose(w, V0, atol=1e-3)


def test_velocity_gives_up_when_two_sightings_are_almost_simultaneous():
    # a point that moves down by the whole image height in one frame interval, seen by a camera that reads upwards: gap 1 - 1 = 0
    H0 = np.array([[1.0, 0, 0], [0, 1.0, 100.0], [0, 0, 1.0]])
    H1 = np.eye(3)
    assert st._rs_velocity(H0, [(H1, 1.0)], -1.0, 100.0, MODS) is None
    assert st._rs_velocity(H0, [(H1, 1.0)], -1.0, 720.0, MODS) is not None
    assert st._rs_velocity(H0, [(H1, 1.0)], 1.0, 100.0, MODS) is not None
