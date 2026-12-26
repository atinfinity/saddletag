"""#217: on a small tilted tag the surface fit of `_meas` often gives no answer, and the plane solution picked can be the
wrong one of the two. `_refine` then also keeps the saddles measured again at the final `H` (`_remeas`), and
`Detection.pose()` asks them only when `_meas` gave no answer. Synthetic (benchmarks/eval_paper_curve scenes), seeds fixed."""
import pathlib
import pickle
import sys

import cv2
import numpy as np
import pytest

import saddletag as st
from saddletag import lens as sl

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "benchmarks"))
import eval_camera_still as ec  # noqa: E402
import eval_defocus as ed  # noqa: E402
import eval_paper_curve as pc  # noqa: E402

SIZE = pc.SIZE
FIELDS = ("id", "corners", "saddles", "obj_modules", "H", "hamming", "blur", "score", "iso", "fit")


def _scene(seed, size, tilt, cid, i, blur=0.0):
    cv2.setRNGSeed(seed * 1000 + i)                 # render() draws from OpenCV's global generator: fix it, not the test order
    sc, ids, phi0, sign = pc.scene_of(seed, size, tilt, i)
    geo = pc.geometry(sc, None if cid == "none" else pc.COND[cid], phi0, sign, st.M)
    mods = ed.modules_of("SaddleTag", ids["SaddleTag"])
    r = pc.render_curved(mods, sc, geo["prof"], geo["phi"], geo["light"])
    if blur:
        r = cv2.GaussianBlur(r, (0, 0), blur)
    img = ec.to_u8(r + pc.noise_for((pc.H0, pc.W0), size, tilt, i, 0))
    return img, sc["K"], geo["truth"][0], ids["SaddleTag"], geo["center"]


def _find(img, tid, center, size, **kw):
    ds = [d for d in st.detect(img, **kw) if d.id == tid and np.linalg.norm(d.corners.mean(0) - center) < 0.3 * size]
    return ds[0] if ds else None


def _rot(r, Rt):
    return float(np.degrees(np.arccos(np.clip((np.trace(cv2.Rodrigues(np.asarray(r, float))[0].T @ Rt) - 1) / 2, -1, 1))))


def _copy(d, **over):
    e = st.Detection()
    for f in st.Detection.__slots__:
        if hasattr(d, f):
            setattr(e, f, getattr(d, f))
    for k, v in over.items():
        setattr(e, k, v)
    return e


def _same(a, b):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, tuple):
        return all(_same(x, y) for x, y in zip(a, b))
    return np.array_equal(a, b)


@pytest.fixture(scope="module")
def fixed():
    """A 48 px tag on a curved sheet at 45 degrees (seed 777, cyl-0.8@0, image 25): no `_meas`, main picks the wrong solution."""
    img, Km, Rt, tid, c = _scene(777, 48, 45, "cyl-0.8@0", 25)
    d = _find(img, tid, c, 48)
    assert d is not None
    return d, img, Km, Rt, tid, c


def test_remeas_picks_the_right_solution_where_meas_has_no_answer(fixed):
    d, img, Km, Rt, *_ = fixed
    assert d._meas is None and d._remeas is not None and len(d._remeas[0]) >= st._PICK_MIN_PTS
    r, t = d.pose(Km, None, SIZE)
    assert _rot(r, Rt) < 20
    ps = d.poses(Km, None, SIZE)
    assert np.array_equal(ps[0][0], r) and np.array_equal(ps[0][1], t)           # poses()[0] is pose()
    assert len(ps) == 2 and _rot(ps[1][0], Rt) > 20                             # the other plane solution is the wrong one
    e = _copy(d, _remeas=None)                                                    # what main does
    assert _rot(e.pose(Km, None, SIZE)[0], Rt) > 20
    assert np.array_equal(e.poses(Km, None, SIZE)[1][0], r)                       # the value is one of the same two
    assert d._poses_ev(Km, None, SIZE)[1] is True


def test_remeas_changes_nothing_else(fixed, monkeypatch):
    """The detections are the same as when `_remeasure` does nothing: every other field bit for bit, and the count."""
    d, img, Km, Rt, *_ = fixed
    got = st.detect(img)
    assert any(x._remeas is not None for x in got)
    monkeypatch.setattr(st, "_remeasure", lambda *a, **k: None)
    ref = st.detect(img)
    assert len(got) == len(ref) and all(x._remeas is None for x in ref)
    for x, y in zip(got, ref):
        for f in FIELDS + ("_meas",):
            assert _same(getattr(x, f), getattr(y, f)), f
    obj = d.obj_modules.reshape(-1, 1, 2)
    pts, keep = st._measure(img, d.H, obj)                                        # the saddles `_remeas` holds: measured at the final H
    assert np.abs(pts[keep].reshape(-1, 2) - d._remeas[1]).max() < 1e-2
    assert np.array_equal(d.obj_modules[keep], d._remeas[0])


def test_remeasure_needs_twelve_points(fixed, monkeypatch):
    d, img, *_ = fixed
    real = st._measure
    obj = d.obj_modules.reshape(-1, 1, 2)
    for n, want in ((11, False), (12, True)):
        def meas(im, H, o, n=n):
            pts, keep = real(im, H, o)
            keep = np.zeros(len(o), bool)
            keep[:n] = True
            return pts, keep
        monkeypatch.setattr(st, "_measure", meas)
        e = _copy(d, _remeas=None)
        st._remeasure(img, e, obj, None)
        assert (e._remeas is not None) is want, n
        if want:
            assert len(e._remeas[0]) == 12


@pytest.fixture(scope="module")
def stale():
    """A tag with a `_meas` that the dense fit left behind (G2) and whose `_meas` gives no answer: 777, cyl-0.8@0, tilt 0, image 5."""
    img, Km, Rt, tid, c = _scene(777, 48, 0, "cyl-0.8@0", 5)
    d = _find(img, tid, c, 48)
    assert d is not None
    return d, img, Km, Rt


def test_a_stale_meas_is_measured_again_and_picked_at_ratio_1_3(stale):
    d, img, Km, Rt = stale
    assert d._meas is not None and d._remeas is not None and len(d._remeas[0]) >= st._PICK_MIN_PTS
    mod, pts = d._meas
    pr = cv2.perspectiveTransform(mod.reshape(-1, 1, 2).astype(np.float64), d.H).reshape(-1, 2)
    assert np.sqrt(((pts - pr) ** 2).sum(1).mean()) / st._geom(d.H)[1] >= st._PICK_STALE      # `_meas` is stale: that is why
    e = _copy(d, _remeas=None)                                                                # what main does
    assert e._pick(Km, None, SIZE, e.poses(Km, None, SIZE)) is None                           # `_meas` has no answer
    assert _rot(e.pose(Km, None, SIZE)[0], Rt) > 20
    assert _rot(d.pose(Km, None, SIZE)[0], Rt) < 20 and d._poses_ev(Km, None, SIZE)[1] is True


def test_the_ratio_limit_for_a_stale_meas_is_1_3(monkeypatch):
    """778, cyl-0.8@45, tilt 0, image 10: a stale `_meas`, the remeasured fit is 1.19 times better (1.1 <= 1.19 < 1.3): no pick."""
    img, Km, Rt, tid, c = _scene(778, 48, 0, "cyl-0.8@45", 10)
    d = _find(img, tid, c, 48)
    assert d is not None and d._meas is not None and d._remeas is not None
    assert d._poses_ev(Km, None, SIZE)[1] is False
    e = _copy(d, _remeas=None)
    assert np.array_equal(d.pose(Km, None, SIZE)[0], e.pose(Km, None, SIZE)[0])
    monkeypatch.setattr(st, "_PICK_RATIO3", 1.1)                                              # the limit is what keeps it out
    assert d._poses_ev(Km, None, SIZE)[1] is True


def test_meas_is_asked_first():
    """A tag whose `_meas` answers: whatever `_remeas` holds, `pose()` is the same."""
    n = 0
    for i in range(12):
        img, Km, Rt, tid, c = _scene(777, 48, 0, "cyl-0.4@0", i)
        d = _find(img, tid, c, 48)
        if d is None or d._meas is None or len(d._meas[0]) < st._PICK_MIN_PTS or not _copy(d, _remeas=None)._poses_ev(Km, None, SIZE)[1]:
            continue                                                             # `_meas` gives no answer here
        n += 1
        base = d.pose(Km, None, SIZE)
        mod, pts = d._meas
        for junk in (None, (mod, pts + np.random.default_rng(2).normal(0, 3.0, pts.shape)), (mod, pts[::-1].copy()), (mod[:11], pts[:11])):
            e = _copy(d, _remeas=junk)
            r, t = e.pose(Km, None, SIZE)
            assert np.array_equal(r, base[0]) and np.array_equal(t, base[1])
            assert [np.array_equal(x[0], y[0]) for x, y in zip(e.poses(Km, None, SIZE), d.poses(Km, None, SIZE))] == [True, True]
    assert n >= 3


def test_no_remeas_for_a_blurred_small_tag_or_a_coarse_quad(monkeypatch):
    img, Km, Rt, tid, c = _scene(777, 48, 45, "cyl-0.8@0", 25, blur=2.0)
    for d in st.detect(img, small_tags="thorough"):
        assert d._remeas is None
    img, Km, Rt, tid, c = _scene(777, 96, 0, "none", 0)
    assert any(d._remeas is not None or d._meas is not None for d in st.detect(img))     # control: it is there without the patch
    real = st._measure
    monkeypatch.setattr(st, "_measure", lambda im, H, obj: (real(im, H, obj)[0], np.zeros(len(obj), bool)))   # nothing is measured: the coarse quad
    ds = st.detect(img)
    assert ds and all(d._meas is None and d._remeas is None for d in ds)


def test_a_flat_tag_gets_the_same_solution_as_without_remeas():
    n = 0
    for i in range(8):
        img, Km, Rt, tid, c = _scene(777, 48, 45, "none", i)
        d = _find(img, tid, c, 48)
        if d is None:
            continue
        n += 1
        r0, t0 = _copy(d, _remeas=None).pose(Km, None, SIZE)
        r1, t1 = d.pose(Km, None, SIZE)
        assert np.array_equal(r0, r1) and np.array_equal(t0, t1), i
    assert n >= 4


def test_shift_moves_remeas_with_the_rest(fixed):
    d, img, Km, Rt, *_ = fixed
    e = _copy(d)
    st._shift(e, 311.0, 127.0)
    assert np.allclose(e._remeas[1], d._remeas[1] + (311.0, 127.0)) and np.array_equal(e._remeas[0], d._remeas[0])
    K2 = Km.copy()
    K2[0, 2] += 311.0
    K2[1, 2] += 127.0
    assert np.allclose(e.pose(K2, None, SIZE)[0], d.pose(Km, None, SIZE)[0], atol=1e-5)
    f = _copy(d)
    del f._remeas                                                                # an old pickle: the slot was never set
    st._shift(f, 5.0, 7.0)
    assert not hasattr(f, "_remeas")


def _mark_remeas(monkeypatch):
    """`detect` as before, but every detection gets `_remeas` = its own saddles (in the coordinates of the image it was read from):
    after a crop (`Tracker`) or a second look (`lens.relook`) they must still equal the saddles in the original pixels."""
    real = st.detect

    def detect(*a, **k):
        ds = real(*a, **k)
        for d in ds:
            d._remeas = (d.obj_modules.copy(), d.saddles.copy())
        return ds
    monkeypatch.setattr(st, "detect", detect)


def test_tracker_crop_gives_remeas_in_image_coordinates(fixed, monkeypatch):
    d, img, Km, Rt, tid, c = fixed
    _mark_remeas(monkeypatch)
    trk = st.Tracker()
    trk.update(img)
    got = [x for x in trk.update(img) if x.id == tid]                           # the second frame is read in a crop
    assert got and trk.full_frames == 1
    assert np.abs(got[0]._remeas[1] - got[0].saddles).max() < 1e-9
    assert np.abs(got[0].saddles - d.saddles).max() < 1.0                       # and the saddles are the image's, not the crop's


def test_lens_second_look_maps_remeas_back(monkeypatch):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import test_lens as tl
    img, tid, _, _ = tl._edge_tag(29)
    _mark_remeas(monkeypatch)
    ds = [d for d in sl.relook(img, [], sl.Fisheye(tl.KF)) if d.id == tid]
    assert ds and ds[0]._remeas is not None
    assert np.abs(ds[0]._remeas[1] - ds[0].saddles).max() < 1e-9
    assert np.abs(ds[0].saddles - ds[0].corners.mean(0)).max() < 200            # in the original pixels, not the crop's


def test_pickle_and_old_detections(fixed):
    d, img, Km, Rt, *_ = fixed
    e = pickle.loads(pickle.dumps(d))
    assert _same(e._remeas, d._remeas) and np.array_equal(e.pose(Km, None, SIZE)[0], d.pose(Km, None, SIZE)[0])
    old = _copy(d)
    del old._remeas                                                              # built by hand / unpickled from an older build
    assert not hasattr(old, "_remeas")
    r, t = old.pose(Km, None, SIZE)
    assert np.array_equal(r, _copy(d, _remeas=None).pose(Km, None, SIZE)[0])
    assert len(old.poses(Km, None, SIZE)) == 2
    assert not [n for n in dir(d) if "meas" in n and not n.startswith("_")]


def test_tracker_pose_follows_remeas(fixed):
    d, img, Km, Rt, tid, c = fixed
    trk = st.Tracker(K=Km, dist=None, size=SIZE)
    out = [x for x in trk.update(img) if x.id == tid]
    x = out[0]
    assert np.array_equal(trk.pose(x)[0], x.pose(Km, None, SIZE)[0])             # the first frame is d.pose()
    assert x._remeas is not None and x._meas is None
    assert _rot(trk.pose(x)[0], Rt) < 20
    assert x._poses_ev(Km, None, SIZE)[1] is True


def test_lens_loses_meas_and_remeas_together(monkeypatch):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import test_lens as tl
    img, tid, _, _ = tl._edge_tag(29)
    real, real_to = st.detect, sl.to_image
    for have_meas, lost, want_meas, want_rem in ((True, "meas", False, False), (True, "rem", False, False), (True, None, True, True),
                                                 (False, "rem", False, False), (False, None, False, True)):
        marks = {"meas": [], "rem": []}

        def detect(*a, **k):
            ds = real(*a, **k)
            for d in ds:
                m, r = d.saddles.copy(), d.saddles.copy()
                marks["meas"].append(m)
                marks["rem"].append(r)
                d._meas = (d.obj_modules.copy(), m) if have_meas else None
                d._remeas = (d.obj_modules.copy(), r)
            return ds

        def to_image(lens, v, pts):
            out = real_to(lens, v, pts)
            return out * np.nan if lost and any(pts is a for a in marks[lost]) else out
        monkeypatch.setattr(st, "detect", detect)
        monkeypatch.setattr(sl, "to_image", to_image)
        ds = [d for d in sl.relook(img, [], sl.Fisheye(tl.KF)) if d.id == tid]
        assert ds, (have_meas, lost)
        assert (ds[0]._meas is not None) is want_meas and (ds[0]._remeas is not None) is want_rem, (have_meas, lost)
