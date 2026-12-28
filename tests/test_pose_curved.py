"""#190: on a curved sheet `Detection.pose()` picks between the two plane solutions with the measured saddles.

The detections here are made from points (no rendering): the measured saddles of a curved sheet (`pc.project`), and the
saddles a plane fit gives back (the homography that `detect` builds `saddles` from when the dense fit runs).
"""
import importlib.util
import pathlib
import pickle
import sys

import cv2
import numpy as np
import pytest

import saddletag as st
from saddletag import render as rd

_spec = importlib.util.spec_from_file_location(
    "eval_paper_curve", pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "eval_paper_curve.py")
pc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pc)

W, H = 1280, 720
K = st.M
SIZE = pc.SIZE


def _make(seed, size, tilt, cid, i, sigma=0.05):
    """(Detection, K matrix, true rotation). `saddles` come from a plane fit (like the dense fit's), `_meas` is what was measured."""
    sc, ids, phi0, sign = pc.scene_of(seed, size, tilt, i, W, H)
    geo = pc.geometry(sc, None if cid == "none" else pc.COND[cid], phi0, sign, K)
    tid = ids["SaddleTag"]
    mod = st._SADDLES[tid]
    pts = pc.project(sc, geo["prof"], geo["phi"], mod, K) + np.random.default_rng([seed, i]).normal(0, sigma, (len(mod), 2))
    Hm, _ = cv2.findHomography(mod, pts, 0)
    d = st.Detection()
    d.id, d.obj_modules, d.H = tid, mod, Hm
    d.saddles = cv2.perspectiveTransform(mod.reshape(-1, 1, 2), Hm).reshape(-1, 2)
    d.corners = cv2.perspectiveTransform(st._SRC_SQ.reshape(-1, 1, 2).astype(np.float64), Hm).reshape(4, 2)
    d.hamming, d.blur, d.score, d.iso, d.fit, d._weak = 0, None, None, None, None, False
    d._meas = (mod.copy(), pts)
    d._plane = None
    return d, sc["K"], geo["truth"][0]


def _old_pose(d, Km):
    """What `pose()` was before #190: IPPE + LM on `saddles`."""
    obj = np.c_[(d.obj_modules - st.M / 2.0) * (SIZE / st.M), np.zeros(len(d.obj_modules))]
    img = d.saddles.reshape(-1, 1, 2)
    ok, r, t = cv2.solvePnP(obj, img, Km, None, flags=cv2.SOLVEPNP_IPPE)
    return cv2.solvePnPRefineLM(obj, img, Km, None, r, t)


def _rot(r, Rt):
    return float(np.degrees(np.arccos(np.clip((np.trace(cv2.Rodrigues(np.asarray(r, float))[0].T @ Rt) - 1) / 2, -1, 1))))


def _copy(d):
    e = st.Detection()
    for f in st.Detection.__slots__:
        setattr(e, f, getattr(d, f))
    return e


def _curved_set(n=24):
    return [_make(777, 48, 0, "cyl-0.4@0", i) for i in range(n)]


def test_curved_sheet_swaps_to_the_right_solution():
    swapped = 0
    for d, Km, Rt in _curved_set():
        r0, t0 = _old_pose(d, Km)
        r1, t1 = d.pose(Km, None, SIZE)
        ps = d.poses(Km, None, SIZE)
        assert np.array_equal(ps[0][0], r1) and np.array_equal(ps[0][1], t1)           # poses()[0] is pose()
        sw = not np.array_equal(r0, r1)
        if sw:
            assert np.array_equal(ps[1][0], r0) and np.array_equal(ps[1][1], t0)
            assert _rot(r0, Rt) > 20 >= _rot(r1, Rt)                                    # the swap fixes a wrong pick
            swapped += 1
        else:
            assert np.array_equal(t0, t1)
        assert _rot(r1, Rt) <= max(_rot(r0, Rt), 20)                                    # never worse than before past 20 deg
    assert swapped >= 5


def test_flat_paper_is_bit_identical_to_the_plane_solution():
    for size, tilt in ((48, 0), (48, 45), (96, 0), (96, 45)):
        for i in range(8):
            d, Km, Rt = _make(777, size, tilt, "none", i)
            r0, t0 = _old_pose(d, Km)
            r1, t1 = d.pose(Km, None, SIZE)
            assert np.array_equal(r0, r1) and np.array_equal(t0, t1), (size, tilt, i)
            ps = d.poses(Km, None, SIZE)
            assert np.array_equal(ps[0][0], r0)


def _swapping():
    for d, Km, Rt in _curved_set():
        if not np.array_equal(_old_pose(d, Km)[0], d.pose(Km, None, SIZE)[0]):
            return d, Km, Rt
    raise AssertionError("no curved example swaps")


def test_translation_of_the_image_changes_nothing():
    """`_shift` (ROI crops, second looks) moves the measured saddles with the rest; with the principal point moved too the pick is the same."""
    d, Km, Rt = _swapping()
    e = _copy(d)
    x0, y0 = 311.0, 127.0
    st._shift(e, x0, y0)
    K2 = Km.copy()
    K2[0, 2] += x0
    K2[1, 2] += y0
    r1, t1 = d.pose(Km, None, SIZE)
    r2, t2 = e.pose(K2, None, SIZE)
    assert np.allclose(r1, r2, atol=1e-5) and np.allclose(t1, t2, atol=1e-5)
    assert np.allclose(e._meas[1], d._meas[1] + (x0, y0))
    assert np.array_equal(e._meas[0], d._meas[0])


def test_outside_the_gate_the_value_is_the_plane_solution():
    d, Km, Rt = _swapping()
    r0, t0 = _old_pose(d, Km)
    mod, pts = d._meas
    cases = {
        "no measured points": None,
        "11 points": (mod[:11], pts[:11]),
        "noisy points (the surface fit is no good)": (mod, pts + np.random.default_rng(1).normal(0, 0.6, pts.shape)),
    }
    for name, meas in cases.items():
        e = _copy(d)
        e._meas = meas
        r1, t1 = e.pose(Km, None, SIZE)
        assert np.array_equal(r0, r1) and np.array_equal(t0, t1), name
        assert np.array_equal(e.poses(Km, None, SIZE)[0][0], r0), name


def test_nothing_new_is_public():
    assert st.Detection.__slots__[:-6] == ("id", "corners", "saddles", "obj_modules", "H", "hamming", "blur", "score", "iso", "fit", "_weak")
    assert st.Detection.__slots__[-6:] == ("_meas", "_remeas", "_plane", "_pre", "_gate_line", "_resc")      # they came with #217, #214, #246, #248 and #256
    d, Km, _ = _make(777, 48, 0, "cyl-0.4@0", 0)
    assert not [n for n in dir(d) if "meas" in n and not n.startswith("_")]
    assert "meas" not in repr(d)


def _flat_image(size_m=0.1, dist=0.6):
    rng = np.random.default_rng(3)
    cv2.setRNGSeed(3)
    Km = np.array([[920.0, 0, W / 2 - 0.5], [0, 920.0, H / 2 - 0.5], [0, 0, 1]])
    R, t = rd.pose_from(dist, 20, 30, 40)
    return rd.render(st.module_matrix(4), size_m, Km, R, t, rd.background(W, H, rng), rng)[0], Km


def test_a_sharp_tag_keeps_its_measured_saddles_and_a_blurred_small_one_does_not():
    img, Km = _flat_image()
    d, = st.detect(img)
    assert d._meas is not None and len(d._meas[0]) >= 12
    assert np.abs(d._meas[1] - d.saddles).max() < 0.5          # a sharp flat tag: what was measured is where the plane puts it
    small, _ = _flat_image(0.1, 3.0)
    for e in st.detect(small, small_tags="thorough"):
        assert e._meas is None or len(e._meas[0]) >= 6


def test_tracker_crop_shifts_the_measured_saddles():
    img, Km = _flat_image()
    full, = st.detect(img)
    trk = st.Tracker()
    trk.update(img)
    d, = trk.update(img)                                         # the second frame is read in a crop
    assert d._meas is not None
    assert np.abs(d._meas[1] - full._meas[1]).max() < 0.5       # not off by the crop's origin
    assert np.abs(d.saddles - full.saddles).max() < 0.5


def test_lens_second_look_maps_the_measured_saddles_back():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import test_lens as tl
    from saddletag import lens as sl
    img, tid, _, _ = tl._edge_tag(29)
    for d in st.detect(img, lens=sl.Fisheye(tl.KF)):
        if d.id == tid:
            assert d._meas is None or np.abs(d._meas[1] - d.saddles).max() < 1.0
            return
    pytest.skip("this tag is not found through the lens in this build")


def test_pickling_keeps_working():
    d, Km, _ = _make(777, 48, 0, "cyl-0.4@0", 0)
    e = pickle.loads(pickle.dumps(d))
    assert np.array_equal(e.pose(Km, None, SIZE)[0], d.pose(Km, None, SIZE)[0])


def _detect_curved(i, seed=777, cid="cyl-0.4@0", size=48, tilt=0):
    """A curved-sheet image rendered like eval_paper_curve's; (Detection nearest the tag, K matrix, true rotation) or None."""
    import eval_camera_still as ec
    import eval_defocus as ed
    sc, ids, phi0, sign = pc.scene_of(seed, size, tilt, i)
    geo = pc.geometry(sc, pc.COND[cid], phi0, sign, st.M)
    if geo["graz"] > pc.GRAZING_DEG:
        return None
    mods = ed.modules_of("SaddleTag", ids["SaddleTag"])
    img = ec.to_u8(pc.render_curved(mods, sc, geo["prof"], geo["phi"], geo["light"]) + pc.noise_for((pc.H0, pc.W0), size, tilt, i, 0))
    best = None
    for d in st.detect(img):
        c = np.asarray(d.corners, float)
        if d.id == ids["SaddleTag"] and np.linalg.norm(c.mean(0) - geo["center"]) < 0.3 * size:
            e = ec.corner_max_err(c, geo["gt"])
            if best is None or e < best[0]:
                best = (e, d)
    return None if best is None else (best[1], sc["K"], geo["truth"][0])


@pytest.fixture(scope="module")
def curved_detections():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "benchmarks"))
    return [_detect_curved(i) for i in (0, 2, 5)]


def test_detect_on_a_curved_sheet_swaps_to_the_right_solution(curved_detections):
    """The whole path: render, detect, `_refine` (dense fit) keeps what was measured, `pose()` swaps and lands near the truth."""
    for got in curved_detections:
        d, Km, Rt = got
        assert d._meas is not None and len(d._meas[0]) >= st._PICK_MIN_PTS
        assert np.abs(d._meas[1] - d.saddles).max() > 0.2           # measured saddles are not the plane fit's
        r0, _ = _old_pose(d, Km)
        r1, _ = d.pose(Km, None, SIZE)
        assert _rot(r0, Rt) > 20                                    # the plane solution is wrong here (main's pose)
        assert _rot(r1, Rt) < 5                                     # and `pose()` is right


def test_a_blurred_tag_is_not_swapped():
    """A detection that the swap would change keeps the plane solution when its blur is `_PICK_BLUR` modules or more."""
    n = 0
    for d, Km, Rt in _curved_set():
        r0, _ = _old_pose(d, Km)
        if np.array_equal(r0, d.pose(Km, None, SIZE)[0]):
            continue
        mpx = st._geom(d.H)[1]
        d.blur = (0.5 * mpx, 0.0, 0.0)
        assert np.array_equal(r0, d.pose(Km, None, SIZE)[0])
        d.blur = (0.2 * mpx, 0.0, 0.0)                              # sharp enough: swaps again
        assert not np.array_equal(r0, d.pose(Km, None, SIZE)[0])
        n += 1
        if n == 3:
            return
    pytest.fail("no swapping detection found")


def test_falling_back_to_the_coarse_quad_leaves_no_measured_saddles(monkeypatch):
    """Saddles rebuilt from a homography are not measurements: the small-tag branch that takes the quad over the fitted
    saddles must not keep `_meas`."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "benchmarks"))
    coarse, hit = [], []
    real_fit, real_model = st._saddle_fit, st._Model

    def fit(gray, obj, H):
        coarse[:] = [np.array(H)]
        return real_fit(gray, obj, H)

    class Fav(real_model):
        def score(self, sigma, L=None, theta=None):
            if sys._getframe(1).f_code.co_name == "_refine":
                hit.append(1)
                return 1.0 if np.array_equal(self._h0, coarse[0]) else 0.0     # prefer the coarse quad
            return super().score(sigma, L, theta)

        def __init__(self, gray, tag_id, H, mpx, scale=1.0):
            self._h0 = np.array(H)
            super().__init__(gray, tag_id, H, mpx, scale)

    monkeypatch.setattr(st, "_saddle_fit", fit)
    monkeypatch.setattr(st, "_Model", Fav)
    img, _ = _flat_image(0.1, 2.5)                                  # about 3.5 px per module: inside the small-tag branch
    ds = st.detect(img, small_tags="thorough")
    assert hit and ds
    assert all(d._meas is None for d in ds)


def _without_meas(d):
    """A Detection put together by hand (or unpickled from a build before #190): the `_meas` slot is never set."""
    e = st.Detection()
    for f in st.Detection.__slots__:
        if f != "_meas":
            setattr(e, f, getattr(d, f))
    assert not hasattr(e, "_meas")
    return e


def test_a_detection_without_the_meas_slot_still_works():
    d, Km, _ = _make(777, 48, 0, "cyl-0.4@0", 0)
    e = _without_meas(d)
    r0, t0 = _old_pose(d, Km)
    r1, t1 = e.pose(Km, None, SIZE)
    assert np.array_equal(r1, r0) and np.array_equal(t1, t0)             # the plane solution, as before #190
    ps = e.poses(Km, None, SIZE)
    assert len(ps) == 2 and np.array_equal(ps[0][0], r0)
    st._shift(e, 5.0, 7.0)                                               # what a Tracker crop does
    assert not hasattr(e, "_meas")


def test_an_old_pickle_without_meas_and_the_tracker_work():
    img, Km = _flat_image()
    d, = st.detect(img)
    e = pickle.loads(pickle.dumps(_without_meas(d)))
    assert not hasattr(e, "_meas")
    assert np.array_equal(e.pose(Km, None, 0.1)[0], d.pose(Km, None, 0.1)[0])
    trk = st.Tracker(K=Km, dist=None, size=0.1)
    trk.update(img)
    for t in trk.update(img):
        trk.pose(t)
