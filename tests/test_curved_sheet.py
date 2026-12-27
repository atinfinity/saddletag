"""#214: tags on a bent sheet of paper: the second reading (`_curved_read`) and the corners measured on the paper edge.

Images are rendered like benchmarks/eval_paper_curve.py (fixed seeds, 777 only), not photographed.
"""
import importlib.util
import pathlib
import sys

import cv2
import numpy as np
import pytest

import saddletag as st
from saddletag import _curved as cu
from saddletag import lens as sl

_BENCH = pathlib.Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(_BENCH))
_spec = importlib.util.spec_from_file_location("eval_paper_curve", _BENCH / "eval_paper_curve.py")
pc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pc)
import eval_camera_still as ec  # noqa: E402
import eval_defocus as ed  # noqa: E402

FIELDS = ("id", "corners", "saddles", "obj_modules", "H", "hamming", "blur", "score", "iso", "fit")


def _scene(size, tilt, cid, i, W=pc.W0, H=pc.H0, shift=0.0, f=0, mods=None):
    """(image, tag id, geometry, K matrix); `shift`: pixels per frame the tag moves along x, `f`: the frame."""
    sc, ids, phi0, sign = pc.scene_of(777, size, tilt, i, W, H)
    tid = ids["SaddleTag"]
    s2 = dict(sc)
    s2["t"] = sc["t"] + np.array([shift * f * sc["t"][2] / sc["K"][0, 0], 0, 0])
    geo = pc.geometry(s2, None if cid == "none" else pc.COND[cid], phi0, sign, st.M)
    m = ed.modules_of("SaddleTag", tid) if mods is None else mods
    img = ec.to_u8(pc.render_curved(m, s2, geo["prof"], geo["phi"], geo["light"]) + pc.noise_for((H, W), size, tilt, i, f))
    return img, tid, geo, sc["K"]


def _tag(ds, tid, geo, size):
    got = [d for d in ds if d.id == tid and np.linalg.norm(np.asarray(d.corners).mean(0) - geo["center"]) < 0.3 * size]
    assert len(got) <= 1
    return got[0] if got else None


def _err(d, geo):
    return ec.corner_max_err(np.asarray(d.corners, float), geo["gt"])


def _same(a, b):
    for f in FIELDS:
        x, y = getattr(a, f), getattr(b, f)
        assert (x is None and y is None) or np.array_equal(np.asarray(x), np.asarray(y)), f


@pytest.fixture(scope="module")
def sheet():
    """cyl-0.8 on a sheet bent about the x axis, 96 px: the plane reading finds the tag, its corners are off."""
    return _scene(96, 0, "cyl-0.8@0", 0)


@pytest.fixture(scope="module")
def reread():
    """cyl-0.8@45 at 45 degrees, 96 px: the plane reading finds nothing."""
    return _scene(96, 45, "cyl-0.8@45", 2)


def test_second_reading_finds_what_the_plane_misses(reread):
    img, tid, geo, _ = reread
    assert _tag(st.detect(img, curved=False), tid, geo, 96) is None
    d = _tag(st.detect(img), tid, geo, 96)
    assert d is not None and d.hamming == 0 and d.blur is None
    assert _err(d, geo) < 0.5


def test_corners_follow_the_paper_edge(sheet):
    img, tid, geo, Km = sheet
    off = _tag(st.detect(img, curved=False), tid, geo, 96)
    on = _tag(st.detect(img), tid, geo, 96)
    assert _err(off, geo) > 1.5 and _err(on, geo) < 0.3
    assert np.array_equal(on.saddles, off.saddles) and np.array_equal(on.H, off.H)
    key = lambda q: sorted(tuple(np.round(np.r_[np.ravel(s[0]), np.ravel(s[1]), s[2]], 10)) for s in q)   # the order may differ (#231)
    assert key(on.poses(Km, None, 0.1)) == key(off.poses(Km, None, 0.1))       # the same two plane solutions, rvec, tvec and rms
    plane = cv2.perspectiveTransform(st._SRC_SQ.reshape(-1, 1, 2).astype(np.float64), on.H).reshape(4, 2)
    assert np.allclose(on._plane, plane) and np.abs(on._plane - on.corners).max() > 1.0
    assert off._plane is None or np.allclose(off._plane, off.corners)


# detections of a flat tag that the base commit gave (rounded to 6 digits): (size, tilt, i) -> (id, corners)
_FLAT = {
    (48, 0, 0): (26, [[1004.153755, 336.303793], [1051.734065, 329.983626], [1058.057827, 377.584615], [1010.466057, 383.88313]]),
    (48, 45, 1): (24, [[415.214643, 580.299248], [438.723472, 605.949863], [402.346897, 640.670799], [377.154813, 615.841737]]),
    (96, 0, 2): (8, [[288.425362, 201.646328], [354.605114, 271.248642], [285.062189, 337.402878], [218.870362, 267.890842]]),
    (96, 45, 3): (12, [[135.538643, 526.426207], [150.077192, 604.906125], [117.373597, 665.251392], [105.310385, 586.413926]]),
}


@pytest.mark.parametrize("key", list(_FLAT))
def test_flat_paper_is_unchanged(key):
    size, tilt, i = key
    img, tid, geo, _ = _scene(size, tilt, "none", i)
    on, off = _tag(st.detect(img), tid, geo, size), _tag(st.detect(img, curved=False), tid, geo, size)
    _same(on, off)
    assert on.id == _FLAT[key][0] and np.allclose(off.corners, _FLAT[key][1], atol=2e-6)
    assert np.array_equal(on.corners, on._plane)


def test_refine_off_has_no_second_reading_and_no_corners(reread, sheet):
    for img, tid, geo, _ in (reread, sheet):
        a, b = st.detect(img, refine=False), st.detect(img, refine=False, curved=False)
        assert len(a) == len(b)
        for d, e in zip(a, b):
            _same(d, e)
            assert d._plane is None


class _Count:
    def __init__(self, monkeypatch):
        self.n = 0
        orig = cu.corners

        plain = st._plain_H
        self.again = []                # what `_plain_H` returned: the second look at a tag read by `align_dark` (#246)

        def counting(*a, **k):
            if not any(a[1] is h for h in self.again):
                self.n += 1
            return orig(*a, **k)

        def again(*a, **k):
            h = plain(*a, **k)
            if h is not None:
                self.again.append(h)
            return h
        monkeypatch.setattr(cu, "corners", counting)
        monkeypatch.setattr(st, "_plain_H", again)


def test_corners_are_measured_once_per_detection(monkeypatch, sheet):
    img, tid, geo, _ = sheet
    c = _Count(monkeypatch)
    ds = st.detect(img)
    assert ds and 0 < c.n <= len(ds)


def test_small_tags_are_measured_once(monkeypatch):
    img, tid, geo, _ = _scene(32, 0, "cyl-0.8@0", 0)
    assert _tag(st.detect(img, small_tags="off"), tid, geo, 32) is None       # found by the small-tag pass only
    c = _Count(monkeypatch)
    ds = st.detect(img)
    assert _tag(ds, tid, geo, 32) is not None and c.n <= len(ds)


def test_lens_measures_once_per_detection(monkeypatch, sheet):
    img, tid, geo, _ = sheet
    K = np.array([[920.0, 0, img.shape[1] / 2 - 0.5], [0, 920.0, img.shape[0] / 2 - 0.5], [0, 0, 1]])
    c = _Count(monkeypatch)
    ds = st.detect(img, lens=sl.Brown(K))
    assert _tag(ds, tid, geo, 96) is not None and c.n <= len(ds)       # in the view crops, not once more outside


def _series(i, n, cid="cyl-0.8@0", size=96, shift=3.0, W=640, H=360):
    out = []
    for f in range(n):
        img, tid, geo, _ = _scene(size, 0, cid, i, W, H, shift, f)
        out.append((img, tid, geo))
    return out


def test_tracker_follows_a_bent_sheet():
    fr = _series(0, 8)
    tr = st.Tracker()
    for img, tid, geo in fr:
        d = _tag(tr.update(img), tid, geo, 96)
        assert d is not None and _err(d, geo) < 0.5
    assert tr.full_frames == 1


def test_tracker_step_is_the_plane_step():
    fr = _series(0, 3)
    tr = st.Tracker()
    prev = None
    for img, tid, geo in fr:
        d = _tag(tr.update(img), tid, geo, 96)
        if prev is not None:
            assert np.allclose(tr._step[tid], d._plane - prev._plane)
        prev = d


def test_tracker_crop_measures_once_per_detection(monkeypatch):
    fr = _series(0, 4)
    tr = st.Tracker()
    tr.update(fr[0][0])
    c = _Count(monkeypatch)
    for img, tid, geo in fr[1:]:
        c.n = 0
        ds = tr.update(img)
        assert 0 < c.n <= len(ds)


_FLAT_TRACK = [
    [[472.7458, 158.071027], [520.348422, 151.751101], [526.637539, 199.350396], [479.083406, 205.643075]],
    [[475.737176, 158.070665], [523.339022, 151.752453], [529.636841, 199.342958], [482.081781, 205.646672]],
    [[478.740392, 158.077293], [526.341972, 151.753068], [532.636936, 199.345048], [485.087076, 205.64311]],
    [[481.739766, 158.070284], [529.341559, 151.753503], [535.635508, 199.343695], [488.083088, 205.644398]],
]


@pytest.mark.parametrize("curved", [False, None])
def test_tracker_on_flat_paper_equals_main(curved):
    tr = st.Tracker(curved=curved)
    for f in range(4):
        img, tid, geo, _ = _scene(48, 0, "none", 0, 640, 360, 3.0, f)
        d = _tag(tr.update(img), tid, geo, 48)
        assert np.allclose(d.corners, _FLAT_TRACK[f], atol=2e-6)
    assert tr.full_frames == 1


def test_shift_moves_the_plane_corners(sheet):
    d = _tag(st.detect(sheet[0]), sheet[1], sheet[2], 96)
    e = st._shift(_copy(d), 10.0, -4.0)
    assert np.allclose(e._plane, d._plane + (10.0, -4.0)) and np.allclose(e.corners, d.corners + (10.0, -4.0))


def _copy(d):
    e = st.Detection()
    for f in st.Detection.__slots__:
        if hasattr(d, f):
            setattr(e, f, getattr(d, f))
    return e


def test_a_detection_without_a_plane_still_works(sheet):
    """Hand-built and unpickled detections have no `_plane`: `corners` stand in for it."""
    d = _tag(st.detect(sheet[0]), sheet[1], sheet[2], 96)
    e = st.Detection()
    for f in st.Detection.__slots__:
        if f != "_plane" and hasattr(d, f):
            setattr(e, f, getattr(d, f))
    assert not hasattr(e, "_plane")
    assert np.array_equal(st._plane_corners(e), e.corners)
    assert len(st._dedupe([e, _copy(e)])) == 1
    tr = st.Tracker()
    tr.update(sheet[0])
    for t in tr.tracks:
        del t._plane
    assert _tag(tr.update(sheet[0]), sheet[1], sheet[2], 96) is not None


_PLANE_SCENES = [(96, 0, "cyl-0.8@0", 0), (96, 0, "cyl-0.4@0", 1), (48, 0, "cyl-0.8@0", 2), (96, 45, "cyl-0.4@45", 3),
                 (48, 45, "cyl-0.4@45", 4), (96, 0, "none", 5),
                 (48, 45, "wave0.02/1@0", 6)]       # a small-tag crop reads it again: the plane reading must stay


@pytest.mark.parametrize("args", _PLANE_SCENES, ids=lambda a: "%d-%d-%s-%d" % a)
def test_what_the_plane_reads_is_not_changed(args):
    """The second reading only adds: every detection of `curved=False` is there with the same H and pose, and the
    corners of its plane are what `curved=False` has as corners."""
    img, tid, geo, K = _scene(*args)
    base = st.detect(img, curved=False)
    new = st.detect(img)
    assert len(new) >= len(base)
    for b in base:
        n = [d for d in new if d.id == b.id and np.linalg.norm(st._plane_corners(d).mean(0) - b.corners.mean(0)) < 1e-6]
        assert len(n) == 1
        n = n[0]
        assert np.array_equal(n.H, b.H) and n.hamming == b.hamming and n.score == b.score
        assert np.array_equal(st._plane_corners(n), b.corners)
        # pose() may now be the fitted cylinder's (#231); the two plane solutions stay the same, only their order may differ
        ps, qs = n.poses(K, None, 0.1), b.poses(K, None, 0.1)
        for p_ in ps:
            assert any(all(np.array_equal(x, y) for x, y in zip(p_, q_)) for q_ in qs)


def _quad(c, side, id_=1):
    d = st.Detection()
    d.id = id_
    d.corners = np.array([[c[0] - side / 2, c[1] - side / 2], [c[0] + side / 2, c[1] - side / 2],
                          [c[0] + side / 2, c[1] + side / 2], [c[0] - side / 2, c[1] + side / 2]], float)
    d._plane = d.corners.copy()
    return d


def test_join_late_adds_only_where_the_plane_has_nothing():
    plane = _quad((100, 100), 40)
    near = _quad((105, 103), 40, 2)          # centre 5.8 px away: within a quarter of the side (10 px)
    far = _quad((200, 100), 40, 3)
    out = st._join_late([plane], [near, far])
    assert [d.id for d in out] == [1, 3]
    assert out[0] is plane
    # the same tag twice among the second readings comes once
    assert [d.id for d in st._join_late([plane], [far, _quad((201, 100), 40, 3)])] == [1, 3]
    # a second reading is also left out where the plane reading is of another ID: the plane reading is not replaced
    assert [d.id for d in st._join_late([plane], [_quad((100, 100), 40, 9)])] == [1]


def test_aside_keeps_the_plane_readings_in_place():
    plane = _quad((100, 100), 40)
    del plane._plane
    second = _quad((200, 100), 40, 2)
    late = []
    assert st._aside([plane, second], late) == [plane] and late == [second]


def test_no_second_reading_is_added_next_to_a_plane_reading(monkeypatch, sheet):
    img, tid, geo, _ = sheet
    base = st.detect(img, curved=False)
    assert _tag(base, tid, geo, 96) is not None
    d = _copy(_tag(base, tid, geo, 96))
    d.id, d.hamming, d.score = (tid + 1) % 20, 0, 0.99
    d.corners = d.corners + (3.0, 2.0)
    d._plane = d.corners
    monkeypatch.setattr(st, "_curved_read", lambda *a, **k: [d])
    assert [x.id for x in st.detect(img)] == [x.id for x in base]
    d.corners = d._plane = d.corners + (150.0, 0.0)          # a place with no reading: it is added
    assert len(st.detect(img)) == len(base) + 1


def _unreadable_mosaic(n=12):
    """Tags with a pattern that is no dictionary word, on bent sheets, tiled into one image."""
    rng = np.random.default_rng(5)
    tiles = []
    for i in range(n):
        m = ed.modules_of("SaddleTag", i % 20).copy()
        k = rng.choice(36, 12, replace=False)
        m[2 + k // 6, 2 + k % 6] = 1 - m[2 + k // 6, 2 + k % 6]       # the outline stays, the word is no word
        img, _, geo, _ = _scene(96, 0, "cyl-0.8@0", i, mods=m)
        cx, cy = (int(round(v)) for v in geo["center"])
        x0, y0 = max(cx - 100, 0), max(cy - 100, 0)
        t = img[y0:y0 + 200, x0:x0 + 200]
        tiles.append(np.pad(t, ((0, 200 - t.shape[0]), (0, 200 - t.shape[1])), constant_values=200))
    return np.vstack([np.hstack(tiles[j:j + 4]) for j in range(0, n, 4)])


def test_unreadable_frames_are_capped(monkeypatch):
    img = _unreadable_mosaic()
    count = {"n": 0, "peak": 0}
    orig, inner = st._curved_read, cu.read_sheet

    def reading(*a, **k):
        count["n"] = 0
        r = orig(*a, **k)
        count["peak"] = max(count["peak"], count["n"])
        return r

    def reading_sheet(gray, outline, idx, H, budget=None):
        left = None if budget is None else budget[0]
        r = inner(gray, outline, idx, H, budget)
        count["n"] += budget is not None and budget[0] < left        # one that went on to the full rectified image
        return r
    monkeypatch.setattr(st, "_curved_read", reading)
    monkeypatch.setattr(cu, "read_sheet", reading_sheet)
    st.detect(img)
    assert 0 < count["peak"] <= cu.MAX
    monkeypatch.setattr(cu, "MAX", 99)
    count["peak"] = 0
    st.detect(img)
    assert count["peak"] > 6          # without the cap more of them go on, so the mosaic does test the cap


@pytest.mark.parametrize("what", ["black", "white", "small", "cut"])
def test_odd_images_do_not_raise(what, sheet):
    if what == "black":
        img = np.zeros((360, 640), np.uint8)
    elif what == "white":
        img = np.full((360, 640), 255, np.uint8)
    elif what == "small":
        img = sheet[0][:32, :32].copy()
    else:
        img = sheet[0][:, int(sheet[2]["center"][0]) - 20:].copy()           # the tag is cut by the left border
    assert isinstance(st.detect(img), list)


def test_the_package_and_the_geometry_agree_on_the_tag_size():
    assert cu.M == st.M


def test_coarse_map_upsampling_is_bilinear():
    H = np.array([[2.0, 0.1, 30], [0.05, 2.2, 20], [1e-4, 0, 1]])
    X = np.random.default_rng(1).normal(0, 0.05, (10, 2))
    p = cu._coarse_map(H, X, 3).astype(np.float64)
    ix = np.arange(cu.N_)
    nodes = np.arange(p.shape[0]) * 6.0
    want = np.empty((cu.N_, cu.N_, 2))
    tmp = np.stack([np.stack([np.interp(ix + .5, nodes, p[:, j, c]) for j in range(p.shape[1])], 1) for c in (0, 1)], -1)
    for c in (0, 1):
        for r in range(cu.N_):
            want[r, :, c] = np.interp(ix + .5, nodes, tmp[r, :, c])
    img = np.random.default_rng(2).integers(0, 255, (500, 500)).astype(np.uint8)
    got = cu._rectify(img, H, X, 3)
    ref = cv2.remap(img, want.astype(np.float32), None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    assert np.abs(got.astype(int) - ref.astype(int)).max() <= 1


def test_fit_returns_a_known_cubic_displacement():
    rng = np.random.default_rng(3)
    X = np.zeros((10, 2))
    X[3:] = rng.normal(0, 0.05, (7, 2))
    pts = rng.uniform(0.5, 9.5, (60, 2))
    su = cu._mono(pts, 3) @ X
    eo = cu._NE[3] @ np.r_[X[:, 0], X[:, 1]]
    got, er, sr = cu._fit(3, eo, np.ones(len(eo), bool), cu._saddle_terms(3, pts, su))
    assert er < 1e-3 and sr < 1e-3
    assert np.abs(cu._mono(pts, 3) @ got - su).max() < 2e-3


@pytest.mark.parametrize("args", [(32, 0, "cyl+0.8@45", 3), (48, 0, "cyl-0.8@45", 2), (48, 45, "cyl-0.8@0", 1)],
                         ids=lambda a: "%d-%d-%s-%d" % a)
def test_refine_off_reads_nothing_again_in_small_tag_crops(args):
    """refine=False is the output of before: the crops of the small-tag look do not read a bent sheet again either."""
    cv2.setRNGSeed(1)
    img, tid, geo, _ = _scene(*args)
    a, b = st.detect(img, refine=False), st.detect(img, refine=False, curved=False)
    assert len(a) == len(b)
    for d, e in zip(a, b):
        _same(d, e)
        assert d._plane is None


def test_lens_keeps_the_plane_reading_of_curved_false():
    """Through a lens the plane readings (what is looked at again, what a crop replaces) do not depend on the second
    readings: every detection of curved=False is there with the same H, saddles, score and pose."""
    cv2.setRNGSeed(1)
    img, tid, geo, _ = _scene(96, 0, "cyl-0.8@45", 2)
    K = np.array([[920.0, 0, img.shape[1] / 2 - 0.5], [0, 920.0, img.shape[0] / 2 - 0.5], [0, 0, 1]])
    base = st.detect(img, curved=False, lens=sl.Brown(K))
    new = st.detect(img, lens=sl.Brown(K))
    assert base and len(new) >= len(base)
    for b in base:
        n = [d for d in new if d.id == b.id and np.linalg.norm(st._plane_corners(d).mean(0) - b.corners.mean(0)) < 1e-6]
        assert len(n) == 1
        n = n[0]
        assert np.array_equal(n.H, b.H) and np.array_equal(n.saddles, b.saddles) and n.score == b.score
        # pose() may now be the fitted cylinder's (#231); the two plane solutions stay the same, only their order may differ
        ps, qs = n.poses(K, None, 0.1), b.poses(K, None, 0.1)
        for p_ in ps:
            assert any(all(np.array_equal(x, y) for x, y in zip(p_, q_)) for q_ in qs)


def test_relook_puts_the_second_readings_of_a_crop_in_late():
    """A crop of `relook` that reads the sheet again does not enter the returned list (that is the plane reading's, as
    with curved=False): the reading goes to `late`."""
    cv2.setRNGSeed(1)
    img, tid, geo, _ = _scene(96, 45, "cyl-0.8@45", 2)           # the plane reads nothing here
    K = np.array([[920.0, 0, img.shape[1] / 2 - 0.5], [0, 920.0, img.shape[0] / 2 - 0.5], [0, 0, 1]])
    late = []
    out = sl.relook(img, [], sl.Brown(K), late=late, curved=True, refine=True)
    ref = sl.relook(img, [], sl.Brown(K), curved=False, refine=True)
    assert len(out) == len(ref) and all(getattr(d, "_plane", None) is None or d.id != tid for d in out)
    assert any(d.id == tid for d in late)


def test_dedupe_goes_by_the_plane_corners():
    a, b = _quad((100, 100), 40), _quad((100, 100), 40)
    a.corners = a.corners + (0, 8.0)          # a measured edge 8 px off: the same tag all the same
    assert len(st._dedupe([a, b])) == 1
    c = _quad((100, 106), 40)
    assert len(st._dedupe([b, c])) == 2


def _tracker_with(prev, step=(0.0, 0.0)):
    tr = st.Tracker()
    tr.vel, tr._step, tr.predicted = {prev.id: np.zeros(2)}, {prev.id: np.full((4, 2), step)}, True
    return tr


def test_tracker_predicts_from_the_plane_corners(monkeypatch):
    prev = _quad((300, 200), 60)
    prev.corners = prev.corners + (25.0, 12.0)          # the measured edge is off the plane
    img = np.zeros((480, 640), np.uint8)
    seen = {}

    def fake(gray, *a, **k):
        seen["off"] = divmod(gray.__array_interface__["data"][0] - img.__array_interface__["data"][0], img.strides[0])
        return []
    monkeypatch.setattr(st, "detect", fake)
    monkeypatch.setattr(st, "_read_predicted", lambda crop, quad, *a, **k: seen.setdefault("quad", quad) is None and [])
    tr = _tracker_with(prev, (2.0, 1.0))
    assert tr._roi(img, prev) is None
    y0, x0 = seen["off"]
    pad = tr.margin * 60 + 8
    assert (x0, y0) == (int(270 - pad), int(170 - pad))          # the crop is cut around the plane, not the measured edge
    p = prev._plane
    assert np.allclose(seen["quad"] + (x0, y0), p + (2.0, 1.0))


def test_read_predicted_measures_the_corners_of_what_it_keeps(monkeypatch):
    quad = _quad((60, 60), 40)._plane.astype(np.float32)
    d = _quad((60, 60), 40, 5)
    del d._plane
    monkeypatch.setattr(st, "detect", lambda *a, **k: [d])
    got = []
    monkeypatch.setattr(st, "_curved_corners", lambda g, ds: got.append(list(ds)))
    st._read_predicted(np.zeros((120, 120), np.uint8), quad, 40.0, 5, True)
    assert got == [[d]]
    got.clear()
    st._read_predicted(np.zeros((120, 120), np.uint8), quad, 40.0, 5, False)
    assert got == []


def test_edge_strips_that_leave_the_image_are_not_measured(sheet):
    """A tag cut close to the image border: the replicated border would look like an edge, nothing is measured then."""
    img, tid, geo, _ = sheet
    d = _tag(st.detect(img, curved=False), tid, geo, 96)
    for margin, measured in ((2, False), (12, True)):
        x0 = int(d.corners.min(0)[0]) - margin
        crop = np.ascontiguousarray(img[:, x0:])
        H = np.array([[1, 0, -x0], [0, 1, 0], [0, 0, 1.0]]) @ d.H
        got = cu.corners(crop, H, d._meas[0], d._meas[1] - (x0, 0))
        assert (got is not None) == measured


def test_a_second_reading_of_the_small_outline_look_only_adds(monkeypatch):
    """Whatever `_fine_look` returns that is a second reading (it has `_plane`) is kept apart and joined at the end: next
    to a plane reading of the same ID (8 px away, more than `_dedupe` merges) it is left out."""
    cv2.setRNGSeed(1)
    img, tid, geo, _ = _scene(48, 0, "none", 0, 1920, 1080)
    base = st.detect(img, far_tags=True, curved=False)
    assert _tag(base, tid, geo, 48) is not None
    d = _copy(_tag(base, tid, geo, 48))
    d.corners = d.corners + (8.0, 0.0)
    d._plane = d.corners
    monkeypatch.setattr(st, "_fine_look", lambda *a, **k: [d])
    assert len(st.detect(img, far_tags=True)) == len(base)


def test_a_detection_with_a_plane_is_not_measured_again(monkeypatch, sheet):
    img, tid, geo, _ = sheet
    d = _copy(_tag(st.detect(img, curved=False), tid, geo, 96))
    c = _Count(monkeypatch)
    d._plane = d.corners.copy()
    st._curved_corners(img, [d])
    assert c.n == 0
    del d._plane
    st._curved_corners(img, [d])
    assert c.n == 1 and d._plane is not None


# --- a flat tag with a part hidden (#215, #171) next to the second reading


def _hidden(sid=4, seed=1, occ=(0.4, -0.1, 0.6, 0.25, 40)):
    """A flat tag whose frame a dark object cuts into: only the look for a hidden frame (#215) reads it."""
    from saddletag import render as rd
    rng = np.random.default_rng(seed)
    cv2.setRNGSeed(seed)
    K = np.array([[920.0, 0, 639.5], [0, 920.0, 359.5], [0, 0, 1]])
    R, t = rd.pose_from(0.75, rng.uniform(0, 40), rng.uniform(0, 360), rng.uniform(0, 360))
    return rd.render(st.module_matrix(sid), 0.1, K, R, t, np.full((720, 1280), 120, np.uint8), rng, occ=occ)[0]


@pytest.mark.parametrize("sid,seed", [(4, 1), (17, 6)])
def test_a_hidden_flat_tag_is_read_as_without_curved(sid, seed):
    img = _hidden(sid, seed)
    assert st.detect(img, occluded=False, curved=False) == []
    a, b = st.detect(img, curved=False), st.detect(img)
    assert [d.id for d in a] == [d.id for d in b] == [sid]
    _same(a[0], b[0])


def test_a_second_reading_does_not_keep_the_look_for_a_hidden_tag_away(monkeypatch):
    """`late` alone does not count as a find: the hidden tag is still looked for, and its plane reading wins."""
    img = _hidden()
    want = st.detect(img, curved=False)[0]
    fake = _copy(want)
    fake.H = want.H * 1.0
    fake.score, fake._plane = 0.123, want.corners.copy()
    calls = []

    def read(gray, cands, out, *a, **k):
        calls.append(len(out))
        return [fake]
    monkeypatch.setattr(st, "_curved_read", read)
    got = st.detect(img)
    assert calls and [d.id for d in got] == [want.id]
    _same(got[0], want)


@pytest.mark.parametrize("plane_from", ["occluded", "predicted", None])
def test_tracker_crop_takes_a_second_reading_only_when_no_plane_reading_exists(monkeypatch, sheet, plane_from):
    img, tid, geo, _ = sheet
    prev = _tag(st.detect(img), tid, geo, 96)
    tr = _tracker_with(prev)
    late, plane = _copy(prev), _copy(prev)
    late._plane, late.score = prev._plane.copy(), 0.11
    plane._plane, plane.corners, plane.score = None, prev._plane.copy(), 0.22
    seen = []

    def det(gray, *a, occluded=None, curved=None, **k):
        seen.append((occluded, curved))
        return ([_copy(plane)] if plane_from == "occluded" else []) if occluded else [_copy(late)]
    monkeypatch.setattr(st, "detect", det)
    monkeypatch.setattr(st, "_read_predicted", lambda *a: [_copy(plane)] if plane_from == "predicted" else [])
    d = tr._roi(img, prev)
    assert d.score == (0.11 if plane_from is None else 0.22)
    assert seen == [(None, True), (True, False)]      # the second crop detection makes no second reading of its own
    assert d._plane is not None                        # looked at once for its corners


def test_early_rejects_are_lower_bounds_of_the_fit():
    """#224: `read_sheet` and `corners` give up on a residual that no displacement can remove; the fits must never get
    below it, or a tag that used to be read would be dropped."""
    rng = np.random.default_rng(4)
    for i in range(60):
        s = 10 ** rng.uniform(-3, 0)
        eo = cu._NE[3] @ rng.normal(0, .02, 20) + rng.normal(0, s, len(cu._NE[3]))
        low = np.sqrt(np.mean((eo - cu._NQ @ (cu._NQ.T @ eo)) ** 2))
        assert cu._fit(3, eo, np.ones(len(eo), bool))[1] >= low * (1 - 1e-9)
        pts = rng.uniform(.5, 9.5, (int(rng.integers(12, 37)), 2))
        su = cu._mono(pts, 3) @ rng.normal(0, .02, (10, 2)) + rng.normal(0, s, pts.shape)
        Q = np.linalg.qr(cu._mono(pts, 4))[0]
        low = np.sqrt(((su - Q @ (Q.T @ su)) ** 2).sum(1).mean())
        for deg in (3, 4):
            eo = cu._NE[deg] @ rng.normal(0, .02, cu._NE[deg].shape[1])
            assert cu._fit(deg, eo, np.ones(len(eo), bool), cu._saddle_terms(deg, pts, su))[2] >= low * (1 - 1e-9)


def test_vertex_index_is_the_first_nearest_contour_point():
    """The outline of a one-pixel spur passes the same points twice: the first pass counts, as a nearest-point search
    would give."""
    im = np.zeros((80, 90), np.uint8)
    cv2.fillPoly(im, [np.array([[12, 10], [70, 18], [62, 66], [15, 60]], np.int32)], 255)
    im[40, 60:88] = 255
    cnt = cv2.findContours(im, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0][0][:, 0]
    assert len(np.unique(cnt, axis=0)) < len(cnt)
    for ap in (cnt[::7], cv2.approxPolyDP(cnt[:, None], 3, True)[:, 0]):
        assert st._vertex_index(cnt, ap) == [int(np.abs(cnt - v).sum(1).argmin()) for v in ap]


def test_pose_cov_takes_the_prior_size_for_the_second_reading_only(reread, sheet):
    """#229: points of a fitted sheet (second reading) are not 'measured one by one'; a plane reading on a bent sheet is."""
    from saddletag import _cov
    img, tid, geo, K = reread
    d = _tag(st.detect(img), tid, geo, 96)
    assert d._meas is not None and not _cov._is_measured(d)
    assert np.isfinite(d.pose_cov(K, None, 0.05)[0]).all()
    img, tid, geo, K = sheet
    d = _tag(st.detect(img), tid, geo, 96)
    assert d.blur is not None or d.iso is not None           # the plane reading: not taken for a second reading
    assert _cov._is_measured(d) == (d._meas is not None and bool(np.abs(d._meas[1] - d.saddles).max() <= 1e-6))
