"""detect(lens=, tilted="steep") (#231): in the look through `lens=`, the thin places of fine texture that no detection covers get a view of
their own and the stretched look in it (`lens.relook(steep=[])`, joined by `lens._add_steep`). It only adds to what `lens=` with `tilted=True` reads, and it is not made
unless asked for. Synthetic frames (benchmarks/synth_distort.py) only."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
import synth_distort as sd  # noqa: E402
import saddletag as st  # noqa: E402
from saddletag import _stretch  # noqa: E402
from saddletag import lens as sl  # noqa: E402
from saddletag import render as rd  # noqa: E402
from test_lens import FIELDS, H, KF, SIZE, W  # noqa: E402

LENS = sl.Fisheye(KF)
SEED = 119            # a 60 px tag at the edge of a 180 degree fisheye: lens= (with True) reads nothing, "steep" reads it (checked before this change)


def _tag(s, side=60):
    """One tag of apparent side `side` px at the edge (half-diagonal ratio 0.8) of a 180 degree fisheye. Returns (id, image, true corners), or None when no such pose fits the frame."""
    model = sd.Fisheye(KF)
    rng = np.random.default_rng(s)
    az = rng.uniform(0, 2 * np.pi)
    r = np.hypot(W / 2, H / 2)
    uv = np.array([W / 2 - 0.5 + 0.8 * r * np.cos(az), H / 2 - 0.5 + 0.8 * r * np.sin(az)])
    R, _ = rd.pose_from(1.0, rng.uniform(0, 50), rng.uniform(0, 360), rng.uniform(0, 360))
    t = sd.place_tag(model, SIZE, 8, uv, R, side)
    if t is None or not sd.in_view(model, SIZE, 8, R, t, W, H):
        return None
    tid = s % len(st.CODES)
    cv2.setRNGSeed(s)
    img, proj = sd.render_distorted(st.module_matrix(tid), SIZE, model, R, t, rd.background(W, H, np.random.default_rng(1)))
    return tid, img, proj(np.float64([[0, 0], [10, 0], [10, 10], [0, 10]]))


def _same(a, b):
    for f in FIELDS:
        va, vb = getattr(a, f), getattr(b, f)
        assert (np.array_equal(va, vb) if isinstance(va, np.ndarray) else va == vb), f


@pytest.fixture
def looks(monkeypatch):
    calls = []
    real = _stretch.look

    def spy(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(_stretch, "look", spy)
    return calls


def test_it_reads_a_tag_that_lens_alone_does_not():
    tid, img, gt = _tag(SEED)
    assert st.detect(img, lens=LENS) == [] and st.detect(img, lens=LENS, tilted=True) == []
    ds = st.detect(img, lens=LENS, tilted="steep")
    assert [d.id for d in ds] == [tid]
    d = ds[0]
    assert max(np.linalg.norm(gt - c, axis=1).min() for c in d.corners) < 3.0     # in the pixels of the frame, not of the view
    assert np.isfinite(d.saddles).all() and np.isfinite(d.H).all()
    rvec, tvec = d.pose(KF, None, SIZE)
    cov, _ = d.pose_cov(KF, None, SIZE)
    assert np.isfinite(rvec).all() and np.isfinite(tvec).all() and np.isfinite(cov).all()


@pytest.mark.parametrize("tilted", [None, False, True])
def test_the_look_is_not_made_without_steep(looks, monkeypatch, tilted):
    _, img, _ = _tag(SEED)
    seen = []
    real = sl.relook
    monkeypatch.setattr(sl, "relook", lambda *a, **k: (seen.append(k.get("steep")), real(*a, **k))[1])
    st.detect(img, lens=LENS, tilted=tilted)
    assert looks == [] and seen and all(x is None for x in seen)


def test_the_look_is_asked_for_by_steep(looks, monkeypatch):
    _, img, _ = _tag(SEED)
    seen = []
    real = sl.relook
    monkeypatch.setattr(sl, "relook", lambda *a, **k: (seen.append(k.get("steep")), real(*a, **k))[1])
    st.detect(img, lens=LENS, tilted="steep")
    assert isinstance(seen[0], list) and all(x is None for x in seen[1:]) and looks


@pytest.mark.parametrize("kw", [dict(refine=False), dict(small_tags="off"), dict(_top=False), dict(_k=1.0)])
def test_it_is_not_made_where_it_does_not_apply(looks, kw):
    _, img, _ = _tag(SEED)
    st.detect(img, lens=LENS, tilted="steep", **kw)
    assert looks == []


@pytest.mark.parametrize("seed", [SEED, 134, 239])
def test_it_only_adds(seed):
    """Everything that lens= with True reads stays, bit for bit, and what `lens=` alone reads too."""
    tid, img, _ = _tag(seed)
    a = st.detect(img, lens=LENS, tilted=True)
    b = st.detect(img, lens=LENS, tilted="steep")
    assert len(b) >= len(a)
    for x in a:
        y = [y for y in b if y.id == x.id and np.array_equal(y.corners, x.corners)]
        assert len(y) == 1
        _same(x, y[0])
    assert {d.id for d in b} - {d.id for d in a} <= {tid}


def test_what_lens_reads_is_not_changed():
    """A tag that `lens=` reads at 120 px: the same detection with or without the look."""
    n = read = 0
    for s in range(60):
        x = _tag(s, 120)
        if x is None:
            continue
        n += 1
        img = x[1]
        a = st.detect(img, lens=LENS, tilted=True)
        b = st.detect(img, lens=LENS, tilted="steep")
        assert [d.id for d in b][:len(a)] == [d.id for d in a]
        read += len(a) > 0
        for x, y in zip(a, b):
            _same(x, y)
    assert n >= 5 and read >= 3


def test_without_a_tag_nothing_is_added():
    rng = np.random.default_rng(5)
    for _ in range(3):
        img = rd.background(W, H, rng)
        assert st.detect(img, lens=LENS, tilted="steep") == []


def test_a_word_far_from_the_dictionary_is_not_added():
    from test_steep import _word_off
    model = sd.Fisheye(KF)
    for seed in (SEED, 134):
        rng = np.random.default_rng(seed)
        az = rng.uniform(0, 2 * np.pi)
        r = np.hypot(W / 2, H / 2)
        uv = np.array([W / 2 - 0.5 + 0.8 * r * np.cos(az), H / 2 - 0.5 + 0.8 * r * np.sin(az)])
        R, _ = rd.pose_from(1.0, rng.uniform(0, 50), rng.uniform(0, 360), rng.uniform(0, 360))
        t = sd.place_tag(model, SIZE, 8, uv, R, 60)
        cv2.setRNGSeed(seed)
        img, _ = sd.render_distorted(_word_off(3, seed), SIZE, model, R, t, rd.background(W, H, np.random.default_rng(1)))
        assert st.detect(img, lens=LENS, tilted="steep") == st.detect(img, lens=LENS, tilted=True)


def test_few_looks_per_frame(looks):
    _, img, _ = _tag(SEED)
    st.detect(img, lens=LENS, tilted="steep")
    assert len(looks) <= sl.STEEP_CROPS


def test_a_tag_read_in_two_crops_is_added_once(monkeypatch):
    """The places are doubled, so that two crops read the same tag: `_add_steep` drops the second."""
    tid, img, _ = _tag(SEED)
    real = _stretch.places
    monkeypatch.setattr(_stretch, "places", lambda g, found=(), most=4: real(g, found, most) * (2 if g.shape == img.shape else 1))
    got = []
    real_add = sl._add_steep
    monkeypatch.setattr(sl, "_add_steep", lambda out, found: (got.append(len(found)), real_add(out, found))[1])
    assert [d.id for d in st.detect(img, lens=LENS, tilted="steep")] == [tid]
    assert got and got[0] >= 2


# ---- the conditions that guard what the look adds, one test each (a copy of lens.py without the condition fails it)

def _fake(corners, tid=5, hamming=0, plane=False):
    d = st.Detection()
    d.id, d.hamming, d.score, d.blur, d.iso, d.fit = tid, hamming, 1.0, None, None, None
    d.corners = np.float64(corners)
    d.saddles = d.corners.copy()
    d.obj_modules = np.float64([[0, 0], [10, 0], [10, 10], [0, 10]])
    d.H = np.eye(3)
    d._weak, d._meas, d._remeas = False, None, None
    d._plane = d.corners.copy() if plane else None
    return d


def _box(cx, cy, w=100, h=100):
    return [[cx - w / 2, cy - h / 2], [cx + w / 2, cy - h / 2], [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]]


PLACE = np.array([400.0, 300.0])
SIDES = (60.0, 6.0)             # the thin blob at PLACE: its diagonal is hypot(*SIDES), about 60.3
GRAY = np.full((H, W), 128, np.uint8)


@pytest.fixture
def stub(monkeypatch):
    """`relook` with the views, the plain detector and the stretched look replaced: the crop is the frame, `to_image` is the identity."""
    s = type("S", (), {})()
    s.reads, s.found, s.look_calls, s.plain = [], [], [], []
    monkeypatch.setattr(sl, "to_image", lambda lens, v, p: np.asarray(p, float).reshape(-1, 2))
    monkeypatch.setattr(sl, "_back", lambda *a: True)
    monkeypatch.setattr(sl, "render_view", lambda gray, lens, v, fill=None: gray)
    monkeypatch.setattr(sl, "_blobs", lambda gray, work_size: [])
    monkeypatch.setattr(_stretch, "places", lambda g, found=(), most=4: (s.found.append([np.array(q) for q in found]), [(1.0, PLACE, None, SIDES)])[1])
    monkeypatch.setattr(_stretch, "look", lambda *a, **k: (s.look_calls.append(1), list(s.reads))[1])
    monkeypatch.setattr(st, "detect", lambda crop, **k: list(s.plain))
    return s


def _relook(dets=(), late=None):
    steep = []
    out = sl.relook(GRAY, list(dets), LENS, work_size=640, late=late, steep=steep, curved=False)
    return steep, out


def test_a_read_in_the_crop_is_kept(stub):
    stub.reads = [_fake(_box(*PLACE))]
    steep, out = _relook()
    assert len(steep) == 1 and out == [] and stub.look_calls


def test_a_read_with_two_corrected_bits_is_dropped(stub):
    stub.reads = [_fake(_box(*PLACE), hamming=sl.MAX_HAMMING + 1)]
    assert _relook()[0] == []
    stub.reads = [_fake(_box(*PLACE), hamming=sl.MAX_HAMMING)]
    assert len(_relook()[0]) == 1


def test_a_read_far_from_the_place_is_dropped(stub):
    dg = float(np.hypot(*SIDES))
    stub.reads = [_fake(_box(PLACE[0] + 0.6 * dg, PLACE[1]))]
    assert _relook()[0] == []
    stub.reads = [_fake(_box(PLACE[0] + 0.4 * dg, PLACE[1]))]
    assert len(_relook()[0]) == 1


def test_no_crop_where_a_crop_read_something(stub):
    big = _fake(_box(*PLACE))                  # a detection whose own crop reads a tag at PLACE
    stub.plain = [_fake(_box(*PLACE))]
    stub.reads = [_fake(_box(*PLACE))]
    steep, out = _relook([big])
    assert stub.look_calls == [] and steep == [] and len(out) == 1
    stub.plain = []                            # the crop reads nothing: the look is made
    steep, _ = _relook([big])
    assert stub.look_calls == [1] and len(steep) == 1


def test_places_are_asked_for_without_the_tags_already_read(stub):
    a, b = _fake(_box(100, 100)), _fake(_box(900, 500), plane=True)
    stub.plain = []
    _relook([a], late=[b])
    quads = stub.found[0]
    assert len(quads) == 2 and any(np.allclose(q, a.corners) for q in quads) and any(np.allclose(q, b.corners) for q in quads)


def test_add_steep_keeps_only_a_read_that_is_new():
    thin = _fake(_box(200, 200, 100, 10), tid=7)
    on_it = _fake(_box(200, 200, 40, 4), tid=9)                      # another ID on a tag that is read
    near = _fake(_box(200, 215, 40, 4), tid=7)                       # the same ID within a quarter of the diagonal, outside the tag
    other = _fake(_box(200, 215, 40, 4), tid=8)                      # another ID there: new
    far = _fake(_box(200, 280, 40, 4), tid=7)                        # the same ID far away: new
    assert sl._add_steep([thin], [on_it]) == []
    assert sl._add_steep([thin], [near]) == []
    assert sl._add_steep([thin], [other]) == [other]
    assert sl._add_steep([thin], [far]) == [far]


def test_add_steep_drops_the_same_tag_twice():
    a, b = _fake(_box(600, 400, 40, 4), tid=3), _fake(_box(601, 400, 40, 4), tid=3)
    assert sl._add_steep([], [a, b]) == [a]
    assert sl._add_steep([], [a, _fake(_box(600, 480, 40, 4), tid=3)])[0] is a


def _late_scene(monkeypatch, steep_read, dim=None):
    """detect(lens, "steep") on a blank frame; the look through the lens reads `steep_read` in its own list and puts the second reading X
    (`late`) at the same place; `dim` is read by the look for a dim tag against a backlight."""
    x = _fake(_box(300, 300, 60, 8), tid=24, plane=True)

    def fake(gray, dets, lens, work_size=None, late=None, steep=None, **kw):
        late.append(x)
        if steep is not None:
            steep.append(steep_read)
        return []

    monkeypatch.setattr(sl, "relook", fake)
    if dim is not None:
        monkeypatch.setattr(st, "_dim_gate", lambda *a: True)
        monkeypatch.setattr(st, "_dim_pass", lambda *a, **k: [dim])
    return x


def test_a_second_reading_is_not_lost_to_the_look(monkeypatch):
    s = _fake(_box(300, 300, 60, 8), tid=23)
    x = _late_scene(monkeypatch, s)
    for tilted in (True, "steep"):
        assert st.detect(GRAY, lens=LENS, tilted=tilted, curved=True) == [x]


def test_a_second_reading_comes_before_the_added_read(monkeypatch):
    s = _fake(_box(600, 500, 60, 8), tid=23)
    x = _late_scene(monkeypatch, s)
    assert st.detect(GRAY, lens=LENS, tilted=True, curved=True) == [x]
    assert st.detect(GRAY, lens=LENS, tilted="steep", curved=True) == [x, s]


def test_a_dim_read_is_not_lost_to_the_look(monkeypatch):
    dim = _fake(_box(300, 301, 60, 8), tid=23)
    s = _fake(_box(300, 300, 60, 8), tid=23)
    _late_scene(monkeypatch, s, dim=dim)
    for tilted in (True, "steep"):
        got = st.detect(GRAY, lens=LENS, tilted=tilted, backlight=True, curved=False)
        assert dim in got and s not in got
