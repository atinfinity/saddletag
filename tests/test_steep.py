"""detect(tilted="steep") (#231): a tag seen at about 80 degrees is a sliver; thin blobs of fine texture are stretched
in a crop to the length of their long side and read there, as the last look. Synthetic frames only. The look only adds
to what `tilted=True` reads, and it is not made unless asked for."""
import cv2
import numpy as np
import pytest

import saddletag as st
from saddletag import _stretch
from saddletag import lens as sl
from saddletag import render as rd

W, H, F = 1920, 1080, 1421.0
K = np.array([[F, 0, 963.97], [0, F, 552.19], [0, 0, 1]])
SQUARE = np.array([[[0, 0], [10, 0], [10, 10], [0, 10]]], np.float64)
SEED80 = 13           # scene(13): 0.5 m, 80 degrees; True reads nothing, "steep" reads the tag (checked on the tree before this change)
_BG = {}


def _bg(w=W, h=H):
    if (w, h) not in _BG:
        _BG[(w, h)] = rd.background(w, h, np.random.default_rng(7))
    return _BG[(w, h)]


def scene(seed, dist=0.5, tilt=80, mods=None, blur=0.7):
    """One tag (38 mm, 1920 x 1080, f = 1421 px) seen at `tilt` degrees. Returns (id, image, corners in the image)."""
    rng = np.random.default_rng(seed)
    R, t = rd.pose_from(dist, tilt, rng.uniform(0, 360), rng.uniform(0, 360),
                        (rng.uniform(-.2, .2) * dist, rng.uniform(-.1, .1) * dist))
    sid = int(rng.integers(0, len(st.CODES)))
    cv2.setRNGSeed(seed)      # rd.render draws noise with the global generator of cv2
    img, Hc = rd.render(st.module_matrix(sid) if mods is None else mods, 0.038, K, R, t, _bg(), rng, blur, 2.0)
    return sid, img, cv2.perspectiveTransform(SQUARE, np.asarray(Hc, np.float64))[0]


@pytest.fixture
def looks(monkeypatch):
    calls = []
    real = _stretch.look

    def spy(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(_stretch, "look", spy)
    return calls


def test_it_reads_a_tag_at_80_degrees_that_true_does_not():
    sid, img, gt = scene(SEED80)
    assert st.detect(img, tilted=True) == []
    ds = st.detect(img, tilted="steep")
    assert [d.id for d in ds] == [sid]
    d = ds[0]
    # the corners come back in the coordinates of the frame, not of the crop
    assert np.linalg.norm(d.corners - gt, axis=1).max() < 1.5
    assert np.linalg.norm(cv2.perspectiveTransform(st._SRC_SQ.reshape(-1, 1, 2).astype(np.float64), d.H).reshape(4, 2) - gt, axis=1).max() < 1.5
    saddles = cv2.perspectiveTransform(d.obj_modules.reshape(-1, 1, 2).astype(np.float64), d.H).reshape(-1, 2)
    assert np.abs(d.saddles - saddles).max() < 2.0
    assert d.blur is None and d.iso is None
    mod, px = d._meas           # what `pose()` uses is in the coordinates of the frame too
    assert np.abs(px - cv2.perspectiveTransform(np.float64(mod).reshape(-1, 1, 2), d.H).reshape(-1, 2)).max() < 2.0


@pytest.mark.parametrize("tilted", [None, False, True])
def test_the_look_is_not_made_without_steep(looks, tilted):
    _, img, _ = scene(SEED80)
    st.detect(img, tilted=tilted)
    assert looks == []
    st.detect(img, tilted="steep")
    assert looks == [1]


@pytest.mark.parametrize("seed, tilt", [(0, 75), (1, 70), (2, 60), (3, 80), (4, 75), (SEED80, 80)])
def test_it_only_adds_to_what_true_reads(seed, tilt):
    _, img, _ = scene(seed, tilt=tilt)
    a = st.detect(img, tilted=True)
    b = st.detect(img, tilted="steep")
    assert len(b) >= len(a)
    for x, y in zip(a, b):
        assert x.id == y.id
        for name in ("corners", "saddles", "H", "obj_modules"):
            assert np.array_equal(getattr(x, name), getattr(y, name))
        assert x.hamming == y.hamming and x.score == y.score


def _same(x, y):
    return all(np.array_equal(getattr(x, n), getattr(y, n)) for n in
               ("id", "corners", "saddles", "H", "obj_modules", "hamming", "score"))


def test_a_second_reading_of_a_bent_sheet_stays():
    """A bent sheet (#214): the tag is a second reading, not a plane one. A worse reading of the stretched crop must not
    take its place."""
    from test_curved_sheet import _scene
    img, tid, _, _ = _scene(96, 60, "cyl-0.4@45", 5)
    a = st.detect(img, tilted=True)
    b = st.detect(img, tilted="steep")
    assert [d.id for d in a] == [tid]
    assert len(b) == len(a) and all(_same(x, y) for x, y in zip(a, b))


def test_a_read_on_a_tag_already_read_is_dropped(monkeypatch):
    """Also when the first one failed the frame check (`_weak`), which `_dedupe` alone would replace."""
    sid, img, _ = scene(0, tilt=75)
    a = st.detect(img, tilted=True)
    assert [d.id for d in a] == [sid]
    real = _stretch.look
    extra = []

    def look(gray, detect, kc, found, *rest):
        ds = real(gray, detect, kc, [], *rest)          # as if the place had not been left out
        for d in ds:
            d._weak = False
        extra.extend(ds)
        return ds

    monkeypatch.setattr(_stretch, "look", look)
    dedupe = st._dedupe

    def weak(ds):
        for d in ds:
            if not any(d is e for e in extra):
                d._weak = True
        return dedupe(ds)

    monkeypatch.setattr(st, "_dedupe", weak)
    b = st.detect(img, tilted="steep")
    assert [d.id for d in extra] == [sid]
    assert len(b) == 1 and _same(a[0], b[0])


@pytest.mark.parametrize("kw", [dict(lens=sl.Brown(K)), dict(refine=False), dict(small_tags="off"), dict(_top=False), dict(_k=1.0)])
def test_it_is_not_made_where_it_does_not_apply(looks, kw):
    _, img, _ = scene(SEED80)
    st.detect(img, tilted="steep", **kw)
    assert looks == []


def test_a_value_other_than_the_four_raises():
    img = np.zeros((100, 100), np.uint8)
    for bad in ("x", "Steep", ""):
        with pytest.raises(ValueError):
            st.detect(img, tilted=bad)
    for ok in (None, False, True, "steep"):
        assert st.detect(img, tilted=ok) == []


# --- the three failures of the prototype (#231) -----------------------------------------------------------------------

def _clutter(seed, px=16, w=1280, h=720):
    """A busy background with a tag of `px` pixels seen from the front (as in test_far_fine)."""
    rng = np.random.default_rng(seed)
    cv2.setRNGSeed(seed)
    k = np.array([[920.0, 0, w / 2 - .5], [0, 920.0, h / 2 - .5], [0, 0, 1]])
    bg = rd.background(w, h, rng)
    dist = 920.0 * 0.1 / px
    sid = int(rng.integers(0, len(st.CODES)))
    cx, cy = rng.uniform(100, w - 100), rng.uniform(100, h - 100)
    R, t = rd.pose_from(dist, 0.0, rng.uniform(0, 360), rng.uniform(0, 360),
                        ((cx - (w / 2 - .5)) * dist / 920.0, (cy - (h / 2 - .5)) * dist / 920.0))
    return sid, rd.render(st.module_matrix(sid), 0.1, k, R, t, bg, rng, 0.7, 2.0)[0]


@pytest.mark.parametrize("seed", [0, 3, 7, 19, 21, 22])
def test_a_small_tag_seen_from_the_front_is_not_added(seed):
    """far_tags=False: a 16 px tag in clutter is not read (the look stretches thin tags only: the ratio of its sides)."""
    _, img = _clutter(seed)
    base = [d.id for d in st.detect(img, far_tags=False, tilted=True)]
    assert [d.id for d in st.detect(img, far_tags=False, tilted="steep")] == base
    assert [d.id for d in st.detect(img, far_tags=False)] == []


def test_the_ratio_is_what_keeps_the_16_px_tag_out(monkeypatch):
    _, img = _clutter(3)
    assert st.detect(img, far_tags=False, tilted="steep") == []
    monkeypatch.setattr(st, "STEEP_MIN_ASPECT", 0.0)
    assert [d.id for d in st.detect(img, far_tags=False, tilted="steep")] != []


@pytest.mark.parametrize("shape", [(1, 50), (3, 3), (50, 1), (23, 200), (200, 23), (1, 1), (24, 24)])
def test_tiny_images_do_not_raise(shape):
    img = np.random.default_rng(0).integers(0, 256, shape).astype(np.uint8)
    assert st.detect(img, tilted="steep") == []
    if min(shape) < 24:         # no blob is that small: the look does not even start
        assert _stretch.look(img, None, 1.0, [], 4, (0.65,), 0.84, 0.92, 2.0) == []


def test_few_nested_reads_without_a_tag(monkeypatch):
    """A background without a tag: "steep" makes at most STEEP_MAX x (1 + len(STEEP_LEVELS)) = 8 nested reads per frame
    more than True."""
    assert st.STEEP_MAX * (1 + len(st.STEEP_LEVELS)) == 8
    calls = []
    real = st.detect

    def counting(*a, **k):
        calls.append(1)
        return real(*a, **k)

    rng = np.random.default_rng(3)
    imgs = [rd.background(1280, 720, rng) for _ in range(5)]
    monkeypatch.setattr(st, "detect", counting)
    for img in imgs:
        assert real(img, tilted=True) == []
    base = len(calls)
    calls.clear()
    for img in imgs:
        assert real(img, tilted="steep") == []
    assert base <= len(calls) <= base + 8 * len(imgs)


# --- no wrong reads ----------------------------------------------------------------------------------------------

def _word_off(n_bits, seed):
    """Module matrix of a tag of the same make whose word is `n_bits` away from every word of the dictionary."""
    rng = np.random.default_rng(seed)
    words = set()
    for r in st._ROTS:
        words |= {int(x) for x in r}
    while True:
        w = int(rng.integers(0, 65536))
        if min(bin(w ^ x).count("1") for x in words) == n_bits:
            break
    m = st.module_matrix(0).copy()
    bits = st._to_bits(w).reshape(4, 4)
    b0 = st._to_bits(int(st._ROTS[0][0])).reshape(4, 4)
    p = m.shape[0] // 2 - 4
    for r in range(4):
        for c in range(4):
            if bits[r, c] != b0[r, c]:
                m[p + 2 * r:p + 2 * r + 2, p + 2 * c:p + 2 * c + 2] ^= 1
    return m


@pytest.mark.parametrize("seed", [SEED80, 21, 30, 2013])       # 2013: read as another tag without `_exact`
def test_a_word_3_bits_off_is_not_read(seed):
    _, img, _ = scene(seed, mods=_word_off(3, seed))
    assert st.detect(img, tilted="steep") == []


def test_exact_leaves_out_the_decodings_for_blur(monkeypatch):
    from test_defocus_disk_decode import _image      # strong disc defocus: read by the disc templates
    calls = []
    real = st._diskdec
    monkeypatch.setattr(st, "_diskdec", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    img = _image(24, 1.0)
    assert [d.id for d in st.detect(img)] == [24] and calls
    n = len(calls)
    assert st.detect(img, _exact=True) == []
    assert len(calls) == n


def test_exact_leaves_out_the_decoding_for_straight_blur(monkeypatch):
    calls = []
    real = st._blurdec
    monkeypatch.setattr(st, "_blurdec", lambda *a: (calls.append(1), real(*a))[1])
    _, img, _ = scene(2013, mods=_word_off(3, 2013))
    crops = []
    real_detect = st.detect

    def look_detect(crop, **k):
        crops.append(k.get("_exact"))
        n = len(calls)
        ds = real_detect(crop, **k)
        assert len(calls) == n
        return ds

    _stretch.look(img, look_detect, 1.0, [], st.STEEP_MAX, st.STEEP_LEVELS, st.STEEP_MIN_SCORE0,
                  st.STEEP_MIN_SCORE2, st.STEEP_MIN_ASPECT)
    assert crops and all(crops)
    _stretch.look(img, lambda c, **k: real_detect(c, **{**k, "_exact": False}), 1.0, [], st.STEEP_MAX, st.STEEP_LEVELS,
                  st.STEEP_MIN_SCORE0, st.STEEP_MIN_SCORE2, st.STEEP_MIN_ASPECT)
    assert calls                # the same crops do reach that decoding without it


def test_the_ratio_is_the_same_for_every_direction_of_the_tilt():
    """A tag tilted about its diagonal has four sides of nearly the same length, and is as thin as one tilted about a side."""
    sq = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    assert _stretch._aspect(sq) == pytest.approx(1.0)
    for deg in (0, 17, 45, 90, 133):
        a = np.radians(deg)
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        for tilt in (60, 80):
            thin = (sq - 5) @ np.diag([1.0, np.cos(np.radians(tilt))]) @ rot.T
            assert _stretch._aspect(thin) == pytest.approx(1 / np.cos(np.radians(tilt)))


# a grid that is no tag: 12 of its 16 blocks agree with the word of one ID and 4 cannot be read (score about 0.81)
FAKE = ["11101100", "10001101", "00111111", "10000111", "10001110", "10110101", "11000100", "10101110"]


@pytest.mark.parametrize("seed", [6, 10])     # noise seeds with which the look reads the grid when there is no floor (4 of 10 do)
def test_a_random_grid_that_hits_a_word_is_not_added(monkeypatch, seed):
    """The weak part of an exact read: the pattern of the ID correlates less with a grid that only happens to fit."""
    mods = np.pad(np.array([[int(c) for c in r] for r in FAKE], np.uint8), 1)
    R, t = rd.pose_from(1.154, 60.72, 233.01, 151.05)
    cv2.setRNGSeed(seed)
    img = rd.render(mods, 0.038, K, R, t, _bg(), np.random.default_rng(seed), noise=2)[0]
    assert st.detect(img, tilted=True) == []
    assert st.detect(img, tilted="steep") == []
    monkeypatch.setattr(st, "STEEP_MIN_SCORE0", 0.0)
    ds = st.detect(img, tilted="steep")
    assert [d.hamming for d in ds] == [0] and ds[0].score < 0.84       # the floor is what keeps it out
