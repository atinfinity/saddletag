"""detect(lens=, tilted="steep") (#231): in the look through `lens=`, the thin places of fine texture that no detection covers get a view of
their own and the stretched look in it (`lens.relook(steep=True)`). It only adds to what `lens=` with `tilted=True` reads, and it is not made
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


@pytest.mark.parametrize("tilted", [None, False, True])
def test_the_look_is_not_made_without_steep(looks, monkeypatch, tilted):
    _, img, _ = _tag(SEED)
    seen = []
    real = sl.relook
    monkeypatch.setattr(sl, "relook", lambda *a, **k: (seen.append(k.get("steep")), real(*a, **k))[1])
    st.detect(img, lens=LENS, tilted=tilted)
    assert looks == [] and seen and not any(seen)


def test_the_look_is_asked_for_by_steep(looks, monkeypatch):
    _, img, _ = _tag(SEED)
    seen = []
    real = sl.relook
    monkeypatch.setattr(sl, "relook", lambda *a, **k: (seen.append(k.get("steep")), real(*a, **k))[1])
    st.detect(img, lens=LENS, tilted="steep")
    assert seen[0] is True and looks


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
    tid, img, _ = _tag(SEED)
    real = _stretch.places
    monkeypatch.setattr(_stretch, "places", lambda g, found=(), most=4: real(g, found, most) * (2 if g.shape == img.shape else 1))
    assert [d.id for d in st.detect(img, lens=LENS, tilted="steep")] == [tid]
