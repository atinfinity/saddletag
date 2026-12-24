"""detect(far_tags=True) and the small outlines (#199): on a cluttered background a 16 px tag has an outline of 20 to 39
points in the work image (half size), too short for the small-blob look (from 4 * M = 40 points). far_tags=True gives
those outlines a second look of their own, for at most FAR_SMALL_MAX places per frame. Synthetic frames only."""
import cv2
import numpy as np
import pytest

import saddletag as st
from saddletag import render as rd

W, H, F = 1280, 720, 920.0
K = np.array([[F, 0, W / 2 - .5], [0, F, H / 2 - .5], [0, 0, 1]])
# seeds of _clutter: far_tags=True reads the 16 px tag, the code before #199 (far_tags=True) does not (checked on the tree before the change)
SEEDS = (15, 27, 29, 32, 46, 49)


def _clutter(seed, n=1, px=16):
    """A busy background (rd.background) with n tags of px pixels, side by side. Returns (ids, image)."""
    rng = np.random.default_rng(seed)
    bg = rd.background(W, H, rng)
    ids = []
    dist = F * 0.1 / px
    for j in range(n):
        ids.append(int(rng.integers(0, len(st.CODES))))
        cx = rng.uniform(100, W - 100) if n == 1 else np.linspace(150, W - 150, n)[j]
        cy = rng.uniform(100, H - 100)
        off = ((cx - (W / 2 - .5)) * dist / F, (cy - (H / 2 - .5)) * dist / F)
        R, t = rd.pose_from(dist, 0.0, rng.uniform(0, 360), rng.uniform(0, 360), off)
        bg = rd.render(st.module_matrix(ids[-1]), 0.1, K, R, t, bg, rng, 0.7, 2.0)[0]
    return ids, bg


def _key(ds):
    return [(d.id, d.corners.copy()) for d in ds]


def _same(a, b):
    return len(a) == len(b) and all(i == j and np.array_equal(p, q) for (i, p), (j, q) in zip(a, b))


@pytest.fixture
def far_small_calls(monkeypatch):
    calls = []
    real = st._far_small

    def spy(*a, **k):
        r = real(*a, **k)
        calls.append(r)
        return r

    monkeypatch.setattr(st, "_far_small", spy)
    return calls


@pytest.mark.parametrize("seed", SEEDS)
def test_far_tags_reads_a_16_px_tag_in_clutter_that_the_default_does_not(seed):
    (sid,), img = _clutter(seed)
    assert [d.id for d in st.detect(img)] == []
    assert [d.id for d in st.detect(img, far_tags=False)] == []
    ds = st.detect(img, far_tags=True)
    assert [d.id for d in ds] == [sid]


@pytest.mark.parametrize("seed", SEEDS[:2])
def test_tracker_reads_it_by_default_and_not_with_far_tags_false(seed):
    (sid,), img = _clutter(seed)
    assert [d.id for d in st.Tracker().update(img)] == [sid]
    assert [d.id for d in st.Tracker(far_tags=False).update(img)] == []


def test_the_default_output_has_no_such_look(far_small_calls):
    for seed in SEEDS:
        _, img = _clutter(seed)
        ref = _key(st.detect(img, tilted=False))
        assert _same(_key(st.detect(img)), ref)
        assert _same(_key(st.detect(img, far_tags=False)), ref)
    assert far_small_calls == []


def test_far_tags_true_looks_once_per_frame(far_small_calls):
    _, img = _clutter(SEEDS[0])
    assert len(st.detect(img, far_tags=True)) == 1
    assert len(far_small_calls) == 1       # the crops of the second look are nested calls: they do not run it


@pytest.mark.parametrize("kw", [dict(tilted=True), dict(tilted=False), dict(small_tags="off"), dict(_k=1.0)])
def test_the_look_does_not_run_where_far_tags_does_not_look(far_small_calls, kw):
    (sid,), img = _clutter(SEEDS[0])
    st.detect(img, far_tags=True, **kw)
    assert far_small_calls == []


def test_tracker_runs_it_on_full_frames_only(far_small_calls):
    """Tracker passes far_tags to the full-frame detect only: its crops (and the crops of every second look) do not run it."""
    (sid,), img = _clutter(SEEDS[0])
    trk = st.Tracker()
    for _ in range(3):
        assert [d.id for d in trk.update(img)] == [sid]
    assert trk.full_frames == 1 and len(far_small_calls) == 1


def test_at_most_two_places_are_read(monkeypatch):
    ids, img = _clutter(0, n=6)
    seen, looked = [], []
    real_fs, real_sp, real_det = st._far_small, st._second_pass, st.detect

    def fs(*a, **k):
        r = real_fs(*a, **k)
        seen.append(r)
        return r

    def sp(gray, small, *a, **k):
        if seen and small is seen[-1]:
            looked.append(len(small))
            st.detect = counting
            try:
                return real_sp(gray, small, *a, **k)
            finally:
                st.detect = real_det
        return real_sp(gray, small, *a, **k)

    crops = []

    def counting(*a, **k):
        crops.append(1)
        return real_det(*a, **k)

    monkeypatch.setattr(st, "_far_small", fs)
    monkeypatch.setattr(st, "_second_pass", sp)
    ds = real_det(img, far_tags=True)
    assert len(looked) == 1 and looked[0] > st.FAR_SMALL_MAX >= len(crops) > 0          # more candidates than places
    assert len(ds) >= 1
    n2 = len(crops)
    crops.clear()
    monkeypatch.setattr(st, "FAR_SMALL_MAX", 1)
    real_det(img, far_tags=True)
    assert 0 < len(crops) <= 1 <= n2


def _tag_like(side, dots=True):
    """Dark square (side x side) on light grey, with white dots on the rows at 1/3 and 2/3. Returns (gray, binary)."""
    g = np.full((40, 40), 200, np.uint8)
    g[10:10 + side, 10:10 + side] = 30
    if dots:
        for r in (10 + side // 3, 10 + 2 * side // 3):
            g[r, 12:10 + side - 1:2] = 200
    return g, np.where(g < 100, 255, 0).astype(np.uint8)


def _cands(g, b, **kw):
    cs = cv2.findContours(b, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
    return st._far_small(cs, b, g, 14), cs


def test_far_small_takes_outlines_from_20_to_39_points_with_changes():
    g, b = _tag_like(10)                                   # outer outline: 36 points
    c, cs = _cands(g, b)
    assert sorted(len(x) for x in cs)[-1] == 36
    assert len(c) == 1 and c[0][0][0] >= st.FAR_SMALL_CROSS and c[0][1] == (10, 10, 10, 10)
    assert _cands(*_tag_like(10, dots=False))[0] == []     # solid: no pattern, no changes
    g11, b11 = _tag_like(11)                               # 40 points: the small-blob look's, not this one's
    assert max(len(x) for x in cv2.findContours(b11, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]) == 40
    assert _cands(g11, b11)[0] == []
    g4, b4 = _tag_like(4)                                  # 12 points: below FAR_SMALL_MIN
    assert _cands(g4, b4)[0] == []


def test_far_small_uses_its_constants(monkeypatch):
    g, b = _tag_like(10)
    assert len(_cands(g, b)[0]) == 1
    monkeypatch.setattr(st, "FAR_SMALL_CROSS", 99)
    assert _cands(g, b)[0] == []
    monkeypatch.setattr(st, "FAR_SMALL_CROSS", 6)
    monkeypatch.setattr(st, "FAR_SMALL_MIN", 37)
    assert _cands(g, b)[0] == []


def test_the_look_keeps_every_read_of_the_texture_look_as_it_is(monkeypatch):
    """The look runs last: what far_tags=True read without it stays, with the same corners to the last bit (#199)."""
    shared = 0
    real = st._far_small
    for seed in range(12):
        (sid,), img = _clutter(seed, px=20)
        with monkeypatch.context() as m:
            m.setattr(st, "_far_small", lambda *a, **k: [])
            before = _key(st.detect(img, far_tags=True, _fine=False))
        boxes = []
        with monkeypatch.context() as m:
            m.setattr(st, "_far_small", lambda *a, **k: boxes.append(real(*a, **k)) or boxes[-1])
            after = _key(st.detect(img, far_tags=True, _fine=False))
        assert _same(after[:len(before)], before)
        # frames where the small outline is a candidate as well: the other order would read the tag from another crop
        shared += any(bx <= c.mean(0)[0] / 2 <= bx + bw and by <= c.mean(0)[1] / 2 <= by + bh
                      for _, c in before for _, (bx, by, bw, bh) in boxes[0])
    assert shared >= 3


def test_strong_blur_still_gets_a_frame_where_only_this_look_reads(monkeypatch):
    """strong_blur=True looks only when nothing was read so far: this look must not take that away (a near tag may be lost)."""
    (sid,), img = _clutter(SEEDS[0])
    calls = []
    real = st._strong_motion
    monkeypatch.setattr(st, "_strong_motion", lambda *a, **k: calls.append(1) or real(*a, **k))
    assert [d.id for d in st.detect(img, far_tags=True, strong_blur=True)] == [sid]
    assert calls == [1]


def test_backlight_looks_before_this_look(monkeypatch):
    """This look comes after the backlight look, so the reads of that look stay as they are."""
    _, img = _clutter(SEEDS[0])
    order = []
    unlit, small = st._unlit_pass, st._far_small
    monkeypatch.setattr(st, "_has_glare", lambda *a, **k: True)
    monkeypatch.setattr(st, "_unlit_pass", lambda *a, **k: order.append("backlight") or unlit(*a, **k))
    monkeypatch.setattr(st, "_far_small", lambda *a, **k: order.append("far_small") or small(*a, **k))
    st.detect(img, far_tags=True, backlight=True)
    assert order == ["backlight", "far_small"]
