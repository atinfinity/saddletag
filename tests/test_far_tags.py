"""detect(far_tags=True) and Tracker(far_tags=...) (#195): a small tag far from a big one is dropped in a frame in which a
tag was found, because the fine-texture look ran only for an empty frame. Synthetic flat images: a 100 px tag (with its
quiet zone) in the top left and a small tag elsewhere (the pixel size counts the quiet zone)."""
import cv2
import numpy as np
import pytest

import saddletag as st

BIG, SMALL = 3, 17
W, H = 1280, 720


def _patch(tid, px):
    m = np.pad(st.module_matrix(tid), 1, constant_values=1).astype(np.float32)
    k = cv2.resize(np.kron(m, np.ones((8, 8), np.float32)), (px, px), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(k, (0, 0), 0.7) * 170 + 40


def _scene(px, gap=None, seed=0):
    """gap=None: the small tag is far away (900, 500); else it sits `gap` px to the right of the big tag."""
    img = np.full((H, W), 215, np.float32)
    img[60:160, 60:160] = _patch(BIG, 100)
    x, y = (900, 500) if gap is None else (160 + gap, 60 + (100 - px) // 2)
    img[y:y + px, x:x + px] = _patch(SMALL, px)
    img += np.random.default_rng(seed).normal(0, 2, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _ids(ds):
    return sorted(d.id for d in ds)


def _key(ds):
    return [(d.id, d.corners.copy()) for d in ds]


def _same(a, b):
    return len(a) == len(b) and all(i == j and np.array_equal(p, q) for (i, p), (j, q) in zip(a, b))


@pytest.fixture
def far():
    return _scene(20)


@pytest.fixture
def adjacent():
    return _scene(24, gap=4)


@pytest.fixture
def texture_calls(monkeypatch):
    calls = []
    real = st._tilt_texture

    def spy(*a, **k):
        calls.append((a, k, [d.id for d in (a[2] if len(a) > 2 else None) or []]))
        return real(*a, **k)

    monkeypatch.setattr(st, "_tilt_texture", spy)
    return calls


def test_far_tag_is_found_only_with_far_tags(far):
    assert _ids(st.detect(far)) == [BIG]
    assert _ids(st.detect(far, far_tags=False)) == [BIG]
    assert _ids(st.detect(far, far_tags=True)) == [BIG, SMALL]


def test_far_tags_keeps_what_the_default_finds_and_adds_nothing_else(far, adjacent):
    for img in (far, adjacent):
        base = _key(st.detect(img))
        on = _key(st.detect(img, far_tags=True))
        assert base and _same(on[:len(base)], base) and len(on) == len(base) + 1


def test_default_and_off_are_the_same_as_tilted_false_when_a_tag_is_found(far, adjacent):
    for img in (far, adjacent):
        ref = _key(st.detect(img, tilted=False))
        assert ref
        assert _same(_key(st.detect(img)), ref)
        assert _same(_key(st.detect(img, far_tags=False)), ref)


def test_a_small_tag_next_to_the_big_one_needs_the_erasing(adjacent, monkeypatch):
    assert _ids(st.detect(adjacent, far_tags=True, _fine=False)) == [BIG, SMALL]
    monkeypatch.setattr(st, "FAR_ERASE", 0.0)       # nothing erased: the two blobs of texture are one
    assert _ids(st.detect(adjacent, far_tags=True, _fine=False)) == [BIG]


def test_every_found_tag_is_erased_at_its_place_on_the_half_size_map(monkeypatch):
    """Work image = original / (2, 3); the map is half of that. Corners are pixel centres, scaled 1.3 times."""
    polys = []
    real = cv2.fillConvexPoly

    def spy(img, pts, *a, **k):
        polys.append(np.asarray(pts).reshape(-1, 2).tolist())
        return real(img, pts, *a, **k)

    class Found:
        def __init__(self, dx, dy):
            self.corners = np.array([[100.5, 151], [220.5, 151], [220.5, 331], [100.5, 331]]) + (dx, dy)

    monkeypatch.setattr(cv2, "fillConvexPoly", spy)
    img = np.random.default_rng(0).integers(0, 255, (240, 320), np.uint8)
    st._tilt_texture(img, 80, [Found(0, 0), Found(240, 120)], 2.0, 3.0)
    # x: 160.5 -/+ 78 -> (82.5 + 0.5) / 4 - 0.5 = 20.25, 59.25;  y: 241 -/+ 117 -> (124 + 0.5) / 6 - 0.5 = 20.25, 59.25
    a = [[20, 20], [59, 20], [59, 59], [20, 59]]
    assert polys == [a, [[x + 60, y + 20] for x, y in a]]


def test_the_texture_look_runs_only_when_asked(far, texture_calls):
    st.detect(far)
    st.detect(far, far_tags=False)
    assert texture_calls == []
    ds = st.detect(far, far_tags=True)
    assert _ids(ds) == [BIG, SMALL] and len(texture_calls) == 1       # once: the crops of the second look do not run it
    # the found tag is handed over to be erased
    assert texture_calls[0][2] == [BIG]


@pytest.mark.parametrize("kw", [dict(tilted=False), dict(small_tags="off")])
def test_far_tags_does_nothing_without_the_look(far, texture_calls, kw):
    assert _same(_key(st.detect(far, far_tags=True, **kw)), _key(st.detect(far, **kw)))
    assert texture_calls == []


def test_tilted_true_looks_once_with_or_without_far_tags(far, texture_calls):
    a = _key(st.detect(far, tilted=True))
    n = len(texture_calls)
    assert n == 1
    b = _key(st.detect(far, tilted=True, far_tags=True))
    assert len(texture_calls) == 2 * n and _same(a, b)
    assert all(c[2] == [] for c in texture_calls)      # tilted=True erases nothing


def test_a_frame_without_a_tag_is_the_same_with_far_tags():
    img = np.full((H, W), 200, np.uint8)
    rng = np.random.default_rng(1)
    img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    assert _ids(st.detect(img)) == _ids(st.detect(img, far_tags=True)) == []


def test_lens_second_look_does_not_run_the_texture_look(far, texture_calls):
    from saddletag.lens import Brown
    K = np.array([[900.0, 0, W / 2], [0, 900.0, H / 2], [0, 0, 1]])
    ds = st.detect(far, lens=Brown(K, np.zeros(5)), far_tags=True)
    assert len(texture_calls) == 1 and BIG in _ids(ds)


# ---- Tracker

@pytest.fixture
def detect_calls(monkeypatch):
    calls = []
    real = st.detect

    def spy(gray, *a, **k):
        calls.append((gray.shape, k.get("far_tags")))
        return real(gray, *a, **k)

    monkeypatch.setattr(st, "detect", spy)
    return calls


def test_tracker_is_on_by_default_and_far_tags_false_turns_it_off(far):
    assert st.Tracker().far_tags is True
    assert st.Tracker(far_tags=True).far_tags is True
    assert st.Tracker(far_tags=False).far_tags is False
    assert _ids(st.Tracker().update(far)) == [BIG, SMALL]
    assert _ids(st.Tracker(far_tags=False).update(far)) == [BIG]


def test_tracker_gives_far_tags_to_the_full_frame_only(far, detect_calls):
    trk = st.Tracker()
    for i in range(3):
        out = trk.update(far)
        assert _ids(out) == [BIG, SMALL]
    assert trk.full_frames == 1                      # the later frames were read in the crops
    full = [c for c in detect_calls if c[0] == far.shape]
    crops = [c for c in detect_calls if c[0] != far.shape]
    assert full == [(far.shape, True)] and len(crops) >= 4
    assert all(c[1] is None for c in crops)


def test_tracker_off_passes_false(far, detect_calls):
    st.Tracker(far_tags=False).update(far)
    assert detect_calls == [(far.shape, False)]


def test_tracker_runs_the_texture_look_only_in_the_full_frame(far, texture_calls):
    trk = st.Tracker(redetect_every=3)
    for _ in range(4):
        trk.update(far)
    assert trk.full_frames == 2 and len(texture_calls) == 2
