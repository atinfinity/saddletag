"""detect(tilted=True) (#114): a tag seen at 75 degrees, 1.0 m, on the images of benchmarks/eval_uneven.py (the first
20 of the condition "ideal 1.0 m 75"). Synthetic only. Since #142 the default (tilted=None) adds a limited texture look to a frame with no detection;
tilted=False is the old default."""
import pathlib
import sys

import numpy as np
import pytest

import saddletag as st
from saddletag import render as rd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "benchmarks"))
import eval_uneven as ev  # noqa: E402

N = 20
MIN_TILTED = 8      # of 20: 10 measured (the default finds 5); the floor leaves room for a platform difference


@pytest.fixture(scope="module")
def images():
    bg = rd.background(ev.W, ev.H, np.random.default_rng(ev.BG_SEED))
    return [(sid, img) for sid, img, *_ in ev.condition_images(bg, "ideal", 1.0, 75, N)]


def _ids(ds):
    return {d.id for d in ds}


def test_tilted_finds_at_least_the_default_and_the_floor(images):
    base = tilt = 0
    for sid, img in images:
        b, t = _ids(st.detect(img, tilted=False)), _ids(st.detect(img, tilted=True))
        assert b <= {sid} and t <= {sid}, "no other ID"
        base += sid in b
        tilt += sid in t
        assert sid in t or sid not in b, "a tag the default finds is also found with tilted=True"
    assert tilt >= max(base, MIN_TILTED)


def _key(ds):
    return [(d.id, np.round(d.corners, 6).tolist()) for d in ds]


def test_default_is_the_same_as_tilted_none(images):
    for _, img in images[:8]:
        assert _key(st.detect(img)) == _key(st.detect(img, tilted=None))


def test_default_equals_tilted_false_when_something_is_found(images, glare_images):
    """A frame in which the first pass finds a tag gets no extra look: identical to tilted=False."""
    n = 0
    for _, img in images + glare_images:
        b = st.detect(img, tilted=False)
        if b:
            n += 1
            assert _key(st.detect(img)) == _key(b)
    assert n >= 5


def test_default_finds_a_steeply_tilted_tag_that_tilted_false_misses(glare_images):
    """lcd+glare 1.0 m 70: tilted=False finds about 1 of 20, the automatic look about 15 (11 -> 78 % on 100)."""
    base = auto = 0
    for sid, img in glare_images:
        b, a = _ids(st.detect(img, tilted=False)), _ids(st.detect(img))
        assert a <= {sid}, "no other ID"
        assert sid in a or sid not in b
        base += sid in b
        auto += sid in a
    assert auto >= max(base + 6, MIN_AUTO)


def test_auto_look_runs_only_on_an_empty_frame_with_limits(glare_images, monkeypatch):
    calls = []
    real = st._tilt_texture
    monkeypatch.setattr(st, "_tilt_texture", lambda im, long_max=140: calls.append(long_max) or real(im, long_max))
    found = next(img for _, img in glare_images if st.detect(img, tilted=False))
    empty = next(img for _, img in glare_images if not st.detect(img, tilted=False))
    calls.clear()
    st.detect(found)
    assert calls == []
    st.detect(empty, tilted=False)
    st.detect(empty, small_tags="off")
    assert calls == []
    st.detect(empty)
    assert calls == [80]
    seen = []
    monkeypatch.setattr(st, "_second_pass", lambda g, c, o, fx, fy, f, limit, *a, **k: seen.append(limit) or [])
    st.detect(empty, far_tags=False)
    assert seen[-1] == st.TILT_AUTO_MAX == 2


def test_no_auto_look_inside_a_lens_relook_or_a_nested_call(glare_images, monkeypatch):
    """lens.relook and the nested crop calls (_k) pass tilted=False / _k: the automatic look runs once per frame, at the top."""
    from saddletag import lens as sl
    seen = []
    real = st.detect
    monkeypatch.setattr(st, "detect", lambda g, *a, **k: seen.append((k.get("tilted"), k.get("_k") is not None)) or real(g, *a, **k))
    h, w = 360, 640
    K = np.array([[300.0, 0, w / 2], [0, 300.0, h / 2], [0, 0, 1]])
    img = np.random.default_rng(3).integers(60, 200, (h, w)).astype(np.uint8)
    sl.relook(img, [], sl.Fisheye(K))
    assert seen and all(t is False for t, _ in seen), seen
    empty = next(img for _, img in glare_images if not st.detect(img, tilted=False))
    calls = []
    real_tex = st._tilt_texture
    monkeypatch.setattr(st, "_tilt_texture", lambda im, long_max=140: calls.append(long_max) or real_tex(im, long_max))
    seen.clear()
    real(empty)
    assert calls == [80]                    # nested crop calls (_k set) never start another look


def test_tilt_texture_long_side_limit():
    rng = np.random.default_rng(0)
    img = np.full((300, 400), 128, np.uint8)
    img[60:100, 100:200] = rng.integers(0, 255, (40, 100))
    assert st._tilt_texture(img) and st._tilt_texture(img, 80) == []


def test_no_detection_without_a_tag():
    for i in range(4):
        rng = np.random.default_rng(5000 + i)
        bg = rd.background(ev.W, ev.H, rng)
        img = np.clip(bg + rng.normal(0, 2.0, bg.shape), 0, 255).astype(np.uint8)
        assert st.detect(img, tilted=True) == []


# ---- #123: places of dense fine texture get a 2x look (tilted=True only) ----
MIN_AUTO = 10       # of 20 for the automatic look on the same images (about 15 measured)
MIN_TEXTURE = 12    # of 20: 15 measured on "lcd+glare 1.0 m 70" (the default finds 1, the outline-only tilted 6)


@pytest.fixture(scope="module")
def glare_images():
    bg = rd.background(ev.W, ev.H, np.random.default_rng(ev.BG_SEED))
    return [(sid, img) for sid, img, *_ in ev.condition_images(bg, "lcd+glare", 1.0, 70, N)]


def test_texture_candidates_on_a_screen_with_glare(glare_images):
    base = tilt = 0
    for sid, img in glare_images:
        b, t = _ids(st.detect(img, tilted=False)), _ids(st.detect(img, tilted=True))
        assert b <= {sid} and t <= {sid}, "no other ID"
        base += sid in b
        tilt += sid in t
    assert tilt >= max(base, MIN_TEXTURE)


def test_tilted_keeps_every_default_detection(glare_images):
    """The default path is not touched: whatever it finds, tilted=True finds too (same ID, same corners)."""
    for _, img in glare_images[:10]:
        base = {d.id: d.corners for d in st.detect(img, tilted=False)}
        tilt = {d.id: d.corners for d in st.detect(img, tilted=True)}
        for k, c in base.items():
            assert k in tilt and np.allclose(tilt[k], c, atol=0.5)


def test_tilted_false_does_not_call_tilt_texture(glare_images, monkeypatch):
    def boom(*a):
        raise AssertionError("_tilt_texture called")
    monkeypatch.setattr(st, "_tilt_texture", boom)
    st.detect(glare_images[0][1], tilted=False)


def test_tilt_texture_edge_cases():
    assert st._tilt_texture(np.zeros((1, 1), np.uint8)) == []
    assert st._tilt_texture(np.full((3, 400), 120, np.uint8)) == []
    assert st._tilt_texture(np.full((200, 300), 128, np.uint8)) == []
    rng = np.random.default_rng(0)
    img = np.full((200, 300), 128, np.uint8)
    img[60:100, 100:160] = rng.integers(0, 255, (40, 60))
    res = st._tilt_texture(img)
    assert res and all(len(r) == 2 and len(r[1]) == 4 for r in res)


def test_second_pass_default_arguments_keep_the_small_tag_result():
    bg = rd.background(ev.W, ev.H, np.random.default_rng(ev.BG_SEED))
    img = next(i for _, i, *_ in ev.condition_images(bg, "ideal", 2.0, 0, 1))
    a = st.detect(img)
    ref = [(d.id, np.round(d.corners, 6).tolist()) for d in a]
    assert ref == [(d.id, np.round(d.corners, 6).tolist()) for d in st.detect(img, small_tags="auto")]
    import inspect
    p = inspect.signature(st._second_pass).parameters
    assert p["grow"].default == 1.6 and p["up"].default is None and p["rect"].default is False


def test_second_pass_rect_crops_the_bounding_rectangle(monkeypatch):
    gray = np.zeros((400, 400), np.uint8)
    seen = []

    def rec(crop, work_size=None, **kw):
        seen.append((crop.shape, work_size))
        return []

    monkeypatch.setattr(st, "detect", rec)
    blob = [(1.0, (100, 100, 80, 20))]
    st._second_pass(gray, blob, [], 2.0, 2.0, 2.0, 4, grow=1.1, up=2.0, rect=True)
    st._second_pass(gray, blob, [], 2.0, 2.0, 2.0, 4, grow=1.1, up=2.0, rect=False)
    (hw, ws), (sw, ws2) = seen
    assert hw == (61, 193) and ws == 2 * 193
    assert sw[0] == sw[1] and sw[1] >= 193 and ws2 == 2 * sw[1]


def test_second_pass_rect_keeps_thin_blobs_in_small_images(monkeypatch):
    gray = np.zeros((480, 640), np.uint8)
    seen = []
    monkeypatch.setattr(st, "detect", lambda crop, work_size=None, **kw: seen.append(crop.shape) or [])
    st._second_pass(gray, [(1.0, (100, 100, 60, 6))], [], 1.0, 1.0, 1.0, 4, grow=1.1, up=2.0, rect=True)
    assert len(seen) == 1 and seen[0][0] >= 17 and seen[0][1] > seen[0][0]


def test_second_pass_rect_is_clipped_at_the_image_edge(monkeypatch):
    gray = np.zeros((200, 300), np.uint8)
    seen = []
    monkeypatch.setattr(st, "detect", lambda crop, work_size=None, **kw: seen.append(crop.shape) or [])
    st._second_pass(gray, [(1.0, (250, 150, 80, 20))], [], 1.0, 1.0, 1.0, 4, grow=1.1, up=2.0, rect=True)
    assert seen == [(31, 58)]
