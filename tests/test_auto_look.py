"""The automatic looks of detect() in a frame where nothing was found (#212): strong blur, bright background, small
quadrilaterals, in that order, until one finds a tag. A frame that is read without them does not change. Synthetic only."""
import threading
import time

import cv2
import numpy as np
import pytest
from test_backlight_unlit import _backlit
from test_far_fine import SEEDS, _clutter, _key, _noisy, _same
from test_lens import KF, _edge_tag
from test_strong_motion_blur import _blurred

import saddletag as st
from saddletag import lens as sl

OFF = dict(strong_blur=False, backlight=False, far_tags=False)
EMPTY = np.full((720, 1280), 128, np.uint8)


def _glare():
    img = EMPTY.copy()
    img[:, 640:] = 255
    return img


@pytest.fixture
def looks(monkeypatch):
    """The looks that ran, in order."""
    ran = []
    for name, key in (("_strong_motion", "blur"), ("_unlit_pass", "backlight"), ("_fine_look", "fine"), ("_dim_pass", "dim")):
        real = getattr(st, name)
        monkeypatch.setattr(st, name, lambda *a, _r=real, _k=key, **k: ran.append(_k) or _r(*a, **k))
    return ran


def test_all_three_run_in_order_on_an_empty_frame(looks):
    assert st.detect(_glare()) == []
    assert looks == ["blur", "backlight", "fine"]


@pytest.mark.parametrize("name,key", [("strong_blur", "blur"), ("backlight", "backlight"), ("far_tags", "fine")])
def test_false_turns_one_off(looks, name, key):
    st.detect(_glare(), **{name: False})
    assert looks == [k for k in ("blur", "backlight", "fine") if k != key]


def test_the_dim_look_is_the_last_and_needs_a_dark_frame(looks):
    img = np.full((720, 1280), 20, np.uint8)
    img[:, 900:] = 255
    assert st.detect(img) == []
    assert looks == ["blur", "backlight", "fine", "dim"]
    looks.clear()
    st.detect(img, backlight=False)
    assert looks == ["blur", "fine"]


def test_the_dim_look_runs_after_the_covered_frame_look_that_reads_nothing(looks, monkeypatch):
    """The look for a covered tag (#215) has a candidate, reads nothing, and the dim look still runs, after it."""
    img = np.full((720, 1280), 20, np.uint8)
    img[:, 900:] = 255
    cv2.putText(img, "E", (1000, 400), cv2.FONT_HERSHEY_SIMPLEX, 6, 0, 30)          # a dark outline without four corners
    real, found = st._occl_cands, []

    def cands(cnts, binary):
        looks.append("covered")
        found.extend(real(cnts, binary) or cnts[:1])
        return found
    monkeypatch.setattr(st, "_occl_cands", cands)
    assert st.detect(img) == []
    assert found and looks[-2:] == ["covered", "dim"]
    looks.clear()
    st.detect(img, occluded=False)
    assert "covered" not in looks and looks[-1] == "dim"


def test_it_stops_at_the_first_look_that_finds_a_tag(looks):
    img, _ = _blurred(7, 20, 40, 5, 90, L=24.0, seed=0)
    assert st.detect(img, **OFF) == []
    assert [d.id for d in st.detect(img)] == [7]
    assert looks == ["blur"]
    looks.clear()
    img, tid = _backlit(0)
    assert st.detect(img, **OFF) == []
    assert [d.id for d in st.detect(img)] == [tid]
    assert looks == ["blur", "backlight"]
    looks.clear()
    (sid,), img = _clutter(SEEDS[0])
    assert [d.id for d in st.detect(img)] == [sid]
    assert looks[-1] == "fine"


def test_a_frame_that_is_read_does_not_change(looks):
    n = 0
    for seed in range(12):
        _, img = _clutter(seed, n=2, px=48)
        ref = st.detect(img, **OFF)
        if ref:
            n += 1
            assert _same(_key(ref), _key(st.detect(img)))
            assert looks == []
        looks.clear()
    assert n >= 8


@pytest.mark.parametrize("kw", [{"tilted": False}, {"tilted": True}, {"small_tags": "off"}, {"_fine": False}, OFF])
def test_nothing_is_automatic_here(looks, kw):
    assert st.detect(_glare(), **kw) == []
    assert looks == []


def test_the_crops_of_the_looks_are_not_looked_at_again(looks):
    for seed in SEEDS:
        looks.clear()
        st.detect(_noisy(seed))
        assert max(looks.count(k) for k in ("blur", "backlight", "fine")) <= 1


def test_the_number_of_second_looks_has_a_limit(monkeypatch):
    calls, real = [], st.detect
    monkeypatch.setattr(st, "detect", lambda *a, **k: calls.append(1) or real(*a, **k))
    for seed in SEEDS:
        calls.clear()
        if real(_noisy(seed)) == []:
            assert len(calls) <= st.SMALL_MAX + st.TILT_AUTO_MAX + 1 + st.FAR_FINE_MAX


def test_the_tracker_looks_in_one_of_4_frames_while_nothing_is_tracked(looks):
    trk, seen = st.Tracker(), []
    for _ in range(9):
        looks.clear()
        trk.update(_glare())
        seen.append(looks == ["blur", "backlight", "fine"])
        assert seen[-1] or looks == []
    assert seen == [True, False, False, False] * 2 + [True]


def test_the_tracker_never_looks_with_false(looks):
    trk = st.Tracker(**OFF)
    for _ in range(5):
        trk.update(_glare())
    assert looks == []


# --- the outlines are made in strips ---

def _quads(img, parts):
    return st._fine_quads(img, [], st._fine_outlines(img, parts))


def _blobs(seed, dense):
    """Tag-like squares and a long bar across the cuts of the strips, among few or many specks."""
    rng = np.random.default_rng(seed)
    img = np.full((720, 1280), 200, np.uint8)
    if dense:
        img[rng.random((360, 640)).repeat(2, 0).repeat(2, 1) < 0.12] = 90
    for y in (180, 360, 540):                                # the cuts of 4 strips
        for x in range(40, 1200, 90):
            s, up = int(rng.integers(18, 44)), int(rng.integers(0, 18))
            tag = cv2.resize(st.draw(int(rng.integers(0, 32)), 8), (s, s), interpolation=cv2.INTER_AREA)
            img[y - up:y - up + s, x:x + s] = tag
    cv2.line(img, (1240, 20), (1255, 700), 20, 5)            # one blob through every strip
    return img


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("parts", [2, 3, 4])
def test_strips_find_the_same_places(monkeypatch, parts, dense):
    ran, real = [], st._fine_join
    monkeypatch.setattr(st, "_fine_join", lambda s: ran.append(1) or real(s))
    for seed in range(3):
        img = _blobs(seed, dense)
        one = _quads(img, 1)
        assert one
        assert one == _quads(img, parts)
    assert bool(ran) == dense                                # both ways are covered


def test_strips_find_the_same_places_with_many_labels():
    """More blobs than 16 bits hold in one strip."""
    img = np.full((1080, 1920), 200, np.uint8)
    img[::4, ::3] = img[1::4, ::3] = img[::4, 1::3] = img[1::4, 1::3] = 60
    img[200:260, 300:360] = cv2.resize(st.draw(5, 8), (60, 60), interpolation=cv2.INTER_AREA)
    b = st._fine_binary(img, 0, 1080)
    assert cv2.connectedComponents(b)[0] > 65536
    assert _quads(img, 1) == _quads(img, 4) != []


def test_a_frame_that_is_read_through_the_lens_does_not_change(looks):
    model = sl.Fisheye(KF)
    edge, tid, _, _ = _edge_tag(10)
    img, _ = _blurred(7, 20, 40, 5, 90, L=24.0, seed=0)
    assert [d.id for d in st.detect(img, lens=model)] == [7]           # nothing through the lens: the looks run
    img[:350, 1047:] = edge[:350, 1047:]
    looks.clear()
    assert [d.id for d in st.detect(img, **OFF)] == []
    assert [d.id for d in st.detect(img, lens=model, **OFF)] == [tid]
    assert _same(_key(st.detect(img, lens=model)), _key(st.detect(img, lens=model, **OFF)))
    assert looks == []


def test_no_thread_goes_on_after_the_return(monkeypatch):
    real, ran = st._fine_outlines, []

    def slow(*a):
        time.sleep(0.2)
        ran.append(1)
        return real(*a)

    monkeypatch.setattr(st, "_fine_outlines", slow)
    monkeypatch.setattr(st, "_cpus", lambda: 4)
    img, _ = _blurred(7, 20, 40, 5, 90, L=24.0, seed=0)      # read by the first look: the outlines are not needed
    assert [d.id for d in st.detect(img)] == [7]
    assert ran == [1]
    assert not [t for t in threading.enumerate() if t.name == "saddletag-fine"]
    monkeypatch.setattr(st, "FAR_FINE_THREAD", False)
    assert [d.id for d in st.detect(img)] == [7]
    assert ran == [1]                                        # without a thread they are not even made
