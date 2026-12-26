"""#216: a dim tag against a strong backlight (a paper tag in front of a window, EV-6) is read by the default call: the
last look, made only when nothing was found, takes the unlit threshold again with a lower mask level and offset."""
import importlib.util
import pathlib

import cv2
import numpy as np
import pytest

import saddletag as st

_spec = importlib.util.spec_from_file_location(
    "eval_backlight", pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "eval_backlight.py")
eb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eb)


def _dim(i, level="EV-6", size=96, tilt=0, layout="behind"):
    cv2.setRNGSeed(216 + i)                  # the noise of the render comes from OpenCV's global generator
    r = np.random.default_rng(np.random.SeedSequence([216, size, tilt, i]))
    sc = eb.scene(r, eb.W0, eb.H0, size, tilt, layout)
    tid = int(r.integers(0, len(st.CODES)))
    img = eb.make_image(sc, st.module_matrix(tid), eb.LEVEL[level], np.random.default_rng(i))
    return img, tid, sc


def _corner_err(d, sc):
    gt = np.asarray(sc["corners"], float)
    return min(float(np.sqrt(((np.roll(d.corners, k, 0) - gt) ** 2).sum(1).mean())) for k in range(4))


@pytest.fixture
def dim_calls(monkeypatch):
    calls = []
    real = st._dim_pass
    monkeypatch.setattr(st, "_dim_pass", lambda *a, **k: calls.append(1) or real(*a, **k))
    return calls


def _read_scene():
    for i in range(10):
        img, tid, sc = _dim(i)
        if [d.id for d in st.detect(img)] == [tid]:
            return img, tid, sc
    raise AssertionError("no EV-6 scene was read")


def test_the_default_call_reads_a_dim_tag_and_false_does_not():
    ok = 0
    for i in range(6):
        img, tid, sc = _dim(i)
        ids = [d.id for d in st.detect(img)]
        assert all(x == tid for x in ids)
        assert st.detect(img, backlight=False) == []
        ok += ids == [tid]
    assert ok >= 4
    img, tid, sc = _read_scene()
    (d,) = st.detect(img)
    assert _corner_err(d, sc) < 0.5


def test_the_gate_wants_a_bright_part_and_a_large_dark_part():
    img, _, _ = _dim(0)
    assert st._dim_gate(img)
    assert not st._dim_gate(np.full((720, 1280), 128, np.uint8))                 # bright all over
    assert not st._dim_gate(np.full((720, 1280), 20, np.uint8))                  # dark, no bright part
    half = np.full((720, 1280), 20, np.uint8)
    half[:, :700] = 200
    assert not st._dim_gate(half)                                                # the dark part is under half
    half[:, 500:] = 20
    assert st._dim_gate(half)


def test_it_runs_only_in_a_frame_with_nothing_found(dim_calls):
    img, tid, _ = _read_scene()
    dim_calls.clear()
    st.detect(img)
    assert dim_calls == [1]
    dim_calls.clear()
    st.detect(img, backlight=False)
    assert dim_calls == []
    st.detect(np.full((720, 1280), 128, np.uint8))                               # no bright part
    st.detect(np.full((720, 1280), 20, np.uint8))                                # only dark
    assert dim_calls == []
    # a frame that is read by the plain call: no dim look
    from test_backlight_unlit import _backlit
    cv2.setRNGSeed(2160)
    img2, tid2 = _backlit(0, level="EV-2")
    assert [d.id for d in st.detect(img2, backlight=False)] == [tid2]
    st.detect(img2)
    assert dim_calls == []


def test_true_also_runs_in_a_frame_with_a_detection_and_adds_nothing_else(dim_calls):
    n = 0
    for i in range(12):
        img, tid, _ = _dim(i, level="EV-3", layout="side")
        ref = st.detect(img, backlight=False)
        if not ref:
            continue
        n += 1
        dim_calls.clear()
        out = st.detect(img, backlight=True)
        assert [d.id for d in out] == [tid] and len(ref) == 1
        assert dim_calls == ([1] if st._dim_gate(img) else [])
    assert n >= 1


def test_it_is_not_automatic_in_the_cases_where_nothing_is(dim_calls):
    img, _, _ = _dim(0)
    for kw in ({"tilted": False}, {"tilted": True}, {"small_tags": "off"}, {"_fine": False}):
        st.detect(img, **kw)
    assert dim_calls == []


def test_the_tracker_looks_in_one_of_4_frames_while_nothing_is_tracked(dim_calls):
    img = np.full((720, 1280), 20, np.uint8)
    img[:, :400] = 200
    trk, seen = st.Tracker(), []
    for _ in range(9):
        dim_calls.clear()
        trk.update(img)
        seen.append(dim_calls == [1])
    assert seen == [True, False, False, False] * 2 + [True]
    dim_calls.clear()
    trk = st.Tracker(backlight=False)
    for _ in range(5):
        trk.update(img)
    assert dim_calls == []


def test_the_gate_does_not_depend_on_the_level_of_the_look(monkeypatch):
    img, _, _ = _dim(0)
    assert st._dim_gate(img) and st.DIM_BRIGHT == 100
    monkeypatch.setattr(st, "DIM_LEVELS", (200,))
    assert st._dim_gate(img)
    half = np.full((720, 1280), 20, np.uint8)
    half[:, :60] = 99                                                           # nothing at DIM_BRIGHT
    assert not st._dim_gate(half)
    half[:, :60] = 100
    assert st._dim_gate(half)


def test_a_read_that_is_too_dim_is_dropped(monkeypatch):
    """EV-8 Rw256, one fixed scene: the tag is read without the check, with corners that are off; with it nothing is returned."""
    img, tid, sc = _dim(0, level="EV-8 Rw256")
    assert st.detect(img) == []
    with monkeypatch.context() as m:
        m.setattr(st, "DIM_MIN_SCORE", 0.0)
        m.setattr(st, "DIM_MIN_CONTRAST", -1e9)
        assert [d.id for d in st.detect(img)] == [tid]


@pytest.mark.parametrize("scale", [0.8, 1 / 1.6, 1.25])
def test_other_sizes_of_the_work_image(scale):
    """The work image is not a whole fraction of the image, or is larger: the dim tag is read, at the right place."""
    ok = 0
    for i in range(4):
        img, tid, sc = _dim(i)
        out = st.detect(img, work_size=int(eb.W0 * scale))
        assert all(d.id == tid and _corner_err(d, sc) < 1 for d in out) and len(out) <= 1
        ok += len(out)
    assert ok >= 2


def test_with_a_lens_the_read_is_added(dim_calls):
    from saddletag import lens
    img, tid, sc = _read_scene()
    f = float(eb.W0)
    K = np.array([[f, 0, eb.W0 / 2 - 0.5], [0, f, eb.H0 / 2 - 0.5], [0, 0, 1]])
    dim_calls.clear()
    (d,) = st.detect(img, lens=lens.Brown(K, np.array([-0.05, 0.01, 0, 0, 0])))
    assert d.id == tid and _corner_err(d, sc) < 1 and dim_calls == [1]


def test_the_look_does_no_curved_work_of_its_own(monkeypatch):
    """The outlines of the look go through the plane reading only (#214): same reads with and without `curved`."""
    img, tid, _ = _read_scene()
    inside, seen, real, read = [0], [], st._dim_pass, st._curved_read

    def dim(*a, **k):
        inside[0] = 1
        try:
            return real(*a, **k)
        finally:
            inside[0] = 0

    monkeypatch.setattr(st, "_dim_pass", dim)
    monkeypatch.setattr(st, "_curved_read", lambda *a, **k: seen.append(inside[0]) or read(*a, **k))
    (d,), (e,) = st.detect(img), st.detect(img, curved=False)
    assert d.id == e.id == tid and np.array_equal(d.H, e.H) and np.array_equal(d.corners, e.corners)
    assert 1 not in seen


def test_a_second_reading_of_a_bent_sheet_does_not_stop_the_look(monkeypatch):
    """A frame with only a second reading (#214) counts as one with nothing found; a read of the look at its place replaces it."""
    from test_curved_sheet import _copy, _scene
    img, tid, _, _ = _scene(96, 45, "cyl-0.8@45", 2)
    (late,) = st.detect(img, backlight=False)
    assert late.id == tid and st.detect(img, backlight=False, curved=False) == []
    calls, found = [], []
    monkeypatch.setattr(st, "_dim_gate", lambda *a: True)
    monkeypatch.setattr(st, "_dim_pass", lambda *a, **k: calls.append(1) or list(found))
    (d,) = st.detect(img)
    assert calls == [1] and np.array_equal(d.corners, late.corners)              # nothing at its place: the second reading stays
    plane = _copy(late)
    plane._plane, plane._meas = None, None                                        # as a read of the plane
    found.append(plane)
    (d,) = st.detect(img)
    assert calls == [1, 1] and d is plane
