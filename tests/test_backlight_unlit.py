"""#165: `detect(backlight=True)` reads a dim paper tag in front of a bright window (second look at the unlit threshold)."""
import importlib.util
import pathlib

import numpy as np

import saddletag as st
from saddletag import render as rd

_spec = importlib.util.spec_from_file_location(
    "eval_backlight", pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "eval_backlight.py")
eb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eb)


def _backlit(i, size=96, tilt=0, level="EV-4"):
    r = np.random.default_rng(np.random.SeedSequence([165, size, tilt, i]))
    sc = eb.scene(r, eb.W0, eb.H0, size, tilt, "behind")
    tid = int(r.integers(0, len(st.CODES)))
    img = eb.make_image(sc, st.module_matrix(tid), eb.LEVEL[level], np.random.default_rng(i))
    return img, tid


def test_backlight_true_finds_the_tag_and_false_does_not_look_again(monkeypatch):
    n = 10
    ok = wrong = 0
    for i in range(n):
        img, tid = _backlit(i)
        ids = [d.id for d in st.detect(img, backlight=True)]
        ok += tid in ids
        wrong += any(x != tid for x in ids)
    assert ok >= 8 and wrong == 0

    calls = []
    real = st._unlit_pass
    monkeypatch.setattr(st, "_unlit_pass", lambda *a, **k: calls.append(1) or real(*a, **k))
    img, _ = _backlit(0)
    st.detect(img, backlight=False)
    assert calls == []                      # no check and no second look
    st.detect(img, backlight=True)
    assert calls == [1]                     # one second look (it runs once per MASK_LEVELS entry inside)


def test_glare_gate_is_off_for_ordinary_frames():
    rng = np.random.default_rng(3)
    bg = rd.background(1280, 720, rng)
    assert not st._has_glare(bg)
    img, _ = _backlit(0)
    assert st._has_glare(img[::2, ::2])


def test_no_tag_in_front_of_a_window_gives_nothing():
    r = np.random.default_rng(5)
    sc = eb.scene(r, eb.W0, eb.H0, 96, 0, "behind")
    img = eb.make_image(sc, None, eb.LEVEL["EV-4"], np.random.default_rng(0))
    assert st.detect(img, backlight=True) == []


def test_tracker_passes_backlight_to_the_full_frame_detection(monkeypatch):
    seen = []
    real = st.detect
    monkeypatch.setattr(st, "detect", lambda *a, **k: ("backlight" in k and seen.append(k["backlight"])) or real(*a, **k))
    img, tid = _backlit(0)
    st.Tracker(backlight=True).update(img)
    st.Tracker().update(img)
    st.Tracker(backlight=False).update(img)
    assert seen == [True, None, False]
