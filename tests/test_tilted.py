"""detect(tilted=True) (#114): a tag seen at 75 degrees, 1.0 m, on the images of benchmarks/eval_uneven.py (the first
20 of the condition "ideal 1.0 m 75"). Synthetic only; the default must stay as it is."""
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
        b, t = _ids(st.detect(img)), _ids(st.detect(img, tilted=True))
        assert b <= {sid} and t <= {sid}, "no other ID"
        base += sid in b
        tilt += sid in t
        assert sid in t or sid not in b, "a tag the default finds is also found with tilted=True"
    assert tilt >= max(base, MIN_TILTED)


def test_default_is_the_same_as_without_the_argument(images):
    for _, img in images[:8]:
        a = st.detect(img)
        b = st.detect(img, tilted=False)
        assert [(d.id, np.round(d.corners, 6).tolist()) for d in a] == [(d.id, np.round(d.corners, 6).tolist()) for d in b]


def test_no_detection_without_a_tag():
    for i in range(4):
        rng = np.random.default_rng(5000 + i)
        bg = rd.background(ev.W, ev.H, rng)
        img = np.clip(bg + rng.normal(0, 2.0, bg.shape), 0, 255).astype(np.uint8)
        assert st.detect(img, tilted=True) == []
