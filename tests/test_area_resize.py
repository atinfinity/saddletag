"""_area_resize (#170): the integral-image area mean matches cv2.resize(INTER_AREA)."""
import cv2
import numpy as np
import pytest

import saddletag as st
from saddletag import _area_resize


@pytest.mark.parametrize("h, w, oh, ow", [
    (286, 286, 107, 107), (190, 186, 112, 110), (145, 158, 103, 112), (600, 640, 80, 85),
    (16, 300, 12, 230), (17, 16, 12, 12), (1200, 1250, 97, 101), (100, 100, 50, 37), (100, 100, 50, 50)])
def test_matches_inter_area(h, w, oh, ow):
    rng = np.random.default_rng(1)
    big = rng.integers(0, 256, (h + 7, w + 9), dtype=np.uint8)
    a = big[3:3 + h, 5:5 + w]               # a view into a larger image, like the crop in _Model
    ref = cv2.resize(a, (ow, oh), interpolation=cv2.INTER_AREA)
    exact = cv2.resize(a.astype(np.float64), (ow, oh), interpolation=cv2.INTER_AREA)     # before rounding
    got = _area_resize(a, (ow, oh))
    assert got.shape == (oh, ow) and got.dtype == np.uint8
    assert np.abs(got - exact).max() <= 0.5 + 1e-3        # the nearest level
    d = got != ref
    assert np.abs(got.astype(int) - ref.astype(int)).max() <= 1
    assert (np.abs(exact[d] % 1 - 0.5) < 1e-3).all()      # cv2 differs only where the mean is a tie (x.5)


def test_flat_white_does_not_wrap():
    a = np.full((1201, 1249), 255, np.uint8)            # the largest sums; near the _Model size limit
    assert (_area_resize(a, (101, 97)) == 255).all()


def test_model_uses_it(monkeypatch):
    calls = []
    monkeypatch.setattr(st, "_area_resize", lambda img, size: calls.append(size) or _area_resize(img, size))
    m = st.module_matrix(5)
    tag = np.kron(np.pad(np.asarray(m), 2, constant_values=np.asarray(m).max()), np.ones((23, 23)))
    img = np.full((720, 720), 255, np.uint8)
    t = (tag / tag.max() * 255).astype(np.uint8)
    img[60:60 + t.shape[0], 60:60 + t.shape[1]] = t
    ds = st.detect(img)
    assert [d.id for d in ds] == [5]
    assert calls
