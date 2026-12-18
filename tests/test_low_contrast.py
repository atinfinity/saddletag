import cv2
import numpy as np

import saddletag as st
from saddletag import render as rd

W, H = 1280, 720
K = np.array([[920.0, 0, W / 2 - .5], [0, 920.0, H / 2 - .5], [0, 0, 1]])


def _scene():
    rng = np.random.default_rng(0)
    R, t = rd.pose_from(0.75, 20, 30, 10)
    return rd.render(st.module_matrix(5), 0.1, K, R, t, rd.background(W, H, rng), rng)[0]


def _dim(img, k=0.06):
    n = np.empty(img.shape, np.int16)
    cv2.setRNGSeed(1)
    cv2.randn(n, 0, 2)
    return cv2.add(cv2.multiply(img, np.full(img.shape, k, np.float32), dtype=cv2.CV_8U), n, dtype=cv2.CV_8U)


def test_dark_tag_detected():
    img = _scene()
    bright = st.detect(img)
    dark = st.detect(_dim(img))
    assert [d.id for d in dark] == [5] and [d.id for d in bright] == [5]
    assert np.abs(dark[0].corners - bright[0].corners).max() < 1.0


def test_dark_background_only_has_no_detection():
    rng = np.random.default_rng(1)
    assert st.detect(_dim(rd.background(W, H, rng))) == []


def test_bright_image_unchanged_without_feature(monkeypatch):
    img = _scene()
    a = [(d.id, d.corners.copy()) for d in st.detect(img)]
    monkeypatch.setattr(st, "CONTRAST_REF", 0)
    b = [(d.id, d.corners.copy()) for d in st.detect(img)]
    assert [x[0] for x in a] == [x[0] for x in b]
    assert all(np.array_equal(x[1], y[1]) for x, y in zip(a, b))


def test_small_tag_on_bright_background_is_not_scaled(monkeypatch):
    img = np.full((720, 1280), 230, np.uint8)
    tag = cv2.resize(st.draw(7), (120, 120), interpolation=cv2.INTER_AREA)
    img[300:300 + tag.shape[0], 500:500 + tag.shape[1]] = tag
    assert st._contrast_scale(img) == 1.0
    a = [(d.id, d.corners.copy()) for d in st.detect(img)]
    monkeypatch.setattr(st, "CONTRAST_REF", 0)
    b = [(d.id, d.corners.copy()) for d in st.detect(img)]
    assert [x[0] for x in a] == [x[0] for x in b]
    assert all(np.array_equal(x[1], y[1]) for x, y in zip(a, b))


def test_dim_below_boundary():
    img = np.full((64, 64), 10, np.uint8)
    img[:, 32:] = st.DIM_BELOW          # p99.5 == DIM_BELOW: not dim, thresholds untouched
    assert st._contrast_scale(img) == 1.0
    img[:, 32:] = st.DIM_BELOW - 1      # just below: dim and narrow range, thresholds shrink
    assert st._contrast_scale(img) < 1.0


def test_tiny_images_do_not_raise():
    for shape in ((1, 50), (3, 3), (50, 1)):
        assert st.detect(np.zeros(shape, np.uint8)) == []
