import cv2
import numpy as np

import saddletag as st
from saddletag import render as rd


def test_detect_drawn_marker():
    img = st.draw(3)
    img = cv2.copyMakeBorder(img, 80, 80, 80, 80, cv2.BORDER_CONSTANT, value=255)
    assert [d.id for d in st.detect(img)] == [3]


def test_detect_rendered_marker():
    rng = np.random.default_rng(0)
    w, h = 1280, 720
    K = np.array([[920.0, 0, w / 2 - .5], [0, 920.0, h / 2 - .5], [0, 0, 1]])
    R, t = rd.pose_from(0.75, 20, 30, 10)
    img = rd.render(st.module_matrix(5), 0.1, K, R, t, rd.background(w, h, rng), rng)[0]
    dets = st.detect(img)
    assert [d.id for d in dets] == [5]
    _, tvec = dets[0].pose(K, np.zeros(5), size=0.10)
    assert np.linalg.norm(np.ravel(tvec) - np.ravel(t)) < 0.005


def test_render_tag_far_off_screen():
    rng = np.random.default_rng(0)
    w, h = 640, 480
    K = np.array([[500.0, 0, w / 2 - .5], [0, 500.0, h / 2 - .5], [0, 0, 1]])
    R, t = rd.pose_from(0.5, 20, 30, 10, offset=(5.0, 0.0))   # centre thousands of px off screen
    bg = rd.background(w, h, rng, clutter=False)
    img, _ = rd.render(st.module_matrix(5), 0.1, K, R, t, bg, rng, noise=1.0)
    assert img.shape == bg.shape and img.dtype == np.uint8
    assert np.abs(img.astype(int) - bg).max() <= 8     # background plus noise only
