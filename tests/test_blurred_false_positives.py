"""#50: a random 10x10 grid (not a marker) smeared by a straight blur of about 1.5-2 modules used to be
accepted as a tag: the wide blur erases the data modules, so the blurred model correlated well from the
frame alone and lifted the score. The strong-blur true positives stay in test_strong_motion_blur.py."""
import cv2
import numpy as np
import pytest

import saddletag as st
from saddletag import render as rd

W, H, F = 1280, 720, 920.0
K = np.array([[F, 0, W / 2 - 0.5], [0, F, H / 2 - 0.5], [0, 0, 1]])


def _blurred_grid(seed, L):
    rng = np.random.default_rng(seed)
    cv2.setRNGSeed(seed)
    mod = np.pad(rng.integers(0, 2, (8, 8)).astype(np.uint8), 1)
    dist = rng.uniform(0.9, 1.5) if L == 12 else rng.uniform(0.6, 1.2)
    R, t = rd.pose_from(dist, rng.uniform(0, 50), rng.uniform(0, 360), rng.uniform(0, 360))
    img, _ = rd.render(mod, 0.1, K, R, t, np.full((H, W), 128, np.uint8), rng, noise=0)
    n = int(np.ceil(L)) | 1
    ker = np.zeros((n + 2, n + 2), np.float32)
    c = (n + 1) / 2.0
    a = np.deg2rad(rng.uniform(0, 180))
    d = np.array([np.cos(a), np.sin(a)]) * L / 2
    cv2.line(ker, tuple(np.round((c - d) * 16).astype(int)), tuple(np.round((c + d) * 16).astype(int)),
             1.0, 1, cv2.LINE_AA, 4)
    img = cv2.filter2D(img, -1, ker / ker.sum())
    n16 = np.empty(img.shape, np.int16)
    cv2.randn(n16, 0, 2.0)
    return cv2.add(img, n16, dtype=cv2.CV_8U)


# seeds picked so that the code before #50 returned a tag id for them
@pytest.mark.parametrize("seed,L", [(2, 12), (36, 16)])
def test_blurred_random_grid_is_not_a_tag(seed, L):
    assert st.detect(_blurred_grid(seed, L)) == []
