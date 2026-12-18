import cv2
import numpy as np
import pytest

import saddletag as st
from saddletag import render as rd

W, H, F = 1280, 720, 920.0
K = np.array([[F, 0, W / 2 - 0.5], [0, F, H / 2 - 0.5], [0, 0, 1]])


def _blurred(tid, tilt, azim, roll, ang_deg, L=24.0, seed=0):
    rng = np.random.default_rng(seed)
    cv2.setRNGSeed(seed)
    R, t = rd.pose_from(0.75, tilt, azim, roll)
    img, _ = rd.render(st.module_matrix(tid), 0.1, K, R, t, np.full((H, W), 128, np.uint8), rng, noise=0)
    n = int(np.ceil(L)) | 1
    ker = np.zeros((n + 2, n + 2), np.float32)
    c = (n + 1) / 2.0
    a = np.deg2rad(ang_deg)
    d = np.array([np.cos(a), np.sin(a)]) * L / 2
    cv2.line(ker, tuple(np.round((c - d) * 16).astype(int)), tuple(np.round((c + d) * 16).astype(int)),
             1.0, 1, cv2.LINE_AA, 4)
    img = cv2.filter2D(img, -1, ker / ker.sum())
    n16 = np.empty(img.shape, np.int16)
    cv2.randn(n16, 0, 2.0)
    return cv2.add(img, n16, dtype=cv2.CV_8U), t


@pytest.mark.parametrize("tid,tilt,azim,roll,ang", [(5, 0, 0, 0, 0), (11, 30, 100, 10, 30)])
def test_strong_line_blur_is_detected(tid, tilt, azim, roll, ang):
    img, t = _blurred(tid, tilt, azim, roll, ang)
    dets = st.detect(img)
    assert [d.id for d in dets] == [tid]
    _, tt = dets[0].pose(K, None, 0.1)
    assert np.linalg.norm(tt.ravel() - t) < 0.005
    assert dets[0].blur[1] > 0.5
