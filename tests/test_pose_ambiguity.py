"""#45: a small tag has two near-mirror pose solutions and one image cannot always tell which is right.
`Detection.poses()` returns both (IPPE order, each LM-refined, with the reprojection RMS in px); the first equals `pose()`.
When the two RMS values are close, the tilt direction is not determined by the image."""
from pathlib import Path

import cv2
import numpy as np

import saddletag as st
from saddletag import render as rd

SIZE = 0.05


def _rot_err_deg(rvec, R):
    Re, _ = cv2.Rodrigues(np.asarray(rvec, float))
    rv, _ = cv2.Rodrigues(Re @ R.T)
    return float(np.degrees(np.linalg.norm(rv)))


def test_large_tag_is_unambiguous():
    W, H, F = 1280, 720, 920.0
    K = np.array([[F, 0, W / 2 - 0.5], [0, F, H / 2 - 0.5], [0, 0, 1]])
    rng = np.random.default_rng(3)
    cv2.setRNGSeed(3)
    R, t = rd.pose_from(0.5, 15, 30, 40)
    bg = np.full((H, W), 120, np.uint8)
    img = rd.render(st.module_matrix(4), 0.1, K, R, t, bg, rng)[0]
    d, = st.detect(img)
    rvec, tvec = d.pose(K, None, SIZE)
    ps = d.poses(K, None, SIZE)
    assert len(ps) == 2
    assert np.array_equal(ps[0][0], rvec) and np.array_equal(ps[0][1], tvec)
    assert ps[1][2] >= 2 * ps[0][2]


def test_small_tag_is_flagged_and_second_solution_is_right():
    # eval_survey fmac (640x480, distorted lens, tag 50 mm, seed 0, index 757): pose() is 119 deg off
    K = np.array([[4.47 / 0.0083, 0, 319.5], [0, 4.47 / 0.0083, 239.5], [0, 0, 1]])
    dist = np.array([-0.286, 0.057, 0.0, 0.0, 0.112])
    R, _ = cv2.Rodrigues(np.array([-0.09465855, -0.77692486, 0.31307663]))
    img = cv2.imread(str(Path(__file__).parent / "data" / "pose_ambiguity_757.png"), cv2.IMREAD_GRAYSCALE)
    d, = st.detect(img, small_tags="thorough")      # the default ("auto", #128) skips this tag's candidate
    assert d.id == 6
    ps = d.poses(K, dist, SIZE)
    assert len(ps) == 2
    assert ps[1][2] < 2 * ps[0][2]
    assert _rot_err_deg(ps[1][0], R) <= 5
    rvec, tvec = d.pose(K, dist, SIZE)
    assert np.array_equal(ps[0][0], rvec) and np.array_equal(ps[0][1], tvec)
    assert _rot_err_deg(rvec, R) > 5  # pose() picks the wrong solution here
