"""#136: _tilt_candidate drops outlines with cheap necessary conditions before the convex hull / minAreaRect.
The result must be the same as the plain order (minAreaRect first); checked on rectangles around the limits."""
import cv2
import numpy as np
import pytest

import saddletag as st


def _plain(cnt, img, min_std, cands):
    """_tilt_candidate as it was before #136 (minAreaRect on the whole outline first)."""
    if len(cnt) < 4 * st.M:
        return
    (_, (rw, rh), _) = cv2.minAreaRect(cnt)
    s, l = min(rw, rh), max(rw, rh)
    if not (st.TILT_SHORT[0] <= s < st.TILT_SHORT[1] and l >= st.TILT_ASPECT * s):
        return
    bx, by, bw, bh = cv2.boundingRect(cnt)
    inner = img[by + bh // 4:by + bh - bh // 4, bx + bw // 4:bx + bw - bw // 4]
    if not inner.size or cv2.meanStdDev(inner)[1][0, 0] <= min_std:
        return
    hull = cv2.convexHull(cnt)
    if len(cv2.approxPolyDP(hull, 0.03 * cv2.arcLength(hull, True), True)) != 4:
        return
    cands.append((cv2.contourArea(hull), (bx, by, bw, bh)))


def _blob(w, h, angle, textured=True):
    """Image with a filled w x h rectangle turned by angle (deg); returns (outline, image)."""
    rng = np.random.default_rng(3)
    img = rng.integers(0, 255, (260, 260), dtype=np.uint8) if textured else np.full((260, 260), 128, np.uint8)
    box = cv2.boxPoints(((130, 130), (w, h), angle)).round().astype(np.int32)
    mask = np.zeros(img.shape, np.uint8)
    cv2.fillConvexPoly(mask, box, 255)
    cnts, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    return max(cnts, key=len), img


def _both(cnt, img):
    a, b = [], []
    _plain(cnt, img, 14, a)
    st._tilt_candidate(cnt, img, 14, b)
    return a, b


@pytest.mark.parametrize("angle", [0, 20, 45, 70])
@pytest.mark.parametrize("w", [3, 4, 5, 20, 33, 34, 35, 36, 40])
@pytest.mark.parametrize("ratio", [1.0, 1.7, 1.8, 1.9, 3.0, 8.0])
def test_same_as_plain_order_around_the_limits(w, ratio, angle):
    cnt, img = _blob(w, int(round(w * ratio)), angle)
    a, b = _both(cnt, img)
    assert a == b


def test_thin_textured_blob_is_kept():
    cnt, img = _blob(12, 40, 30)
    a, b = _both(cnt, img)
    assert len(b) == 1 and a == b


def test_flat_blob_is_dropped():
    cnt, img = _blob(12, 40, 30, textured=False)
    assert _both(cnt, img) == ([], [])


def test_fat_blob_is_dropped_by_area_over_diagonal():
    """area / bbox diagonal >= TILT_SHORT[1] means the minimum width is already too big for a short side."""
    cnt, img = _blob(90, 130, 0)
    bx, by, bw, bh = cv2.boundingRect(cnt)
    assert abs(cv2.contourArea(cnt)) >= st.TILT_SHORT[1] * np.hypot(bw - 1, bh - 1)
    assert _both(cnt, img) == ([], [])
