"""_line_blur は旧実装(filter2D / warpAffine)と許容差内で一致する。"""
import cv2
import numpy as np
import pytest

from saddletag import _line_blur


def _reference(img, length, theta, presmooth=0.5):
    dx, dy = np.cos(theta), np.sin(theta)
    if length <= 7.0:
        r = int(np.ceil(length / 2.0)) + 1
        ker = np.zeros((2 * r + 1, 2 * r + 1), np.float32)
        o = (np.arange(4 * int(np.ceil(length)) + 1) + 0.5) / (4 * int(np.ceil(length)) + 1) * length - length / 2.0
        x, y = r + o * dx, r + o * dy
        x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
        fx, fy = x - x0, y - y0
        for ox, oy, wgt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            np.add.at(ker, (y0 + oy, x0 + ox), wgt)
        return cv2.filter2D(img, -1, ker / ker.sum(), borderType=cv2.BORDER_REPLICATE)
    n = int(np.ceil(length / float(np.clip(2.0 * presmooth, 1.0, 4.0)))) + 1
    acc = np.zeros_like(img)
    h, w = img.shape
    A = np.array([[1, 0, 0], [0, 1, 0]], np.float64)
    for k in range(n):
        o = (k + 0.5) / n * length - length / 2.0
        A[0, 2], A[1, 2] = o * dx, o * dy
        acc += cv2.warpAffine(img, A, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return acc / n


@pytest.mark.parametrize("length,theta,presmooth", [(3, 0.3, 0.5), (6.5, 2.0, 0.9), (12.6, -0.2, 1.2), (20, 1.4, 2.5)])
def test_matches_reference(length, theta, presmooth):
    img = np.random.default_rng(0).uniform(0, 255, (120, 140)).astype(np.float32)
    out = _line_blur(img, length, theta, presmooth)
    assert out.dtype == np.float32 and out.shape == img.shape
    assert np.abs(out - _reference(img, length, theta, presmooth)).max() <= 0.01


@pytest.mark.parametrize("length,theta", [(3, 0.3), (12.6, -0.2)])
def test_constant_image_stays_constant(length, theta):
    img = np.full((60, 70), 100.0, np.float32)
    assert np.abs(_line_blur(img, length, theta) - 100.0).max() <= 1e-3
