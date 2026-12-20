"""_line_blur は整数ずらしの重み付き和(参照実装)と許容差内で一致する。"""
import cv2
import numpy as np
import pytest

from saddletag import _line_blur


def _reference(img, length, theta, presmooth=0.5):
    """Reference implementation: weighted sum of integer-shifted copies (scaleAdd)."""
    if length <= 7.0:
        m = 4 * int(np.ceil(length)) + 1
    else:
        m = int(np.ceil(length / float(np.clip(2.0 * presmooth, 1.0, 4.0)))) + 1
    o = (np.arange(m) + 0.5) / m * length - length / 2.0
    x, y = o * np.cos(theta), o * np.sin(theta)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    taps = {}
    for ox, oy, wgt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        for a, b, c in zip((y0 + oy).tolist(), (x0 + ox).tolist(), wgt.tolist()):
            if c > 1e-9:
                taps[(a, b)] = taps.get((a, b), 0.0) + c
    total = sum(taps.values())
    r = max(max(abs(a), abs(b)) for a, b in taps)
    h, w = img.shape
    pad = cv2.copyMakeBorder(img, r, r, r, r, cv2.BORDER_REPLICATE)
    acc = np.zeros_like(img)
    for (a, b), c in taps.items():
        cv2.scaleAdd(pad[r - a:r - a + h, r - b:r - b + w], c / total, acc, acc)
    return acc


@pytest.mark.parametrize("length,theta,presmooth", [(3, 0.3, 0.5), (6.5, 2.0, 0.9), (8, 0.7, 1.0), (10, -1.0, 1.0), (12.6, -0.2, 1.2), (20, 1.4, 2.5), (20, 3.0, 0.5)])
def test_matches_reference(length, theta, presmooth):
    img = np.random.default_rng(0).uniform(0, 255, (120, 140)).astype(np.float32)
    out = _line_blur(img, length, theta, presmooth)
    assert out.dtype == np.float32 and out.shape == img.shape
    assert np.abs(out - _reference(img, length, theta, presmooth)).max() <= 0.005


@pytest.mark.parametrize("length,theta", [(3, 0.3), (12.6, -0.2)])
def test_constant_image_stays_constant(length, theta):
    img = np.full((60, 70), 100.0, np.float32)
    assert np.abs(_line_blur(img, length, theta) - 100.0).max() <= 1e-3


@pytest.mark.parametrize("length", [7.0, 7.01])
@pytest.mark.parametrize("theta", [0.0, np.pi / 2])
def test_boundary_cases(length, theta):
    """L=7 の境目(短い経路 / 長い経路)、軸に沿った向き、画像より大きいずらし(小さい画像)。"""
    rng = np.random.default_rng(1)
    for shape in ((120, 140), (5, 7), (3, 30)):
        img = rng.uniform(0, 255, shape).astype(np.float32)
        out = _line_blur(img, length, theta, 1.0)
        assert out.shape == img.shape and out.dtype == np.float32
        assert np.abs(out - _reference(img, length, theta, 1.0)).max() <= 0.005


def test_gaussian_cache_is_read_only_and_reused():
    import saddletag as st

    img = np.random.default_rng(0).uniform(0, 255, (60, 60)).astype(np.float32)
    m = object.__new__(st._Model)
    m.sharpf, m.L, m.theta, m.clipped, m._gcache = img, 0.0, 0.0, False, None
    v1 = m._model(1.0)
    assert not v1.flags.writeable
    with pytest.raises(ValueError):
        v1[0, 0] = 1.0
    assert m._model(1.0) is v1
    assert m._model(2.0) is not v1
