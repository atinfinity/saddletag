"""#108: the work image size follows the input size (work_size=None), and 1280x720 is unchanged."""
import cv2
import numpy as np
import pytest

import saddletag as st
from saddletag import render as rd


@pytest.mark.parametrize("h, w, expect", [
    (720, 1280, 640), (1080, 1920, 960), (1920, 1080, 960), (2160, 3840, 960),
    (1440, 2560, 2560 / 3), (768, 1024, 640), (480, 640, 640), (240, 320, 640),
    (480, 641, 641), (600, 800, 800), (720, 960, 960), (720, 961, 640), (720, 1279, 640), (1200, 1600, 800),
])
def test_auto_work_size_table(h, w, expect):
    assert st.auto_work_size(h, w) == pytest.approx(expect)


def _scene(W, H, F, dist, tilt, seed, size=0.038, sid=7):
    K = np.array([[F, 0, W / 2 - 0.5], [0, F, H / 2 - 0.5], [0, 0, 1]])
    rng = np.random.default_rng(seed)
    cv2.setRNGSeed(seed)
    bg = rd.background(W, H, rng)
    R, t = rd.pose_from(dist, tilt, 30.0, 40.0)
    img, _ = rd.render(st.module_matrix(sid), size, K, R, t, bg, rng)
    return img, sid


def _first_resize(monkeypatch, fn):
    seen = []
    real = cv2.resize

    def rec(src, dsize, *a, **k):
        out = real(src, dsize, *a, **k)
        if src.shape[1] >= 1920:     # the work image is the first resize of the full frame
            seen.append((out.shape[1], out.shape[0]))
        return out

    monkeypatch.setattr(cv2, "resize", rec)
    fn()
    return seen[0]


def _key(ds):
    return [(d.id, np.round(d.corners, 6).tolist(), np.round(d.saddles, 6).tolist()) for d in ds]


def test_720p_default_equals_640():
    img, sid = _scene(1280, 720, 920.0, 0.6, 20, 3, size=0.10)
    a, b = st.detect(img), st.detect(img, work_size=640)
    assert [d.id for d in a] == [sid] and _key(a) == _key(b)


def test_1080p_default_work_image(monkeypatch):
    img, _ = _scene(1920, 1080, 1421.0, 1.0, 30, 5)
    assert _first_resize(monkeypatch, lambda: st.detect(img)) == (960, 540)
    assert _first_resize(monkeypatch, lambda: st.detect(img, work_size=640)) == (640, 360)


def test_tracker_full_frame_uses_auto_size(monkeypatch):
    img, _ = _scene(1920, 1080, 1421.0, 1.0, 30, 5)
    assert _first_resize(monkeypatch, lambda: st.Tracker().update(img)) == (960, 540)
    assert _first_resize(monkeypatch, lambda: st.Tracker(work_size=640).update(img)) == (640, 360)


def test_1080p_small_tag_needs_auto_size():
    # 1920x1080, f=1421, 38 mm tag at 1.5 m, 0 deg (fixed seed): 640 misses it, the default finds it
    img, sid = _scene(1920, 1080, 1421.0, 1.5, 0, 1)
    assert not any(d.id == sid for d in st.detect(img, work_size=640))
    assert any(d.id == sid for d in st.detect(img))


def test_1440p_whole_factor_keeps_the_fast_path(monkeypatch):
    """2560x1440 -> 1/3 (853x480): the scale is passed, not the size, so cv2.resize keeps its integer path."""
    calls = []
    real = cv2.resize

    def rec(src, dsize, *a, **k):
        if src.shape[1] == 2560:
            calls.append((dsize, k.get("fx")))
        return real(src, dsize, *a, **k)

    monkeypatch.setattr(cv2, "resize", rec)
    st.detect(np.full((1440, 2560), 128, np.uint8))
    assert calls[0][0] is None and abs(calls[0][1] - 1 / 3) < 1e-12


def test_1440p_corners_map_back_by_the_whole_factor():
    """853 columns x 3 = 2559: the work image covers exact 3x3 boxes and drops the last column, so corners map
    back by 3, not 2560/853. Without refinement the corners must match those of the same frame cut to 2559
    columns (an exact 1/3); mapping back by 2560/853 would move them about 1 px at the right edge."""
    img, sid = _scene(2560, 1440, 1895.0, 0.6, 10, 3, size=0.08, sid=4)
    img = np.ascontiguousarray(np.roll(img, 700, axis=1))      # the tag towards the right edge
    a = [d for d in st.detect(img, refine=False) if d.id == sid]
    b = [d for d in st.detect(np.ascontiguousarray(img[:, :2559]), refine=False) if d.id == sid]
    assert a and b and a[0].corners[:, 0].mean() > 1800
    assert np.abs(a[0].corners - b[0].corners).max() < 1e-3
