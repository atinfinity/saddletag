"""#144: 何も検出できなかった画像だけ、二値の暗い側を太らせて輪郭を取り直す(24 px の直線ブレ)。"""
import cv2
import numpy as np
import pytest

import saddletag as st
from test_strong_motion_blur import K, _blurred


def test_24px_blur_is_found_by_second_look(monkeypatch):
    img, t = _blurred(7, 20, 40, 5, 90, L=24.0, seed=0)
    monkeypatch.setattr(st, "_strong_motion", lambda *a, **k: [])
    assert st.detect(img) == []                      # 1 回目の四隅の段では取れない
    monkeypatch.undo()
    dets = st.detect(img)
    assert [d.id for d in dets] == [7]
    assert dets[0].fit >= st._BLURDEC_MIN_FIT and dets[0].blur[1] > 0.5
    _, tt = dets[0].pose(K, None, 0.1)
    assert np.linalg.norm(tt.ravel() - t) < 0.02


def test_not_run_when_something_was_found(monkeypatch):
    img, _ = _blurred(5, 0, 0, 0, 0, L=12.0)

    def boom(*a, **k):
        raise AssertionError("second look must not run")

    monkeypatch.setattr(st, "_strong_motion", boom)
    assert [d.id for d in st.detect(img)] == [5]


def test_not_run_without_refine(monkeypatch):
    called = []
    monkeypatch.setattr(st, "_strong_motion", lambda *a, **k: called.append(1) or [])
    st.detect(np.full((240, 320), 128, np.uint8), refine=False)
    assert not called
    st.detect(np.full((240, 320), 128, np.uint8))
    assert called                                    # 何もないフレームでは 1 回走る


class _D:
    def __init__(self, fit, blur):
        self.fit, self.blur = fit, blur


@pytest.mark.parametrize("fit,blur,kept", [
    (st._BLURDEC_MIN_FIT, (3.0, 0.6), True),
    (st._BLURDEC_MIN_FIT - 1e-6, (3.0, 0.6), False),
    (None, (3.0, 0.6), False),
    (0.99, None, False),
    (0.99, (3.0, 0.5), False),
])
def test_second_look_needs_fit_and_line_blur(monkeypatch, fit, blur, kept):
    img = np.zeros((200, 200), np.uint8)
    binary = np.zeros((200, 200), np.uint8)
    binary[50:150, 50:150] = 255
    quad = np.array([[50, 50], [150, 50], [150, 150], [50, 150]], np.float32)
    monkeypatch.setattr(st, "_blur_quad", lambda *a: quad)
    seen = {}

    def fake_detect(gray, **kw):
        seen.update(kw)
        return [_D(fit, blur)]

    monkeypatch.setattr(st, "detect", fake_detect)
    out = st._strong_motion(img, binary, img, 200, 1.0, 14, 1.0, 1.0)
    assert (len(out) == 1) is kept
    assert seen["small_tags"] == "off" and len(seen["_quads"][0]) >= 1


def test_blur_quad_square_yes_thin_sliver_no():
    img = np.random.default_rng(0).integers(0, 255, (300, 300), dtype=np.uint8)
    sq = np.zeros((300, 300), np.uint8)
    sq[100:200, 100:200] = 255
    thin = np.zeros((300, 300), np.uint8)
    thin[100:110, 20:280] = 255
    find = lambda b: cv2.findContours(b, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
    assert any(st._blur_quad(c, img, 14) is not None for c in find(sq))
    assert all(st._blur_quad(c, img, 14) is None for c in find(thin))
