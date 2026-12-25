"""#144: 何も検出できなかった画像だけ、二値の暗い側を太らせて輪郭を取り直す(24 px の直線ブレ)。"""
import cv2
import numpy as np
import pytest

import saddletag as st
from test_strong_motion_blur import K, _blurred


def test_24px_blur_is_found_only_with_strong_blur(monkeypatch):
    img, t = _blurred(7, 20, 40, 5, 90, L=24.0, seed=0)
    assert st.detect(img, strong_blur=False) == []   # 1 回目の四隅の段では取れない
    dets = st.detect(img, strong_blur=True)
    assert [d.id for d in dets] == [7]
    assert dets[0].fit >= st._BLURDEC_MIN_FIT and dets[0].blur[1] > 0.5
    _, tt = dets[0].pose(K, None, 0.1)
    assert np.linalg.norm(tt.ravel() - t) < 0.02


def test_strong_blur_false_never_calls_the_second_look(monkeypatch):
    called = []
    monkeypatch.setattr(st, "_strong_motion", lambda *a, **k: called.append(1) or [])
    st.detect(np.full((240, 320), 128, np.uint8), strong_blur=False)
    img, _ = _blurred(7, 20, 40, 5, 90, L=24.0, seed=0)
    st.detect(img, strong_blur=False)
    assert not called
    st.detect(np.full((240, 320), 128, np.uint8), strong_blur=True)
    assert called                                    # 指定すると、何もないフレームで 1 回走る


def test_not_run_when_something_was_found(monkeypatch):
    img, _ = _blurred(5, 0, 0, 0, 0, L=12.0)

    def boom(*a, **k):
        raise AssertionError("second look must not run")

    monkeypatch.setattr(st, "_strong_motion", boom)
    assert [d.id for d in st.detect(img, strong_blur=True)] == [5]


def test_not_run_without_refine(monkeypatch):
    called = []
    monkeypatch.setattr(st, "_strong_motion", lambda *a, **k: called.append(1) or [])
    st.detect(np.full((240, 320), 128, np.uint8), refine=False, strong_blur=True)
    assert not called


def test_tracker_passes_strong_blur_on(monkeypatch):
    seen = []
    real = st.detect
    monkeypatch.setattr(st, "detect", lambda g, *a, **k: seen.append(k.get("strong_blur")) or real(g, *a, **k))
    st.Tracker(strong_blur=True).update(np.full((240, 320), 128, np.uint8))
    st.Tracker().update(np.full((240, 320), 128, np.uint8))
    st.Tracker(strong_blur=False).update(np.full((240, 320), 128, np.uint8))
    assert seen == [True, None, False]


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


def _record_detect(monkeypatch):
    seen = []
    real = st.detect
    monkeypatch.setattr(st, "detect", lambda g, *a, **k: seen.append(k) or real(g, *a, **k))
    return seen


def test_tracker_crop_gets_the_second_look(monkeypatch):
    img, _ = _blurred(7, 20, 40, 5, 90, L=24.0, seed=0)
    trk = st.Tracker(strong_blur=True)
    assert [d.id for d in trk.update(img)] == [7]    # 全画面の 1 回目で見つかる
    seen = _record_detect(monkeypatch)
    assert [d.id for d in trk.update(img)] == [7]    # 次は切り出しだけ（1 回目で落ち、2 回目で拾う）
    crops = [k for k in seen if k.get("small_tags") == "off" and "_k" not in k and "_quads" not in k]
    assert [k.get("strong_blur", False) for k in crops] == [False, True]
    assert all(k["tilted"] is False for k in crops)


def test_tracker_crop_without_strong_blur_is_unchanged(monkeypatch):
    img, _ = _blurred(7, 20, 40, 5, 90, L=24.0, seed=0)
    trk = st.Tracker(strong_blur=True)
    trk.update(img)
    seen = _record_detect(monkeypatch)
    plain = st.Tracker(occluded=True)
    plain.tracks, plain.vel, plain.n = trk.tracks, {}, 1
    plain.update(img)
    crops = [k for k in seen if k.get("small_tags") == "off" and "_k" not in k and "_quads" not in k]
    assert crops and all(not k.get("strong_blur", False) for k in crops)
    assert crops[-1].get("occluded") is True        # occluded の 2 回目は以前のまま


def test_lens_relook_receives_strong_blur(monkeypatch):
    import saddletag.lens as sl
    got = {}
    monkeypatch.setattr(sl, "relook", lambda gray, dets, lens, **kw: got.update(kw) or dets)
    st.detect(np.full((240, 320), 128, np.uint8), lens=sl.Brown(K, np.zeros(5)), strong_blur=True)
    assert got["strong_blur"] is True
    st.detect(np.full((240, 320), 128, np.uint8), lens=sl.Brown(K, np.zeros(5)))
    assert got["strong_blur"] is False


def test_strong_blur_finds_nothing_in_blurred_tagless_images():
    rng = np.random.default_rng(3)
    for i in range(12):
        base = cv2.resize(rng.integers(0, 256, (12, 16), dtype=np.uint8), (640, 480), interpolation=cv2.INTER_NEAREST)
        n = 25
        ker = np.zeros((n, n), np.float32)
        ker[n // 2, :] = 1.0 / n                    # 25 px の横ブレ
        if i % 2:
            ker = ker.T.copy()
        img = cv2.filter2D(base, -1, ker)
        assert st.detect(img, strong_blur=True) == []
