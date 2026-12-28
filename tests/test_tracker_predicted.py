"""#176: a strong straight blur breaks the outline of the frame, so the crop gives nothing. The Tracker then reads the
corners it predicts from the last two frames as they are."""
import cv2
import numpy as np
import pytest

import saddletag as st
from saddletag import render as rd

W, H = 960, 720
K = np.array([[920.0, 0, W / 2 - 0.5], [0, 920.0, H / 2 - 0.5], [0, 0, 1]])
SQ = np.float64([[[0, 0], [st.M, 0], [st.M, st.M], [0, st.M]]])


def _blur(img, length, angle):
    n = int(length) | 1
    ker = np.zeros((n + 2, n + 2), np.float32)
    c, d = (n + 1) / 2.0, np.array([np.cos(angle), np.sin(angle)]) * length / 2
    cv2.line(ker, tuple(np.round((c - d) * 16).astype(int)), tuple(np.round((c + d) * 16).astype(int)), 1.0, 1, cv2.LINE_AA, 4)
    return cv2.filter2D(img, -1, ker / ker.sum())


def _video(sid, n=13, blur_from=4, length=24.0, seed=1):
    """A tag that drifts and turns; from frame `blur_from` on, every frame has a straight blur. [(image, true corners)]"""
    rng = np.random.default_rng(seed)
    cv2.setRNGSeed(seed)
    bg, out = np.full((H, W), 120, np.uint8), []
    for i in range(n):
        R, t = rd.pose_from(0.8, 20, 30, 10 + 2 * i, (0.004 * i, 0.002 * i))
        img, Hc = rd.render(st.module_matrix(sid), 0.1, K, R, t, bg, rng)
        out.append((_blur(img, length, 0.5 + 0.4 * i) if i >= blur_from else img, cv2.perspectiveTransform(SQ, Hc)[0]))
    return out


def _ids(trk, frames):
    return [[d.id for d in trk.update(f)] for f in frames]


@pytest.mark.parametrize("sid", [4, 17])
@pytest.mark.parametrize("every", [0, 5])
def test_tracker_keeps_the_id_through_a_strong_blur(sid, every):
    seq = _video(sid)
    trk, plain = st.Tracker(redetect_every=every), st.Tracker(redetect_every=every, predicted=False, strong_blur=False)
    for i, (img, c) in enumerate(seq):
        dets = trk.update(img)
        assert [d.id for d in dets] == [sid], f"frame {i}"
        assert np.sqrt(((dets[0].corners - c) ** 2).sum(1).mean()) < 2.5, f"frame {i}: corners off"
    off = _ids(plain, [f for f, _ in seq])
    # turned off: some blurred frames are lost, the first one too (with every=5 it is a periodic full frame)
    assert off[:4] == [[sid]] * 4 and off[4] == [] and off.count([]) >= 3
    assert trk.full_frames < plain.full_frames


@pytest.mark.parametrize("every", [0, 5])
def test_works_without_the_occluded_look(every):
    frames = [f for f, _ in _video(4)]
    assert _ids(st.Tracker(redetect_every=every, occluded=False, predicted=True), frames) == [[4]] * len(frames)


def test_a_removed_tag_is_dropped_and_another_id_is_not_taken_for_it():
    clean, other = _video(4, n=8, blur_from=99), _video(17, n=8, blur_from=0)
    empty = _blur(np.random.default_rng(0).integers(100, 140, (H, W), np.uint8), 24, 0.5)
    trk = st.Tracker()
    assert _ids(trk, [f for f, _ in clean[:4]] + [empty] * 4) == [[4]] * 4 + [[]] * 4
    trk = st.Tracker()
    ids = _ids(trk, [f for f, _ in clean[:4]] + [f for f, _ in other[4:]])
    assert ids[:4] == [[4]] * 4 and all(4 not in x for x in ids[4:])


def test_a_read_far_from_the_prediction_is_dropped(monkeypatch):
    img = _video(4, n=1)[0][0]
    d = st.detect(img)[0]
    side = float(np.ptp(d.corners, axis=0).max())
    monkeypatch.setattr(st, "detect", lambda *a, **k: [d])
    for frac, kept in ((0.0, 1), (0.03, 1), (0.05, 0)):
        assert len(st._read_predicted(img, d.corners + (frac * side, 0.0), side, 4)) == kept
    assert st._read_predicted(img, d.corners, side, 5) == []


def test_another_tracked_tag_stays_when_one_is_blurred():
    a, b = _video(4, seed=1), _video(17, blur_from=99, seed=2)
    frames = [np.hstack([x, y]) for (x, _), (y, _) in zip(a, b)]
    assert [sorted(x) for x in _ids(st.Tracker(), frames)] == [[4, 17]] * len(frames)


def test_clear_frames_never_use_the_predicted_look(monkeypatch):
    def boom(*a):
        raise AssertionError("predicted look on a clear frame")
    monkeypatch.setattr(st, "_read_predicted", boom)
    assert _ids(st.Tracker(), [f for f, _ in _video(4, blur_from=99)]) == [[4]] * 13


def test_turned_off_never_uses_the_predicted_look(monkeypatch):
    def boom(*a):
        raise AssertionError("predicted look with predicted=False")
    monkeypatch.setattr(st, "_read_predicted", boom)
    frames = [f for f, _ in _video(4)]
    assert _ids(st.Tracker(redetect_every=5, predicted=False, strong_blur=False), frames).count([]) >= 3     # lost, and still not used


@pytest.mark.parametrize("kw,looks", [({"occluded": False, "predicted": False}, 0), ({"occluded": False}, 1)])
def test_a_periodic_full_frame_looks_in_the_crop_only_when_a_rescue_is_on(monkeypatch, kw, looks):
    frames, calls = [f for f, _ in _video(4)], []
    trk, roi = st.Tracker(redetect_every=5, strong_blur=False, **kw), st.Tracker._roi
    assert _ids(trk, frames[:4]) == [[4]] * 4
    monkeypatch.setattr(st.Tracker, "_roi", lambda self, g, p: calls.append(p.id) or roi(self, g, p))
    trk.update(frames[4])                # the 5th frame: a periodic full frame, and the first blurred one
    assert len(calls) == looks


@pytest.mark.parametrize("sid", [4, 17])
def test_an_unread_prediction_is_aligned_to_the_image_and_read_again(monkeypatch, sid):
    """#270: corners about 0.3 modules off lose a blurred tag that the same image gives from better corners."""
    img, c = _video(sid, n=1, blur_from=0, length=20.0)[0]
    side = float(np.ptp(c, axis=0).max())
    off = [c + np.multiply(s, 0.025 * side) for s in ((-1, 1), (1, -1))]
    for q in off:
        d, = st._read_predicted(img, q, side, sid)
        assert np.abs(d.corners - c).max() < 0.5
        assert st._read_predicted(img, q, side, (sid + 1) % 32) == []                    # not read as another id
        assert st._read_predicted(np.full_like(img, 120), q, side, sid) == []            # the tag is gone
    monkeypatch.setattr(st, "_align_predicted", lambda *a: None)
    assert [st._read_predicted(img, q, side, sid) for q in off] == [[], []]


def test_a_prediction_that_reads_is_not_aligned(monkeypatch):
    def boom(*a):
        raise AssertionError("aligned although the first read worked")
    img, c = _video(4, n=1, blur_from=0, length=20.0)[0]
    monkeypatch.setattr(st, "_align_predicted", boom)
    assert len(st._read_predicted(img, c, float(np.ptp(c, axis=0).max()), 4)) == 1


def test_the_distance_after_aligning_is_taken_from_the_prediction(monkeypatch):
    img, c = _video(4, n=1, blur_from=0, length=20.0)[0]
    side = float(np.ptp(c, axis=0).max())
    monkeypatch.setattr(st, "_align_predicted", lambda *a: c)
    assert st._read_predicted(img, c + (0.06 * side, 0.0), side, 4) == []


def test_aligning_a_degenerate_prediction_gives_none():
    img = np.full((200, 200), 120, np.uint8)
    line = np.float64([[20, 20], [120, 20], [120, 20.001], [20, 20.001]])
    assert st._align_predicted(img, line, 4) is None
