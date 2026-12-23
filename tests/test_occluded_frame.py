"""#6: a finger or object over part of the black frame breaks the outline, so the tag was not found.
detect(..., occluded=True) rebuilds the frame from the long straight edges that remain. It is off by default
(it costs about +1.8 ms per frame), so the default result must not change."""
import cv2
import numpy as np
import pytest

import saddletag as st
from saddletag import render as rd

W, H, F = 1280, 720, 920.0
K = np.array([[F, 0, W / 2 - 0.5], [0, F, H / 2 - 0.5], [0, 0, 1]])
BRIGHT = (0.4, -0.1, 0.6, 0.1, 230)     # light object over the middle of an edge (10 % of the edge)
DARK = (0.4, -0.1, 0.6, 0.25, 40)      # dark finger-like object that merges with the frame


def _image(seed, sid, occ):
    rng = np.random.default_rng(seed)
    cv2.setRNGSeed(seed)
    R, t = rd.pose_from(0.75, rng.uniform(0, 40), rng.uniform(0, 360), rng.uniform(0, 360))
    bg = np.full((H, W), 120, np.uint8)
    return rd.render(st.module_matrix(sid), 0.1, K, R, t, bg, rng, occ=occ)[0]


@pytest.mark.parametrize("sid,seed,occ", [(4, 1, BRIGHT), (17, 2, BRIGHT), (4, 1, DARK), (17, 6, DARK)])
def test_occluded_frame_is_found_only_when_asked(sid, seed, occ):
    img = _image(seed, sid, occ)
    assert st.detect(img) == []
    dets = st.detect(img, occluded=True)
    assert [d.id for d in dets] == [sid]


@pytest.mark.parametrize("sid,seed", [(4, 1), (17, 2), (31, 5)])
def test_unoccluded_image_gives_the_same_result(sid, seed):
    img = _image(seed, sid, None)
    a, b = st.detect(img), st.detect(img, occluded=True)
    assert [d.id for d in a] == [sid] and [d.id for d in b] == [sid]
    assert np.allclose(a[0].corners, b[0].corners) and a[0].hamming == b[0].hamming


def _video(sid, seed, occ, n=12, first=4):
    """A tag drifting a little each frame; from frame `first` on, `occ` covers part of its frame."""
    rng = np.random.default_rng(seed)
    cv2.setRNGSeed(seed)
    tilt, azim, roll = rng.uniform(0, 40), rng.uniform(0, 360), rng.uniform(0, 360)
    bg = np.full((H, W), 120, np.uint8)
    out = []
    for i in range(n):
        R, t = rd.pose_from(0.75, tilt, azim, roll, (0.004 * i, 0.002 * i))
        out.append(rd.render(st.module_matrix(sid), 0.1, K, R, t, bg, rng, occ=occ if i >= first else None)[0])
    return out


@pytest.mark.parametrize("kw", [{}, {"occluded": True}])      # on by default since #171
@pytest.mark.parametrize("sid,seed,occ", [(4, 1, DARK), (4, 1, BRIGHT)])
def test_tracker_keeps_the_id_through_a_finger(sid, seed, occ, kw):
    frames = _video(sid, seed, occ)
    clean = _video(sid, seed, None)     # the same poses without the finger: reference corners
    trk = st.Tracker(redetect_every=0, **kw)
    for i, img in enumerate(frames):
        dets = trk.update(img)
        assert [d.id for d in dets] == [sid], f"frame {i}"
        ref = st.detect(clean[i])
        assert [d.id for d in ref] == [sid]
        assert np.abs(dets[0].corners - ref[0].corners).max() < 0.5, f"frame {i}: corners off"
    assert trk.full_frames == 1       # never went back to full-frame detection

    plain = st.Tracker(redetect_every=0, occluded=False, predicted=False)
    ids = [[d.id for d in plain.update(img)] for img in frames]
    assert ids[:4] == [[sid]] * 4
    assert ids[4:] == [[]] * 8        # turned off: the tag is lost for as long as the finger is there


@pytest.mark.parametrize("occ", [DARK, BRIGHT])
def test_tracker_keeps_the_id_across_periodic_full_frames(occ):
    frames = _video(4, 1, occ, n=14)
    trk = st.Tracker(redetect_every=5)
    assert [[d.id for d in trk.update(f)] for f in frames] == [[4]] * 14
    assert trk.full_frames == 3       # the first frame, n=5 and n=10
    plain = st.Tracker(redetect_every=5, occluded=False, predicted=False)
    assert [[d.id for d in plain.update(f)] for f in frames] == [[4]] * 4 + [[]] * 10


@pytest.mark.parametrize("first", [0, 1])      # the covered tag is before / after the lost one in `tracks`
def test_tracker_keeps_a_covered_tag_when_another_tag_is_lost(first):
    a, b = _video(4, 1, DARK, n=6), _video(17, 2, None, n=6)
    empty = np.full((H, W), 120, np.uint8)
    trk = st.Tracker(redetect_every=0)
    dets = trk.update(np.hstack([a[0], b[0]]))
    assert sorted(d.id for d in dets) == [4, 17]
    trk.tracks = sorted(dets, key=lambda d: d.id, reverse=bool(first))
    for i in range(1, 6):
        right = b[i] if i < 4 else empty
        ids = [d.id for d in trk.update(np.hstack([a[i], right]))]
        assert sorted(ids) == ([4, 17] if i < 4 else [4]), f"frame {i}"
    assert trk.full_frames == 3       # the first frame, the loss, and the first search for the lost tag (1 frame later)
    assert trk._lost == {17}


def test_tracker_full_frame_detection_never_uses_the_rescue(monkeypatch):
    calls, real, depth = [], st.detect, [0]

    def spy(gray, *a, **k):
        if not depth[0]:
            calls.append((gray.shape, bool(k.get("occluded"))))
        depth[0] += 1
        try:
            return real(gray, *a, **k)
        finally:
            depth[0] -= 1
    monkeypatch.setattr(st, "detect", spy)
    clean, gone = _video(4, 1, None, n=2)[0], np.full((H, W), 120, np.uint8)
    trk = st.Tracker(redetect_every=0, predicted=False)     # the predicted look (#176) has its own tests
    assert [d.id for d in trk.update(clean)] == [4]
    assert trk.update(gone) == []
    assert [o for s, o in calls if s != (H, W)] == [False, True]      # the crop: plain, then the rescue
    assert [o for s, o in calls if s == (H, W)] == [False, False]     # the full frames: always plain


# #143: an object over ~20 % of one edge leaves three sides (a "U") of the outline; the 4th is rebuilt from them
U_BRIGHT = (0.2, -0.2, 0.8, 0.15, 230)
U_DARK = (0.2, -0.2, 0.8, 0.15, 40)


@pytest.mark.parametrize("sid,seed,occ", [(4, 1, U_BRIGHT), (17, 2, U_BRIGHT), (4, 1, U_DARK), (31, 7, U_DARK)])
def test_three_sided_frame_is_found_only_when_asked(sid, seed, occ):
    img = _image(seed, sid, occ)
    assert st.detect(img) == []
    assert [d.id for d in st.detect(img, occluded=True)] == [sid]


def test_default_never_calls_the_rescue(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("rescue called without occluded=True")
    monkeypatch.setattr(st, "_rescue_pick", boom)
    for occ in (U_BRIGHT, U_DARK):
        assert st.detect(_image(4, 1, occ)) == []


def test_three_sided_candidates_are_capped(monkeypatch):
    # a 40 px square outline: every side can be the base run B, and each gives a candidate
    cnt = np.array([[0, 0], [40, 0], [40, 40], [0, 40]], np.int32).reshape(-1, 1, 2)
    full = st._rescue_u_quads(cnt)
    assert 3 <= len(full) <= 3 * st._RESCUE_U_MAX
    monkeypatch.setattr(st, "_RESCUE_U_MAX", 2)
    capped = st._rescue_u_quads(cnt)
    assert len(capped) == 2 < len(full)


def test_tag_free_image_gives_nothing_when_occluded():
    rng = np.random.default_rng(3)
    bg = rd.background(W, H, rng)
    assert st.detect(bg, occluded=True) == []


def test_gate_passes_a_patterned_outline_and_drops_smooth_ones():
    # a tag-like blob: black frame with a checker pattern inside; the box lines cross it many times
    binary = np.zeros((120, 120), np.uint8)
    binary[20:80, 20:80] = 255
    for i in range(24, 76, 8):
        binary[i:i + 4, 24:76] = 0
        binary[24:76, i:i + 4] = 255 - binary[24:76, i:i + 4]
    cnt = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0]
    assert st._rescue_gate(binary, cnt)
    # a smooth filled blob and a thin bar cross the box lines at most twice each
    for rect in ((20, 20, 80, 80), (10, 50, 110, 56)):
        smooth = np.zeros((120, 120), np.uint8)
        cv2.rectangle(smooth, rect[:2], rect[2:], 255, -1)
        c = cv2.findContours(smooth, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0][0]
        assert not st._rescue_gate(smooth, c)


def test_gate_stops_the_rescue_for_a_smooth_outline(monkeypatch):
    calls = []
    real = st._rescue_pick
    monkeypatch.setattr(st, "_rescue_pick", lambda *a: calls.append(1) or real(*a))
    img = np.full((240, 320), 200, np.uint8)
    cv2.fillPoly(img, [np.array([[60, 60], [220, 60], [220, 100], [100, 100], [100, 180], [60, 180]])], 20)  # smooth L-shape
    st.detect(img, occluded=True)
    assert calls == []
    monkeypatch.setattr(st, "_RESCUE_GATE_CROSS", 0)
    st.detect(img, occluded=True)
    assert calls


def test_three_sided_pre_test_drops_candidates_before_the_refit(monkeypatch):
    cnt = np.array([[0, 0], [40, 0], [40, 40], [0, 40]], np.int32).reshape(-1, 1, 2)
    assert st._rescue_u_quads(cnt)
    seen = []
    assert st._rescue_u_quads(cnt, lambda pts: seen.append(pts) and False) == []
    assert seen
    refits = []
    real = st._rescue_refit
    monkeypatch.setattr(st, "_rescue_refit", lambda *a: refits.append(1) or real(*a))
    st._rescue_u_quads(cnt, lambda pts: False)
    assert refits == []


@pytest.mark.parametrize("sid,seed,occ", [(4, 1, DARK), (17, 6, DARK), (4, 1, BRIGHT)])
def test_gate_passes_the_outline_that_rescues_an_occluded_tag(monkeypatch, sid, seed, occ):
    img = _image(seed, sid, occ)
    assert sid not in [d.id for d in st.detect(img)]            # only the rescue can find it
    real, seen = st._rescue_gate, []
    monkeypatch.setattr(st, "_rescue_gate", lambda b, c: seen.append(real(b, c)) or seen[-1])
    assert sid in [d.id for d in st.detect(img, occluded=True)]
    assert any(seen)
