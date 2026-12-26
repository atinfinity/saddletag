"""#6: a finger or object over part of the black frame breaks the outline, so the tag was not found.
detect(..., occluded=True) rebuilds the frame from the long straight edges that remain. It is off by default
(it costs about +1.8 ms per frame). Since #215 the default (occluded=None) does it only for a frame in which nothing else
was found; occluded=False never does, and gives the result of before."""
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
def test_occluded_frame_is_found_unless_turned_off(sid, seed, occ):
    img = _image(seed, sid, occ)
    assert st.detect(img, occluded=False) == []
    for kw in ({}, {"occluded": True}):
        assert [d.id for d in st.detect(img, **kw)] == [sid]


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


def test_tracker_full_frame_detection_uses_the_automatic_rescue_only(monkeypatch):
    calls, real, depth = [], st.detect, [0]

    def spy(gray, *a, **k):
        if not depth[0]:
            calls.append((gray.shape, k.get("occluded", "default")))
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
    assert [o for s, o in calls if s != (H, W)] == ["default", True]      # the crop: plain, then the rescue
    assert [o for s, o in calls if s == (H, W)] == [None, None]           # the full frames: automatic, never True
    calls.clear()
    trk = st.Tracker(redetect_every=0, predicted=False, occluded=False)
    assert [d.id for d in trk.update(clean)] == [4]
    assert trk.update(gone) == []
    assert [o for s, o in calls if s != (H, W)] == ["default"]            # turned off: the crop is plain only,
    assert [o for s, o in calls if s == (H, W)] == [False, False]         # and so are the full frames


# #143: an object over ~20 % of one edge leaves three sides (a "U") of the outline; the 4th is rebuilt from them
U_BRIGHT = (0.2, -0.2, 0.8, 0.15, 230)
U_DARK = (0.2, -0.2, 0.8, 0.15, 40)


@pytest.mark.parametrize("sid,seed,occ", [(4, 1, U_BRIGHT), (17, 2, U_BRIGHT), (4, 1, U_DARK), (31, 7, U_DARK)])
def test_three_sided_frame_is_found_unless_turned_off(sid, seed, occ):
    img = _image(seed, sid, occ)
    assert st.detect(img, occluded=False) == []
    for kw in ({}, {"occluded": True}):
        assert [d.id for d in st.detect(img, **kw)] == [sid]


def _count_rescue(monkeypatch):
    calls, real = [], st._rescue_pick
    monkeypatch.setattr(st, "_rescue_pick", lambda *a, **k: calls.append(1) or real(*a, **k))
    return calls


def test_turned_off_never_calls_the_rescue(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("rescue called with occluded=False")
    monkeypatch.setattr(st, "_rescue_pick", boom)
    for occ in (U_BRIGHT, U_DARK):
        assert st.detect(_image(1, 4, occ), occluded=False) == []


def test_default_does_not_call_the_rescue_when_a_tag_is_read(monkeypatch):
    calls = _count_rescue(monkeypatch)
    img = _image(1, 4, None)
    assert [d.id for d in st.detect(img)] == [4]
    assert calls == []


def test_a_readable_tag_next_to_a_hidden_one_gives_the_result_of_off(monkeypatch):
    """One tag is read, so the frame is not "nothing found": the hidden one stays unread, as with occluded=False."""
    a, b = _image(1, 4, None), _image(2, 17, BRIGHT)
    img = np.hstack([a, b])
    off = st.detect(img, occluded=False)
    assert [d.id for d in off] == [4]
    calls = _count_rescue(monkeypatch)
    got = st.detect(img)
    assert calls == []
    assert [d.id for d in got] == [4] and np.array_equal(got[0].corners, off[0].corners)


@pytest.mark.parametrize("kw", [{"tilted": False}, {"tilted": True}, {"small_tags": "off"}, {"refine": False}])
def test_no_automatic_rescue_when_the_looks_are_not_automatic(monkeypatch, kw):
    calls = _count_rescue(monkeypatch)
    st.detect(_image(1, 4, U_BRIGHT), **kw)
    assert calls == []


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
    assert sid not in [d.id for d in st.detect(img, occluded=False)]            # only the rescue can find it
    real, seen = st._rescue_gate, []
    monkeypatch.setattr(st, "_rescue_gate", lambda b, c: seen.append(real(b, c)) or seen[-1])
    assert sid in [d.id for d in st.detect(img, occluded=True)]
    assert any(seen)


def _nested(monkeypatch):
    """Count the nested detect calls of the automatic rescue (occluded=True with candidate outlines)."""
    calls, real = [], st.detect

    def spy(gray, *a, **k):
        if k.get("occluded") is True and k.get("_quads") is not None:
            calls.append(1)
        return real(gray, *a, **k)
    monkeypatch.setattr(st, "detect", spy)
    return calls


def test_tag_free_image_costs_at_most_one_nested_detect(monkeypatch):
    calls = _nested(monkeypatch)
    rng = np.random.default_rng(3)
    for _ in range(4):
        assert st.detect(rd.background(W, H, rng), strong_blur=False, backlight=False, far_tags=False) == []
    assert len(calls) == 4          # one per frame (the background always has outlines worth a look), never more
    calls.clear()
    assert st.detect(rd.background(W, H, rng), occluded=False) == []
    assert calls == []


@pytest.mark.parametrize("off,n", [(False, 3), (True, 0)])
def test_tracker_waiting_rescues_every_4th_frame(monkeypatch, off, n):
    calls = _nested(monkeypatch)
    rng = np.random.default_rng(3)
    bg = rd.background(W, H, rng)
    trk = st.Tracker(redetect_every=0, occluded=False if off else None, strong_blur=False, backlight=False, far_tags=False)
    for _ in range(9):
        assert trk.update(bg) == []
    assert len(calls) == n        # frames 1, 5 and 9


@pytest.mark.parametrize("occ", [DARK, BRIGHT, U_DARK])
def test_tracker_picks_up_and_follows_a_tag_that_is_hidden_from_the_start(occ):
    frames = _video(4, 1, occ, n=8, first=0)
    trk = st.Tracker(redetect_every=0)
    assert [[d.id for d in trk.update(f)] for f in frames] == [[4]] * 8
    assert trk.full_frames == 1       # the first frame only: the crops follow it
    off = st.Tracker(redetect_every=0, occluded=False)
    assert [[d.id for d in off.update(f)] for f in frames] == [[]] * 8


@pytest.mark.parametrize("occ", [DARK, U_BRIGHT])
def test_lens_look_reads_a_hidden_tag_after_the_look_through_the_lens(occ):
    from saddletag import lens as sl
    img = _image(1, 4, occ)
    lens = sl.Brown(K)
    assert st.detect(img, occluded=False, lens=lens) == []
    assert [d.id for d in st.detect(img, lens=lens)] == [4]


def test_what_the_rescue_reads_is_looked_at_through_the_lens(monkeypatch):
    """The last look through the lens gets the rescued tag, does not rescue again, and its result is returned (#215)."""
    from saddletag import lens as sl
    calls, real = [], sl.relook

    def relook(gray, dets, lens, **kw):
        out = real(gray, dets, lens, **kw)
        calls.append(([d.id for d in dets], kw["occluded"], out))
        return out

    monkeypatch.setattr(sl, "relook", relook)
    dets = st.detect(_image(1, 4, DARK), lens=sl.Brown(K))
    ids, occluded, out = calls[-1]
    assert ids == [4] and occluded is False
    assert [d.id for d in dets] == [4] and any(dets[0] is d for d in out)
    calls.clear()
    st.detect(_image(1, 4, DARK), lens=sl.Brown(K), occluded=np.True_)
    assert calls and all(c[1] is True for c in calls)


def _blob(binary, x, y, n=60):
    """A tag-like dark square with a busy pattern (40 black/white changes along the box lines)."""
    binary[y:y + n, x:x + n] = 255
    for i in range(6, n - 6, 8):
        binary[y + i:y + i + 4, x + 6:x + n - 6] = 0
        binary[y + 6:y + n - 6, x + i:x + i + 4] = 255 - binary[y + 6:y + n - 6, x + i:x + i + 4]


def _cands(binary, mode=cv2.RETR_LIST):
    cnts = cv2.findContours(binary, mode, cv2.CHAIN_APPROX_NONE)[0]
    return cnts, st._occl_cands(cnts, binary)


def test_occl_cands_passes_a_frame_like_outline():
    b = np.zeros((200, 300), np.uint8)
    _blob(b, 10, 10)
    cnts, got = _cands(b)
    assert len(got) == 1 and cv2.boundingRect(got[0]) == (10, 10, 60, 60)
    assert len(cnts) > 1             # the holes of the pattern are outlines too: not passed (the outer one is)


def test_occl_cands_drops_small_thin_smooth_and_inner_outlines():
    b = np.zeros((200, 300), np.uint8)
    _blob(b, 10, 10, 20)             # shorter side < OCCL_AUTO_SIDE
    cv2.rectangle(b, (100, 10), (230, 40), 255, -1)       # 130 x 30: longer than OCCL_AUTO_ASP * shorter
    cv2.rectangle(b, (100, 100), (160, 160), 255, -1)     # smooth: too few black/white changes
    assert _cands(b)[1] == []
    c = np.zeros((200, 300), np.uint8)
    _blob(c, 10, 10, 60)
    holes = [x for x in cv2.findContours(c, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0] if cv2.boundingRect(x)[2] < 60]
    assert holes and st._occl_cands(holes, c) == []


def test_occl_cands_returns_at_most_the_limit_largest_first():
    b = np.zeros((300, 900), np.uint8)
    sizes = [40, 44, 48, 52, 56, 60, 64, 68, 72, 76]
    for k, n in enumerate(sizes):
        _blob(b, 5 + 85 * k, 10 + (k % 2) * 100, n)
    _, got = _cands(b, cv2.RETR_EXTERNAL)
    assert len(got) == st.OCCL_AUTO_MAX
    area = [np.prod(cv2.boundingRect(c)[2:]) for c in got]
    assert area == sorted(area, reverse=True) and cv2.boundingRect(got[0])[2] == sizes[-1]


def test_the_rescue_is_the_last_automatic_look(monkeypatch):
    """The rescue is tried after the other automatic looks (#215)."""
    order = []
    real_blur, real_pick = st._strong_motion, st._rescue_pick
    monkeypatch.setattr(st, "_strong_motion", lambda *a, **k: order.append("blur") or real_blur(*a, **k))
    monkeypatch.setattr(st, "_rescue_pick", lambda *a, **k: order.append("rescue") or real_pick(*a, **k))
    assert [d.id for d in st.detect(_image(1, 4, DARK))] == [4]
    assert order and order[0] == "blur" and "rescue" in order
    order.clear()
    st.detect(_image(1, 4, DARK), strong_blur=False, backlight=False)
    assert "blur" not in order and "rescue" in order
