"""detect(far_tags=True) and the small quadrilaterals of the full-resolution frame (#201): on a cluttered background a
small tag whose frame is lost in the half-size work image is found as a convex quadrilateral in the full-size frame.
The look is added after every other look, so what was read before stays as it is. `Tracker` runs it in one out of 4
full-frame detections while nothing is tracked. Synthetic frames only."""
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import saddletag as st
from saddletag import render as rd

W, H, F = 1280, 720, 920.0
# seeds of _clutter(seed, px=16): far_tags=True reads the tag, the code before #201 (far_tags=True) does not (checked on the tree before the change)
SEEDS = (0, 3, 7, 19, 21, 22)


def _clutter(seed, n=1, px=16, w=W, h=H):
    """A busy background (rd.background) with n tags of px pixels, side by side. Returns (ids, image)."""
    rng = np.random.default_rng(seed)
    cv2.setRNGSeed(seed)      # rd.render draws noise with the global generator of cv2
    K = np.array([[F, 0, w / 2 - .5], [0, F, h / 2 - .5], [0, 0, 1]])
    bg = rd.background(w, h, rng)
    ids = []
    dist = F * 0.1 / px
    for j in range(n):
        ids.append(int(rng.integers(0, len(st.CODES))))
        cx = rng.uniform(100, w - 100) if n == 1 else np.linspace(150, w - 150, n)[j]
        cy = rng.uniform(100, h - 100)
        off = ((cx - (w / 2 - .5)) * dist / F, (cy - (h / 2 - .5)) * dist / F)
        R, t = rd.pose_from(dist, 0.0, rng.uniform(0, 360), rng.uniform(0, 360), off)
        bg = rd.render(st.module_matrix(ids[-1]), 0.1, K, R, t, bg, rng, 0.7, 2.0)[0]
    return ids, bg


def _key(ds):
    return [(d.id, d.corners.copy()) for d in ds]


def _same(a, b):
    return len(a) == len(b) and all(i == j and np.array_equal(p, q) for (i, p), (j, q) in zip(a, b))


@pytest.fixture
def fine_calls(monkeypatch):
    calls = []
    real = st._fine_quads

    def spy(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(st, "_fine_quads", spy)
    return calls


@pytest.mark.parametrize("seed", SEEDS)
def test_it_reads_a_16_px_tag_in_clutter_that_far_tags_alone_does_not(seed):
    (sid,), img = _clutter(seed)
    assert [d.id for d in st.detect(img, far_tags=False)] == []
    assert [d.id for d in st.detect(img, far_tags=True, _fine=False)] == []
    ds = st.detect(img, far_tags=True)
    assert [d.id for d in ds] == [sid]
    assert float(np.linalg.norm(ds[0].corners[0] - ds[0].corners[2])) < 40


def test_tracker_reads_it_by_default_and_not_with_far_tags_false():
    (sid,), img = _clutter(SEEDS[0])
    assert [d.id for d in st.Tracker().update(img)] == [sid]
    assert [d.id for d in st.Tracker(far_tags=False).update(img)] == []


@pytest.mark.parametrize("seed", SEEDS[:3] + (11, 12))
def test_the_look_only_adds(monkeypatch, seed):
    """Without the look, the reads of far_tags=True stay at the front, in the same order, with the same corners."""
    _, img = _clutter(seed, n=3, px=24)
    with monkeypatch.context() as m:
        m.setattr(st, "_fine_look", lambda *a, **k: [])
        before = _key(st.detect(img, far_tags=True))
    after = _key(st.detect(img, far_tags=True))
    assert _same(after[:len(before)], before)
    _, img = _clutter(seed)
    with monkeypatch.context() as m:
        m.setattr(st, "_fine_look", lambda *a, **k: [])
        before = _key(st.detect(img, far_tags=True))
    after = _key(st.detect(img, far_tags=True))
    assert _same(after[:len(before)], before) and len(after) >= len(before)


def test_a_read_at_the_same_place_does_not_replace_a_weak_one(monkeypatch):
    """A read of the same ID within 4 px is dropped before the merging of _dedupe, which would replace a weak read."""
    (sid,), img = _clutter(SEEDS[0])
    (d,) = st.detect(img, far_tags=True)
    real = st._fine_quads
    monkeypatch.setattr(st, "_fine_quads", lambda gray, found, outlines=None: real(gray, [], outlines))      # the candidate is not excluded
    second = st._second_pass      # ... nor is its read: only the filter of _fine_look is left
    monkeypatch.setattr(st, "_second_pass", lambda gray, c, found, *a, **k: second(gray, c, (), *a, **k))
    assert [e.id for e in st._fine_look(img, [])] == [sid]
    d._weak = True
    out = [d]
    assert st._fine_look(img, out) == [] and out == [d] and out[0] is d
    d2 = SimpleNamespace(id=(sid + 1) % len(st.CODES), corners=d.corners + 30)
    assert [e.id for e in st._fine_look(img, [d2])] == [sid]      # another ID, or another place: kept


@pytest.mark.parametrize("hamming,score,kept", [(0, 0.5, True), (1, 0.9, False), (1, 0.92, True), (1, 0.95, True), (1, None, True)])
def test_a_read_with_a_corrected_bit_needs_a_high_score(monkeypatch, hamming, score, kept):
    """1 corrected bit needs SMALL_MIN_SCORE2 (0.92) in this look; _second_pass checks 2 bits. An exact read has no limit."""
    d = SimpleNamespace(id=5, corners=np.zeros((4, 2)), hamming=hamming, score=score)
    monkeypatch.setattr(st, "_second_pass", lambda *a, **k: [d])
    assert st._fine_look(np.full((H, W), 128, np.uint8), []) == ([d] if kept else [])


@pytest.mark.parametrize("kw", [dict(occluded=True), dict(strong_blur=True), dict(backlight=True), dict(refine=False),
                                dict(occluded=True, strong_blur=True, backlight=True), dict(small_tags="thorough")])
@pytest.mark.parametrize("seed,n,px", [(19, 1, 16), (0, 3, 20), (8, 4, 24)])
def test_the_look_only_adds_with_the_other_options(monkeypatch, seed, n, px, kw):
    _, img = _clutter(seed, n=n, px=px)
    with monkeypatch.context() as m:
        m.setattr(st, "_fine_look", lambda *a, **k: [])
        before = _key(st.detect(img, far_tags=True, **kw))
    after = _key(st.detect(img, far_tags=True, **kw))
    assert _same(after[:len(before)], before) and len(after) >= len(before)


LENS_K = np.array([[F, 0, W / 2 - .5], [0, F, H / 2 - .5], [0, 0, 1]])


@pytest.mark.parametrize("seed,n,px", [(19, 1, 16), (0, 3, 20), (8, 4, 24)])
@pytest.mark.parametrize("refine", [True, False])
def test_the_look_only_adds_with_a_lens(monkeypatch, seed, n, px, refine):
    """With `lens=`, what was read before keeps its corners and its place at the front: the added reads come at the end."""
    _, img = _clutter(seed, n=n, px=px)
    lens = st.lens.Brown(LENS_K, np.array([-0.1, 0.01, 0, 0]))
    with monkeypatch.context() as m:
        m.setattr(st, "_fine_look", lambda *a, **k: [])
        before = _key(st.detect(img, far_tags=True, lens=lens, refine=refine))
    after = _key(st.detect(img, far_tags=True, lens=lens, refine=refine))
    assert _same(after[:len(before)], before) and len(after) >= len(before)


def test_what_the_look_adds_is_not_given_to_the_look_through_the_lens(monkeypatch):
    _, img = _clutter(19, n=1, px=16)
    lens = st.lens.Brown(LENS_K, np.array([-0.1, 0.01, 0, 0]))
    seen = []
    real = st.lens.relook
    monkeypatch.setattr(st.lens, "relook", lambda gray, dets, *a, **k: seen.append(list(dets)) or real(gray, dets, *a, **k))
    ds = st.detect(img, far_tags=True, lens=lens)
    assert len(seen) == 1 and seen[0] == []          # nothing was read before: the read of this look is not in it
    assert len(ds) == 1


def test_a_weak_read_stays_through_the_last_dedupe_of_detect(monkeypatch):
    (sid,), img = _clutter(SEEDS[0])
    (d,) = st.detect(img, far_tags=True)
    weak = SimpleNamespace(id=d.id, corners=d.corners.copy(), _weak=True)
    real = st._fine_quads
    monkeypatch.setattr(st, "_fine_quads", lambda gray, found, outlines=None: real(gray, [], outlines))      # the candidate is not excluded
    second = st._second_pass      # ... nor is its read: only the filter of _fine_look is left
    monkeypatch.setattr(st, "_second_pass", lambda gray, c, found, *a, **k: second(gray, c, (), *a, **k))
    monkeypatch.setattr(st, "_has_glare", lambda *a, **k: True)
    monkeypatch.setattr(st, "_unlit_pass", lambda *a, **k: [weak])
    ds = st.detect(img, far_tags=True, backlight=True)
    assert len(ds) == 1 and ds[0] is weak


@pytest.mark.parametrize("kw", [dict(tilted=True), dict(tilted=False), dict(small_tags="off"), dict(_fine=False),
                                dict(_k=1.0), dict(work_size=1280), dict(work_size=400), dict(far_tags=False)])
def test_the_look_does_not_run_where_it_does_not_apply(fine_calls, kw):
    _, img = _clutter(SEEDS[0])
    kw = {"far_tags": True, **kw}
    st.detect(img, **kw)
    assert fine_calls == []


def test_far_tags_false_never_looks(fine_calls):
    for seed in SEEDS[:3]:
        _, img = _clutter(seed)
        ref = _key(st.detect(img, far_tags=False, _fine=False))
        assert _same(_key(st.detect(img, far_tags=False)), ref)
    assert fine_calls == []


@pytest.mark.parametrize("w,h,ws", [(1280, 720, None), (1920, 1080, None), (1280, 720, 900.0), (1280, 720, 640.0)])
def test_it_runs_once_when_the_work_image_is_a_reduced_copy(fine_calls, w, h, ws):
    _, img = _clutter(1, w=w, h=h)
    st.detect(img, far_tags=True, work_size=ws)
    assert fine_calls == [1]      # the crops of the second looks are nested calls: they do not run it


def test_it_does_not_run_on_a_frame_of_more_than_twice_the_work_size(fine_calls):
    img = np.full((1440, 2560), 120, np.uint8)
    st.detect(img, far_tags=True)       # 2560 / 853 = 3
    assert fine_calls == []


def test_it_does_not_run_in_the_nested_looks_of_lens(fine_calls):
    _, img = _clutter(SEEDS[0], px=60)
    lens = st.lens.Brown(np.array([[F, 0, W / 2 - .5], [0, F, H / 2 - .5], [0, 0, 1]]), np.array([-0.1, 0.01, 0, 0]))
    st.detect(img, far_tags=True, lens=lens)
    assert fine_calls == [1]


def test_at_most_four_places_are_read(monkeypatch):
    _, img = _clutter(1)
    boxes = [((float(50 - i), 20.0), (40 + 90 * i, 100, 30, 30)) for i in range(9)]
    crops = []
    real = st.detect

    def counting(*a, **k):
        if k.get("small_tags") == "off":
            crops.append(1)
        return real(*a, **k)

    with monkeypatch.context() as m:
        m.setattr(st, "_fine_quads", lambda gray, found, outlines=None: [])
        m.setattr(st, "detect", counting)
        real(img, far_tags=True)
        n0 = len(crops)
    crops.clear()
    monkeypatch.setattr(st, "_fine_quads", lambda gray, found, outlines=None: boxes)
    monkeypatch.setattr(st, "detect", counting)
    real(img, far_tags=True)
    assert len(crops) - n0 == st.FAR_FINE_MAX == 4          # the quotas of the other looks are not used up
    crops.clear()
    monkeypatch.setattr(st, "FAR_FINE_MAX", 2)
    real(img, far_tags=True)
    assert len(crops) - n0 == 2


def _tag_image(mpx=2, tag_id=5, size=60, bg=200):
    """A tag (with its quiet zone) of mpx px per module on a plain background. Returns (gray, tag frame corners)."""
    t = cv2.resize(st.draw(tag_id, 8), None, fx=mpx / 8.0, fy=mpx / 8.0, interpolation=cv2.INTER_AREA)
    img = np.full((size, size), bg, np.uint8)
    o = (size - t.shape[0]) // 2
    img[o:o + t.shape[0], o:o + t.shape[1]] = np.minimum(t, bg)
    a, b = o + mpx, o + mpx * (st.M + 1)
    return img, np.array([[a, a], [b, a], [b, b], [a, b]], np.float32)


def _outer_points(img):
    return max(len(c) for c in st._fine_outlines(img) if cv2.contourArea(c, True) < 0)


def test_a_drawn_tag_is_a_candidate_and_the_score_passes():
    img, q = _tag_image()
    c = st._fine_quads(img, [])
    assert len(c) == 1
    (s, g), (x, y, w, h) = c[0]
    assert g >= st.FAR_FINE_MIN[0] and s >= st.FAR_FINE_MIN[1] and 18 <= w <= 26 and 18 <= h <= 26
    g, s, frac = st._fine_score(img, q)
    assert g >= st.FAR_FINE_MIN[0] and s >= st.FAR_FINE_MIN[1] and frac >= st.FAR_FINE_MIN[2]


def test_the_score_of_a_plain_square_has_no_inner_pattern():
    img = np.full((60, 60), 200, np.uint8)
    img[20:40, 20:40] = 30
    q = np.array([[20, 20], [40, 20], [40, 40], [20, 40]], np.float32)
    g, s, frac = st._fine_score(img, q)
    assert s < st.FAR_FINE_MIN[1]
    assert st._fine_quads(img, []) == []


def test_the_point_count_range_has_a_lower_bound_that_counts_and_an_upper_one_that_does_not(monkeypatch):
    img, _ = _tag_image()
    n = _outer_points(img)
    assert st.FAR_FINE_PTS[0] <= n < st.FAR_FINE_PTS[1]
    for lo, hi, ok in ((n, n + 1, True), (n + 1, 200, False), (36, n, False), (36, n + 1, True), (n - 1, n, False)):
        monkeypatch.setattr(st, "FAR_FINE_PTS", (lo, hi))
        assert bool(st._fine_quads(img, [])) is ok, (lo, hi)


def test_the_point_count_defaults():
    assert st.FAR_FINE_PTS == (36, 200)


def test_a_hole_is_not_a_candidate():
    """A dark plate with the tag in a bright window: the outline of the window runs the other way round (area > 0)."""
    img, _ = _tag_image(size=90)
    plate = np.full((90, 90), 30, np.uint8)
    t = img[15:75, 15:75]
    plate[15:75, 15:75] = t
    boxes = [b for _, b in st._fine_quads(plate, [])]
    assert all(not (14 <= x <= 16 and 14 <= y <= 16 and w >= 58) for x, y, w, h in boxes)
    assert len(st._fine_quads(img, [])) == 1               # the same tag on a plain background is one


def test_a_candidate_that_is_not_convex_is_not_taken():
    img, _ = _tag_image(mpx=3, size=80)
    assert len(st._fine_quads(img, [])) == 1
    cut = img.copy()
    cut[18:40, 18:40] = 200                                 # a notch in the corner of the black frame
    assert st._fine_quads(cut, []) == []


def test_the_inside_of_a_tag_that_was_read_is_not_a_candidate():
    img, q = _tag_image()
    assert len(st._fine_quads(img, [])) == 1
    found = [SimpleNamespace(corners=q.astype(np.float64))]
    assert st._fine_quads(img, found) == []
    far = [SimpleNamespace(corners=q.astype(np.float64) + 40)]
    assert len(st._fine_quads(img, far)) == 1


@pytest.mark.parametrize("name,val", [("FAR_FINE_C", 120), ("FAR_FINE_MIN", (250, 8, 0.8)), ("FAR_FINE_MIN", (12, 250, 0.8)),
                                      ("FAR_FINE_MIN", (12, 8, 1.1)), ("FAR_FINE_EPS", 0.0), ("FAR_FINE_DOTS", 50)])
def test_the_constants_are_used(monkeypatch, name, val):
    img, _ = _tag_image(mpx=3, size=80)
    img = cv2.warpAffine(img, cv2.getRotationMatrix2D((39.5, 39.5), 20, 1), (80, 80), borderValue=200)     # turned: not 4 points without a tolerance
    assert len(st._fine_quads(img, [])) == 1
    monkeypatch.setattr(st, name, val)
    assert st._fine_quads(img, []) == []


def test_strong_blur_and_backlight_look_before_this_look(monkeypatch):
    (sid,), img = _clutter(SEEDS[0])
    order = []
    strong, unlit, fine = st._strong_motion, st._unlit_pass, st._fine_quads
    monkeypatch.setattr(st, "_has_glare", lambda *a, **k: True)
    monkeypatch.setattr(st, "_strong_motion", lambda *a, **k: order.append("strong") or strong(*a, **k))
    monkeypatch.setattr(st, "_unlit_pass", lambda *a, **k: order.append("backlight") or unlit(*a, **k))
    monkeypatch.setattr(st, "_fine_quads", lambda *a, **k: order.append("fine") or fine(*a, **k))
    ds = st.detect(img, far_tags=True, strong_blur=True, backlight=True)
    assert order == ["strong", "backlight", "fine"] and [d.id for d in ds] == [sid]


@pytest.fixture
def full_calls(monkeypatch):
    """The `_fine` of every full-frame detect of a Tracker (the detects of its crops do not get far_tags)."""
    calls, crops = [], []
    real = st.detect

    def spy(gray, *a, **k):
        (calls if "far_tags" in k else crops).append(k.get("_fine"))
        return real(gray, *a, **k)

    monkeypatch.setattr(st, "detect", spy)
    return calls, crops


def _tag_frame(present, mpx=8, tag_id=5):
    img = np.full((360, 640), 200, np.uint8)
    if present:
        t = cv2.resize(st.draw(tag_id, 8), None, fx=mpx / 8.0, fy=mpx / 8.0, interpolation=cv2.INTER_AREA)
        img[100:100 + t.shape[0], 200:200 + t.shape[1]] = t
    return img


@pytest.mark.parametrize("every", [30, 0])
def test_without_a_track_the_look_runs_in_every_4th_full_frame(full_calls, every):
    calls, _ = full_calls
    trk = st.Tracker(redetect_every=every)
    for _ in range(12):
        trk.update(_tag_frame(False))
    assert calls == [True, False, False, False, True, False, False, False, True, False, False, False]


@pytest.mark.parametrize("every", [3, 0])
def test_with_a_track_every_full_frame_runs_it_and_after_a_loss_the_idle_rule_starts(full_calls, every):
    calls, crops = full_calls
    trk = st.Tracker(redetect_every=every)
    assert [d.id for d in trk.update(_tag_frame(True))] == [5] and calls == [True]
    for _ in range(6):
        trk.update(_tag_frame(True))
    assert calls[0] is True and all(c is True for c in calls) and all(c is None for c in crops)
    if every:
        assert len(calls) == 3        # frames 1, 3, 6: the periodic full-frame detections
    n = len(calls)
    for _ in range(5):
        trk.update(_tag_frame(False))
    lost = calls[n:]
    assert lost == [True, False, False, False, True]        # the frame it was lost in (a track is still there), 3 idle, the 4th


def test_the_idle_rule_counts_from_the_frame_that_looked(full_calls):
    calls, _ = full_calls
    trk = st.Tracker(redetect_every=30)
    trk.update(_tag_frame(True))
    trk.update(_tag_frame(False))                           # lost: full-frame detect, with a track
    assert calls == [True, True]
    for _ in range(4):
        trk.update(_tag_frame(False))
    assert calls[2:] == [False, False, False, True]


def test_the_tracker_with_far_tags_false_never_runs_it(fine_calls):
    trk = st.Tracker(far_tags=False)
    for _ in range(6):
        trk.update(_tag_frame(False))
    assert fine_calls == []


# --- the frame is not smoothed before the threshold (#210) ---

# seeds of _tilted: read now, not before #210 (checked on the tree before the change)
THIN = (11, 60, 82, 87)


def _tilted(seed, px=24, tilt=60, w=W, h=H):
    """One tag of px pixels, tilted: two sides of its black frame are about 1 px wide."""
    rng = np.random.default_rng([210, seed])
    cv2.setRNGSeed(seed + 1)
    K = np.array([[F, 0, w / 2 - .5], [0, F, h / 2 - .5], [0, 0, 1]])
    tag_id, dist = int(rng.integers(0, len(st.CODES))), F * 0.1 / px
    R, t = rd.pose_from(dist, tilt, rng.uniform(0, 360), rng.uniform(0, 360), (rng.uniform(-.4, .4) * dist, rng.uniform(-.2, .2) * dist))
    return tag_id, rd.render(st.module_matrix(tag_id), 0.1, K, R, t, rd.background(w, h, rng), rng, 0.7, 2.0)[0]


@pytest.mark.parametrize("seed", THIN)
def test_a_thin_frame_of_a_tilted_tag_is_kept(seed):
    tag_id, img = _tilted(seed)
    assert [d.id for d in st.detect(img, far_tags=True, _fine=False)] == []
    assert [d.id for d in st.detect(img, far_tags=True)] == [tag_id]


def test_dots_of_noise_are_dropped_and_a_tag_is_not():
    img, _ = _tag_image()
    big = np.full((200, 200), 200, np.uint8)
    big[60:120, 60:120] = img
    n = len(st._fine_outlines(big))
    noisy = big.copy()
    noisy[5:55:9, 5:195:9] = 100                            # single dark pixels
    noisy[130:195:9, 5:195:9] = noisy[131:195:9, 5:195:9] = 100      # ... and pairs
    assert len(st._fine_outlines(noisy)) == n


# --- the outlines are traced in a second thread (#204) ---

def _noisy(seed):
    img = _clutter(seed)[1]
    n = np.random.default_rng(seed).normal(0, 8, img.shape)
    return np.clip(img + n, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("seed", SEEDS)
def test_thread_and_no_thread_give_the_same(monkeypatch, seed):
    img = _noisy(seed)
    a = _key(st.detect(img, far_tags=True))
    monkeypatch.setattr(st, "FAR_FINE_THREAD", False)
    assert _same(a, _key(st.detect(img, far_tags=True)))


def test_a_thread_is_started_for_an_empty_frame_by_default(monkeypatch):
    started, real = [], st._fine_start
    monkeypatch.setattr(st, "_fine_start", lambda gray: started.append(1) or real(gray))
    st.detect(np.full((H, W), 128, np.uint8))
    assert started == [1]
    st.detect(_read_frame())
    assert started == [1]                    # not for a frame that is read


def _read_frame():
    ids, img = _clutter(1, px=96)
    assert [d.id for d in st.detect(img, far_tags=False)] == ids
    return img


def test_a_thread_is_only_used_for_the_look(monkeypatch):
    started = []
    real = st._fine_start
    monkeypatch.setattr(st, "_fine_start", lambda gray: started.append(1) or real(gray))
    (sid,), img = _clutter(SEEDS[0])
    small = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
    st.detect(img, far_tags=False)
    st.detect(small, far_tags=True)
    st.detect(img, far_tags=True, small_tags="off")
    st.detect(img, far_tags=True, tilted=True)
    st.detect(img, far_tags=True, _fine=False)
    assert started == []
    assert [d.id for d in st.detect(img, far_tags=True)] == [sid]
    assert started == [1]


@pytest.mark.parametrize("how", ["constant", "one cpu", "cannot start", "fails"])
def test_it_works_without_the_thread(monkeypatch, how):
    (sid,), img = _clutter(SEEDS[0])
    main, real, ran = st.threading.current_thread(), st._fine_outlines, []

    def outlines(gray, parts=1):
        ran.append(st.threading.current_thread() is main)
        if how == "fails" and not ran[-1]:
            raise MemoryError
        return real(gray, parts)

    def no_start(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(st, "_fine_outlines", outlines)
    monkeypatch.setattr(st, "_cpus", lambda: 1 if how == "one cpu" else 4)
    if how == "constant":
        monkeypatch.setattr(st, "FAR_FINE_THREAD", False)
    if how == "cannot start":
        monkeypatch.setattr(st.threading.Thread, "start", no_start)
    assert [d.id for d in st.detect(img, far_tags=True)] == [sid]
    assert ran == ([False, True] if how == "fails" else [True])


def test_parallel_calls_give_the_same_and_leave_no_thread():
    from concurrent.futures import ThreadPoolExecutor
    imgs = [_clutter(s)[1] for s in SEEDS] * 4
    want = [_key(st.detect(im, far_tags=True)) for im in imgs]
    with ThreadPoolExecutor(6) as ex:
        got = list(ex.map(lambda im: _key(st.detect(im, far_tags=True)), imgs))
    assert all(_same(a, b) for a, b in zip(want, got))
    assert not [t for t in st.threading.enumerate() if t.name == "saddletag-fine"]


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork")
def test_a_forked_child_does_not_wait_for_a_thread_of_the_parent():
    """In a process of its own, with 1 OpenCV thread: on macOS the parallel code of OpenCV itself fails in a forked child."""
    code = f"""if 1:
        import os, sys
        sys.path[:0] = [{str(Path(st.__file__).parents[1])!r}, {str(Path(__file__).parent)!r}]
        import cv2
        cv2.setNumThreads(1)
        import saddletag as st, test_far_fine as t
        (sid,), img = t._clutter({SEEDS[0]})
        read = lambda: [d.id for d in st.detect(img, far_tags=True)] == [sid]
        assert read()
        pid = os.fork()
        if pid == 0:
            os._exit(0 if read() else 3)
        sys.exit(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
