"""Tracker vs. per-frame full-frame detect on synthetic multi-tag / fast / disappearing sequences."""
import cv2
import numpy as np
import pytest

import saddletag as st
from saddletag import render as rd

W, H = 640, 360
K = np.array([[460.0, 0, W / 2 - .5], [0, 460.0, H / 2 - .5], [0, 0, 1]])   # smoke-test K scaled to 640 px
SIZE = 0.1
IDS = (3, 5, 9)
# Tracker corners vs. full-frame detect corners (px). Measured max over these sequences is 0.047 px
# (the Tracker detects in a re-scaled crop, so sub-pixel differences are expected); 0.2 px leaves
# 5x headroom for platform float differences, yet is far below the tag size (~85 px), so a wrong
# tag or wrong corner order would still fail.
CORNER_TOL = 0.2


def _frames(poses_per_frame, seed=0):
    """poses_per_frame: list (frames) of dict id -> (dist, tilt, azim, roll, (ox, oy)) or None (not drawn)."""
    rng = np.random.default_rng(seed)
    cv2.setRNGSeed(seed)
    bg = rd.background(W, H, rng)
    out = []
    for poses in poses_per_frame:
        img = bg
        for tid, p in poses.items():
            if p is None:
                continue
            R, t = rd.pose_from(*p)
            img = rd.render(st.module_matrix(tid), SIZE, K, R, t, img, rng, noise=1.0)[0]
        out.append(img)
    return out


def _compare(frames):
    """Returns (rows, tracker); row = (missing ids, extra ids, max corner err, full-detect ids) per frame."""
    trk = st.Tracker(redetect_every=0)
    rows = []
    for img in frames:
        a = {d.id: d for d in trk.update(img)}
        b = {d.id: d for d in st.detect(img)}
        err = max((np.abs(a[i].corners - b[i].corners).max() for i in a.keys() & b.keys()), default=0.0)
        rows.append((sorted(b.keys() - a.keys()), sorted(a.keys() - b.keys()), err, sorted(b)))
    return rows, trk


def _assert_same(frames):
    rows, trk = _compare(frames)
    for i, (miss, extra, err, truth) in enumerate(rows):
        assert truth == sorted(IDS), f"frame {i}: bad scene, full detect found {truth}"
        assert not miss and not extra, f"frame {i}: tracker missing {miss}, extra {extra}"
        assert err < CORNER_TOL, f"frame {i}: corner diff {err:.3f}px"
    # only the first frame is a full-frame detection: every other frame went through the ROI path
    assert trk.full_frames == 1, f"{trk.full_frames} full-frame detections in {len(frames)} frames"
    return rows


def _multi(n=8):
    seq = []
    for i in range(n):
        a = i / n * 2 * np.pi
        seq.append({
            3: (0.55, 15 + 10 * np.sin(a), 30, 12 * i, (-0.20 + 0.005 * i, -0.05)),
            5: (0.60, 20, 40 * a, -10 * i, (0.0, 0.04 * np.sin(a))),
            9: (0.55, 25, 10, 8 * i, (0.20 - 0.005 * i, 0.05)),
        })
    return seq


def test_multi_tag():
    rows = _assert_same(_frames(_multi()))
    assert len(rows) == 8


def _fast(n=8, step=0.05, roll=25):
    """Rows of tags that never overlap; every frame ~step*836 px (0.05 -> ~42 px) shift and `roll` deg."""
    seq = []
    for i in range(n):
        seq.append({
            3: (0.55, 15, 30, roll * i, (-0.20 + step * i, -0.12)),
            5: (0.60, 20, 40, -roll * i, (0.18 - step * i, 0.0)),
            9: (0.55, 25, 10, roll * i, (-0.20 + step * i, 0.13)),
        })
    return seq


def test_fast_motion():
    _assert_same(_frames(_fast()))


EVERY = 4
GONE = (3, 4, 5, 6, 7)     # tag 5 is hidden in these frames
BACK = 8                   # first frame where it is visible again
# Full-frame detections happen at frames 3, 7, 11 (n % EVERY == 0): it returns at 8, the worst case,
# so it can only be picked up again at frame 11 = BACK + EVERY - 1.
OFF_X = {3: 0.40, 4: 0.44, 5: 0.40, 6: 0.44, 7: 0.40}   # off_screen: x offset (m) of tag 5, see below


def _vanish(mode, n=12):
    seq = _multi(n)
    for i in GONE:
        # not_drawn: absent. off_screen: tag 5 sits at the right image edge, only partly in view
        seq[i][5] = None if mode == "not_drawn" else (0.60, 20, 40, 0, (OFF_X[i], 0.0))
    return seq


def test_off_screen_differs_from_not_drawn():
    a, b = _frames(_vanish("not_drawn")), _frames(_vanish("off_screen"))
    for i in GONE:     # (other frames differ by noise only: drawing consumes the shared rng)
        # the partly visible tag changes real pixels, not just noise (noise sigma 1 -> |diff| ~ 1-3)
        assert (np.abs(a[i].astype(int) - b[i]) > 30).sum() > 200, f"frame {i}"


@pytest.mark.parametrize("mode", ["not_drawn", "off_screen"])
def test_tag_disappears_and_returns_periodic_redetect(mode):
    frames = _frames(_vanish(mode))
    trk = st.Tracker(redetect_every=EVERY)
    reacquired = None
    for i, img in enumerate(frames):
        dets = {d.id: d for d in trk.update(img)}
        full = {d.id: d for d in st.detect(img)}
        assert set(dets) <= set(full), f"frame {i}: ghost ids {set(dets) - set(full)}"
        for k in dets:
            assert np.abs(dets[k].corners - full[k].corners).max() < CORNER_TOL, f"frame {i} id {k}"
        if i < GONE[0]:
            assert set(dets) == set(full) == set(IDS)
        elif i in GONE:
            assert set(dets) == set(full) == {3, 9}     # hidden tag not reported
        else:
            assert set(full) == set(IDS), f"frame {i}: bad scene"
            if reacquired is None and set(dets) == set(IDS):
                reacquired = i
    assert reacquired is not None, "tag never re-acquired"
    assert reacquired > BACK, "re-acquired immediately: the delayed path was not exercised"
    assert reacquired - BACK <= EVERY - 1, f"re-acquired {reacquired - BACK} frames late"


def _run(frames, redetect_every=0):
    """Returns (ids per frame, indices of frames with a full-frame detection, tracker)."""
    trk = st.Tracker(redetect_every=redetect_every)
    got, fulls = [], []
    for i, img in enumerate(frames):
        before = trk.full_frames
        got.append({d.id for d in trk.update(img)})
        if trk.full_frames > before:
            fulls.append(i)
    return got, fulls, trk


def _lost_tag_run(mode):
    frames = _frames(_vanish(mode))
    got, fulls, trk = _run(frames)
    return got, {d.id for d in st.detect(frames[-1])}, fulls


@pytest.mark.parametrize("mode", ["not_drawn", "off_screen"])
def test_lost_tag_reacquire_backoff(mode):
    got, truth, fulls = _lost_tag_run(mode)
    assert truth == set(IDS)
    assert fulls == [0, 3, 4, 6, 10]
    assert got[8] == got[9] == {3, 9}      # the delayed path was exercised
    assert got[10] == got[11] == set(IDS)


@pytest.mark.parametrize("mode", ["not_drawn", "off_screen"])
def test_lost_tag_reacquired_without_periodic_redetect(mode):
    got, truth, _ = _lost_tag_run(mode)
    assert got[-1] == truth


def _never_returns():
    a, b = _frames(_multi(2)[0:1] + [{**_multi(2)[0], 5: None}])
    return [a, a] + [b] * 98


def test_lost_tag_never_returns_bounded_full_frames():
    got, fulls, _ = _run(_never_returns())
    assert fulls == [0, 2, 3, 5, 9, 17, 33, 65, 97]
    assert all(g == {3, 9} for g in got[2:])


def test_redetect_every_positive_has_no_backoff():
    _, fulls, _ = _run(_never_returns(), redetect_every=40)
    assert fulls == [0, 2, 39, 79]


def _seq(gone_sets, n):
    """_multi(n) with the given tag-5 / tag-9 hidden frames: gone_sets = {id: set of frame indices}."""
    seq = _multi(n)
    for tid, frames in gone_sets.items():
        for i in frames:
            seq[i][tid] = None
    return seq


def test_lost_again_after_return_resets_gap():
    # tag 5 hidden at 3..6 and again at 12..16: the second loss restarts the backoff at gap 1
    frames = _frames(_seq({5: set(range(3, 7)) | set(range(12, 17))}, 18))
    got, fulls, _ = _run(frames)
    assert fulls == [0, 3, 4, 6, 10, 12, 13, 15]     # no search between 10 and 12: nothing is lost
    assert got[10] == got[11] == set(IDS)
    assert all(g == {3, 9} for g in got[12:])        # still hidden at the end (back at 17, next search 19)


def test_two_ids_lost_and_reacquired():
    # tag 5 hidden at 3..6, tag 9 at 4..8: losing the second one resets the gap to 1 (search at 5)
    frames = _frames(_seq({5: set(range(3, 7)), 9: set(range(4, 9))}, 12))
    got, fulls, _ = _run(frames)
    assert fulls == [0, 3, 4, 5, 7, 11]
    assert got[5] == got[6] == {3}                   # both hidden
    assert got[7] == got[8] == {3, 5}                # 5 is back first, 9 still waits for the next search
    assert got[11] == set(IDS)
