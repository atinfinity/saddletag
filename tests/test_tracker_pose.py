"""#65: Tracker(K=..., size=...).pose(d) follows the two IPPE solutions as two branches over frames and
returns the one a vote over the last 5 frames prefers. The vote itself is a pure function (`_vote_step`)."""
import cv2
import numpy as np
import pytest

import saddletag as st
from saddletag import render as rd
from saddletag import _vote_step

W, H = 640, 360
K = np.array([[460.0, 0, W / 2 - .5], [0, 460.0, H / 2 - .5], [0, 0, 1]])
SIZE = 0.1
RA = np.array([0.5, 0.0, 0.0])      # branch A and branch B: two rotations 40 degrees apart
RB = np.array([-0.2, 0.0, 0.0])


def _image(tid=5):
    rng = np.random.default_rng(0)
    cv2.setRNGSeed(0)
    R, t = rd.pose_from(0.6, 20, 30, 10)
    bg = np.full((H, W), 120, np.uint8)
    return rd.render(st.module_matrix(tid), SIZE, K, R, t, bg, rng, noise=1.0)[0], bg


def _run(frames):
    """frames: list of (a_first, rms_a, rms_b); a_first False puts branch B at index 0. Returns the chosen branch per frame."""
    prev, hist, out = None, [], []
    for a_first, ra, rb in frames:
        rv = [RA, RB] if a_first else [RB, RA]
        rms = [ra, rb] if a_first else [rb, ra]
        k, prev, hist = _vote_step(prev, hist, rv, rms)
        out.append("A" if np.array_equal(rv[k], RA) else "B")
    return out


def test_pose_without_K_raises():
    img, _ = _image()
    trk = st.Tracker()
    d, = trk.update(img)
    with pytest.raises(ValueError):
        trk.pose(d)
    with pytest.raises(ValueError):
        st.Tracker(K=K).pose(d)         # size missing


def test_update_result_is_the_same_with_K():
    img, _ = _image()
    a, = st.Tracker().update(img)
    b, = st.Tracker(K=K, dist=None, size=SIZE).update(img)
    assert a.id == b.id
    assert np.array_equal(a.corners, b.corners) and np.array_equal(a.saddles, b.saddles)


def test_first_frame_equals_pose():
    img, _ = _image()
    trk = st.Tracker(K=K, dist=None, size=SIZE)
    d, = trk.update(img)
    r, t = trk.pose(d)
    r0, t0 = d.pose(K, None, SIZE)
    assert np.array_equal(r, r0) and np.array_equal(t, t0)


def test_pose_rejects_a_detection_of_an_older_update():
    img, _ = _image()
    trk = st.Tracker(K=K, size=SIZE)
    d, = trk.update(img)
    trk.update(img)
    with pytest.raises(ValueError):
        trk.pose(d)


def test_memory_is_dropped_when_the_id_is_missing_for_one_frame():
    img, bg = _image()
    trk = st.Tracker(K=K, size=SIZE)
    d, = trk.update(img)
    assert d.id in trk._mem and len(trk._mem[d.id][1]) == 1
    trk.update(img)
    assert len(trk._mem[d.id][1]) == 2          # the history grows while the tag stays
    assert trk.update(bg) == []
    assert trk._mem == {} and trk._pose == {}
    d, = trk.update(img)
    assert len(trk._mem[d.id][1]) == 1          # started again


def test_single_odd_frame_does_not_switch_branch():
    # A fits better in every frame but the 3rd; the order of the two solutions flips in the 4th
    frames = [(True, 1.0, 2.0), (True, 1.0, 2.0), (True, 2.0, 1.0), (False, 1.0, 2.0), (True, 1.0, 2.0)]
    assert _run(frames) == ["A"] * 5
    # a per-frame choice by rms alone would have taken B in the 3rd frame
    assert _run([(True, 2.0, 1.0), (True, 2.0, 1.0)]) == ["A", "B"]


def test_vote_switches_after_a_lasting_change_and_ties_take_the_first():
    frames = [(True, 1.0, 2.0)] * 2 + [(True, 2.0, 1.0)] * 5
    assert _run(frames) == ["A", "A", "A", "A", "B", "B", "B"]    # window of 5: B leads from the 5th frame
    assert _run([(True, 1.0, 1.0)]) == ["A"]
    assert _run([(False, 1.0, 1.0)]) == ["B"]                     # the first solution, whichever branch it is


def test_vote_window_is_five_frames():
    frames = [(True, 1.0, 3.0)] * 3 + [(True, 3.0, 1.0)] * 4
    assert _run(frames)[4] == "A"        # last 5 frames: 3 for A, 2 for B
    assert _run(frames)[5] == "B"        # last 5: 2 for A, 3 for B (a window of 6 would tie, and take the first: A)


def test_first_frame_is_the_first_solution_even_if_the_second_fits_better():
    assert _run([(True, 2.0, 1.0)]) == ["A"]
    assert _run([(False, 2.0, 1.0)]) == ["B"]       # B is index 0 here
    k, prev, hist = _vote_step(None, [], [RA, RB], [2.0, 1.0])
    assert k == 0 and len(hist) == 1 and hist[0] > 0     # it is still put in the history


def test_single_solution_returns_it_and_drops_the_memory(monkeypatch):
    img, _ = _image()
    trk = st.Tracker(K=K, size=SIZE)
    d, = trk.update(img)
    trk.update(img)
    assert d.id in trk._mem
    two = st.Detection._poses_ev

    def one(self, *a):
        out, ev = two(self, *a)
        return out[:1], ev
    monkeypatch.setattr(st.Detection, "_poses_ev", one)
    d, = trk.update(img)
    assert trk._mem == {}
    r, t = trk.pose(d)
    r0, t0 = d.pose(K, None, SIZE)
    assert np.array_equal(r, r0) and np.array_equal(t, t0)


def test_two_tags_with_the_same_id_each_get_their_own_pose():
    rng = np.random.default_rng(0)
    cv2.setRNGSeed(0)
    img = np.full((H, W), 120, np.uint8)
    for ox in (-0.12, 0.12):
        R, t = rd.pose_from(0.6, 20, 30, 10, offset=(ox, 0.0))
        img = rd.render(st.module_matrix(5), SIZE, K, R, t, img, rng, noise=1.0)[0]
    trk = st.Tracker(K=K, size=SIZE)
    ds = trk.update(img)
    assert [d.id for d in ds] == [5, 5]                       # both tags are kept
    for frame in range(2):
        for d in ds:
            r, t = trk.pose(d)
            r0, t0 = d.pose(K, None, SIZE)
            assert np.array_equal(r, r0) and np.array_equal(t, t0)
        assert trk._mem == {}                                 # no memory for an ID seen twice
        ds = trk.update(img)
    assert abs(trk.pose(ds[0])[1][0, 0] - trk.pose(ds[1])[1][0, 0]) > 0.1   # the two are different poses
