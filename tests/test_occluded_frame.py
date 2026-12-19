"""#6: a finger or object over part of the black frame breaks the outline, so the tag was not found.
detect(..., occluded=True) rebuilds the frame from the long straight edges that remain. It is off by default
(it costs about +2 ms per frame), so the default result must not change."""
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


@pytest.mark.parametrize("sid,seed,occ", [(4, 1, DARK), (4, 1, BRIGHT)])
def test_tracker_keeps_the_id_through_a_finger(sid, seed, occ):
    frames = _video(sid, seed, occ)
    clean = _video(sid, seed, None)     # the same poses without the finger: reference corners
    trk = st.Tracker(redetect_every=0, occluded=True)
    for i, img in enumerate(frames):
        dets = trk.update(img)
        assert [d.id for d in dets] == [sid], f"frame {i}"
        ref = st.detect(clean[i])
        assert [d.id for d in ref] == [sid]
        assert np.abs(dets[0].corners - ref[0].corners).max() < 0.5, f"frame {i}: corners off"
    assert trk.full_frames == 1       # never went back to full-frame detection

    plain = st.Tracker(redetect_every=0)
    ids = [[d.id for d in plain.update(img)] for img in frames]
    assert ids[:4] == [[sid]] * 4
    assert ids[4:] == [[]] * 8        # default: the tag is lost for as long as the finger is there
