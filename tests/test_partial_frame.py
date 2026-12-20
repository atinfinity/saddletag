"""#125: the frame check (black ring, white quiet zone) failed on a tag whose corners are right, because part of
the frame is hidden or too thin to see.  By default such a candidate is now kept when the word is exact (0 corrected
bits), at most PART_BAD[0] of 36 ring / PART_BAD[1] of 44 quiet-zone modules are bad and the pattern/image correlation
is at least PART_MIN_SCORE.  Everything else (a tag with a third of its frame hidden, no tag at all) still gives nothing."""
import cv2
import numpy as np
import pytest

import saddletag as st
from saddletag import render as rd
from test_occluded_frame import _image

# mid-gray object over the white quiet zone along one side: the ring of the quiet zone fails, the black frame is intact
GRAY_A = (-0.1, -0.1, 0.6, -0.01, 110)
GRAY_B = (0.2, -0.1, 1.0, -0.01, 110)
CASES = [(4, 3, GRAY_A), (17, 3, GRAY_B)]
EDGE30 = (0.3, -0.1, 0.6, 0.1, 230)     # light object over 30 % of one edge of the black frame


@pytest.mark.parametrize("sid,seed,occ", CASES)
def test_partly_hidden_frame_is_kept_by_default(sid, seed, occ, monkeypatch):
    img = _image(seed, sid, occ)
    dets = st.detect(img)
    assert [d.id for d in dets] == [sid]
    assert dets[0].hamming == 0 and dets[0]._weak is True and dets[0].score >= st.PART_MIN_SCORE
    monkeypatch.setattr(st, "PART_MIN_SCORE", 9)        # the score gate switched off by an impossible value
    assert st.detect(img) == []


@pytest.mark.parametrize("sid,seed,occ", CASES)
def test_refine_off_still_drops_a_weak_candidate(sid, seed, occ):
    assert st.detect(_image(seed, sid, occ), refine=False) == []


@pytest.mark.parametrize("sid,seed,occ", CASES)
def test_bad_count_limit_is_a_boundary(sid, seed, occ, monkeypatch):
    img = _image(seed, sid, occ)
    monkeypatch.setattr(st, "PART_BAD", (10, 0))        # this image has more than 0 bad quiet-zone modules
    assert st.detect(img) == []


@pytest.mark.parametrize("sid,seed", [(4, 1), (17, 2)])
def test_third_of_an_edge_hidden_is_not_kept(sid, seed):
    assert st.detect(_image(seed, sid, EDGE30)) == []


def test_no_tag_gives_nothing():
    rng = np.random.default_rng(5)
    for i in range(10):
        img = cv2.GaussianBlur(rng.integers(0, 255, (720, 1280)).astype(np.uint8), (0, 0), 2 + i % 3)
        assert st.detect(img) == []
        assert st.detect(img, occluded=True, tilted=True) == []
    assert st.detect(np.full((720, 1280), 120, np.uint8)) == []
