"""#125: the frame check (black ring, white quiet zone) failed on a tag whose corners are right, because part of
the frame is hidden or too thin to see.  By default such a candidate is now kept when the word is exact (0 corrected
bits), at most PART_BAD[0] of 36 ring / PART_BAD[1] of 44 quiet-zone modules are bad and the pattern/image correlation
is at least PART_MIN_SCORE.  Everything else (no tag at all) still gives nothing."""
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


# bad modules of these images (measured by lowering the limits one at a time): ID 4 has 0 black-ring and 6
# quiet-zone modules bad, ID 17 has 2 and 5.  A limit equal to the count keeps the tag, one less drops it.
BAD = {4: (0, 6), 17: (2, 5)}


@pytest.mark.parametrize("sid,seed,occ", CASES)
def test_quiet_zone_limit_is_exact(sid, seed, occ, monkeypatch):
    img, (bad_ring, bad_quiet) = _image(seed, sid, occ), BAD[sid]
    monkeypatch.setattr(st, "PART_BAD", (10, bad_quiet))
    assert [d.id for d in st.detect(img)] == [sid]
    monkeypatch.setattr(st, "PART_BAD", (10, bad_quiet - 1))
    assert st.detect(img) == []


def test_black_ring_limit_is_exact(monkeypatch):
    sid, seed, occ = 17, 3, GRAY_B
    img, bad_ring = _image(seed, sid, occ), BAD[sid][0]
    monkeypatch.setattr(st, "PART_BAD", (bad_ring, 11))
    assert [d.id for d in st.detect(img)] == [sid]
    monkeypatch.setattr(st, "PART_BAD", (bad_ring - 1, 11))
    assert st.detect(img) == []


def test_no_tag_gives_nothing():
    rng = np.random.default_rng(5)
    for i in range(10):
        img = cv2.GaussianBlur(rng.integers(0, 255, (720, 1280)).astype(np.uint8), (0, 0), 2 + i % 3)
        assert st.detect(img) == []
        assert st.detect(img, occluded=True, tilted=True) == []
    assert st.detect(np.full((720, 1280), 120, np.uint8)) == []
