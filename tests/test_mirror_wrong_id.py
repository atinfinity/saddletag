"""#207: a tag seen in a mirror (or through its back) must not be returned as another ID. 8 of the 32 codes are, once
mirrored, 2 bits away from another code, so the 2 bit correction used to accept them."""
import cv2
import numpy as np
import pytest

import saddletag as st

NEAR = [0, 3, 13, 15, 17, 18, 20, 30]      # mirrored: another ID at 2 bits
SYMMETRIC = [23, 29]                       # mirrored: the very same pattern (rotated)
NONE = np.zeros((4, 4), bool)


def _img(tid, mirror=False, occ=None):
    """A 100 px tag, turned by 20 deg, on grey."""
    tag = st.draw(tid, 10, quiet=2)
    if occ is not None:
        y, x, h, w, v = occ
        tag[y:y + h, x:x + w] = v
    A = cv2.getRotationMatrix2D((69.5, 69.5), 20, 1.0)
    A[:, 2] += (90, 50)
    img = cv2.warpAffine(tag, A, (320, 240), borderValue=120, flags=cv2.INTER_AREA)
    img = cv2.GaussianBlur(img, (0, 0), 0.7)
    return cv2.flip(img, 1) if mirror else img


def _word(tid, mirror=False):
    m = st.module_matrix(tid)
    if mirror:
        m = m[:, ::-1]
    return int(st._to_word(m[1:-1:2, 1:-1:2]))


def test_mirrored_table_is_the_mirrored_picture():
    for tid in range(len(st.CODES)):
        assert _word(tid) == st.CODES[tid]
        assert _word(tid, mirror=True) in st._MIRRORED[4 * tid:4 * tid + 4]


@pytest.mark.parametrize("kw", [{}, {"far_tags": True}, {"occluded": True}])
def test_mirrored_tag_is_not_another_id(kw):
    for tid in range(len(st.CODES)):
        assert [d.id for d in st.detect(_img(tid), **kw)] == [tid]
        got = [d.id for d in st.detect(_img(tid, mirror=True), **kw)]
        assert got == ([tid] if tid in SYMMETRIC else []), (tid, got)


def test_near_codes_are_the_documented_ones():
    near = [t for t in range(len(st.CODES)) if st._LUT_ID[_word(t, True)] not in (-1, t)]
    assert near == NEAR


def test_tracker_drops_mirrored_tag():
    for tid in NEAR:
        trk = st.Tracker()
        img = _img(tid, mirror=True)
        assert not any(trk.update(img) for _ in range(5))


def test_only_two_bit_readings_are_questioned():
    for tid in range(len(st.CODES)):
        w = int(st._ROTS[tid][0])
        assert not st._is_mirror(w, tid, 0, NONE)
        assert not any(st._is_mirror(w ^ (1 << b), tid, 0, NONE) for b in range(16))


def test_covered_blocks_do_not_count_against_the_decoded_id():
    """Covered blocks have a random sign. If all readable blocks agree with the ID it stays, however well a mirrored
    code fits; the same word read without erasures is dropped."""
    n = 0
    for tid in range(len(st.CODES)):
        for a in range(16):
            for b in range(a):
                w = int(st._ROTS[tid][0]) ^ (1 << a) ^ (1 << b)
                if not st._is_mirror(w, tid, 0, NONE):
                    continue
                n += 1
                er = st._to_bits((1 << a) | (1 << b)).astype(bool)
                assert st._decode(w, er) == (tid, 0)
                assert not st._is_mirror(w, tid, 0, er)
    assert n > 0
