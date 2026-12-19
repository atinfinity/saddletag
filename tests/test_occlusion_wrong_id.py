"""#53: a genuine tag with its middle covered by a uniform gray rectangle used to be reported as ANOTHER id
(IDs 4 and 31 differ in 5 bits, 4 of them in the middle four blocks). The covered blocks read ~0, so their
sign is noise; they are now erasures (cost 1 instead of 2 in the error budget)."""
import cv2
import numpy as np
import pytest

import saddletag as st
from saddletag import render as rd

W, H, F = 1280, 720, 920.0
K = np.array([[F, 0, W / 2 - 0.5], [0, F, H / 2 - 0.5], [0, 0, 1]])


def _middle_covered(seed, sid):
    """A tag at ~0.75 m, tilted, with a gray rectangle (0.4-0.74 of the edge each way) inside the border."""
    rng = np.random.default_rng(seed)
    cv2.setRNGSeed(seed)
    R, t = rd.pose_from(0.75, rng.uniform(0, 50), rng.uniform(0, 360), rng.uniform(0, 360))
    w, h = rng.uniform(0.4, 0.74, 2)
    x0, y0 = rng.uniform(0.13, 0.87 - w), rng.uniform(0.13, 0.87 - h)
    occ = (x0, y0, x0 + w, y0 + h, int(rng.integers(70, 155)))
    bg = np.full((H, W), 120, np.uint8)
    return rd.render(st.module_matrix(sid), 0.1, K, R, t, bg, rng, occ=occ)[0]


# (true id, seed): the commit before this fix returned the other one of 4 / 31 for each of these
@pytest.mark.parametrize("sid,seed", [(4, 3), (4, 5), (31, 8), (31, 24)])
def test_covered_tag_never_returns_another_id(sid, seed):
    dets = st.detect(_middle_covered(seed, sid))
    assert dets, "the covered tag is not detected at all"
    assert all(d.id == sid for d in dets)


def _blocks(word_bits):
    return st._to_word(np.asarray(word_bits, dtype=np.uint8))


def _case():
    """ID 4 seen at rotation 0 with its middle four blocks (5, 6, 9, 10) erased and three of them flipped
    to the value ID 31 has there."""
    a, b = st._rotations(st.CODES[4])[0], st._rotations(st.CODES[31])[0]
    mid = [5, 6, 9, 10]
    diff = [k for k in mid if (a ^ b) >> k & 1]
    assert len(diff) >= 3
    word = a
    for k in diff[:3]:
        word ^= 1 << k
    erased = np.zeros(16, bool)
    erased[mid] = True
    return a, word, erased


def test_decode_erasures_recover_the_true_id():
    a, word, erased = _case()
    assert int(st._LUT_ID[word]) == 31            # the plain table is fooled
    assert st._decode(word, erased) == (4, 0)


def test_decode_without_erasures_is_the_table():
    a, word, _ = _case()
    none = np.zeros(16, bool)
    assert st._decode(word, none) == (int(st._LUT_ID[word]), int(st._LUT_ROT[word]))
    assert st._decode(a, none) == (4, 0)


def test_decode_rejects_too_many_erasures_or_errors():
    a = st._rotations(st.CODES[4])[0]
    e5 = np.zeros(16, bool)
    e5[:5] = True
    assert st._decode(a, e5) == (-1, 0)           # e = 5 >= MIN_DIST
    e2 = np.zeros(16, bool)
    e2[:2] = True
    word = a ^ (1 << 10)                           # t = 1 readable error, e = 2: 2t + e = 4 passes ...
    assert st._decode(word, e2) == (4, 0)
    word = a ^ (1 << 10) ^ (1 << 2) ^ (1 << 3)     # ... t = 3, e = 2: rejected
    assert st._decode(word, e2) == (-1, 0)
    # t = 1, e = 2 passes 2t + e < 5, but 3 differing bits in all exceed MAX_CORR with a readable error: rejected
    word = a ^ (1 << 10) ^ 1 ^ 2
    assert st._decode(word, e2) == (-1, 0)
