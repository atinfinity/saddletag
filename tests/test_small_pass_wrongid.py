"""#132: a read from the second look at a small blob that needed 2 corrected bits returned another ID for 3 of the
100 images of benchmarks/bench_distortion.py (fisheye 180 deg, edge band, side 60 px, seed 31). The second look now
keeps a read with 2 corrected bits only when its pattern/image correlation is at least SMALL_MIN_SCORE2."""
import pathlib
import sys

import cv2
import numpy as np
import pytest

import saddletag as st
from saddletag import render as rd

BENCH = str(pathlib.Path(__file__).resolve().parents[1] / "benchmarks")

WRONG = (21, 91)             # image indices (0-based) whose second look returned another ID before the fix
# (image 82 of the same condition is a first-pass read of another ID with 2 corrected bits; not part of this change)


def _images(wanted, seed=31, mi=8, bi=2, si=0):
    """The SaddleTag images of benchmarks/bench_distortion.py for model mi (8 = fisheye180), band bi (2 = edge),
    side index si (0 = 60 px): same pose, ID and noise draws (the AprilTag and ArUco images are rendered too, so
    that the OpenCV noise generator moves on exactly as in the benchmark)."""
    pytest.importorskip("pupil_apriltags")   # benchmarks/bench.py needs it (bench group, not installed in CI)
    if BENCH not in sys.path:
        sys.path.insert(0, BENCH)
    import bench as B
    import bench_distortion as bd
    import synth_distort as sd
    cv2.setNumThreads(1)
    name, model = bd.models()[mi]
    band, side = list(bd.BANDS)[bi], bd.SIDES[si]
    rng = np.random.default_rng([seed, mi, bi, si])
    cv2.setRNGSeed(seed + 100 * mi + 10 * bi + si)
    bg = rd.background(bd.W, bd.H, np.random.default_rng(seed))
    out = {}
    for i in range(max(wanted) + 1):
        R, t, _, _ = bd.sample_pose(model, band, side, rng)
        sid = int(rng.integers(0, len(st.CODES)))
        aid = int(rng.integers(0, 250))
        for m, mod in (("SaddleTag", st.module_matrix(sid)), ("AprilTag", B.mods(B.AP_DICT, aid)),
                       ("ArUco", B.mods(B.AR_DICT, aid))):
            img, _ = sd.render_distorted(mod, B.SIZE, model, R, t, bg, blur=0.7, noise=2.0)
            if m == "SaddleTag" and i in wanted:
                out[i] = (img, sid)
    return out


@pytest.fixture(scope="module")
def images():
    return _images(set(WRONG))


def test_second_look_gives_no_other_id(images, monkeypatch):
    monkeypatch.setattr(st, "_is_mirror", lambda *a: False)      # see below: SMALL_MIN_SCORE2 alone must do it
    for i in WRONG:
        img, sid = images[i]
        assert {d.id for d in st.detect(img, work_size=640)} <= {sid}


def test_before_the_fix_another_id(images, monkeypatch):
    # both IDs are what the mirrored tag reads as (13 -> 0, 30 -> 18), so the check of #207 drops them as well: off here
    monkeypatch.setattr(st, "SMALL_MIN_SCORE2", 0.0)
    monkeypatch.setattr(st, "_is_mirror", lambda *a: False)
    got = [any(d.id != images[i][1] for d in st.detect(images[i][0], work_size=640)) for i in WRONG]
    assert got == [True, True]


class _D:
    def __init__(self, hamming, score):
        self.hamming, self.score = hamming, score


def test_limit_is_exactly_at_min_score2():
    lim = st.SMALL_MIN_SCORE2
    assert st._second_look_ok(_D(2, lim), lim)
    assert not st._second_look_ok(_D(2, np.nextafter(lim, 0)), lim)
    assert not st._second_look_ok(_D(2, lim - 0.01), lim)
    # 0 and 1 corrected bits are not touched by this limit (the normal MIN_SCORE decides)
    assert st._second_look_ok(_D(0, 0.5), lim)
    assert st._second_look_ok(_D(1, 0.5), lim)
    assert st._second_look_ok(_D(2, None), lim)
