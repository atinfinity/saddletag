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
# Tracker corners vs. full-frame detect corners (px). Measured max over these sequences is 0.04 px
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
            cx, cy = K[0, 2] + K[0, 0] * p[4][0] / p[0], K[1, 2] + K[1, 1] * p[4][1] / p[0]
            if not (-80 < cx < W + 80 and -80 < cy < H + 80):     # centre far outside: nothing to draw
                continue
            R, t = rd.pose_from(*p)
            img = rd.render(st.module_matrix(tid), SIZE, K, R, t, img, rng, noise=1.0)[0]
        out.append(img)
    return out


def _compare(frames):
    """Returns per-frame (missing ids, extra ids, max corner err) of Tracker vs full detect."""
    trk = st.Tracker(redetect_every=0)
    rows = []
    for img in frames:
        a = {d.id: d for d in trk.update(img)}
        b = {d.id: d for d in st.detect(img)}
        err = max((np.abs(a[i].corners - b[i].corners).max() for i in a.keys() & b.keys()), default=0.0)
        rows.append((sorted(b.keys() - a.keys()), sorted(a.keys() - b.keys()), err, sorted(b)))
    return rows


def _assert_same(frames):
    rows = _compare(frames)
    for i, (miss, extra, err, truth) in enumerate(rows):
        assert truth == sorted(IDS), f"frame {i}: bad scene, full detect found {truth}"
        assert not miss and not extra, f"frame {i}: tracker missing {miss}, extra {extra}"
        assert err < CORNER_TOL, f"frame {i}: corner diff {err:.3f}px"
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


def _vanish(mode, n=12, gone=(3, 4, 5, 6)):
    seq = _multi(n)
    for i in gone:
        seq[i][5] = None if mode == "not_drawn" else (0.60, 20, 40, 0, (0.55, 0.0))
    return seq


@pytest.mark.parametrize("mode", ["not_drawn", "off_screen"])
def test_tag_disappears_and_returns_periodic_redetect(mode):
    # With the default periodic full-frame re-detection a returning tag is picked up again, but only
    # at the next periodic full frame, so allow a lag of up to `every` frames after it returns.
    every, back = 4, 7
    frames = _frames(_vanish(mode))
    trk = st.Tracker(redetect_every=every)
    for i, img in enumerate(frames):
        got = {d.id for d in trk.update(img)}
        truth = {d.id for d in st.detect(img)}
        if i < 3:
            assert got == truth == set(IDS)
        elif i < back:
            assert got == truth == {3, 9}, f"frame {i}"       # hidden tag is not reported (no ghost)
        elif i >= back + every:
            assert got == truth == set(IDS), f"frame {i}: {got} vs {truth}"


@pytest.mark.xfail(strict=True, reason="redetect_every=0: after a tag is lost, nothing triggers a full-frame "
                   "detect while the other tags are tracked, so the returning tag is never re-acquired")
@pytest.mark.parametrize("mode", ["not_drawn", "off_screen"])
def test_tag_disappears_and_returns_no_periodic_redetect(mode):
    frames = _frames(_vanish(mode))
    trk = st.Tracker(redetect_every=0)
    got = [{d.id for d in trk.update(img)} for img in frames]
    assert got[-1] == set(IDS)
