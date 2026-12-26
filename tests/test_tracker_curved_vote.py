"""#193: `Tracker.pose` counts the surface fit of a sharp frame in its two-branch vote.

`_vote_step(ev=True)` adds `_VOTE_CURVED` for the branch `rvecs[0]` is tied to. `Detection._poses_ev` says whether the frame
had such a vote. The first frame, a lost ID and the same ID twice keep their rules; a frame without a vote in the last 5
is voted exactly as before.
"""
import pathlib
import sys

import numpy as np
import pytest

import saddletag as st
from saddletag import _vote_step

RA = np.array([0.5, 0.0, 0.0])
RB = np.array([-0.2, 0.0, 0.0])


def _old_vote_step(prev, hist, rvecs, rms):
    """`_vote_step` as it was before #193 (a copy)."""
    ia = 0
    if prev is not None:
        keep = st._rot_angle(rvecs[0], prev[0]) + st._rot_angle(rvecs[1], prev[1])
        swap = st._rot_angle(rvecs[0], prev[1]) + st._rot_angle(rvecs[1], prev[0])
        ia = 0 if keep <= swap else 1
    d = float(np.log(max(rms[ia], 1e-6) / max(rms[1 - ia], 1e-6)))
    hist = (list(hist) + [d])[-st._VOTE_WINDOW:]
    tot = sum(hist)
    if prev is None:
        k = 0
    else:
        k = ia if tot < 0 else (1 - ia if tot > 0 else 0)
    return k, [rvecs[ia], rvecs[1 - ia]], hist


def test_without_evidence_the_vote_step_is_the_old_one():
    rng = np.random.default_rng(193)
    for _ in range(200):
        rv = [rng.normal(0, 0.8, 3) for _ in range(2)]
        rms = list(rng.uniform(0.05, 2.0, 2))
        prev = None if rng.random() < 0.2 else [rng.normal(0, 0.8, 3) for _ in range(2)]
        hist = list(rng.normal(0, 1.0, int(rng.integers(0, 6))))
        a = _vote_step(prev, hist, rv, rms)
        b = _vote_step(prev, hist, rv, rms, ev=False)
        c = _old_vote_step(prev, hist, rv, rms)
        for x in (a, b):
            assert x[0] == c[0] and x[2] == c[2]
            assert all(np.array_equal(p, q) for p, q in zip(x[1], c[1]))


def _run(frames):
    """frames: (a_first, rms_a, rms_b, ev). With ev, the surface fit supports the solution at index 0."""
    prev, hist, out = None, [], []
    for a_first, ra, rb, ev in frames:
        rv = [RA, RB] if a_first else [RB, RA]
        rms = [ra, rb] if a_first else [rb, ra]
        k, prev, hist = _vote_step(prev, hist, rv, rms, ev)
        out.append("A" if np.array_equal(rv[k], RA) else "B")
    return out


def test_votes_outweigh_a_plane_that_prefers_the_other_branch_and_expire_after_5_frames():
    # the plane fits B better by a factor 0.55 in every frame; the surface fit supports A in every frame
    voted = [(True, 1.0, 0.55, True)] * 6
    assert _run(voted) == ["A"] * 6
    # the votes stop: A holds while a vote is still in the window, B comes back when the 5th frame without one is in
    frames = voted[:1] + [(True, 1.0, 0.55, False)] * 5
    assert _run(frames) == ["A", "A", "A", "A", "A", "B"]
    # with no vote at all it is B from the second frame, as before
    assert _run([(True, 1.0, 0.55, False)] * 3) == ["A", "B", "B"]


def test_four_votes_for_A_and_one_for_B_give_A():
    frames = [(True, 1.0, 0.55, True)] * 2 + [(False, 1.0, 0.55, True)] + [(True, 1.0, 0.55, True)] * 2
    assert _run(frames)[-1] == "A"
    frames = [(True, 1.0, 0.55, True)] * 4 + [(False, 0.55, 1.0, True)]
    assert _run(frames)[-1] == "A"


def test_the_vote_is_added_towards_the_branch_of_the_first_solution():
    k, prev, hist = _vote_step([RA, RB], [], [RA, RB], [1.0, 1.0], True)
    assert hist == [-st._VOTE_CURVED]
    k, prev, hist = _vote_step([RA, RB], [], [RB, RA], [1.0, 1.0], True)     # the first solution is branch B now
    assert hist == [st._VOTE_CURVED]


# ---- from detect(): a curved sheet, a static camera -------------------------------------------------------------------

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "benchmarks"))
import eval_camera_still as ec  # noqa: E402
import eval_defocus as ed  # noqa: E402
import eval_paper_curve as pc  # noqa: E402

SIZE = pc.SIZE


def _frames(i, n, seed=777, cid="cyl-0.4@0", size=48, tilt=0):
    sc, ids, phi0, sign = pc.scene_of(seed, size, tilt, i)
    geo = pc.geometry(sc, pc.COND[cid], phi0, sign, st.M)
    mods = ed.modules_of("SaddleTag", ids["SaddleTag"])
    f0 = pc.render_curved(mods, sc, geo["prof"], geo["phi"], geo["light"])
    imgs = [ec.to_u8(f0 + pc.noise_for((pc.H0, pc.W0), size, tilt, i, fr)) for fr in range(n)]
    return imgs, sc["K"], geo["center"], size


def _mine(trk, img, center, size):
    ds = [d for d in trk.update(img) if np.linalg.norm(np.asarray(d.corners, float).mean(0) - center) < 0.3 * size]
    assert len(ds) == 1
    return ds[0]


@pytest.fixture(scope="module")
def streams():
    return {i: _frames(i, 6) for i in (0, 2)}


def _drive(imgs, Km, center, size):
    trk = st.Tracker(K=Km, dist=None, size=SIZE)
    got = []
    for img in imgs:
        d = _mine(trk, img, center, size)
        got.append((trk.pose(d)[0], d.pose(Km, None, SIZE)[0], d))
    return trk, got


@pytest.fixture(params=["bend", "plane"])
def mode(request, monkeypatch):
    """Runs a test with the fitted cylinder (`bend`) and without it (`plane`, `_BEND_RMS` 0: the plane vote of #193 alone).
    Returns the list `(surface pose used, ev)` of the `Tracker`'s `_poses_ev` calls."""
    if request.param == "plane":
        monkeypatch.setattr(st, "_BEND_RMS", 0.0)
    calls = []
    real = st.Detection._poses_ev

    def spy(self, K, dist, size, bent=None, *rest):
        out, ev = real(self, K, dist, size, bent, *rest)
        if bent is not None:                              # `Tracker` passes the list; `pose()` and `poses()` do not
            calls.append((bool(bent), ev))
        return out, ev
    monkeypatch.setattr(st.Detection, "_poses_ev", spy)
    return request.param, calls


def _check_mode(mode, n):
    name, calls = mode
    calls = calls[:n]
    assert len(calls) == n
    if name == "bend":
        assert all(used for used, _ in calls)            # every frame had the surface fitted and used
    else:
        assert all(ev is True and not used for used, ev in calls)


@pytest.mark.parametrize("i", [0, 2])
def test_the_sixth_frame_of_a_curved_sheet_is_the_curved_pose(streams, i, mode):
    imgs, Km, center, size = streams[i]
    _, got = _drive(imgs, Km, center, size)
    r_trk, r_pose, d = got[-1]
    assert np.array_equal(r_trk, r_pose)
    assert d._meas is not None
    _check_mode(mode, 6)


@pytest.mark.parametrize("i", [0, 2])
def test_without_the_curved_vote_main_would_miss(streams, i, monkeypatch):
    imgs, Km, center, size = streams[i]
    monkeypatch.setattr(st, "_VOTE_CURVED", 0.0)
    monkeypatch.setattr(st, "_BEND_RMS", 0.0)      # #231: the fitted surface pose is not voted, it would hide the plane vote's miss
    _, got = _drive(imgs, Km, center, size)
    assert not np.array_equal(got[-1][0], got[-1][1])      # the plane vote alone follows the wrong solution here


def test_the_first_frame_is_the_curved_pose_and_a_lost_tag_starts_again(streams, mode):
    imgs, Km, center, size = streams[0]
    trk = st.Tracker(K=Km, dist=None, size=SIZE)
    d = _mine(trk, imgs[0], center, size)
    assert np.array_equal(trk.pose(d)[0], d.pose(Km, None, SIZE)[0])
    _mine(trk, imgs[1], center, size)
    assert trk.update(np.full_like(imgs[0], 128)) == []
    assert trk._mem == {}
    d = _mine(trk, imgs[2], center, size)
    assert len(trk._mem[d.id][1]) == 1
    assert np.array_equal(trk.pose(d)[0], d.pose(Km, None, SIZE)[0])


def test_one_surface_fit_per_tag_and_frame(streams, monkeypatch):
    imgs, Km, center, size = streams[0]
    n = []
    real = st._curved_fit
    monkeypatch.setattr(st, "_curved_fit", lambda *a, **k: n.append(1) or real(*a, **k))
    trk = st.Tracker(K=Km, dist=None, size=SIZE)
    for img in imgs[:3]:
        n.clear()
        d = _mine(trk, img, center, size)
        trk.pose(d)
        assert len(n) == 1
    monkeypatch.setattr(st, "_PICK_MIN_PTS", 10 ** 6)      # no measured saddles to fit: the surface is never fitted
    n.clear()
    d = _mine(trk, imgs[3], center, size)
    trk.pose(d)
    assert n == []


def test_poses_ev_agrees_with_poses(streams):
    imgs, Km, center, size = streams[0]
    d = _mine(st.Tracker(), imgs[0], center, size)
    out, ev = d._poses_ev(Km, None, SIZE)
    ps = d.poses(Km, None, SIZE)
    assert ev is True
    assert all(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2] for a, b in zip(out, ps))
    d.blur = (5.0, 0.0, 0.0)                                  # blurred: no vote
    assert d._poses_ev(Km, None, SIZE)[1] is False


# ---- the vote flag of `_poses_ev` / `_pick` ----------------------------------------------------------------------------

def test_poses_ev_flag_is_true_for_either_answer_and_false_for_none(monkeypatch):
    from test_pose_curved import _make
    d, Km, _ = _make(777, 48, 0, "cyl-0.4@0", 0)
    monkeypatch.setattr(st.Detection, "_pick", lambda self, *a: None)
    plain = d._poses_ev(Km, None, SIZE)[0]                      # IPPE's order
    for v in (0, 1, None):
        monkeypatch.setattr(st.Detection, "_pick", lambda self, *a, v=v: v)
        out, ev = d._poses_ev(Km, None, SIZE)
        assert ev is (v is not None)
        want = plain[::-1] if v == 1 else plain          # v == 1: the second solution comes first
        assert all(np.array_equal(a[0], b[0]) for a, b in zip(out, want))


def test_a_flat_sharp_tag_gives_no_vote():
    """The residual gate of `_pick` gives None (not 0) when the saddles fit no surface well (noisy points)."""
    from test_pose_curved import _make
    n = 0
    for i in range(12):
        d, Km, _ = _make(777, 96, 0, "none", i, sigma=1.5)
        assert d._meas is not None and len(d._meas[0]) >= st._PICK_MIN_PTS
        sols = d.poses(Km, None, SIZE)
        assert d._pick(Km, None, SIZE, sols) is None
        assert d._poses_ev(Km, None, SIZE)[1] is False
        n += 1
    assert n == 12
