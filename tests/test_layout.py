"""#228: Layout and Layout.pose, one pose from several tags of known placement (synthetic; a few seconds)."""
import cv2
import numpy as np
import pytest

import saddletag as st

K = np.array([[600.0, 0, 319.5], [0, 600.0, 239.5], [0, 0, 1]])
SIZE, GAP = 0.04, 0.01


def rodr(v):
    return cv2.Rodrigues(np.asarray(v, float).reshape(3, 1))[0]


def fake(tid, Rc, tc, dist=None, noise=0.03, rng=None):
    """A hand-built Detection of tag `tid` seen with tag-to-camera pose (Rc, tc): saddles projected, plus noise."""
    d = st.Detection()
    d.id = tid
    d.obj_modules = st._SADDLES[tid].copy()
    obj = st.object_points(tid, SIZE)
    p = cv2.projectPoints(obj, cv2.Rodrigues(Rc)[0], np.asarray(tc, float), K, dist)[0].reshape(-1, 2)
    d.saddles = p + (rng or np.random.default_rng(0)).normal(0, noise, p.shape)
    src = np.float32([[0, 0], [st.M, 0], [st.M, st.M], [0, st.M]])
    corners = cv2.projectPoints(np.c_[(src - st.M / 2) * (SIZE / st.M), np.zeros(4)], cv2.Rodrigues(Rc)[0],
                                np.asarray(tc, float), K, dist)[0].reshape(-1, 2)
    d.corners = corners
    d.H = cv2.getPerspectiveTransform(src, corners.astype(np.float32)).astype(np.float64)
    d.hamming, d.blur, d.score = 0, None, 1.0
    return d


def board_scene(lay, ids, R0, t0, dist=None, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in ids:
        Rb, tb, _ = lay._tags[i]
        out.append(fake(i, R0 @ Rb, R0 @ tb + t0, dist, rng=rng))
    return out


def err(p, R0, t0):
    return (np.degrees(np.linalg.norm(cv2.Rodrigues(rodr(p.rvec) @ R0.T)[0])),
            np.linalg.norm(p.tvec.ravel() - t0) / np.linalg.norm(t0) * 100)


R0 = rodr([0.5, -0.3, 0.2])
T0 = np.array([0.02, -0.01, 0.5])


# ---------------------------------------------------------------- values
def test_layout_rejects_bad_values():
    ok = (None, (0, 0, 0), 0.04)
    for bad in ({}, [], None, {32: ok}, {-1: ok}, {1.5: ok}, {"a": ok}, {True: ok}, {1: (None, (0, 0), 0.04)},
                {1: (None, (0, 0, 0), 0)}, {1: (None, (0, 0, 0), -1.0)}, {1: (None, (0, 0, 0), np.nan)},
                {1: (None, (0, 0, 0), np.inf)}, {1: (None, (0, 0, np.nan), 0.04)}, {1: ((0, 0), (0, 0, 0), 0.04)},
                {1: (None, (0, 0, 0))}, {1: 5}):
        with pytest.raises(ValueError):
            st.Layout(bad)
    lay = st.Layout({3: ([0, 0, 0.5], np.array([[1.0], [2.0], [3.0]]), 0.04), np.int64(7): (None, (0.05, 0, 0), 0.04)})
    assert lay.ids == (3, 7)
    R, t, size = lay._tags[3]
    assert np.allclose(R, rodr([0, 0, 0.5])) and np.allclose(t, [1, 2, 3]) and size == 0.04
    with pytest.raises(KeyError):
        lay._tags[4]


def test_grid_rejects_bad_values():
    for bad in (dict(ids=[[1, 1]], size=0.04, gap=0.01), dict(ids=[[1, 2], [2, 3]], size=0.04, gap=0.01),
                dict(ids=[], size=0.04, gap=0.01), dict(ids=[[None]], size=0.04, gap=0.01),
                dict(ids=[[1]], size=0, gap=0.01), dict(ids=[[1]], size=0.04, gap=-0.01),
                dict(ids=[[1]], size=0.04, gap=np.nan), dict(ids=[[40]], size=0.04, gap=0.01)):
        with pytest.raises(ValueError):
            st.Layout.grid(**bad)


def test_grid_coordinates():
    lay = st.Layout.grid([[0, 1, 2], [3, None, 5]], size=0.04, gap=0.01)
    assert lay.ids == (0, 1, 2, 3, 5)
    want = {0: (-0.05, -0.025), 1: (0, -0.025), 2: (0.05, -0.025), 3: (-0.05, 0.025), 5: (0.05, 0.025)}
    for i, (x, y) in want.items():
        R, t, size = lay._tags[i]
        assert np.allclose(t, [x, y, 0]) and np.allclose(R, np.eye(3)) and size == 0.04


def test_layout_does_not_alias_its_input():
    rv = np.array([0.0, 0.0, 0.3])
    tags = {1: (rv, np.zeros(3), 0.04)}
    lay = st.Layout(tags)
    rv[2] = 1.0
    tags[2] = (None, np.zeros(3), 0.04)
    assert lay.ids == (1,) and np.allclose(lay._tags[1][0], rodr([0, 0, 0.3]))


# ---------------------------------------------------------------- pose
def test_four_tag_board_is_close_to_truth():
    lay = st.Layout.grid([[0, 1], [2, 3]], SIZE, GAP)
    p = lay.pose(board_scene(lay, [0, 1, 2, 3], R0, T0), K)
    assert p.ids == (0, 1, 2, 3) and p.rejected == ()
    rot, pos = err(p, R0, T0)
    assert rot < 0.5 and pos < 0.5
    assert p.rvec.shape == (3, 1) and p.tvec.shape == (3, 1)
    assert 0.98 < p.scale < 1.02 and p.rms < 0.2


def test_rendered_board():
    """Real detections of a rendered image, not hand-built ones."""
    lay = st.Layout.grid([[0, 1, 2], [3, 4, 5]], SIZE, GAP)
    img = np.full((480, 640), 200, np.uint8)
    Rr, tr = rodr([0.4, 0.2, 0.1]), np.array([0.01, 0.0, 0.45])
    for i in lay.ids:
        Rb, tb, _ = lay._tags[i]
        Rc, tc = Rr @ Rb, Rr @ tb + tr
        tag = st.draw(i, 16, 1)
        n = tag.shape[0]
        u = SIZE / st.M / 16
        A = np.array([[u, 0, (0.5 / 16 - 1 - st.M / 2) * SIZE / st.M], [0, u, (0.5 / 16 - 1 - st.M / 2) * SIZE / st.M], [0, 0, 1]])
        G = K @ np.c_[Rc[:, 0], Rc[:, 1], tc] @ A
        w = cv2.warpPerspective(cv2.GaussianBlur(tag, (0, 0), 3.0), G, (640, 480), flags=cv2.INTER_AREA, borderValue=-1)
        m = cv2.warpPerspective(np.ones((n, n), np.uint8), G, (640, 480), flags=cv2.INTER_NEAREST)
        img[m > 0] = w[m > 0]
    dets = st.detect(img)
    assert len([d for d in dets if d.id in lay.ids]) >= 5
    p = lay.pose(dets, K)
    rot, pos = err(p, Rr, tr)
    assert len(p.ids) >= 5 and rot < 1.0 and pos < 1.0


def test_single_tag_is_detection_pose_moved():
    lay = st.Layout({4: (np.array([0.1, 0.2, 0.3]), (0.03, -0.02, 0.01), SIZE)})
    Rb, tb, _ = lay._tags[4]
    d = fake(4, R0 @ Rb, R0 @ tb + T0)
    p = lay.pose([d], K)
    r, t = d.pose(K, None, SIZE)
    Rc = rodr(r) @ Rb.T
    assert np.allclose(rodr(p.rvec), Rc, atol=1e-9) and np.allclose(p.tvec.ravel(), t.ravel() - Rc @ tb, atol=1e-9)
    assert p.ids == (4,) and p.rejected == () and p.scale == 1.0 and p.rms < 0.2
    rot, pos = err(p, R0, T0)
    assert rot < 2 and pos < 2


def test_no_usable_tag_gives_none():
    lay = st.Layout.grid([[0, 1]], SIZE, GAP)
    other = fake(9, R0, T0)
    assert lay.pose([], K) is None
    assert lay.pose([other], K) is None


def test_ids_outside_the_layout_change_nothing():
    lay = st.Layout.grid([[0, 1], [2, 3]], SIZE, GAP)
    dets = board_scene(lay, [0, 1, 2, 3], R0, T0)
    extra = fake(9, rodr([0.1, 0.0, 0.0]), np.array([0.2, 0.1, 0.5]))
    a, b = lay.pose(dets, K), lay.pose(dets + [extra], K)
    assert np.array_equal(a.rvec, b.rvec) and np.array_equal(a.tvec, b.tvec) and a.ids == b.ids and a.rms == b.rms
    one = st.Layout.grid([[0]], SIZE, GAP)
    a, b = one.pose(dets[:1], K), one.pose(dets[:1] + [extra], K)
    assert np.array_equal(a.rvec, b.rvec) and np.array_equal(a.tvec, b.tvec)
    assert one.pose([extra], K) is None


def test_same_id_twice_is_not_used():
    lay = st.Layout.grid([[0, 1], [2, 3]], SIZE, GAP)
    dets = board_scene(lay, [0, 1, 2, 3], R0, T0)
    p = lay.pose(dets + [fake(2, R0, T0 + [0.1, 0, 0])], K)
    assert p.rejected == (2,) and p.ids == (0, 1, 3)
    rot, pos = err(p, R0, T0)
    assert rot < 1.0 and pos < 1.0
    assert lay.pose([dets[0], dets[0]], K) is None          # the only tag seen is twice in the list


def test_a_tag_moved_by_one_pitch_is_rejected():
    lay = st.Layout.grid([[0, 1, 2], [3, 4, 5]], SIZE, GAP)
    dets = board_scene(lay, [0, 1, 2, 3, 4, 5], R0, T0)
    wrong = st.Layout({i: (None, lay._tags[i][1] + ([SIZE + GAP, 0, 0] if i == 4 else 0), SIZE) for i in lay.ids})
    p = wrong.pose(dets, K)
    assert 4 in p.rejected and 4 not in p.ids and len(p.ids) == 5
    rot, _ = err(p, R0, T0)
    assert rot < 1.0


def test_two_tags_that_disagree_give_the_larger_one():
    lay = st.Layout.grid([[0, 1]], SIZE, GAP)
    near = fake(0, R0, T0)
    far = fake(1, R0, T0 + [0.0, 0.0, 0.3])               # farther away (smaller), and nowhere near the layout
    p = lay.pose([far, near], K)
    assert p.ids == (0,) and p.rejected == (1,) and p.scale == 1.0


def test_roof_layout_and_dist():
    tags = {}
    for f, sg in enumerate((-1, 1)):
        rv = np.array([0, sg * np.pi / 4, 0.0])
        for j in range(2):
            tags[2 * f + j] = (rv, rodr(rv) @ [sg * 0.025, (j - 0.5) * 0.05, 0], SIZE)
    lay = st.Layout(tags)
    p = lay.pose(board_scene(lay, [0, 1, 2, 3], R0, T0), K)
    rot, pos = err(p, R0, T0)
    assert p.ids == (0, 1, 2, 3) and rot < 0.5 and pos < 0.5
    dist = np.array([-0.2, 0.05, 0.001, -0.001, 0.0])
    flat = st.Layout.grid([[0, 1, 2], [3, 4, 5]], SIZE, GAP)
    p = flat.pose(board_scene(flat, list(range(6)), R0, T0, dist=dist), K, dist)
    rot, pos = err(p, R0, T0)
    assert len(p.ids) == 6 and rot < 0.5 and pos < 0.5
    assert flat.pose(board_scene(flat, [0, 1], R0, T0, dist=dist), K, dist.reshape(1, 5)) is not None


def test_scale_absorbs_a_wrong_size_not_a_wrong_gap():
    lay = st.Layout.grid([[0, 1], [2, 3]], SIZE, GAP)
    dets = board_scene(lay, [0, 1, 2, 3], R0, T0)
    big = st.Layout.grid([[0, 1], [2, 3]], SIZE * 1.02, GAP - 0.02 * SIZE)       # same centres, bigger tags
    p = big.pose(dets, K)
    assert abs(p.scale - 1 / 1.02) < 0.005
    assert err(p, R0, T0)[0] < 0.5 and err(p, R0, T0)[1] < 0.5
    wide = st.Layout.grid([[0, 1], [2, 3]], SIZE, GAP * 1.2)
    p = wide.pose(dets, K)
    assert err(p, R0, T0)[0] < 0.5 and err(p, R0, T0)[1] > 0.5


def test_inputs_are_not_changed():
    lay = st.Layout.grid([[0, 1], [2, 3]], SIZE, GAP)
    dets = board_scene(lay, [0, 1, 2, 3], R0, T0) + [fake(2, R0, T0)]
    before = [(d.id, d.saddles.copy(), d.H.copy(), d.obj_modules.copy()) for d in dets]
    ids = [id(d) for d in dets]
    Kc = K.copy()
    lay.pose(dets, Kc)
    assert [id(d) for d in dets] == ids and np.array_equal(K, Kc)
    for d, (i, s, H, o) in zip(dets, before):
        assert d.id == i and np.array_equal(d.saddles, s) and np.array_equal(d.H, H) and np.array_equal(d.obj_modules, o)


def test_bad_K():
    lay = st.Layout.grid([[0]], SIZE, GAP)
    for bad in (np.eye(2), np.full((3, 3), np.nan), np.zeros((3, 3))):
        with pytest.raises(ValueError):
            lay.pose([fake(0, R0, T0)], bad)


def test_layoutpose_repr():
    lay = st.Layout.grid([[0, 1]], SIZE, GAP)
    p = lay.pose(board_scene(lay, [0, 1], R0, T0), K)
    assert "LayoutPose" in repr(p)


@pytest.mark.filterwarnings("error")
def test_a_tag_that_would_be_behind_the_camera_does_not_spoil_the_fit():
    """The layout puts tag 1 at z = -0.6, behind the camera for the true pose: its detection is a misread."""
    tags = {0: (None, (-0.05, 0, 0), SIZE), 1: (None, (0.0, 0.0, -0.6), SIZE), 2: (None, (0.05, 0, 0), SIZE)}
    lay = st.Layout(tags)
    good = st.Layout({i: tags[i] for i in (0, 2)})
    dets = board_scene(good, [0, 2], R0, T0) + [fake(1, rodr([0.2, 0.1, 0.0]), np.array([0.03, 0.02, 0.5]))]
    p = lay.pose(dets, K)
    assert p.ids == (0, 2) and p.rejected == (1,)
    assert err(p, R0, T0)[0] < 1.0 and err(p, R0, T0)[1] < 1.0


@pytest.mark.filterwarnings("error")      # no division by zero or non-finite value for a point at or behind z = 0
def test_wrong_placements_anywhere_are_rejected():
    """One tag of a 6-tag grid is placed at a random position and direction (also behind the camera)."""
    rng = np.random.default_rng(12)
    flat = st.Layout.grid([[0, 1, 2], [3, 4, 5]], SIZE, GAP)
    bad = 0
    for k in range(60):
        dets = board_scene(flat, list(range(6)), R0, T0, seed=k)
        j = int(rng.integers(6))
        tags = {i: (None, flat._tags[i][1], SIZE) for i in flat.ids}
        tags[j] = (rng.normal(0, 1.5, 3), rng.uniform(-0.8, 0.8, 3), SIZE)
        p = st.Layout(tags).pose(dets, K)
        rot, pos = err(p, R0, T0)
        bad += not (rot < 1.0 and pos < 1.0 and j in p.rejected)
    assert bad == 0


def test_tvec_and_rvec_are_copied():
    for shape in ((3,), (3, 1)):
        tv = np.array([0.05, 0.0, 0.0]).reshape(shape)
        rv = np.array([0.0, 0.0, 0.3]).reshape(shape)
        lay = st.Layout({1: (rv, tv, SIZE)})
        want = lay._tags[1][1].copy()
        tv[:] = 9.0
        rv[:] = 9.0
        assert np.array_equal(lay._tags[1][1], want) and np.allclose(lay._tags[1][0], rodr([0, 0, 0.3]))


def test_dets_may_be_a_generator():
    lay = st.Layout.grid([[0, 1], [2, 3]], SIZE, GAP)
    dets = board_scene(lay, [0, 1, 2, 3], R0, T0)
    assert lay.pose((d for d in dets), K).ids == (0, 1, 2, 3)


def test_bool_is_not_a_number_in_grid():
    for bad in (dict(ids=[[1, True]], size=0.04, gap=0.01), dict(ids=[[1]], size=0.04, gap=True),
                dict(ids=[[1]], size=True, gap=0.01)):
        with pytest.raises(ValueError):
            st.Layout.grid(**bad)


def test_one_big_wrong_tag_does_not_outweigh_three_small_right_ones():
    # tag 9 is seen much closer (bigger) than the other three, and its given place is wrong
    t0 = np.array([0.0, 0.0, 1.1])
    seen = {1: (None, (-0.05, 0.0, 0.0), SIZE), 2: (None, (0.0, 0.05, 0.0), SIZE), 3: (None, (0.05, 0.0, 0.0), SIZE),
            9: (None, (0.0, -0.03, -0.75), SIZE)}
    for k in range(20):
        rng = np.random.default_rng(k)
        R = rodr([0.35, -0.25, 0.2 * k])
        dets = board_scene(st.Layout(seen), [1, 2, 3], R, t0, seed=k)
        dets.append(fake(9, rodr([0.2, 0.1, 0.0]), np.array([0.03, -0.02, 0.33]), rng=rng))
        wrong = dict(seen)
        wrong[9] = (rng.normal(0, 1.0, 3), rng.uniform(-0.2, 0.2, 3), SIZE)
        p = st.Layout(wrong).pose(dets, K)
        assert p.ids == (1, 2, 3) and p.rejected == (9,), (k, p.ids, p.rejected)
        assert err(p, R, t0)[0] < 5.0
