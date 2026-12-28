"""A strongly blurred tag is not read as a straight (motion) blur (#248), a real straight blur still is (also on a dark narrow
surround, where it reads low: #253), and a tag whose gate does not take a straight blur does not go through the re-judging. Fixed synthetic scenes of benchmarks/eval_dark_edge.py."""
import pathlib
import sys

import numpy as np
import pytest

import saddletag as st

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "benchmarks"))
import eval_dark_edge as ev  # noqa: E402

SEED = 777


def _cond(margin, px, blur, bg, line=0):
    return ev.Cond(ev._name(margin, px, blur, bg, line), float(margin), px, blur, str(bg), line, 0, ())


WHITE = _cond(3, 50, 3.0, 255)        # 640x480, white surround, blur 3.0 px: read as a straight blur from the first pose before #248
LINE = _cond(3, 50, 0.8, 110, 8)      # a real straight blur: 8 px
PLAIN = _cond(1, 50, 1.5, 110)        # a blurred tag whose gate does not take a straight blur
SHARP = _cond(1, 50, 0.6, 110)
SHORT = _cond(3, 50, 0.8, 255, 4)     # a short straight blur (4 px) on a wide white surround: its isotropic estimate is about 1.18 px (#262)
SHORT_FINE = _cond(3, 50, 0.5, 255, 4)  # the same with a finer base blur: the estimate is lower still


def _read(c, i):
    tid, R, t, img = ev.scene(c, SEED, i)
    ds = [d for d in st.detect(img) if d.id == tid]
    assert len(ds) == 1
    z, rot = ev.depth_rot(ds[0], R, t)
    return ds[0], z, rot, ev.corner_err(ds[0].corners, ev.truth_corners(R, t))


@pytest.mark.parametrize("i", [3, 7, 24, 56])      # main (b2eaa74) read these as a line and was 4.8 to 9 deg off
def test_plain_blur_is_not_read_as_a_straight_blur(i):
    d, z, rot, cerr = _read(WHITE, i)
    assert d.fit is not None and d.blur[1] == 0.0, d.blur
    assert rot < 1.0 and abs(z) < 1.0 and cerr < 0.5, (rot, z, cerr)
    assert d._gate_line, "the gate at the first pose took a line here: the re-judging is what this scene is for"


@pytest.mark.parametrize("i", [3, 7])      # frame check failed (`_weak`): main kept these only because the gate read a line
def test_weak_tag_the_gate_read_as_a_line_is_still_detected(i):
    d, z, rot, cerr = _read(WHITE, i)
    assert d._weak and d._gate_line
    assert d.fit is not None and d.fit > 0.95 and d.blur[1] == 0.0, (d.fit, d.blur)
    assert rot < 1.0, rot


@pytest.mark.parametrize("i", [1, 5, 25])
def test_real_straight_blur_stays_a_line(i):
    """Still a line, and a good one. The kind and the fit are the same as before #248; the corners are not (since #253 a straight
    reading is aligned with `align_dark`, so they may move: K3 of `eval_pose_cov.py` allows 1.0 px). One tree cannot show that
    here; the benchmarks compare with the other tree."""
    d, z, rot, cerr = _read(LINE, i)
    assert d.blur[1] > 0.5, d.blur
    assert rot < 2.0 and cerr < 0.5, (rot, cerr)
    assert d._gate_line


class _Probe:
    """Records, per `_dense` call, the results of its `motion_search` calls (None = no line)."""

    def __init__(self, monkeypatch):
        self.dense = []
        dense, ms = st._dense, st._Model.motion_search

        def _dense(*a, **k):
            self.dense.append([])
            return dense(*a, **k)

        def _ms(model, *a, **k):
            r = ms(model, *a, **k)
            self.dense[-1].append(r is not None)
            return r

        monkeypatch.setattr(st, "_dense", _dense)
        monkeypatch.setattr(st._Model, "motion_search", _ms)


@pytest.mark.parametrize("c, i", [(PLAIN, 0), (PLAIN, 1), (SHARP, 0), (_cond(3, 50, 1.0, 255), 2)])
def test_no_gate_line_means_no_second_look(monkeypatch, c, i):
    probe = _Probe(monkeypatch)
    img = ev.scene(c, SEED, i)[3]
    st.detect(img)
    assert probe.dense, "no dense refinement ran: the scene does not test the gate"
    for calls in probe.dense:
        assert len(calls) <= 1, calls          # the gate's search only
        if calls:
            assert calls == [False], calls     # a line would have been taken by the gate: not this scene


def test_a_gate_line_is_judged_once_more(monkeypatch):
    probe = _Probe(monkeypatch)
    _, _, _, img = ev.scene(WHITE, SEED, 3)
    st.detect(img)
    assert probe.dense and probe.dense[0][0] is True, probe.dense       # the gate took a line ...
    assert len(probe.dense[0]) == 2 and probe.dense[0][1] is False      # ... and the aligned pose does not


def test_a_clear_line_is_not_judged_again(monkeypatch):
    """A line that fits very well on a tag it does not wash out skips the isotropic reading; with the shortcut off, the
    second judgement keeps the same reading, bit for bit."""
    c = _cond(3, 80, 1.5, 255, 8)
    probe = _Probe(monkeypatch)
    d = _read(c, 0)[0]
    assert probe.dense[0] == [True], probe.dense
    assert d.blur[1] > 0.5, d.blur
    monkeypatch.setattr(st, "LINE_CLEAR_FIT", 2.0)
    probe.dense.clear()
    e = _read(c, 0)[0]
    assert probe.dense[0] == [True, True], probe.dense
    assert np.array_equal(d.corners, e.corners) and (d.blur, d.fit, d.score) == (e.blur, e.fit, e.score)


@pytest.mark.parametrize("c, i", [(WHITE, 3), (WHITE, 7), (LINE, 1), (LINE, 5)])
def test_asking_only_whether_there_is_a_line_gives_the_same_answer(monkeypatch, c, i):
    """`motion_search(exists=True)` stops early but says "line" or "no line" as the full search does."""
    real, seen = st._Model.motion_search, []

    def both(model, *a, exists=False):
        if exists:
            quick = real(model, *a, exists=True)
            seen.append((quick is None, real(model, *a) is None))
            return quick
        return real(model, *a)
    monkeypatch.setattr(st._Model, "motion_search", both)
    monkeypatch.setattr(st, "LINE_CLEAR_FIT", 2.0)
    st.detect(ev.scene(c, SEED, i)[3])
    assert seen and all(q == f for q, f in seen), seen


NARROW_DARK = [(_cond(1, 50, 0.8, 110, 6), 1), (_cond(1, 50, 0.8, 110, 6), 3), (_cond(1, 50, 0.8, 110, 6), 11),
               (_cond(1, 50, 0.8, 0, 6), 5), (_cond(1, 50, 0.8, 0, 6), 12), (_cond(1, 50, 0.8, 110, 4), 0)]


@pytest.mark.parametrize("c, i", NARROW_DARK)      # before #253 these were read as a plain blur (the dark surround makes it read low)
def test_a_straight_blur_on_a_dark_narrow_surround_is_read_as_a_line(c, i):
    d, z, rot, cerr = _read(c, i)
    assert d.blur[1] > 3.0, d.blur
    assert d._gate_line
    assert d._pre is not None, "a dark surround: the last alignment is align_dark's"
    # L6 / 11 is the least accurate of them: 1.40 deg on arm64, 1.63 on x86-64 (rounding), 3.10 before #253
    limit = 2.2 if (c.line, i) == (6, 11) else 1.5
    assert rot < limit and abs(z) < 0.5 and cerr < 0.25, (rot, z, cerr)


def test_a_straight_blur_on_a_white_surround_is_looked_for_from_the_old_limit(monkeypatch):
    """The lower limit is for a dark surround only: on white the blur does not read low, and the search costs time."""
    probe = _Probe(monkeypatch)
    img = ev.scene(_cond(3, 50, 1.0, 255), SEED, 2)[3]
    st.detect(img)
    assert probe.dense and all(not calls for calls in probe.dense), probe.dense


def test_a_dark_plain_blur_below_the_old_limit_is_looked_at_and_stays_plain(monkeypatch):
    probe = _Probe(monkeypatch)
    d, z, rot, cerr = _read(_cond(1, 50, 1.5, 110), 0)
    assert d.fit is not None and d.blur[1] == 0.0, d.blur
    assert probe.dense and probe.dense[0] == [False], probe.dense      # the search ran, and found no line


def test_the_plain_alignment_a_curved_sheet_asks_for_keeps_the_line(monkeypatch):
    """`_plain_H` aligns with the line of a straight reading (the last round was `align_dark`'s on its model)."""
    seen = []
    align = st._Model.align

    def spy(self, sigma):
        seen.append(self.L)
        return align(self, sigma)
    tid, R, t, img = ev.scene(NARROW_DARK[0][0], SEED, 1)
    d = [d for d in st.detect(img) if d.id == tid][0]
    assert d.blur[1] > 0 and d._pre is not None
    monkeypatch.setattr(st._Model, "align", spy)
    assert st._plain_H(img, d) is not None
    assert seen and seen[-1] > 0, seen


def test_the_trial_isotropic_reading_stays_plain(monkeypatch):
    """When the gate takes a line, the isotropic reading made to re-judge the kind is aligned with `align`, never `align_dark`
    (it only records that the dark alignment is wanted): the only `align_dark` call with a line on the model is the line's. A tag
    that entered the search only by the lower limit (#253) also makes the plain reading of old, whose `align_dark` has no line."""
    seen = []
    align_dark = st._Model.align_dark

    def spy(self, sigma):
        seen.append(self.L)
        return align_dark(self, sigma)
    monkeypatch.setattr(st._Model, "align_dark", spy)
    for c, i in ((NARROW_DARK[0][0], 1), (LINE, 1)):
        seen.clear()
        d, z, rot, cerr = _read(c, i)
        assert d.blur[1] > 0.5, d.blur
        assert seen[0] > 0 and sum(v > 0 for v in seen) == 1 and len(seen) <= 2, seen


def test_a_straight_blur_on_a_white_surround_with_the_gate_shut_leaves_no_dark_mark():
    """`align_dark` is `align` where the gate (`dark_on`) is shut: the reading keeps no `_pre`. This scene is one of those; a
    white surround does not shut the gate for every straight reading (next test)."""
    d, z, rot, cerr = _read(_cond(3, 50, 0.8, 255, 8), 0)
    assert d.blur[1] > 0.5 and d._pre is None


def test_a_straight_blur_on_a_white_surround_can_still_be_aligned_with_align_dark():
    """#253 aligns a straight reading with `align_dark` too, and the gate is judged on the model with its line: the smear of the
    line can make a side of the quiet zone read dark even on white. Tuning seed 778, 50 px, blur 0.6, line 8 px: the corners move
    (0.31 px) and the depth error falls from -1.13% to -0.27%. This pins what limitations.md says (15 of 287 straight readings
    on white moved in the tuning images, at most 0.56 px); it is not a promise that white is unchanged."""
    c = _cond(1, 50, 0.6, 255, 8)
    tid, R, t, img = ev.scene(c, 778, 1)
    ds = [d for d in st.detect(img) if d.id == tid]
    assert len(ds) == 1
    d = ds[0]
    assert d.blur[1] > 0.5 and d._pre is not None
    assert abs(ev.depth_rot(d, R, t)[0]) < 0.5


def test_an_isotropic_reading_on_a_dark_surround_keeps_align_dark():
    """The gate took a line here, the aligned pose does not: the isotropic reading is then aligned with `align_dark`."""
    d, z, rot, cerr = _read(_cond(1, 50, 3.0, 110), 0)
    assert d._gate_line and d.blur[1] == 0.0, (d._gate_line, d.blur)
    assert d._pre is not None


@pytest.mark.parametrize("gate_line, kept", [(True, True), (False, False), (None, False)])
def test_strong_motion_asks_the_gate_not_only_the_blur(monkeypatch, gate_line, kept):
    """`_strong_motion` keeps a tag whose blur ended isotropic when the first gate took a line; a Detection without
    `_gate_line` (made by hand) works too."""
    class D:
        fit, blur = 0.99, (3.0, 0.0, 0.0)
    d = D()
    if gate_line is not None:
        d._gate_line = gate_line
    img = np.zeros((200, 200), np.uint8)
    binary = np.zeros((200, 200), np.uint8)
    binary[50:150, 50:150] = 255
    quad = np.array([[50, 50], [150, 50], [150, 150], [50, 150]], np.float32)
    monkeypatch.setattr(st, "_blur_quad", lambda *a: quad)
    monkeypatch.setattr(st, "detect", lambda gray, **kw: [d])
    assert (len(st._strong_motion(img, binary, img, 200, 1.0, 14, 1.0, 1.0)) == 1) is kept


def test_motion_from_limits():
    assert st.MOTION_FROM == 1.2 and st.MOTION_FROM_DARK == 0.8


@pytest.mark.parametrize("cnd,i", [(SHORT, 1), (SHORT, 2), (SHORT, 4), (SHORT, 6), (SHORT_FINE, 1), (SHORT_FINE, 3), (SHORT_FINE, 4)])
def test_a_short_straight_blur_on_a_white_surround_is_read_as_a_line(cnd, i):
    """#262: a line of 4 px reads as a plain blur of 1.1 to 1.25 px (less with a finer base blur), mostly just under the old limit
    of 1.2 for a surround that is not dark, so it was never looked at. Main read these as a plain blur, 0.4 to 0.7 deg and
    0.05 to 0.13 px off; the line reading is 0.05 to 0.13 deg and 0.02 to 0.05 px off."""
    d, z, rot, cerr = _read(cnd, i)
    assert d.blur[1] > 0.5, d.blur
    assert rot < 0.3 and cerr < 0.06, (rot, cerr)


def test_a_useless_line_reading_from_the_lower_limit_is_read_again_as_isotropic():
    """#253: seed 777, scene 2401 (55 px, tilt 40, blur 1.5, dark surround) enters the line search only through
    `MOTION_FROM_DARK`; the line reading is no use, so it is read as isotropic as on main, not left as a saddle point."""
    import cv2
    import eval_pose_cov as pc
    cv2.setRNGSeed((777 * 100003 + 2401) % 2147483647)
    img, tid, R0, t0, row = pc.single_scene(777, 2401, "single")
    ds = [d for d in st.detect(img) if d.id == tid]
    assert len(ds) == 1
    d = ds[0]
    assert d.blur is not None and d.blur[1] == 0.0 and d.blur[0] > 0, d.blur
    assert d._gate_line is False
    assert abs(d.fit - 0.909) < 0.01, d.fit


@pytest.mark.parametrize("what,seed,i,line", [("tgt", 778, 2686, False), ("tgt", 9920021, 915, False), ("tgt", 9940003, 152, False),
                                              ("tgt", 246801, 3018, False)])
def test_a_tag_that_entered_the_line_search_only_by_the_lower_limit_is_not_lost(what, seed, i, line):
    """#253: these small tags (hamming 1) on a dark surround (blur 1.5) read as a line of about 3 px with a score of 0.82 to 0.825,
    under `MIN_SCORE[1]` (0.83), and the plain reading scores higher (0.85 to 0.88); taking the line lost the detection (checked
    without the rule: none of the four is found; the fit of the line is higher in one scene, 0.887 against 0.883, but its score is not).
    The plain reading is kept, so they are found as before. The seeds are tuning seeds (9940003 is #256's)."""
    import cv2
    import eval_pose_cov as pc
    cv2.setRNGSeed((seed * 100003 + i) % 2147483647)
    img, tid, R0, t0, row = pc.single_scene(seed, i, what)
    ds = [d for d in st.detect(img) if d.id == tid]
    assert len(ds) == 1
    assert ds[0]._gate_line is False and (ds[0].blur is None or ds[0].blur[1] == 0.0)


def _scene_dets(what, seed, i):
    import cv2
    import eval_pose_cov as pc
    cv2.setRNGSeed((seed * 100003 + i) % 2147483647)
    if what in ("layout", "layoutbg"):
        with pc._layout_axes(what == "layoutbg"):
            img = pc.L.scene(seed, i)[0]
        return None, st.detect(img)
    img, tid, R0, t0, row = pc.single_scene(seed, i, what)
    return tid, st.detect(img)


@pytest.mark.parametrize("what,seed,i,tid,want", [
    ("single", 777, 2973, 8, (0.7, 0.9701)),
    ("occ", 9920003, 561, 21, (0.665, None)),
    ("layout", 9920021, 196, 18, None),
    ("layoutbg", 9920003, 200, 16, None),
])
def test_a_dark_only_search_that_returns_isotropic_is_read_as_on_main(what, seed, i, tid, want):
    """#253 (design6): the retry judgement returned the isotropic reading with `_gate_line` still set, so the weak branch of
    `detect` kept a candidate that main drops. The four scenes must read as on main: no `_gate_line`, not weak, the plain
    isotropic reading (or, where main found nothing, no detection of that tag)."""
    t, dets = _scene_dets(what, seed, i)
    mine = [d for d in dets if d.id == (t if t is not None else tid)]
    assert all(not getattr(d, "_gate_line", False) for d in dets)
    if want is None:
        assert mine == []
        return
    assert len(mine) == 1
    d = mine[0]
    assert not d._weak and d.blur is not None and d.blur[1] == 0.0 and abs(d.blur[0] - want[0]) < 1e-3
    if want[1] is not None:
        assert abs(d.fit - want[1]) < 1e-3


def test_a_dark_only_search_whose_plain_reading_fails_is_not_replaced_by_the_trial_reading(monkeypatch):
    """#253 (design6): `iso = full if (full.ok or new_in) else iso`. For a tag that entered the line search only through
    `MOTION_FROM_DARK`, the reading to return is the one main makes (`full`, with `align_dark`), good or not. When it fails (`ok`
    False) main finds no dense reading and keeps the saddle solution; the trial reading (`iso`, plain alignment, made only to
    judge the kind) must not take its place. A real failure is rare (none in 9000 scenes of seed 777), so it is forced here:
    tuning seed 777, tgt scene 68, whose `full` is the last `_rounds` call of `_dense` with no line and `dark_ok`."""
    import cv2
    import eval_pose_cov as pc
    rounds = st._rounds
    state = {"trial": False, "forced": 0}

    def fake(gray, d, H, mpx, g, sigma, L, theta, fit, score, dark_ok=True):
        rd = rounds(gray, d, H, mpx, g, sigma, L, theta, fit, score, dark_ok)
        if not dark_ok:
            state["trial"] = True
        elif state["trial"] and L == 0.0:
            state["trial"] = False
            state["forced"] += 1
            return rd._replace(ok=False)
        return rd

    monkeypatch.setattr(st, "_rounds", fake)
    cv2.setRNGSeed((777 * 100003 + 68) % 2147483647)
    img, tid, R0, t0, row = pc.single_scene(777, 68, "tgt")
    ds = [d for d in st.detect(img) if d.id == tid]
    assert state["forced"] == 1, state
    assert all(d.fit is None for d in ds), [(d.fit, d.blur) for d in ds]      # the saddle solution, no dense reading


PLAIN_WHITE = _cond(3, 40, 1.0, 255)      # an ordinary blur on a white surround: its estimate (0.8 to 1.2 px) now starts the straight-blur search (#262)
BACK_WHITE = _cond(3, 30, 0.6, 255)       # white surround: the search finds a line, but not a better one than the plain reading: back to the plain reading
BACK_GRAY = _cond(1, 30, 1.5, 110)


def _read_spy(c, i):
    """`_read`, and what `motion_search` returned on the way (None = no line found; empty = never called)."""
    calls = []
    real = st._Model.motion_search

    def spy(self, *a, **k):
        r = real(self, *a, **k)
        calls.append(r)
        return r

    st._Model.motion_search = spy
    try:
        return _read(c, i), calls
    finally:
        st._Model.motion_search = real


@pytest.mark.parametrize("i", range(12))
def test_an_ordinary_blur_on_a_white_surround_is_not_read_as_a_line(i):
    (d, z, rot, cerr), _ = _read_spy(PLAIN_WHITE, i)
    assert d.blur[1] == 0.0 and not d._gate_line, (d.blur, d._gate_line)
    assert rot < 1.0 and abs(z) < 1.0 and cerr < 0.3, (rot, z, cerr)


def test_the_search_starts_below_the_old_limit_on_a_white_surround():
    """At least some of these ordinary blurs now enter the search (the estimate is under MOTION_FROM): the new part of #262."""
    n = sum(len(_read_spy(PLAIN_WHITE, i)[1]) for i in range(12))
    assert n > 0


@pytest.mark.parametrize("c,i", [(BACK_WHITE, 35), (BACK_GRAY, 213)])
def test_a_line_that_is_not_better_than_the_plain_reading_is_given_back(c, i):
    """The search entered only below MOTION_FROM and found a line, but the line is not better (fit and score): the reading is the
    plain one as it was before, with no line gate (#253's rule, now also on a white surround). Natural scenes of seed 777, found in
    the tuning runs of #262: one search found a line and the reading is still plain."""
    (d, z, rot, cerr), calls = _read_spy(c, i)
    assert any(r is not None for r in calls), calls
    assert d.blur[1] == 0.0 and not d._gate_line, (d.blur, d._gate_line)
    assert cerr < 0.5, cerr
