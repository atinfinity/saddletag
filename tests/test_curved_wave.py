"""#231: the corners of a sheet that waves (`_curved._wave`): the two edge curves that meet at a corner, continued over their
last 3 modules, cross. Images are rendered like benchmarks/eval_paper_curve.py (fixed seeds, none of the final ones)."""
import importlib.util
import pathlib
import sys

import numpy as np
import pytest

import saddletag as st
from saddletag import _curved as cu

_BENCH = pathlib.Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(_BENCH))
_spec = importlib.util.spec_from_file_location("eval_curved_wave", _BENCH / "eval_curved_wave.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)

_SIDES = ((0, 0), (0, 1), (2, 1), (2, 0)), ((3, 0), (1, 0), (1, 1), (3, 1)), ((-1, -1), (1, -1), (1, 1), (-1, 1))


def _g(shape, pert, size, tilt):
    return (shape, pert, size, tilt)


def _image(seed, g, i):
    img, geo, tid = ev.make_image(seed, g, i)
    return img, geo, tid


def _tag(ds, tid, geo, size):
    got = [d for d in ds if d.id == tid and np.linalg.norm(np.asarray(d.corners).mean(0) - geo["center"]) < 0.3 * size]
    assert len(got) == 1
    return got[0]


def _err(c, geo):
    return float(np.linalg.norm(np.asarray(c) - geo["gt"], axis=1).max())


@pytest.fixture
def spy(monkeypatch):
    """The results of the calls of `_wave` (None or corners)."""
    calls = []
    orig = cu._wave

    def wrap(*a, **k):
        r = orig(*a, **k)
        calls.append(r)
        return r
    monkeypatch.setattr(cu, "_wave", wrap)
    return calls


# ---- a short wave: the corners go to the true ones
@pytest.mark.parametrize("seed, shape", [(777, "wave0.02/0.5@45")])
def test_short_wave_corners_are_closer_than_the_plane_ones(seed, shape, spy):
    g = _g(shape, "", 96, 0)
    got = []
    for i in range(8):
        img, geo, tid = _image(seed, g, i)
        d = _tag(st.detect(img), tid, geo, 96)
        got.append((_err(d._plane, geo), _err(d.corners, geo), bool(np.allclose(d.corners, d._plane, atol=0, rtol=0))))
    assert any(r is not None for r in spy)                      # the way through `_wave` was taken
    assert np.median([e for _, e, _ in got]) < 0.45 and np.median([p for p, _, _ in got]) > 0.5
    assert sum(not same for _, _, same in got) >= 6
    assert all(e < p + 0.1 for p, e, _ in got)


# ---- flat tags: the corners are the plane ones
FLAT = [(777, _g("flat", "", 96, 0), 0), (777, _g("flat", "", 48, 45), 3),
        (777, _g("flat", "blur2", 96, 0), 1), (777, _g("flat", "blur1", 48, 0), 2), (777, _g("flat", "mot9", 96, 45), 34),
         (246801, _g("flat", "blur1", 96, 45), 280),          # a thin rhombus: long sides, but blurred sharp corners
        (777, _g("flat", "noise10", 48, 0), 4), (778, _g("flat", "noise10", 48, 0), 10), (778, _g("flat", "noise10", 96, 45), 7)]


@pytest.mark.parametrize("seed, g, i", FLAT)
def test_flat_tag_corners_do_not_change(seed, g, i):
    img, geo, tid = _image(seed, g, i)
    d = _tag(st.detect(img), tid, geo, g[2])
    assert np.array_equal(d.corners, d._plane)
    assert np.array_equal(d.corners, _tag(st.detect(img, curved=False), tid, geo, g[2]).corners)


def test_flat_tag_in_strong_noise_would_move_without_the_scatter_test(monkeypatch):
    """The image (seed 778, noise 10, 48 px) on which a corner moved by 3 times the scatter: the test keeps it on the plane."""
    g = _g("flat", "noise10", 48, 0)
    img, geo, tid = _image(778, g, 10)
    kept = _tag(st.detect(img), tid, geo, 48)
    assert np.array_equal(kept.corners, kept._plane)
    monkeypatch.setattr(cu, "WAVE_SIG", 3.0)
    moved = _tag(st.detect(img), tid, geo, 48)
    assert _err(moved.corners, geo) > _err(kept.corners, geo) + 0.1


# ---- a sheet that the cubic / quartic correction takes: the result is that one
def test_a_cylinder_keeps_the_result_it_had(spy, monkeypatch):
    g = _g("cyl-0.8@0", "", 96, 0)
    img, geo, tid = _image(777, g, 0)
    d = _tag(st.detect(img), tid, geo, 96)
    assert not np.array_equal(d.corners, d._plane) and _err(d.corners, geo) < 0.3
    assert spy == []                                            # `_wave` is not asked
    monkeypatch.setattr(cu, "_wave", lambda *a, **k: pytest.fail("called"))
    assert np.array_equal(_tag(st.detect(img), tid, geo, 96).corners, d.corners)


def test_curved_false_does_not_ask_wave(monkeypatch):
    img, geo, tid = _image(777, _g("wave0.02/0.5@45", "", 96, 0), 0)
    monkeypatch.setattr(cu, "_wave", lambda *a, **k: pytest.fail("called"))
    d = _tag(st.detect(img, curved=False), tid, geo, 96)
    assert getattr(d, "_plane", None) is None or np.array_equal(d.corners, d._plane)


def test_the_blur_of_the_detection_is_given_to_corners(monkeypatch):
    seen = []
    orig = cu.corners
    monkeypatch.setattr(cu, "corners", lambda gray, H, mod, pts, blur=0.: seen.append(blur) or orig(gray, H, mod, pts, blur))
    img, geo, tid = _image(777, _g("flat", "blur2", 96, 0), 1)
    d = _tag(st.detect(img), tid, geo, 96)
    assert d.blur is not None and seen and max(seen) == pytest.approx(max(map(abs, d.blur[:2])))


# ---- `_wave` alone
_M = cu.M
_T = cu._T
_END = _T < 3
_Q = {0: (0.04, 0.02, 0.010), 1: (0.06, -0.01, 0.015)}      # offset at the distance t from the corner: a + b t + c t^2


def _offsets(coef, mid=0.1):
    """Edge offsets (4 sides x `_nt`) that follow `coef[side][end]` = (a, b, c) at both ends and `mid` between."""
    o = np.full((4, len(_T)), float(mid))
    for s in range(4):
        for e in (0, 1):
            a, b, c = coef[s][e]
            near = _T < 3 if e == 0 else _T > _M - 3
            t = _T[near] if e == 0 else _M - _T[near]
            o[s, near] = a + b * t + c * t * t
    return o


def _coef(scale=1.0):
    return [[tuple(scale * np.array(_Q[(s + e) % 2]) * (1 + 0.1 * s + 0.05 * e)) for e in (0, 1)] for s in range(4)]


def _expected(coef):
    """Where the quadratics of the two sides that meet at each corner cross (solved by iterating), as `_wave` is meant to give them."""
    out = []
    for (hs, he), (vs, ve), (sx, sy) in zip(*_SIDES):
        def f(s, e, t):
            return np.polyval(coef[s][e][::-1], t)
        dx = dy = 0.0
        for _ in range(60):
            dy, dx = f(hs, he, -dx), f(vs, ve, -dy)
        out.append((sx * dx, sy * dy))
    return cu._C + np.array(out)


def _call(o, bend=0.05, blur=0.0, H=None, ok=None):
    o = np.asarray(o, float)
    flat = o.reshape(-1)
    return cu._wave(np.eye(3) if H is None else H, flat, np.ones(flat.size, bool) if ok is None else ok, bend, float(np.sqrt(np.mean(flat ** 2))), blur)


def test_wave_returns_the_corners_of_the_quadratics_that_meet(monkeypatch):
    monkeypatch.setattr(cu, "WAVE_SIG", 0.0)
    coef = _coef()
    c = _call(_offsets(coef))
    assert c is not None and np.allclose(c, _expected(coef), atol=1e-9)
    assert not np.allclose(c, cu._C, atol=0.01)


def test_wave_moves_corners_through_the_homography(monkeypatch):
    monkeypatch.setattr(cu, "WAVE_SIG", 0.0)
    H = np.array([[8.0, 1.0, 50.0], [-1.0, 9.0, 30.0], [0.001, 0.0005, 1.0]])
    coef = _coef()
    assert np.allclose(_call(_offsets(coef), H=H), cu._hom(H, _expected(coef)), atol=1e-8)


def test_wave_gives_none_for_noise_only_offsets(monkeypatch):
    rng = np.random.default_rng(5)
    o = rng.normal(0, 0.012, (4, len(_T)))
    o[:, 4:-4] += 0.03 * np.sign(rng.normal(size=(4, len(_T) - 8)))         # the middle is off the plane too
    assert _call(o) is None
    monkeypatch.setattr(cu, "WAVE_SIG", 0.0)
    assert _call(o) is not None, "the scatter test, not another one, is what stopped it"


def test_wave_scatter_test_is_per_corner():
    """Two corners whose edges are straight and on the plane stay; the other two (about 10 times the scatter) move."""
    coef = _coef()
    coef[0][0] = coef[3][0] = coef[0][1] = coef[1][0] = (0.0, 0.0, 0.0)
    rng = np.random.default_rng(1)
    o = _offsets(coef) + rng.normal(0, 0.003, (4, len(_T)))
    moved = np.linalg.norm(_call(o) - cu._C, axis=1)
    assert moved[0] == moved[1] == 0.0 and moved[2] > 0.05 and moved[3] > 0.05, moved


GATES = [
    ("bend", dict(bend=cu.WAVE_BEND * 0.9)),
    ("blur", dict(blur=10.0)),
    ("ok", dict(ok=np.r_[np.zeros(1, bool), np.ones(4 * len(_T) - 1, bool)])),
]


@pytest.mark.parametrize("name, kw", GATES, ids=[g[0] for g in GATES])
def test_wave_gates(monkeypatch, name, kw):
    monkeypatch.setattr(cu, "WAVE_SIG", 0.0)
    coef = _coef()
    assert _call(_offsets(coef)) is not None
    assert _call(_offsets(coef), **kw) is None


def test_wave_gate_edge_offsets_small(monkeypatch):
    """Only the rms of the whole edge is just under the limit (the middle of the sides is off the plane enough)."""
    monkeypatch.setattr(cu, "WAVE_SIG", 0.0)
    o = np.zeros((4, len(_T)))
    o[:, 4:-4] = 0.0255
    ev = float(np.sqrt(np.mean(o ** 2)))
    assert ev < cu.WAVE_EDGE <= 0.0255 and np.sqrt(np.mean(o[:, 4:-4] ** 2)) >= cu.WAVE_MID
    assert _call(o) is None
    monkeypatch.setattr(cu, "WAVE_EDGE", ev * 0.99)
    assert _call(o) is not None


def test_wave_gate_largest_offset(monkeypatch):
    monkeypatch.setattr(cu, "WAVE_SIG", 0.0)
    o = _offsets(_coef())
    o[1, 10] = cu.WAVE_MAX + 0.05
    assert _call(o) is None


def test_wave_gate_middle_of_the_sides_on_the_plane(monkeypatch):
    """Blur rounds the corners of a flat tag and leaves the middle of its sides on the plane: the rms there is the test."""
    monkeypatch.setattr(cu, "WAVE_SIG", 0.0)
    o = _offsets(_coef(), mid=0.0)
    mid = float(np.sqrt(np.mean(o[:, 4:-4] ** 2)))
    assert _call(o) is not None
    monkeypatch.setattr(cu, "WAVE_MID", mid * 1.01)
    assert _call(o) is None


def test_wave_gate_quadratic_must_fit_the_ends(monkeypatch):
    monkeypatch.setattr(cu, "WAVE_SIG", 0.0)
    o = _offsets(_coef())
    o[2, 1] += 0.15                                    # a kink inside the last 3 modules
    o[2, 3] -= 0.15
    assert _call(o) is None


def test_wave_all_corners_on_the_plane_gives_none(monkeypatch):
    o = _offsets(_coef(0.0), mid=0.1)
    assert _call(o) is None
