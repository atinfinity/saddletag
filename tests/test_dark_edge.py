"""#246: 周りが暗いとき、密な合わせ込みのタグが小さく読まれる(奥行きが遠く出る)のを、最後の合わせ込みで直す。

最後の round の align だけを、余白の外の明るさを未知として一緒に解く `_Model.align_dark` に置き換えた。score・fit・blur・iso と採否は
今のまま。直線ブレと読んだタグ、白飛びした画像、別の合わせ込み(ECC)は今の `align` のまま。画像は benchmarks/eval_dark_edge.py の合成。
"""
import importlib.util
import pathlib

import cv2
import numpy as np
import pytest

import saddletag as st

_B = pathlib.Path(__file__).resolve().parents[1] / "benchmarks"
_spec = importlib.util.spec_from_file_location("eval_dark_edge", _B / "eval_dark_edge.py")
ede = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ede)


def _cond(margin=1.0, blur=1.5, bg="0", px=50, line=0):
    return ede.Cond("t", float(margin), px, blur, str(bg), line, 99, ())     # one name: the same pose and noise for every background


def _scene(i=0, **kw):
    return ede.scene(_cond(**kw), 5, i)


def _stretch(d, R, t):
    """How much the detected saddles are too large (+) or too small (-) compared with the true ones, in px."""
    obj = np.c_[(d.obj_modules - st.M / 2) * (ede.SIZE / st.M), np.zeros(len(d.obj_modules))]
    tr = cv2.projectPoints(obj, cv2.Rodrigues(R)[0], t, ede.K, None)[0].reshape(-1, 2)
    c = tr - tr.mean(0)
    return float(((d.saddles - tr) * c).sum() / (c ** 2).sum() * np.sqrt((c ** 2).sum(1).mean()))


def _mine(img, tid):
    ds = [d for d in st.detect(img) if d.id == tid]
    assert len(ds) == 1
    return ds[0]


def _model(img, d, scale=1.0):
    mpx = float(np.linalg.norm(d.corners[1] - d.corners[0])) / st.M
    m = st._Model(img, d.id, d.H, mpx, scale)
    assert m.ok
    return m


@pytest.fixture
def old_align(monkeypatch):
    """What main does: the plain `align` in the last round."""
    monkeypatch.setattr(st._Model, "align_dark", st._Model.align)


@pytest.fixture
def calls(monkeypatch):
    """How often the last round used `align_dark`, and how often it re-measured the blur."""
    n = dict(dark=0, sigma=0)
    ad, es = st._Model.align_dark, st._Model.edge_sigma

    def dark(self, s):
        n["dark"] += 1
        return ad(self, s)

    def sigma(self, s):
        n["sigma"] += 1
        return es(self, s)
    monkeypatch.setattr(st._Model, "align_dark", dark)
    monkeypatch.setattr(st._Model, "edge_sigma", sigma)
    return n


# ---- the parts ---------------------------------------------------------------------------------------------------

def test_each_basis_rises_towards_its_own_side():
    tid, R, t, img = _scene()
    m = _model(img, _mine(img, tid))
    idx, ds = m._edge_geo()
    E = m._edge_bases(1.5)
    assert E.shape == (4, len(idx)) and E.dtype == np.float32 and 0 <= E.min() and E.max() <= 1
    for k in range(4):
        near = (ds[k] < 1.0) & np.all([ds[j] > 6 for j in range(4) if j != k], axis=0)     # the middle of side k, far from the others
        assert near.sum() > 20
        assert E[k][near].mean() > 0.3
        assert all(E[j][near].mean() < 0.01 for j in range(4) if j != k)
        deep = ds[k] > 4
        assert deep.any() and E[k][deep].max() < 0.05 and E[k][ds[k] < 0.5].mean() > E[k][(ds[k] > 1.5) & (ds[k] < 2.5)].mean()     # fades inwards


def test_projection_removes_the_rows_and_drops_flat_ones():
    rng = np.random.default_rng(0)
    A0 = rng.normal(size=(3, 200)).astype(np.float32)
    A, Gi = st._proj(np.vstack([A0, np.zeros((1, 200), np.float32)]))
    assert len(A) == 3
    v = rng.normal(size=200).astype(np.float32)
    r = v - (A.T @ (Gi @ (A @ v).astype(np.float64))).astype(np.float32)
    assert np.abs(A @ r).max() < 1e-3 * np.abs(v).max() * np.sqrt(200)


@pytest.mark.parametrize("bg", [0, 110, 255])
def test_remeasured_blur_does_not_depend_on_the_surround(bg):
    """The offset and the outside brightness are solved out of the correlation: the blur comes out as it is (1.5 px), not smaller."""
    tid, R, t, img = _scene(bg=bg)
    m = _model(img, _mine(img, tid))
    s = m.edge_sigma(1.1)
    assert 1.4 < s < 1.6
    if bg == 0:                    # what the plain correlation reads there: the surround counts as blur
        assert m.blur_sigma(0.8, 2.2, 5)[0] < 1.25


def test_rho_is_the_outside_brightness_relative_to_the_paper():
    rho = {}
    for bg in (0, 110, 255):
        tid, R, t, img = _scene(bg=bg)
        m = _model(img, _mine(img, tid))
        rho[bg] = m.edge_rho(1.5)
    assert np.abs(rho[255]).max() < 0.05
    assert np.all(rho[0] < -0.7) and np.all(rho[110] < -0.3) and np.all(rho[0] < rho[110])


# ---- the corners -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bg", [0, 110])
def test_dark_surround_stretch_is_gone(bg, monkeypatch):
    new, old = [], []
    for i in range(8):
        tid, R, t, img = _scene(i, bg=bg)
        new.append(_stretch(_mine(img, tid), R, t))
    ad = st._Model.align_dark
    monkeypatch.setattr(st._Model, "align_dark", st._Model.align)
    for i in range(8):
        tid, R, t, img = _scene(i, bg=bg)
        old.append(_stretch(_mine(img, tid), R, t))
    monkeypatch.setattr(st._Model, "align_dark", ad)
    assert abs(np.mean(new)) < 0.03 and np.abs(new).max() < 0.1          # the spread of the corners stays within 0.1 px
    assert np.mean(old) < -0.05                                            # without the fix the tag comes out too small


def test_wide_quiet_zone_and_white_surround_are_left_alone(old_align, monkeypatch):
    """A quiet zone of 3 modules on white: the corners are what the plain alignment gives (0.05 px)."""
    ad = st._Model.__dict__["align_dark"]
    dets = []
    for use_new in (True, False):
        monkeypatch.setattr(st._Model, "align_dark", ad if use_new else st._Model.align)
        row = []
        for i in range(5):
            tid, R, t, img = _scene(i, margin=3, bg=255)
            row.append(_mine(img, tid).saddles)
        dets.append(row)
    assert max(np.abs(a - b).max() for a, b in zip(*dets)) < 0.05


def test_low_contrast_picture_is_corrected_too(monkeypatch):
    """The outside brightness is a fraction of the contrast of the tag, so a dim picture needs the fix as much."""
    res = []
    for i in range(6):
        tid, R, t, img = _scene(i, bg=0)
        dim = np.clip((img.astype(np.float32) - 25) * 0.3 + 25 + 0.5, 0, 255).astype(np.uint8)
        d = [d for d in st.detect(dim) if d.id == tid]
        if d:
            res.append(_stretch(d[0], R, t))
    assert len(res) >= 4 and abs(np.mean(res)) < 0.06


def test_tag_cut_by_the_image_border():
    """The quiet zone leaves the picture on one side: no failure, and the corners stay near the plain alignment's."""
    tid, R, t, img = _scene(bg=0)
    d0 = _mine(img, tid)
    x0 = int(d0.corners[:, 0].min()) - 1
    crop = np.ascontiguousarray(img[:, x0:])
    got = [d for d in st.detect(crop) if d.id == tid]
    assert len(got) == 1
    d = got[0]
    m = _model(crop, d)
    assert np.isfinite(m._edge_bases(1.5)).all()
    H = m.align_dark(1.5)
    assert H is not None and np.abs(cv2.perspectiveTransform(st._SRC_SQ.reshape(-1, 1, 2).astype(np.float64), H).reshape(4, 2) - d.corners).max() < 1.5


# ---- what does not change ----------------------------------------------------------------------------------------

def _print(ds):
    return sorted((d.id, d.hamming, d.score, d.fit, d.blur, d.iso) for d in ds)


@pytest.mark.parametrize("kw", [dict(bg=0), dict(bg=110, blur=3.0), dict(bg=255), dict(margin=3, bg=0, blur=0.8, line=12), dict(bg=110, blur=0.8, line=6)])
def test_score_fit_blur_and_selection_are_those_of_the_plain_alignment(kw, monkeypatch):
    ad = st._Model.__dict__["align_dark"]
    got = []
    for use_new in (True, False):
        monkeypatch.setattr(st._Model, "align_dark", ad if use_new else st._Model.align)
        got.append([_print(st.detect(_scene(i, **kw)[3])) for i in range(4)])
    assert got[0] == got[1]
    assert all(g for g in got[0])


def test_straight_blur_keeps_the_plain_alignment(monkeypatch):
    def boom(self, s):
        raise AssertionError("align_dark ran on a straight-line blur")
    monkeypatch.setattr(st._Model, "align_dark", boom)
    n = 0
    for i in range(4):
        tid, R, t, img = _scene(i, margin=3, bg=0, blur=0.8, line=12)
        d = _mine(img, tid)
        assert d.blur[1] > 0
        n += 1
    assert n == 4


def test_isotropic_blur_uses_it(calls):
    tid, R, t, img = _scene(bg=0)
    d = _mine(img, tid)
    assert d.fit is not None and d.blur[1] == 0
    assert calls["dark"] == 1


def test_clipped_picture_keeps_the_plain_alignment(calls):
    tid, R, t, img = _scene(bg=0)
    bright = np.clip((img.astype(np.float32) - 25) * 2.2 + 25, 0, 255).astype(np.uint8)
    d = [d for d in st.detect(bright) if d.id == tid]
    assert len(d) == 1 and d[0].fit is not None
    assert _model(bright, d[0]).clipped
    assert calls["dark"] == 0


def test_other_aligner_keeps_the_plain_alignment(calls, monkeypatch):
    monkeypatch.setattr(st, "ALIGNER", "ecc")
    tid, R, t, img = _scene(bg=0)
    assert [d for d in st.detect(img) if d.id == tid]
    assert calls["dark"] == 0


def test_unsolvable_system_gives_the_plain_alignment(monkeypatch):
    tid, R, t, img = _scene(bg=0)
    m = _model(img, _mine(img, tid))
    monkeypatch.setattr(st, "_ic_align_dark", lambda *a, **k: None)
    assert np.array_equal(m.align_dark(1.5), m.align(1.5))


# ---- the gate ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bg, opens", [(0, True), (110, True), (255, False)])
def test_gate_opens_only_for_a_dark_surround(bg, opens, calls):
    for i in range(3):
        tid, R, t, img = _scene(i, bg=bg)
        assert _mine(img, tid).fit is not None
    assert (calls["sigma"] > 0) == opens
    if not opens:
        assert calls["sigma"] == 0


def test_closed_gate_does_not_re_measure_the_blur_nor_use_the_bases(monkeypatch):
    seen = []
    orig = st._ic_align_dark
    monkeypatch.setattr(st, "_ic_align_dark", lambda t, r, m, E, **k: (seen.append(len(E)), orig(t, r, m, E, **k))[1])
    for bg, rows in ((255, 0), (0, 4)):
        seen.clear()
        tid, R, t, img = _scene(bg=bg)
        _mine(img, tid)
        assert seen == [rows]
