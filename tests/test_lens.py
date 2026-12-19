"""detect(..., lens=) と saddletag.lens の単体テスト(#60)。画像は benchmarks/synth_distort.py の光線追跡で作る。"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
import synth_distort as sd  # noqa: E402
import saddletag as st  # noqa: E402
from saddletag import lens as sl  # noqa: E402
from saddletag import render as rd  # noqa: E402

W, H = 1280, 720
F150 = (W / 2) / np.deg2rad(75)          # 水平画角 150 度の等距離魚眼(bench_distortion.py の fisheye150)
KF = np.array([[F150, 0, W / 2 - 0.5], [0, F150, H / 2 - 0.5], [0, 0, 1]])
KB = np.array([[920.0, 0, W / 2 - 0.5], [0, 920.0, H / 2 - 0.5], [0, 0, 1]])
SIZE = 0.10
FIELDS = ("id", "corners", "saddles", "obj_modules", "H", "hamming", "blur", "score", "iso", "fit")


def _edge_tag(s):
    """画面の端寄り(半対角線比 0.8)、見かけの一辺 120 px の魚眼のタグ。乱数種 s で決まる 1 枚。"""
    model = sd.Fisheye(KF)
    rng = np.random.default_rng(s)
    az = rng.uniform(0, 2 * np.pi)
    uv = np.array([W / 2 - 0.5 + 0.8 * np.hypot(W / 2, H / 2) * np.cos(az), H / 2 - 0.5 + 0.8 * np.hypot(W / 2, H / 2) * np.sin(az)])
    R, _ = rd.pose_from(1.0, rng.uniform(0, 50), rng.uniform(0, 360), rng.uniform(0, 360))
    t = sd.place_tag(model, SIZE, 8, uv, R, 120)
    assert t is not None and sd.in_view(model, SIZE, 8, R, t, W, H)
    tid = s % len(st.CODES)
    cv2.setRNGSeed(s)
    img, proj = sd.render_distorted(st.module_matrix(tid), SIZE, model, R, t, rd.background(W, H, np.random.default_rng(1)))
    return img, tid, proj, R


def _rot_err(d, R):
    obj = np.c_[(d.obj_modules - st.M / 2.0) * (SIZE / st.M), np.zeros(len(d.obj_modules))]
    pts = sl.Fisheye(KF).undistort(d.saddles).reshape(-1, 1, 2)
    _, r, t = cv2.solvePnP(obj, pts, KF, None, flags=cv2.SOLVEPNP_IPPE)
    r, _ = cv2.solvePnPRefineLM(obj, pts, KF, None, r, t)
    Re, _ = cv2.Rodrigues(r)
    return float(np.degrees(np.arccos(np.clip((np.trace(Re.T @ R) - 1) / 2, -1, 1))))


def test_lens_none_is_the_default():
    img, _, _, _ = _edge_tag(29)
    rng = np.random.default_rng(0)
    plain = rd.render(st.module_matrix(3), SIZE, KB, *rd.pose_from(0.6, 30, 20, 10), rd.background(W, H, rng), rng)[0]
    for im in (img, plain):
        a, b = st.detect(im), st.detect(im, lens=None)
        assert len(a) == len(b) >= 1
        for x, y in zip(a, b):
            for f in FIELDS:
                va, vb = getattr(x, f), getattr(y, f)
                if isinstance(va, np.ndarray):
                    assert np.array_equal(va, vb), f
                else:
                    assert va == vb, f


def test_lens_finds_a_tag_the_default_misses():
    img, tid, proj, R = _edge_tag(10)
    assert st.detect(img) == []                       # 前提: 既定では 0 件(切り出しの経路を通る)
    ds = st.detect(img, lens=sl.Fisheye(KF))
    assert [d.id for d in ds] == [tid]
    d = ds[0]
    assert np.linalg.norm(proj(d.obj_modules) - d.saddles, axis=1).max() < 0.1
    assert _rot_err(d, R) < 0.1


def test_lens_drops_two_bit_corrections(monkeypatch):
    """切り出しの検出は訂正 1 ビット以下だけを採る(2 ビット訂正は遠い周辺の読み違いの元)。"""
    img, tid, _, _ = _edge_tag(10)
    real = st.detect

    def forced(h):
        def det(gray, *a, **k):
            ds = real(gray, *a, **k)
            for d in ds:
                d.hamming = h
            return ds
        return det

    monkeypatch.setattr(st, "detect", forced(1))
    assert [d.id for d in sl.relook(img, [], sl.Fisheye(KF))] == [tid]   # 対照: 1 ビットなら採る
    monkeypatch.setattr(st, "detect", forced(2))
    assert sl.relook(img, [], sl.Fisheye(KF)) == []


def test_lens_rotation_not_worse_than_default():
    img, tid, proj, R = _edge_tag(29)
    d0 = [d for d in st.detect(img) if d.id == tid]
    d1 = [d for d in st.detect(img, lens=sl.Fisheye(KF)) if d.id == tid]
    assert len(d0) == 1 and len(d1) == 1
    e0, e1 = _rot_err(d0[0], R), _rot_err(d1[0], R)
    assert e1 <= e0 and e1 <= 0.3
    assert np.linalg.norm(proj(d1[0].obj_modules) - d1[0].saddles, axis=1).max() < 0.1


def test_roundtrip():
    rng = np.random.default_rng(3)
    uv = np.c_[rng.uniform(0, W, 2000), rng.uniform(0, H, 2000)]
    for lens in (sl.Fisheye(KF), sl.Brown(KB, [-0.30, 0.10, 0, 0, 0]), sl.Brown(KB)):
        xy = lens.unproject(uv)
        ok = np.isfinite(xy).all(1)
        assert ok.mean() > 0.9
        back = lens.project(np.c_[xy[ok], np.ones(ok.sum())])
        assert np.abs(back - uv[ok]).max() <= 1e-6
    # 光線 → 切り出しの画素 → 元の画素も往復する
    lens = sl.Fisheye(KF)
    v = sl.view(lens, (1200.0, 650.0), 150.0)
    Rv, fv, S = v
    c = (S - 1) / 2.0
    q = sl.to_image(lens, v, [[c, c]])
    assert np.abs(q - [1200.0, 650.0]).max() <= 1e-6


def test_lens_matches_synth_models():
    P = np.random.default_rng(4).normal(size=(500, 3)) + [0, 0, 2.0]
    for a, b in ((sl.Fisheye(KF), sd.Fisheye(KF)), (sl.Brown(KB, [-0.3, 0.1, 0, 0, 0]), sd.Brown(KB, [-0.3, 0.1, 0, 0, 0]))):
        pa, pb = a.project(P), b.project(P)
        ok = np.isfinite(pa).all(1) & np.isfinite(pb).all(1)
        assert ok.sum() > 300
        assert np.abs(pa[ok] - pb[ok]).max() < 1e-9


def test_edges_and_tiny_crops_do_not_fail():
    lens = sl.Fisheye(np.array([[(W / 2) / np.deg2rad(90), 0, W / 2 - 0.5], [0, 400.0, H / 2 - 0.5], [0, 0, 1]]))
    assert sl.view(lens, (-5.0, 360.0), 100.0) is None          # 85 度を超える光線
    img = np.full((H, W), 128, np.uint8)
    cv2.rectangle(img, (0, 0), (60, 60), 20, -1)                  # 画面の隅の塊
    cv2.rectangle(img, (W - 3, H - 3), (W - 1, H - 1), 20, -1)    # 極小
    cv2.putText(img, "0123", (0, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 230, 3)
    assert st.detect(img, lens=lens) == []
    v = sl.view(sl.Fisheye(KF), (W - 1.0, H / 2), 1.0)             # 画面の端、極小の切り出しは CROP_MIN に
    assert v[2] == sl.CROP_MIN
    crop = sl.render_view(img, sl.Fisheye(KF), v)
    assert crop.shape == (sl.CROP_MIN, sl.CROP_MIN)
    assert st.detect(np.zeros((40, 40), np.uint8), lens=sl.Fisheye(KF)) == []


def test_bad_lens_is_rejected_early():
    img = np.full((120, 160), 128, np.uint8)               # 候補のない画像でも、検出の前に弾く
    with pytest.raises(TypeError, match="lens must be"):
        st.detect(img, lens=KF)                            # K をそのまま渡す誤り
    with pytest.raises(TypeError, match="lens must be"):
        st.detect(img, lens="fisheye")
    with pytest.raises(ValueError, match="3x3"):
        st.lens.Fisheye(np.eye(2))
    with pytest.raises(ValueError, match="positive fx"):
        st.lens.Brown(np.diag([0.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="dist must hold"):
        st.lens.Brown(KF, [0.1, 0.2, 0.3])
    L = st.lens.Fisheye(KF)
    L.K = np.full((3, 3), np.nan)                          # 作った後に壊した中身も detect で弾く
    with pytest.raises(ValueError, match="3x3"):
        st.detect(img, lens=L)
    assert st.detect(img, lens=st.lens.Brown(KF, np.zeros(5))) == []
