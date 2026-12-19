"""benchmarks/synth_distort.py の単体テスト(numpy と cv2 だけ。検出器は回さない)。"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
import synth_distort as sd  # noqa: E402
import saddletag as st  # noqa: E402
from saddletag import render as rd  # noqa: E402

W, H, F = 1280, 720, 920.0
K = np.array([[F, 0, W / 2 - 0.5], [0, F, H / 2 - 0.5], [0, 0, 1]])
SIZE = 0.10


def _bg():
    return rd.background(W, H, np.random.default_rng(1))


def test_identity_matches_plain_render():
    bg = _bg()
    rng = np.random.default_rng(2)
    for tilt in (0, 30, 50):
        R, t = rd.pose_from(0.75, tilt, rng.uniform(0, 360), rng.uniform(0, 360), (0.05, -0.03))
        mod = st.module_matrix(5)
        ref, _ = rd.render(mod, SIZE, K, R, t, bg, rng, noise=0)
        img, _ = sd.render_distorted(mod, SIZE, sd.Brown(K, np.zeros(5)), R, t, bg, noise=0)
        assert np.abs(img.astype(int) - ref.astype(int)).mean() <= 1.0


def test_brown_roundtrip():
    rng = np.random.default_rng(3)
    uv = np.c_[rng.uniform(0, W, 2000), rng.uniform(0, H, 2000)]
    for k1 in (-0.2, -0.1, 0.1, 0.2):
        assert sd.roundtrip_error(sd.Brown(K, [k1, 0, 0, 0, 0]), uv) < 1e-3
    assert sd.roundtrip_error(sd.Brown(K, [-0.3, 0.1, 0, 0, 0]), uv) < 1e-3


def test_fisheye_roundtrip():
    rng = np.random.default_rng(4)
    for fov in (120, 150, 180):
        f = (W / 2) / np.deg2rad(fov / 2)
        m = sd.Fisheye(np.array([[f, 0, W / 2 - 0.5], [0, f, H / 2 - 0.5], [0, 0, 1]]))
        uv = np.c_[rng.uniform(300, 980, 500), rng.uniform(100, 620, 500)]
        assert sd.roundtrip_error(m, uv) < 1e-3
        pts, dist = m.pose_inputs(uv)
        assert dist is None and pts.shape == uv.shape


def test_fisheye_is_equidistant_and_undistort_is_pinhole():
    """絶対値の確認: r_d = f·θ(既知の θ)、pose_inputs の点は K·(x/z) のピンホール投影。"""
    f = 400.0
    cx, cy = 639.5, 359.5
    m = sd.Fisheye(np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]]))
    for th_deg in (10, 30, 60, 80):
        th = np.deg2rad(th_deg)
        for az in (0.0, 1.0, 2.5):
            P = np.array([[np.sin(th) * np.cos(az), np.sin(th) * np.sin(az), np.cos(th)]]) * 2.0
            uv = m.project(P)[0]
            assert abs(np.hypot(*(uv - [cx, cy])) - f * th) < 1e-9          # r_d = f·θ
            assert abs(np.arctan2(uv[1] - cy, uv[0] - cx) - az) < 1e-9        # 方位は保たれる
            pts, _ = m.pose_inputs(uv[None])
            pin = np.array([f * P[0, 0] / P[0, 2] + cx, f * P[0, 1] / P[0, 2] + cy])
            assert np.abs(pts[0] - pin).max() < 1e-3                          # K·(x/z)
    # θ=85° 以上は背景(NaN)
    assert np.isnan(m.project(np.array([[np.sin(np.deg2rad(86)), 0.0, np.cos(np.deg2rad(86))]]))).all()


def test_truth_points_land_on_rendered_corners():
    """歪みつきの真値の点が、描かれたタグの隅(黒枠の外周)に 0.5 px 以内で乗る。"""
    bg = np.full((H, W), 120, np.uint8)
    mod = np.ones((10, 10), np.uint8)
    mod[0, :] = mod[-1, :] = mod[:, 0] = mod[:, -1] = 0       # 黒枠の中は白
    f = (W / 2) / np.deg2rad(150 / 2)
    Kf = np.array([[f, 0, W / 2 - 0.5], [0, f, H / 2 - 0.5], [0, 0, 1]])
    for model in (sd.Brown(K, [-0.2, 0, 0, 0, 0]), sd.Fisheye(Kf)):
        R, _ = rd.pose_from(0.0, 0, 0, 20)
        t = sd.place_tag(model, SIZE, 10, (800, 450), R, 120)
        assert t is not None and sd.in_view(model, SIZE, 10, R, t, W, H)
        img, proj = sd.render_distorted(mod, SIZE, model, R, t, bg, blur=0.5, noise=0)
        # 黒枠の外周は 4 辺とも暗い→明るいへ切り替わる。各辺の中点で法線方向のエッジ位置を調べる。
        for i in range(4):
            mid_mod = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
            m = (mid_mod[i] + mid_mod[(i + 1) % 4]) / 2
            c = proj([m])[0]
            n = (m - 5) / np.linalg.norm(m - 5)                 # 外向き(モジュール座標)
            p1 = proj([m + 0.01 * n])[0]
            nv = (p1 - c) / np.linalg.norm(p1 - c)               # 画素での外向き
            s = np.arange(-6, 6.001, 0.05)
            vals = np.array([cv2.getRectSubPix(img, (1, 1), tuple(c + x * nv))[0, 0] for x in s])
            # 外側は白い余白(215)、内側は黒枠(30)。中間の明るさ(122.5)を横切る位置がエッジ。
            j = np.where((vals[:-1] < 122.5) & (vals[1:] >= 122.5))[0]
            assert len(j), "edge not found"
            x = s[j[0]] + (122.5 - vals[j[0]]) / (vals[j[0] + 1] - vals[j[0]]) * 0.05
            assert abs(x) < 0.5
