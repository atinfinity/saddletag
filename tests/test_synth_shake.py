"""benchmarks/synth_shake.py の単体テスト(numpy と cv2 だけ。検出器は回さない)。
`eval_survey` は pupil_apriltags を読み込むので、旧カーネルの定義(`degrade`)だけをここに写している。"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
import synth_shake as sh  # noqa: E402
import saddletag as st  # noqa: E402
from saddletag import render as rd  # noqa: E402


@pytest.mark.parametrize("kind", sh.KINDS)
@pytest.mark.parametrize("length", [8, 24])
def test_psf_sum_and_centroid(kind, length):
    rng = np.random.default_rng(5)
    for _ in range(5):
        psf, info = sh.make_psf(kind, length, rng)
        assert abs(psf.sum() - 1) < 1e-12
        assert np.abs(sh.centroid(psf)).max() < 1e-6
        assert psf.min() >= 0 and psf.shape[0] % 2 == 1
        assert 0 < info["straight"] <= 1.0 + 1e-9
        assert info["diag"] <= length + 1e-6


def test_trajectory_lengths():
    rng = np.random.default_rng(6)
    for kind in ("line", "arc90", "arc180", "walk"):
        pts, _ = sh.trajectory(kind, 16, rng)
        path = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
        assert abs(path - 16) < 0.2


def test_dwell_has_half_the_weight_at_one_end():
    pts, _ = sh.trajectory("dwell", 12, np.random.default_rng(7))
    d = np.linalg.norm(pts - pts[0], axis=1)
    assert (d < 1e-9).mean() == pytest.approx(0.5, abs=0.01)


def _old_line_kernel_blur(img, rng, motion):
    """`eval_survey.degrade` の直線ブレ部分(ノイズなし)。"""
    n = int(np.ceil(motion)) | 1
    ker = np.zeros((n + 2, n + 2), np.float32)
    a = rng.uniform(0, np.pi)
    c = (n + 1) / 2.0
    d = np.array([np.cos(a), np.sin(a)]) * motion / 2
    cv2.line(ker, tuple(np.round((c - d) * 16).astype(int)), tuple(np.round((c + d) * 16).astype(int)),
             1.0, 1, cv2.LINE_AA, 4)
    return cv2.filter2D(img, -1, ker / ker.sum()), a


def test_line_matches_old_kernel():
    rng = np.random.default_rng(8)
    bg = rd.background(1280, 720, rng)
    R, t = rd.pose_from(0.75, 30, 40, 20)
    K = np.array([[920.0, 0, 639.5], [0, 920.0, 359.5], [0, 0, 1]])
    img, _ = rd.render(st.module_matrix(3), 0.10, K, R, t, bg, rng, noise=0)
    for motion in (8, 12, 24):
        old, a = _old_line_kernel_blur(img, np.random.default_rng(motion), motion)
        psf, _ = sh.make_psf("line", motion, rng, angle=a)
        new = sh.apply_psf(img, psf)
        assert np.abs(new.astype(int) - old.astype(int)).mean() <= 1.0


def test_ramp_density_is_1_to_4():
    """ramp は端から端へ滞在密度が 1:4 に線形変化する(速度は 4:1)。"""
    pts, _ = sh.trajectory("ramp", 24.0, np.random.default_rng(7), angle=0.0)
    x = pts[:, 0] - pts[0, 0]
    assert abs(abs(x[-1]) - 24.0) < 0.1
    x = np.abs(x)
    # 密度 ∝ 1 + 3 s/L なので、両端 10% の区間の点数比は (1+3*0.95)/(1+3*0.05)=3.35
    first = np.sum(x < 2.4)
    last = np.sum(x > 21.6)
    assert 3.2 < last / first < 3.5
    # 端の速度比 4:1(点列は時間一様なので、隣の点の間隔の比)
    d = np.diff(x)
    assert 3.8 < d[0] / d[-1] < 4.2
