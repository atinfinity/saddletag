"""#51: a candidate whose frame check fails under strong straight blur is decoded with blurred templates."""
import cv2
import numpy as np
import pytest

import saddletag as st
from saddletag import render as rd

W, H, F = 1280, 720, 920.0
K = np.array([[F, 0, W / 2 - 0.5], [0, F, H / 2 - 0.5], [0, 0, 1]])


def _blurred(tid, tilt, azim, roll, ang_deg, L=24.0, seed=0):
    rng = np.random.default_rng(seed)
    cv2.setRNGSeed(seed)
    R, t = rd.pose_from(0.75, tilt, azim, roll)
    img, _ = rd.render(st.module_matrix(tid), 0.1, K, R, t, np.full((H, W), 128, np.uint8), rng, noise=0)
    n = int(np.ceil(L)) | 1
    ker = np.zeros((n + 2, n + 2), np.float32)
    c = (n + 1) / 2.0
    a = np.deg2rad(ang_deg)
    d = np.array([np.cos(a), np.sin(a)]) * L / 2
    cv2.line(ker, tuple(np.round((c - d) * 16).astype(int)), tuple(np.round((c + d) * 16).astype(int)),
             1.0, 1, cv2.LINE_AA, 4)
    img = cv2.filter2D(img, -1, ker / ker.sum())
    n16 = np.empty(img.shape, np.int16)
    cv2.randn(n16, 0, 2.0)
    return cv2.add(img, n16, dtype=cv2.CV_8U), t


def _modq_of(template_row):
    """A 12 x 12 `modq` whose inner 8 x 8 is the given template (what _blurdec looks at)."""
    modq = np.full((st._MQ, st._MQ), 128.0, np.float32)
    modq[2:-2, 2:-2] = 128.0 + 60.0 * template_row.reshape(8, 8)
    return modq


def test_every_template_decodes_to_its_own_id_and_rotation():
    tb = st._blurdec_tables()
    assert tb["T"].shape == (36, 128, 64)
    for a in range(0, 36, 5):                       # a few of the 36 blur directions / lengths
        for j in range(128):
            assert st._blurdec(_modq_of(tb["T"][a, j])) == (int(tb["ids"][j]), tb["ks"][j])


def test_random_grids_are_rarely_decoded():
    # the margin (0.12) is what keeps unstructured grids out: 6 of these 300 pass it, almost all stay None
    rng = np.random.default_rng(3)
    hits = sum(st._blurdec(rng.uniform(0, 255, (st._MQ, st._MQ)).astype(np.float32))[0] >= 0 for _ in range(300))
    assert hits <= 9


@pytest.mark.parametrize("tid,tilt,azim,roll,ang", [(3, 0, 0, 0, 0), (5, 30, 100, 10, 5), (20, 20, 50, 5, 170)])
def test_strong_blur_along_the_frame_is_decoded_by_templates(monkeypatch, tid, tilt, azim, roll, ang):
    img, t = _blurred(tid, tilt, azim, roll, ang)
    calls = []
    real = st._blurdec
    monkeypatch.setattr(st, "_blurdec", lambda modq: calls.append(real(modq)) or calls[-1])
    dets = st.detect(img)
    assert [d.id for d in dets] == [tid]
    assert any(c[0] == tid for c in calls)          # it went through the template decode (main drops these frames)
    assert dets[0].hamming == 0 and dets[0].fit >= st._BLURDEC_MIN_FIT and dets[0].blur[1] > 0.5
    _, tt = dets[0].pose(K, None, 0.1)
    assert np.linalg.norm(tt.ravel() - t) < 0.02


def test_no_template_decode_without_refine_and_clean_tag_unchanged():
    img, _ = _blurred(5, 30, 100, 10, 5)
    st._BLURDEC.clear()
    assert st.detect(img, refine=False) == []        # frame check failed and refine=False: dropped before any template use
    assert not st._BLURDEC
    img, _ = _blurred(5, 30, 100, 10, 0, L=1.0)      # (almost) no blur: decoded exactly, no template result is used
    dets = st.detect(img)
    assert [d.id for d in dets] == [5] and dets[0].hamming == 0


@pytest.mark.parametrize("tid,tilt,azim,roll,ang", [(3, 0, 0, 0, 0), (5, 30, 100, 10, 5), (20, 20, 50, 5, 170)])
def test_template_decode_is_dropped_when_the_dense_fit_is_below_the_gate(monkeypatch, tid, tilt, azim, roll, ang):
    # #78: the d.fit gate (_BLURDEC_MIN_FIT) applies to template-decoded detections (a false `elif weak and (...)`
    # falls through to the `elif blurdec` gate); guard it so a refactor of that chain cannot drop it
    img, _ = _blurred(tid, tilt, azim, roll, ang)
    dets = st.detect(img, strong_blur=False, far_tags=False)
    assert [d.id for d in dets] == [tid]
    fit = dets[0].fit
    monkeypatch.setattr(st, "_BLURDEC_MIN_FIT", fit - 1e-4)
    assert [d.id for d in st.detect(img, strong_blur=False, far_tags=False)] == [tid]
    monkeypatch.setattr(st, "_BLURDEC_MIN_FIT", fit + 1e-4)
    assert st.detect(img, strong_blur=False, far_tags=False) == []      # (the look of strong_blur takes other corners, which fit better)
