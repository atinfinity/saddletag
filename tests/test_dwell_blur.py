"""#61: 直線ブレのモデルが合わないブレ(片端で静止してから動く dwell)で、PSF を推定して合わせ直す処理。"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmarks"))
import synth_shake as sh  # noqa: E402
import saddletag as st  # noqa: E402
from saddletag import render as rd  # noqa: E402

W, H, F = 1280, 720, 920.0
K = np.array([[F, 0, W / 2 - 0.5], [0, F, H / 2 - 0.5], [0, 0, 1]])
TID = 5


def _render(tilt, azim, roll, seed=0):
    rng = np.random.default_rng(seed)
    cv2.setRNGSeed(seed)
    R, t = rd.pose_from(0.75, tilt, azim, roll)
    img, _ = rd.render(st.module_matrix(TID), 0.1, K, R, t, np.full((H, W), 128, np.uint8), rng, noise=0)
    return img, R, rng


def _dwell():
    img, R, rng = _render(10, 0, 20)
    psf, _ = sh.make_psf("dwell", 24, rng, angle=0.0)
    return sh.apply_psf(img, psf, noise=2.0), R


def _sharp():
    img, _, _ = _render(30, 100, 10, seed=1)
    return img


def _line12():
    img, _, rng = _render(20, 40, 10, seed=2)
    psf, _ = sh.make_psf("line", 12, rng, angle=np.deg2rad(30))
    return sh.apply_psf(img, psf, noise=2.0)


def _rot_err(d, R):
    r, _ = d.pose(K, None, 0.1)
    Re, _ = cv2.Rodrigues(r)
    return np.degrees(np.arccos(np.clip((np.trace(Re.T @ R) - 1) / 2, -1, 1)))


def test_dwell_rotation():
    """片端で半分止まるブレ: 対称な直線のモデルでは回転が約 20° 外れる(変更前)。"""
    img, R = _dwell()
    ds = [d for d in st.detect(img) if d.id == TID]
    assert len(ds) == 1
    d = ds[0]
    assert d.blur[1] > 0.5 and d.fit < st.KERNEL_BELOW        # PSF の推定に回るフレーム
    assert _rot_err(d, R) < 5.0


def test_kernel_off_is_old_path(monkeypatch):
    """KERNEL_ROUNDS = 0 で切れる: 検出・blur・fit は同じで、corners だけが変わる。"""
    img, _ = _dwell()
    a = st.detect(img)
    monkeypatch.setattr(st, "KERNEL_ROUNDS", 0)
    b = st.detect(img)
    assert [d.id for d in a] == [d.id for d in b]
    assert [d.blur for d in a] == [d.blur for d in b] and [d.fit for d in a] == [d.fit for d in b]
    assert not np.array_equal(a[0].corners, b[0].corners)


def test_gate_closed_unchanged(monkeypatch):
    """門を通らない(鮮明、直線ブレ)フレームの corners は変更前と同じ。"""
    for img in (_sharp(), _line12()):
        a = st.detect(img)
        assert a and all(d.fit is None or d.fit >= st.KERNEL_BELOW or d.blur[1] <= 0.5 for d in a)
        monkeypatch.setattr(st, "KERNEL_ROUNDS", 0)
        b = st.detect(img)
        monkeypatch.undo()
        assert len(a) == len(b) and all(np.array_equal(x.corners, y.corners) for x, y in zip(a, b))


# 変更前(main a825275)の corners。門を通らないので 1 bit も変わらない。
MAIN_SHARP = [[[599.1710887096298, 292.11814632274366], [704.6541408779755, 306.55805682571423], [682.5916743016106, 431.5000831457397], [578.5610436917692, 409.0018274266312]]]
MAIN_LINE12 = [[[588.4071337948881, 288.8402069007136], [709.457739770732, 312.179330973388], [689.7395608942608, 428.9913305045261], [573.778580828394, 403.9560546332468]]]


def test_gate_closed_matches_main():
    for img, ref in ((_sharp(), MAIN_SHARP), (_line12(), MAIN_LINE12)):
        a = st.detect(img)
        assert [d.id for d in a] == [TID]
        assert np.array_equal(a[0].corners, np.array(ref[0]))


def test_kernel_estimate():
    """既知の非対称な核(線 13 px、露光の約半分が片端の 3 px)で畳み込んだ模様から、核の重心が 0.3 px 以内で戻る。
    (片寄りが強いほど、しきい値で線の側が削られて重心が端に寄る。この核で約 0.26 px。)"""
    img, _, rng = _render(10, 0, 20, seed=3)
    d = st.detect(img)[0]
    ker = np.zeros((21, 21), np.float32)
    ker[10, 4:17] = 1.0
    ker[10, 4:7] += 4.0
    ker /= ker.sum()
    blurred = cv2.filter2D(img, -1, cv2.flip(ker, -1), borderType=cv2.BORDER_REPLICATE)
    m = st._Model(blurred, d.id, d.H, 11.0, 1.0)
    assert m.ok
    k = m.kernel(12)
    r = k.shape[0] // 2
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    gx = (np.arange(21) - 10) @ ker.sum(0)
    assert abs((k * xx).sum() - gx) < 0.3 and abs((k * yy).sum()) < 0.3


MAIN_FISH = [[1117.7525367364412, 491.00310540007564], [1134.7168492651613, 449.21435329445],
             [1202.32129710353, 414.22176250840863], [1177.6152181988464, 459.79683606003]]


def _fisheye():
    """bench_distortion(seed 31)の fisheye180 edge 60、frame 37 の姿勢。ブレはないが、歪みのせいで直線ブレの
    fit が低く(約 0.94)PSF の推定の門を通る。ノイズの乱数種だけ固定する。"""
    import bench as B
    import bench_distortion as BD
    import synth_distort as sd
    names = [n for n, _ in BD.models()]
    model = dict(BD.models())["fisheye180"]
    rng = np.random.default_rng([31, names.index("fisheye180"), list(BD.BANDS).index("edge"), BD.SIDES.index(60)])
    for _ in range(38):
        R, t, _, _ = BD.sample_pose(model, "edge", 60, rng)
        sid = int(rng.integers(0, len(st.CODES)))
        rng.integers(0, 250)
    bg = rd.background(BD.W, BD.H, np.random.default_rng(31))
    cv2.setRNGSeed(0)
    img, _ = sd.render_distorted(st.module_matrix(sid), B.SIZE, model, R, t, bg, blur=0.7, noise=2.0)
    return img, sid


def test_fisheye_kernel_rejected(monkeypatch):
    """レンズの歪みは 1 つの核で説明できない: 核のモデルの一致度が KERNEL_ACCEPT に届かず、main と同じ corners。
    門(KERNEL_ACCEPT)を外すと corners が変わる。"""
    img, sid = _fisheye()
    a = [d for d in st.detect(img) if d.id == sid]
    assert len(a) == 1 and a[0].blur[1] > 0.5 and a[0].fit < st.KERNEL_BELOW
    assert np.array_equal(a[0].corners, np.array(MAIN_FISH))
    monkeypatch.setattr(st, "KERNEL_ACCEPT", -1.0)
    b = [d for d in st.detect(img) if d.id == sid]
    assert not np.array_equal(b[0].corners, a[0].corners)
