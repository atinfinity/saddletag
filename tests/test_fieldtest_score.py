"""fieldtest/score.py on synthetic image sequences: the sheet of sheet.py seen by a pinhole camera, then held
still (with known sub-pixel jitter) or blurred more and more. numpy + cv2 only; AprilTag parts need pupil_apriltags."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fieldtest"))
import score  # noqa: E402
import sheet  # noqa: E402

W, H, F = 1024, 768, 900.0
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])
PX_PER_MM = 4.0
LAY = sheet.layout(size_mm=40, per_system=4)


def _view():
    """The sheet 600 mm in front of the camera, tilted 20 degrees: page image -> camera image (gray float)."""
    page = sheet.render(LAY, PX_PER_MM)
    R, _ = cv2.Rodrigues(np.array([np.radians(20), np.radians(8), 0.0]))
    w, h = LAY["page_mm"]
    t = np.array([0, 0, 600.0]) - R @ np.array([w / 2, h / 2, 0])          # page centre on the optical axis
    Hm = K @ np.c_[R[:, 0], R[:, 1], t] @ np.diag([1 / PX_PER_MM, 1 / PX_PER_MM, 1])
    img = cv2.warpPerspective(page, Hm, (W, H), flags=cv2.INTER_AREA, borderValue=110)
    return img.astype(np.float32) * 0.75 + 30          # paper ~220, ink ~30


VIEW = _view()


def _frame(rng, blur=0.0, shift=(0.0, 0.0), noise=1.5):
    img = VIEW
    if shift != (0.0, 0.0):
        img = cv2.warpAffine(img, np.float32([[1, 0, shift[0]], [0, 1, shift[1]]]), (W, H),
                             flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    return np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)


def _write(folder, imgs):
    folder.mkdir()
    for i, im in enumerate(imgs):
        cv2.imwrite(str(folder / f"{i:03d}.png"), im)
    return folder


def _calib(tmp_path):
    p = tmp_path / "calib.json"
    p.write_text(json.dumps({"model": "brown", "K": K.tolist(), "dist": [0, 0, 0, 0, 0], "size": [W, H],
                             "rms": 0.1, "n_images": 20}))
    return p


def _rows(md):
    """Table rows of a markdown text: every row of a table must have as many cells as its header."""
    tables, cur = [], []
    for line in md.splitlines() + [""]:
        if line.startswith("|"):
            cur.append(line)
        elif cur:
            tables.append(cur)
            cur = []
    for t in tables:
        assert len({r.count("|") for r in t}) == 1, t
    return tables


def test_static_rates_and_spread(tmp_path):
    rng = np.random.default_rng(1)
    sig = 0.5                                        # px, per axis
    shifts = rng.normal(0, sig, (8, 2))
    shifts -= shifts.mean(0)
    folder = _write(tmp_path / "static", [_frame(rng, shift=tuple(s)) for s in shifts])
    md, js = score.score([folder], "static", calib=_calib(tmp_path), apriltag=False)
    _rows(md)
    res = js["inputs"][0]
    assert res["frames"] == 8
    true_px = float(np.sqrt(shifts.var(0).sum()))
    for s in ("saddletag", "saddletag_linear", "aruco"):
        e = res["systems"][s]
        assert e["rate"] == 1.0 and e["wrong_id"] == 0
        assert e["rel_mm_median"] < 0.6                       # all tags move together: relative positions keep
        stt = e["static"]
        assert len(stt["tags"]) == 4
        assert stt["center_px_std"] == pytest.approx(true_px, rel=0.2)
        # an image shift of d px moves the tag sideways by d * Z / f (the depth of one tag is noisier)
        for t in stt["tags"].values():
            sx, sy, _ = t["pos_mm_std_xyz"]
            assert np.hypot(sx, sy) == pytest.approx(true_px * t["dist_mm"] / F, rel=0.35)
        assert stt["pos_mm_std"] >= np.hypot(sx, sy)
        assert stt["ang_deg_std"] < 0.5
        assert 550 < stt["dist_mm"] < 700
    assert "| SaddleTag (linear) | 4 |" in md


def test_static_without_motion_is_tight(tmp_path):
    rng = np.random.default_rng(2)
    folder = _write(tmp_path / "still", [_frame(rng) for _ in range(5)])
    _, js = score.score([folder], "static", apriltag=False)
    for s in ("saddletag", "aruco"):
        stt = js["inputs"][0]["systems"][s]["static"]
        assert stt["center_px_std"] < 0.1
        assert stt["pos_mm_std"] is None                       # no calibration: no pose


SHAKE = (0.0, 0.0, 0.7, 1.5, 3.0, 6.0, 14.0, 14.0)


def test_shake_blur_levels_and_rates(tmp_path):
    rng = np.random.default_rng(3)
    folder = _write(tmp_path / "shake", [_frame(rng, blur=b) for b in SHAKE])
    md, js = score.score([folder], "shake", apriltag=False)
    tables = _rows(md)
    assert len(tables) == 2
    res = js["inputs"][0]
    lv = [f["blur_level"] for f in res["frames_detail"]]
    assert lv[0] == pytest.approx(1.0, abs=0.1)
    assert all(b >= a - 0.05 for a, b in zip(lv, lv[1:]))      # more blur -> higher level
    assert lv[-1] > 4
    bins = res["shake"]["bins"]
    assert sum(b["frames"] for b in bins) == len(SHAKE)
    for s in ("saddletag", "aruco"):
        assert bins[0]["systems"][s]["rate"] == 1.0
        assert bins[0]["systems"][s]["rel_mm_median"] < 0.5
        assert bins[-1]["systems"][s]["rate"] < 1.0             # 14 px blur loses tags
    # with and without set_gamma on the same frames: both reported
    assert set(res["systems"]) >= {"saddletag", "saddletag_linear", "aruco"}


def test_wrong_layout_counts_wrong_ids(tmp_path):
    rng = np.random.default_rng(4)
    folder = _write(tmp_path / "f", [_frame(rng)])
    small = sheet.layout(size_mm=40, per_system=2)                # the frames show IDs 0-3, the layout only 0-1
    lay = tmp_path / "sheet.json"
    lay.write_text(json.dumps(small))
    _, js = score.score([folder], layout=lay, apriltag=False)
    e = js["inputs"][0]["systems"]["aruco"]
    assert e["rate"] == 1.0 and e["wrong_id"] == 2


def test_apriltag_static(tmp_path):
    pytest.importorskip("pupil_apriltags")
    rng = np.random.default_rng(5)
    folder = _write(tmp_path / "a", [_frame(rng) for _ in range(3)])
    _, js = score.score([folder], "static")
    e = js["inputs"][0]["systems"]["apriltag"]
    assert e["rate"] == 1.0 and e["static"]["center_px_std"] < 0.15


def test_cli_writes_md_and_json(tmp_path):
    rng = np.random.default_rng(6)
    folder = _write(tmp_path / "c", [_frame(rng) for _ in range(2)])
    assert score.main([str(folder), "--no-apriltag", "--out", str(tmp_path / "r" / "res")]) == 0
    assert (tmp_path / "r" / "res.md").read_text().startswith("# ")
    js = json.loads((tmp_path / "r" / "res.json").read_text())
    assert js["inputs"][0]["systems"]["saddletag"]["rate"] == 1.0


def test_lens_distortion_is_removed_with_calib(tmp_path):
    D = np.array([-0.25, 0.08, 0, 0, 0])
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    und = cv2.undistortPoints(np.c_[xs.ravel(), ys.ravel()].reshape(-1, 1, 2), K, D, P=K).reshape(H, W, 2)
    rng = np.random.default_rng(7)
    imgs = [cv2.remap(_frame(rng), und[..., 0], und[..., 1], cv2.INTER_LINEAR, borderValue=110) for _ in range(2)]
    folder = _write(tmp_path / "d", imgs)
    cal = tmp_path / "c.json"
    cal.write_text(json.dumps({"model": "brown", "K": K.tolist(), "dist": D.tolist(), "size": [W, H]}))
    _, raw = score.score([folder], apriltag=False)
    _, fixed = score.score([folder], calib=cal, apriltag=False)
    a = raw["inputs"][0]["systems"]["saddletag"]["rel_mm_median"]
    b = fixed["inputs"][0]["systems"]["saddletag"]["rel_mm_median"]
    assert fixed["inputs"][0]["systems"]["saddletag"]["rate"] == 1.0
    assert b < 0.3 and a > 2 * b
