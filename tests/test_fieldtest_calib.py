"""fieldtest/calibrate.py と calib.py のテスト。真値の K と歪みでチェッカーボードを合成して校正し、真値に近いかを見る。

画像は出力画素ごとに歪みの逆で正規化座標へ戻し、ボード平面との交点のマスの色を引く（SS x SS = 3x3 の副画素で平均）。
numpy と cv2 だけで動く。
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fieldtest"))
import calib  # noqa: E402
import calibrate  # noqa: E402
import checkerboard  # noqa: E402

W, H = 640, 480
PATTERN = (9, 6)
SQUARE = 20.0    # mm
SS = 3
_CRIT = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 40, 1e-12)

BROWN_K = np.array([[520.0, 0, 322.0], [0, 518.0, 236.0], [0, 0, 1]])
BROWN_D = np.array([-0.28, 0.09, 0.0008, -0.0005, 0.0])
FISH_K = np.array([[260.0, 0, 318.0], [0, 260.0, 243.0], [0, 0, 1]])
FISH_D = np.array([0.03, -0.01, 0.004, -0.001])


def _unproject(model, K, D, uv):
    uv = np.ascontiguousarray(uv, np.float64).reshape(-1, 1, 2)
    if model == "brown":
        return cv2.undistortPoints(uv, K, D, None, None, None, _CRIT).reshape(-1, 2)
    return cv2.fisheye.undistortPoints(uv, K, D, criteria=_CRIT).reshape(-1, 2)


def _project(model, K, D, P):
    P = np.asarray(P, float).reshape(-1, 1, 3)
    if model == "brown":
        return cv2.projectPoints(P, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)
    return cv2.fisheye.projectPoints(P, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)


def _rays(model, K, D):
    """副画素ごとの正規化座標（姿勢によらないので 1 回だけ求める）。"""
    ys, xs = np.mgrid[0:H * SS, 0:W * SS]
    uv = np.c_[(xs.ravel() + 0.5) / SS - 0.5, (ys.ravel() + 0.5) / SS - 0.5]
    return _unproject(model, K, D, uv)


def _render(xy, R, t):
    """ボード（交点 PATTERN、1 マス SQUARE、周りに白 1 マス、その外は灰色）を写した画像。"""
    # 平面 z=0 の点 (X, Y) は R[:, :2] @ (X, Y) + t。光線 (x, y, 1) との交点はホモグラフィの逆
    Hm = np.c_[R[:, 0], R[:, 1], t]
    q = np.c_[xy, np.ones(len(xy))] @ np.linalg.inv(Hm).T
    ok = q[:, 2] > 0
    X, Y = q[:, 0] / q[:, 2], q[:, 1] / q[:, 2]
    # 交点 (0,0) は左上の内側の交点。マスの添字は floor(X / SQUARE)
    i, j = np.floor(X / SQUARE), np.floor(Y / SQUARE)
    inside = ok & (i >= -1) & (i < PATTERN[0]) & (j >= -1) & (j < PATTERN[1])
    border = ok & (i >= -2) & (i <= PATTERN[0]) & (j >= -2) & (j <= PATTERN[1])
    v = np.full(len(xy), 128.0)
    v[border] = 220.0
    v[inside & ((i + j) % 2 == 0)] = 30.0
    img = v.reshape(H * SS, W * SS)
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    img = cv2.GaussianBlur(img, (0, 0), 0.5)
    img += np.random.default_rng(0).normal(0, 1.0, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _outline():
    """白い縁の外周（ボード座標、mm）。歪みで曲がるので辺の上に点を並べる。"""
    a, bx, by = -2 * SQUARE, PATTERN[0] * SQUARE, PATTERN[1] * SQUARE
    s = np.linspace(0, 1, 30, endpoint=False)
    return np.r_[np.c_[a + (bx - a) * s, np.full_like(s, a)], np.c_[np.full_like(s, bx), a + (by - a) * s],
                 np.c_[bx - (bx - a) * s, np.full_like(s, by)], np.c_[np.full_like(s, a), by - (by - a) * s]]


def _poses(model, K, D, n, z):
    """ボードの中心が画面のあちこちに来て、いろいろな向きに傾いた姿勢。z はボードの中心までの視線方向の奥行き（mm）。
    ボードは白い縁まで画面に収める
    （一部が切れると、端のマスと白い縁の角を交点と取り違えることがある）。"""
    rng = np.random.default_rng(5)
    center = np.array([(PATTERN[0] - 1) * SQUARE / 2, (PATTERN[1] - 1) * SQUARE / 2, 0.0])
    edge = np.c_[_outline(), np.zeros(len(_outline()))]
    targets = [(0.5, 0.5), (0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75), (0.5, 0.25), (0.5, 0.75),
               (0.25, 0.5), (0.75, 0.5), (0.4, 0.45), (0.6, 0.55), (0.5, 0.5)]
    out = []
    for k in range(n):
        u, v = targets[k % len(targets)]
        ray = _unproject(model, K, D, [[u * W, v * H]])[0]
        d = np.array([ray[0], ray[1], 1.0])
        axis = np.cross([0.0, 0.0, 1.0], d / np.linalg.norm(d))
        face = cv2.Rodrigues(axis / max(np.linalg.norm(axis), 1e-12) * np.arcsin(min(np.linalg.norm(axis), 1.0)))[0]
        for _ in range(200):
            # 視線に正対させてから傾ける（撮るときと同じく、画面の端でもボードをカメラに向ける）
            a = np.deg2rad(rng.uniform([-35, -35, -20], [35, 35, 20]))
            R = face @ cv2.Rodrigues(a)[0]
            t = d * rng.uniform(*z) - R @ center
            P = edge @ R.T + t
            if (P[:, 2] <= 0).any():
                continue
            uv = _project(model, K, D, P)
            if uv.min() >= 3 and uv[:, 0].max() <= W - 4 and uv[:, 1].max() <= H - 4:
                out.append((R, t))
                break
    assert len(out) == n
    return out


def _write_views(folder, model, K, D, z, n=12):
    folder.mkdir()
    xy = _rays(model, K, D)
    for k, (R, t) in enumerate(_poses(model, K, D, n, z)):
        cv2.imwrite(str(folder / f"v{k:02d}.png"), _render(xy, R, t))


def _map_error(model, K, D, K2, D2, folder):
    """ボードの交点が写った範囲（全画像の交点の凸包）の格子点を、真値で正規化座標へ戻して推定値で投影し直したときの
    ずれ（px、最大）。交点のない画像の隅は外挿になるので見ない。"""
    found, _ = calibrate.load_folder(folder, PATTERN)
    hull = cv2.convexHull(np.concatenate([c for _, c in found]).astype(np.float32))
    ys, xs = np.mgrid[0:H:10, 0:W:10]
    uv = np.c_[xs.ravel(), ys.ravel()].astype(float)
    uv = uv[[cv2.pointPolygonTest(hull, (float(x), float(y)), False) >= 0 for x, y in uv]]
    assert len(uv) > 0.5 * (H // 10) * (W // 10)
    xy = _unproject(model, K, D, uv)
    back = _project(model, K2, D2, np.c_[xy, np.ones(len(xy))])
    return float(np.abs(back - uv).max())


@pytest.mark.parametrize("model,K,D,z", [("brown", BROWN_K, BROWN_D, (330, 450)),
                                         ("fisheye", FISH_K, FISH_D, (200, 270))])
def test_calibrate_recovers_truth(tmp_path, capsys, model, K, D, z):
    folder = tmp_path / "imgs"
    _write_views(folder, model, K, D, z)
    out = tmp_path / "calib.json"
    rc = calibrate.main([str(folder), "--board", "9x6", "--square-mm", str(SQUARE), "--model", model, "-o", str(out)])
    assert rc == 0
    text = capsys.readouterr().out
    assert "再投影誤差 RMS" in text and "画像ごとの誤差" in text
    c = calib.load_calib(out)
    assert c["model"] == model and c["size"] == (W, H)
    assert c["n_images"] >= 10
    assert c["rms"] < 0.3
    np.testing.assert_allclose(c["K"][[0, 1], [0, 1]], K[[0, 1], [0, 1]], rtol=0.01)
    np.testing.assert_allclose(c["K"][:2, 2], K[:2, 2], atol=3.0)
    assert abs(c["dist"][0] - D[0]) < 0.02
    assert _map_error(model, K, D, c["K"], c["dist"], folder) < 1.0


def test_find_corners_on_generated_board():
    g = checkerboard.board_image(PATTERN, 20)
    c = calibrate.find_corners(g, PATTERN)
    assert c is not None and c.shape == (PATTERN[0] * PATTERN[1], 2)
    # 交点は (1 + i) マス目の境界。画素の中心が整数座標なので境界は 20k - 0.5
    exp = calibrate.board_points(PATTERN, 20)[:, :2] + 2 * 20 - 0.5
    # 並びも見る。このボード（10x7 マス）は 180° 回すと同じ形なので、OpenCV は逆順で返すことがある
    # （逆順は板を 180° 回したのと同じで、校正には効かない）
    d = min(np.abs(c - exp).max(), np.abs(c - exp[::-1]).max())
    assert d < 0.5


def _frame(board_px=None, seed=0):
    """ボードの無い（board_px を渡すとボードを貼った）1280x720 の灰色画像。模様と雑音入り。"""
    rng = np.random.default_rng(seed)
    g = cv2.GaussianBlur(rng.uniform(0, 255, (720, 1280)).astype(np.float32), (0, 0), 8)
    g = cv2.normalize(g, None, 40, 220, cv2.NORM_MINMAX) + rng.normal(0, 3, (720, 1280))
    g = np.clip(g, 0, 255).astype(np.uint8)
    if board_px:
        b = checkerboard.board_image(PATTERN, board_px)
        g[100:100 + b.shape[0], 200:200 + b.shape[1]] = b
    return g


def test_find_corners_preview():
    assert calibrate.find_corners_preview(_frame(), PATTERN) is None
    g = _frame(board_px=30)
    fast = calibrate.find_corners_preview(g, PATTERN)
    full = calibrate.find_corners(g, PATTERN)
    assert fast is not None and full is not None and fast.shape == full.shape
    # 縮小画像で探した交点も、元の画素座標で 1.5 px 以内（並びは逆のことがある）
    assert min(np.abs(fast - full).max(), np.abs(fast - full[::-1]).max()) < 1.5


@pytest.mark.parametrize("args", [["--square-mm", "0"], ["--square-mm", "-5"], ["--square-mm", "nan"],
                                  ["--square-mm", "abc"], ["--square-mm", "25", "--max-err", "0"],
                                  ["--square-mm", "25", "--min-images", "0"],
                                  ["--square-mm", "25", "--min-images", "2.5"]])
def test_calibrate_rejects_bad_numbers(tmp_path, capsys, args):
    with pytest.raises(SystemExit) as e:
        calibrate.main([str(tmp_path), *args])
    assert e.value.code == 2
    assert "argument" in capsys.readouterr().err


@pytest.mark.parametrize("args", [["--square-mm", "0"], ["--square-mm", "-25"], ["--dpi", "0"]])
def test_checkerboard_rejects_bad_numbers(tmp_path, args):
    with pytest.raises(SystemExit) as e:
        checkerboard.main([*args, "-o", str(tmp_path / "b.pdf")])
    assert e.value.code == 2
    assert not (tmp_path / "b.pdf").exists()


@pytest.mark.parametrize("model, other", [("fisheye", "brown"), ("brown", "fisheye")])
def test_calibration_failure_is_a_clear_message(tmp_path, monkeypatch, model, other):
    # OpenCV が失敗するかどうかは版や CPU で変わるので、校正の関数に cv2.error を投げさせる
    def fail(*args, **kwargs):
        raise cv2.error("cv2.error: (-215:Assertion failed) fake failure")

    if model == "fisheye":
        monkeypatch.setattr(cv2.fisheye, "calibrate", fail)
    else:
        monkeypatch.setattr(cv2, "calibrateCamera", fail)
    pts = calibrate.board_points(PATTERN, 20)[:, :2] * 5 + 100
    monkeypatch.setattr(calibrate, "load_folder", lambda folder, pattern: ([(f"v{k}.png", pts) for k in range(8)], (W, H)))
    out = tmp_path / "calib.json"
    with pytest.raises(SystemExit) as e:
        calibrate.main([str(tmp_path), "--square-mm", "20", "--model", model, "-o", str(out)])
    msg = e.value.code
    assert isinstance(msg, str)      # 文字列の SystemExit は終了コード 1 で、トレースバックは出ない
    assert f"{model} の校正に失敗しました" in msg and f"--model {other}" in msg and "OpenCV:" in msg
    assert not out.exists()


def test_calibration_failure_exit_code(tmp_path):
    # 存在しないフォルダなど、main が文字列で SystemExit するときの終了コードを実際のプロセスで確かめる
    import subprocess  # noqa: PLC0415
    r = subprocess.run([sys.executable, str(Path(calibrate.__file__)), str(tmp_path / "none"), "--square-mm", "20"],
                       capture_output=True, text=True)
    assert r.returncode == 1 and "Traceback" not in r.stderr and "フォルダがありません" in r.stderr


def test_calib_roundtrip_and_validation(tmp_path):
    p = tmp_path / "c.json"
    calib.save_calib(p, "fisheye", FISH_K, FISH_D, (W, H), 0.12, 15)
    raw = json.loads(p.read_text())
    assert set(raw) == {"model", "K", "dist", "size", "rms", "n_images"}
    c = calib.load_calib(p)
    assert isinstance(c["K"], np.ndarray) and c["K"].shape == (3, 3)
    np.testing.assert_array_equal(c["dist"], FISH_D)
    assert c["size"] == (W, H) and c["n_images"] == 15
    with pytest.raises(ValueError):
        calib.save_calib(p, "fisheye", FISH_K, BROWN_D, (W, H), 0.1, 10)
    with pytest.raises(ValueError):
        calib.save_calib(p, "pinhole", FISH_K, FISH_D, (W, H), 0.1, 10)


def test_checkerboard_pdf_and_png(tmp_path):
    pdf = checkerboard.board_pdf(PATTERN, 25.0)
    assert pdf.startswith(b"%PDF-1.4") and pdf.rstrip().endswith(b"%%EOF")
    assert b"square 25 mm" in pdf
    with pytest.raises(ValueError):
        checkerboard.board_pdf(PATTERN, 60.0)
    png = tmp_path / "b.png"
    assert checkerboard.main(["--square-mm", "25.4", "--dpi", "100", "-o", str(png)]) == 0
    from PIL import Image
    im = Image.open(png)
    assert im.size == (12 * 100, 9 * 100)
    assert round(im.info["dpi"][0]) == 100
