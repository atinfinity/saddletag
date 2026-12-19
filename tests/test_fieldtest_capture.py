"""fieldtest/capture.py without a camera: an image folder or a video file as input, headless (numpy + cv2 only)."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fieldtest"))
import capture  # noqa: E402
import score  # noqa: E402
import sheet  # noqa: E402

LAY = sheet.layout(size_mm=40, per_system=4)


def _frames(n):
    page = sheet.render(LAY, 3.0)
    h, w = page.shape
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    rng = np.random.default_rng(0)
    out = []
    for i in range(n):
        dst = np.float32([[60, 50], [900, 30], [930, 650], [40, 620]]) + i * 2.0
        img = cv2.warpPerspective(page, cv2.getPerspectiveTransform(src, dst), (960, 680), flags=cv2.INTER_AREA,
                                  borderValue=110)
        img = np.clip(img * 0.75 + 30 + rng.normal(0, 1.5, img.shape), 0, 255).astype(np.uint8)
        out.append(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
    return out


def _check_log(out, n):
    lines = [json.loads(s) for s in (out / "frames.jsonl").read_text().splitlines()]
    assert len(lines) == n
    for r in lines:
        assert (out / r["file"]).exists()
        assert "t" in r and "exposure" in r and r["exposure"] is None        # files carry no exposure
        found = {(d["system"], d["id"]) for d in r["detections"]}
        assert {("saddletag", i) for i in range(4)} <= found and {("aruco", i) for i in range(4)} <= found
    return lines


def test_image_folder_headless(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    for i, f in enumerate(_frames(3)):
        cv2.imwrite(str(src / f"{i}.png"), f)
    out = tmp_path / "out"
    assert capture.main(["--input", str(src), "--out", str(out), "--headless", "--save", "all", "--no-apriltag"]) == 0
    _check_log(out, 3)
    # score.py reads the capture folder directly
    _, js = score.score([out], apriltag=False)
    assert js["inputs"][0]["frames"] == 3 and js["inputs"][0]["systems"]["aruco"]["rate"] == 1.0


def test_video_headless_with_pose(tmp_path):
    vid = tmp_path / "clip.avi"
    frames = _frames(4)
    wr = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, frames[0].shape[1::-1])
    if not wr.isOpened():
        pytest.skip("no MJPG writer in this OpenCV build")
    for f in frames:
        wr.write(f)
    wr.release()
    cal = tmp_path / "calib.json"
    cal.write_text(json.dumps({"model": "brown", "K": [[800, 0, 480], [0, 800, 340], [0, 0, 1]],
                               "dist": [0, 0, 0, 0, 0], "size": [960, 680], "rms": 0.2, "n_images": 15}))
    out = tmp_path / "out"
    assert capture.main(["--input", str(vid), "--out", str(out), "--headless", "--save", "all", "--no-apriltag",
                         "--calib", str(cal), "--size-mm", "40"]) == 0
    lines = _check_log(out, 4)
    assert [r["t"] for r in lines] == pytest.approx([0.0, 0.1, 0.2, 0.3], abs=1e-3)      # video time [s]
    d = lines[0]["detections"][0]
    assert len(d["tvec_mm"]) == 3 and d["tvec_mm"][2] > 0


def test_headless_needs_input():
    with pytest.raises(SystemExit):
        capture.main(["--headless"])


def test_recorder_video(tmp_path):
    rec = capture.Recorder(tmp_path)
    f = _frames(1)[0]
    rec.start_video(f, 10.0)
    for i in range(3):
        rec.write_video(f, {"t": i / 10, "exposure": -6.0, "gain": None})
    rec.stop_video()
    vids = list(tmp_path.glob("video_000.*[!l]"))
    assert vids and cv2.VideoCapture(str(vids[0])).isOpened()
    log = [json.loads(s) for s in (tmp_path / "video_000.jsonl").read_text().splitlines()]
    assert [r["exposure"] for r in log] == [-6.0] * 3


def test_load_calib_and_undistort(tmp_path):
    import common
    K = [[500, 0, 320], [0, 500, 240], [0, 0, 1]]
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"model": "fisheye", "K": K, "dist": [0.1, 0.01, 0, 0], "size": [640, 480]}))
    c = common._load_calib(p)
    pts = np.array([[320.0, 240.0], [600.0, 400.0]])
    u = common.undistort(pts, c)
    assert np.allclose(u[0], pts[0]) and np.linalg.norm(u[1] - pts[0]) > np.linalg.norm(pts[1] - pts[0])
    p.write_text(json.dumps({"model": "fisheye", "K": K, "dist": [0.1], "size": [640, 480]}))
    with pytest.raises(ValueError):
        common._load_calib(p)
