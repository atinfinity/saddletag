"""fieldtest/capture.py without a camera: an image folder or a video file as input, headless (numpy + cv2 only)."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "fieldtest"))
import calib  # noqa: E402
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
    calib.save_calib(cal, "brown", [[800, 0, 480], [0, 800, 340], [0, 0, 1]], [0, 0, 0, 0, 0], (960, 680), 0.2, 15)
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
    calib.save_calib(p, "fisheye", K, [0.1, 0.01, 0, 0], (640, 480), 0.3, 12)
    c = common.load_calib(p)
    pts = np.array([[320.0, 240.0], [600.0, 400.0]])
    u = common.undistort(pts, c)
    assert np.allclose(u[0], pts[0]) and np.linalg.norm(u[1] - pts[0]) > np.linalg.norm(pts[1] - pts[0])
    for bad in ({"model": "fisheye", "K": K, "dist": [0.1], "size": [640, 480], "rms": 0.3, "n_images": 12},
                {"model": "brown", "K": K, "dist": [0] * 5, "size": [640, 480]},          # no rms / n_images
                "not json"):
        p.write_text(bad if isinstance(bad, str) else json.dumps(bad))
        with pytest.raises(ValueError, match="calibration file"):
            common.load_calib(p)
    with pytest.raises(ValueError, match="cannot read"):
        common.load_calib(tmp_path / "missing.json")


def test_cli_errors_without_traceback(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    for args in (["--calib", str(bad), "--size-mm", "40"], ["--gamma", "sRGBx"]):
        with pytest.raises(SystemExit) as e:
            capture.main(["--input", str(tmp_path), "--headless", *args])
        assert e.value.code == 2
    err = capsys.readouterr().err
    assert "bad calibration file" in err and "--gamma must be" in err
    assert score.main([str(tmp_path), "--calib", str(bad)]) == 1


def test_rerun_into_same_folder_keeps_earlier_frames(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    imgs = _frames(3)
    for i, f in enumerate(imgs[:2]):
        cv2.imwrite(str(src / f"{i}.png"), f)
    out = tmp_path / "out"
    args = ["--input", str(src), "--out", str(out), "--headless", "--save", "all", "--no-apriltag"]
    assert capture.main(args) == 0
    first = (out / "frames" / "00000.png").read_bytes()
    cv2.imwrite(str(src / "2.png"), imgs[2])
    assert capture.main(args) == 0                             # 3 more frames, numbered after the first 2
    assert (out / "frames" / "00000.png").read_bytes() == first
    lines = [json.loads(s) for s in (out / "frames.jsonl").read_text().splitlines()]
    assert [r["file"] for r in lines] == [f"frames/{i:05d}.png" for i in range(5)]
    assert sorted(p.name for p in (out / "frames").iterdir()) == [f"{i:05d}.png" for i in range(5)]
    rec = capture.Recorder(out)
    rec.start_video(imgs[0], 10.0)
    rec.stop_video()
    rec = capture.Recorder(out)
    assert rec.next == 5 and rec.nvideo == 1                    # the next video does not overwrite video_000


def test_camera_opens_at_the_calibrated_size(tmp_path, monkeypatch):
    cal = tmp_path / "calib.json"
    calib.save_calib(cal, "brown", [[1400, 0, 960], [0, 1400, 540], [0, 0, 1]], [0, 0, 0, 0, 0], (1920, 1080),
                     0.3, 20)
    got = []
    monkeypatch.setattr(capture, "run", lambda source, out, c, size_mm, headless, save, gamma, apriltag,
                        width, height, fps, raw, tilted: got.append((width, height)) or (0, 0, 0))
    assert capture.main(["--calib", str(cal), "--size-mm", "38"]) == 0
    assert capture.main(["--calib", str(cal), "--size-mm", "38", "--width", "1280", "--height", "720"]) == 0
    assert capture.main([]) == 0
    assert got == [(1920, 1080), (1280, 720), (1280, 720)]


def test_tilted_option_reaches_detect(tmp_path, monkeypatch):
    """--tilted (capture.py, score.py) runs SaddleTag with detect(tilted=True); without it the argument is not passed."""
    import saddletag as st
    src = tmp_path / "in"
    src.mkdir()
    cv2.imwrite(str(src / "0.png"), _frames(1)[0])
    seen = []
    real = st.detect
    monkeypatch.setattr(st, "detect", lambda gray, **kw: seen.append(kw.get("tilted", False)) or real(gray, **kw))
    for flag, want in (([], False), (["--tilted"], True)):
        seen.clear()
        assert capture.main(["--input", str(src), "--out", str(tmp_path / f"o{want}"), "--headless", "--no-apriltag",
                             *flag]) == 0
        assert seen and seen[0] is want       # crops of a second look call detect again, without it
        seen.clear()
        assert score.main([str(src), "--no-apriltag", *flag]) == 0
        assert seen and seen[0] is want       # crops of a second look call detect again, without it
