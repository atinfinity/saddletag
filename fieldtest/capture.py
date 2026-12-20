"""Camera view for the field test: SaddleTag, AprilTag 36h11 and ArUco detections drawn over the image, and saving.
Based on .dev-flow/2/live.py.

    uv run --group bench python fieldtest/capture.py --camera 0 --calib calib.json --size-mm 40
    uv run python fieldtest/capture.py --input shots/            # image folder or video file instead of a camera
    uv run python fieldtest/capture.py --input clip.mp4 --headless --save all

Keys:  s = save this frame   r = start/stop saving every frame   v = start/stop recording a video
       space = pause   q / Esc = quit
With --calib the frames are undistorted before detection (as saddletag.detect expects); --raw turns that off.
Output (--out): frames/NNNNN.png with one line per saved frame in frames.jsonl (time t [s], exposure and gain as
the camera reports them or null, detections, and pose in mm with --calib), and video_NNN.mp4 with
video_NNN.jsonl (time and exposure of every recorded frame). score.py reads the output folder directly.
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def _next_index(out, pattern, log=None):
    """1 + the highest number in the names matching `pattern` (and in the files listed in `log`), or 0."""
    names = [p.name for p in out.glob(pattern)]
    if log and (out / log).exists():
        for line in (out / log).read_text().splitlines():
            try:
                names.append(Path(json.loads(line)["file"]).name)
            except (ValueError, KeyError, TypeError):
                continue
    nums = [int(m.group(1)) for m in (re.search(r"(\d+)", n) for n in names) if m]
    return max(nums) + 1 if nums else 0


class Recorder:
    """Saving of stills (frames/ + frames.jsonl) and videos (video_NNN.mp4 + .jsonl) into one folder."""

    def __init__(self, out):
        """An existing folder is continued: numbering starts after its highest frame and video, so an earlier run is
        never overwritten and frames.jsonl keeps one line per file."""
        self.out = Path(out)
        self.next, self.nvideo = _next_index(self.out, "frames/*.png", "frames.jsonl"), _next_index(self.out, "video_*")
        self.saved = 0              # frames saved by this run
        self.writer, self.vlog = None, None

    def save(self, frame, meta, dets_json):
        (self.out / "frames").mkdir(parents=True, exist_ok=True)
        name = f"frames/{self.next:05d}.png"
        cv2.imwrite(str(self.out / name), frame)
        rec = {"file": name, "source": meta["name"], "t": meta["t"], "exposure": meta["exposure"],
               "gain": meta["gain"], "detections": dets_json}
        with open(self.out / "frames.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        self.next += 1
        self.saved += 1

    def start_video(self, frame, fps):
        self.out.mkdir(parents=True, exist_ok=True)
        h, w = frame.shape[:2]
        base = self.out / f"video_{self.nvideo:03d}"
        self.writer = cv2.VideoWriter(str(base) + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not self.writer.isOpened():          # no mp4 encoder in this OpenCV build: Motion JPEG in AVI
            self.writer = cv2.VideoWriter(str(base) + ".avi", cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
        self.vlog = open(str(base) + ".jsonl", "w")
        self.nvideo += 1

    def write_video(self, frame, meta):
        self.writer.write(frame)
        self.vlog.write(json.dumps({"t": meta["t"], "exposure": meta["exposure"], "gain": meta["gain"]}) + "\n")

    def stop_video(self):
        if self.writer is not None:
            self.writer.release()
            self.vlog.close()
        self.writer, self.vlog = None, None

    @property
    def recording(self):
        return self.writer is not None


def run(source, out, calib=None, size_mm=None, headless=False, save="none", gamma="srgb", apriltag=True,
        width=1280, height=720, fps=None, raw=False, tilted=False):
    """Process every frame of `source` (see common.frames). Returns (frames, frames with a detection, saved).
    With a calibration the frames are undistorted before detection (raw=True: detect in the raw frame); the saved
    frames and videos are always the raw camera frames."""
    det = common.Detectors(apriltag=apriltag, gamma=gamma, tilted=tilted)
    und = common.Undistorter(calib) if calib is not None and not raw else None
    pcal = und.calib if und is not None else calib
    for m in det.missing:
        print("skipped:", m)
    rec = Recorder(out)
    cont = save == "all"
    is_cam = str(source).isdigit()
    if fps is None:
        fps = 30.0
        if not is_cam and Path(str(source)).is_file():
            cap = cv2.VideoCapture(str(source))
            fps = cap.get(cv2.CAP_PROP_FPS) or fps
            cap.release()
        elif not is_cam:
            fps = 10.0
    win = "fieldtest capture (s: save, r: save all, v: video, space: pause, q: quit)"
    n, hit, ms_avg, paused = 0, 0, None, False
    for frame, meta in common.frames(source, width, height):
        work = und(frame) if und is not None else frame
        t0 = time.perf_counter()
        dets = det.detect(work)
        ms = (time.perf_counter() - t0) * 1e3
        ms_avg = ms if ms_avg is None else 0.9 * ms_avg + 0.1 * ms
        n += 1
        hit += bool(dets)
        poses = {}
        if calib is not None and size_mm:
            for d in dets:
                poses[(d["system"], d["id"])] = common.pose(d, size_mm, pcal)
        dj = [common.det_json(d, poses.get((d["system"], d["id"]))) for d in dets]
        if rec.recording:
            rec.write_video(frame, meta)
        if cont:
            rec.save(frame, meta, dj)
        if headless:
            continue
        view = work.copy()
        info = {k: f"z {p[1][2]:.0f} mm" for k, p in poses.items()}
        common.draw_dets(view, dets, info)
        counts = "  ".join(f"{common.NAMES[s].split()[0]} {sum(d['system'] == s for d in dets)}" for s in det.systems)
        exp = "" if meta["exposure"] is None else f"  exp {meta['exposure']:g}"
        state = ("  REC" if cont else "") + ("  VIDEO" if rec.recording else "")
        h, w = frame.shape[:2]
        cv2.putText(view, f"{w}x{h}  {ms_avg:.0f} ms  {counts}  saved {rec.saved}{exp}{state}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255) if state else (255, 255, 0), 2, cv2.LINE_AA)
        cv2.imshow(win, view)
        wait = 1 if is_cam else max(1, int(1000 / fps))
        while True:
            k = cv2.waitKey(wait) & 0xFF
            if k in (ord("q"), 27):
                rec.stop_video()
                cv2.destroyAllWindows()
                return n, hit, rec.saved
            if k == ord(" "):
                paused = not paused
            if k == ord("r"):
                cont = not cont
            if k == ord("v"):
                if rec.recording:
                    rec.stop_video()
                else:
                    rec.start_video(frame, fps)
                    rec.write_video(frame, meta)
            if k == ord("s") and not cont:
                rec.save(frame, meta, dj)
            if not paused:
                break
    rec.stop_video()
    if not headless:
        cv2.destroyAllWindows()
    return n, hit, rec.saved


def main(argv=None):
    p = argparse.ArgumentParser(description="Camera view with SaddleTag / AprilTag / ArUco detections, and saving.")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    src.add_argument("--input", help="image folder, capture.py output folder or video file instead of a camera")
    p.add_argument("--out", default=None, help="output folder (default fieldtest/captures/<time>)")
    p.add_argument("--calib", help="calibration file (JSON of fieldtest/calibrate.py) for the distance display / pose")
    p.add_argument("--size-mm", type=float, default=None, help="black border of the tags [mm] (pose needs it)")
    p.add_argument("--raw", action="store_true", help="with --calib: detect in the raw frame (default: undistorted)")
    p.add_argument("--width", type=int, default=None,
                   help="camera frame width (default: the size in --calib, else 1280)")
    p.add_argument("--height", type=int, default=None,
                   help="camera frame height (default: the size in --calib, else 720)")
    p.add_argument("--fps", type=float, default=None, help="video fps (default: from the input, 30 for a camera)")
    p.add_argument("--gamma", default="srgb", help="SaddleTag set_gamma: srgb (default), rec709, a number or none")
    p.add_argument("--tilted", action="store_true",
                   help="SaddleTag with detect(tilted=True): also looks for tags at 70 degrees or more (a little slower)")
    p.add_argument("--no-apriltag", action="store_true", help="do not run AprilTag (it needs pupil_apriltags)")
    p.add_argument("--headless", action="store_true", help="no window: process the input once (not for a camera)")
    p.add_argument("--save", choices=("none", "all"), default="none", help="all = save every frame from the start")
    a = p.parse_args(argv)
    source = a.input if a.input is not None else str(a.camera)
    if a.headless and source.isdigit():
        p.error("--headless needs --input (a camera never ends)")
    if a.calib and not a.size_mm:
        p.error("--calib needs --size-mm (the black border of the tags)")
    g = a.gamma.lower()
    try:
        gamma = None if g == "none" else (g if g in ("srgb", "rec709") else float(g))
    except ValueError:
        p.error(f"--gamma must be srgb, rec709, none or a number, not {a.gamma!r}")
    out = a.out or str(Path(__file__).resolve().parent / "captures" / time.strftime("%Y%m%d-%H%M%S"))
    try:
        calib = common.load_calib(a.calib) if a.calib else None
    except ValueError as e:
        p.error(str(e))
    size = (calib or {}).get("size") or (1280, 720)          # open the camera at the calibrated size
    width = a.width if a.width is not None else int(size[0])
    height = a.height if a.height is not None else int(size[1])
    try:
        n, hit, saved = run(source, out, calib, a.size_mm, a.headless, a.save, gamma, not a.no_apriltag,
                            width, height, a.fps, a.raw, a.tilted)
    except (OSError, FileNotFoundError) as e:
        print(e, file=sys.stderr)
        return 1
    print(f"frames {n}, with a detection {hit}, saved {saved} -> {out if saved else '-'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
