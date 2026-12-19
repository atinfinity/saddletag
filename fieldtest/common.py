"""Shared parts of the field-test tools (sheet.py, capture.py, score.py): the three marker systems, their detectors,
frame sources (camera, image folder, video file), the calibration file and pose estimation.

Run the tools from the repository root, e.g. `uv run python fieldtest/score.py ...`; they import this file as `common`.
"""
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

import saddletag as st

# --- the three systems. Same dictionaries as benchmarks/bench.py.
SYSTEMS = ("saddletag", "apriltag", "aruco")
NAMES = {"saddletag": "SaddleTag", "saddletag_linear": "SaddleTag (linear)", "apriltag": "AprilTag 36h11",
         "aruco": "ArUco 6X6_250"}
ARUCO_DICT = cv2.aruco.DICT_6X6_250
APRIL_DICT = cv2.aruco.DICT_APRILTAG_36h11      # only for drawing; detection uses pupil_apriltags (AprilTag 3)
FRAME_MODULES = {"saddletag": st.M, "apriltag": 8, "aruco": 8}     # modules across the outer black border
COLORS = {"saddletag": (0, 220, 0), "saddletag_linear": (0, 160, 0), "apriltag": (255, 128, 0),
          "aruco": (0, 128, 255)}   # BGR
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm")


def base_system(system):
    """'saddletag_linear' (the same tags detected without set_gamma) -> 'saddletag'."""
    return "saddletag" if system.startswith("saddletag") else system


def tag_modules(system, tid):
    """k x k array (1 white / 0 black) of the tag from the outer edge of its black border (no quiet zone)."""
    if system == "saddletag":
        return st.module_matrix(tid)
    d = cv2.aruco.getPredefinedDictionary(ARUCO_DICT if system == "aruco" else APRIL_DICT)
    return (cv2.aruco.generateImageMarker(d, int(tid), 8, borderBits=1) > 127).astype(np.uint8)


# --- calibration file (format of #89). TODO: switch to the loader in fieldtest/calib.py once #89 is merged.
def _load_calib(path):
    """{"model": "brown" | "fisheye", "K": 3x3, "dist": [...], "size": [w, h], "rms", "n_images"} -> dict with
    K and dist as float64 arrays."""
    c = json.loads(Path(path).read_text())
    if c.get("model") not in ("brown", "fisheye"):
        raise ValueError(f"{path}: model must be 'brown' or 'fisheye', not {c.get('model')!r}")
    K = np.asarray(c["K"], np.float64)
    if K.shape != (3, 3):
        raise ValueError(f"{path}: K must be 3x3")
    dist = np.asarray(c.get("dist", []), np.float64).ravel()
    if c["model"] == "fisheye" and dist.size != 4:
        raise ValueError(f"{path}: a fisheye model needs 4 distortion coefficients, got {dist.size}")
    return {**c, "K": K, "dist": dist}


class Undistorter:
    """Removes the lens distortion of whole frames (saddletag.detect expects undistorted images). The output keeps
    the camera matrix K, so after it the points need no undistortion: use `self.calib` (dist = 0) for the pose."""

    def __init__(self, calib):
        self.src = calib
        self.calib = {**calib, "dist": np.zeros(0)}
        self.maps, self.shape = None, None

    def __call__(self, frame):
        h, w = frame.shape[:2]
        if self.maps is None or self.shape != (h, w):
            K, D = self.src["K"], self.src["dist"]
            size = self.src.get("size")
            if size and tuple(size) != (w, h):
                print(f"warning: calibration is for {size[0]}x{size[1]}, frames are {w}x{h}")
            if self.src["model"] == "fisheye":
                self.maps = cv2.fisheye.initUndistortRectifyMap(K, D.reshape(4, 1), np.eye(3), K, (w, h),
                                                                cv2.CV_16SC2)
            else:
                self.maps = cv2.initUndistortRectifyMap(K, D, None, K, (w, h), cv2.CV_16SC2)
            self.shape = (h, w)
        return cv2.remap(frame, *self.maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def undistort(pts, calib):
    """Image points (N x 2, px) -> the same points without lens distortion, still in px of K."""
    pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    if calib is None or not calib["dist"].size or not np.any(calib["dist"]):
        return pts.reshape(-1, 2)
    K = calib["K"]
    if calib["model"] == "fisheye":
        out = cv2.fisheye.undistortPoints(pts, K, calib["dist"].reshape(4, 1), P=K)
    else:
        out = cv2.undistortPoints(pts, K, calib["dist"], P=K)
    return out.reshape(-1, 2)


def pose(det, size_mm, calib):
    """(rvec, tvec [mm]) of a detection; tag frame as in saddletag: origin at the centre, x right, y down."""
    obj = np.c_[(det["obj"] - 0.5) * size_mm, np.zeros(len(det["obj"]))]
    img = undistort(det["img"], calib).reshape(-1, 1, 2)
    K = calib["K"]
    _, r, t = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_IPPE)
    r, t = cv2.solvePnPRefineLM(obj, img, K, None, r, t)
    return r.ravel(), t.ravel()


# --- detectors
_UNIT_SQ = np.float64([[0, 0], [1, 0], [1, 1], [0, 1]])


def _quad_det(system, tid, corners):
    """A 4-corner detection (corners TL, TR, BR, BL of the tag's own frame)."""
    c = np.asarray(corners, np.float64).reshape(4, 2)
    H = cv2.getPerspectiveTransform(_UNIT_SQ.astype(np.float32), c.astype(np.float32))
    ctr = cv2.perspectiveTransform(np.float64([[[0.5, 0.5]]]), H).reshape(2)
    return {"system": system, "id": int(tid), "corners": c, "center": ctr, "obj": _UNIT_SQ, "img": c}


class Detectors:
    """Runs the detectors of the three systems on one gray image.

    AprilTag 3 needs pupil_apriltags (dependency group `bench`); without it the AprilTag system is left out and
    `self.missing` says so. SaddleTag runs with set_gamma(gamma); `linear=True` runs it a second time without
    gamma (system 'saddletag_linear') to compare the two on the same frames."""

    def __init__(self, apriltag=True, gamma="srgb", linear=False):
        self.gamma, self.linear = gamma, linear
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.aruco = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(ARUCO_DICT), p)
        self.april, self.missing = None, []
        if apriltag:
            try:
                from pupil_apriltags import Detector
                self.april = Detector(families="tag36h11", nthreads=1, quad_decimate=2.0, refine_edges=1)
            except ImportError:
                self.missing.append("apriltag (pupil_apriltags is not installed: uv sync --group bench)")
        self.systems = (["saddletag"] + (["saddletag_linear"] if linear else [])
                        + (["apriltag"] if self.april is not None else []) + ["aruco"])

    def _saddle(self, gray, gamma, name):
        keep = st.LINEARIZE
        st.set_gamma(gamma)
        try:
            dets = st.detect(gray)
        finally:
            st.LINEARIZE = keep
        out = []
        for d in dets:
            ctr = cv2.perspectiveTransform(np.float64([[[st.M / 2, st.M / 2]]]), d.H).reshape(2)
            out.append({"system": name, "id": int(d.id), "corners": np.asarray(d.corners, np.float64).reshape(4, 2),
                        "center": ctr, "obj": np.asarray(d.obj_modules, np.float64) / st.M,
                        "img": np.asarray(d.saddles, np.float64).reshape(-1, 2),
                        "blur": None if d.blur is None else [float(v) for v in d.blur]})
        return out

    def detect(self, gray):
        """-> list of dicts: system, id, corners (4 x 2 px), center (px), obj (points in units of the black border,
        0..1) and img (their image positions, px) for the pose."""
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        out = self._saddle(gray, self.gamma, "saddletag")
        if self.linear:
            out += self._saddle(gray, None, "saddletag_linear")
        if self.april is not None:
            for d in self.april.detect(gray):
                if d.hamming <= 1:      # as in benchmarks/bench.py
                    # pupil_apriltags lists the corners the other way round: reorder to TL, TR, BR, BL
                    out.append(_quad_det("apriltag", d.tag_id, np.asarray(d.corners)[[1, 0, 3, 2]]))
        cs, ids, _ = self.aruco.detectMarkers(gray)
        if ids is not None:
            for c, i in zip(cs, ids.ravel()):
                out.append(_quad_det("aruco", i, c.reshape(4, 2)))
        return out


def det_json(d, p=None):
    """A detection as JSON (p = optional (rvec, tvec mm))."""
    out = {"system": d["system"], "id": d["id"], "corners": np.round(d["corners"], 3).tolist(),
           "center": np.round(d["center"], 3).tolist()}
    if d.get("blur") is not None:
        out["blur"] = d["blur"]
    if p is not None:
        out["rvec"], out["tvec_mm"] = np.round(p[0], 6).tolist(), np.round(p[1], 3).tolist()
    return out


def draw_dets(img, dets, info=None):
    """Draw detections (outline + system and ID) on a BGR image, in place."""
    for d in dets:
        col = COLORS.get(d["system"], (255, 255, 255))
        c = np.round(d["corners"]).astype(np.int32)
        cv2.polylines(img, [c], True, col, 2, cv2.LINE_AA)
        cv2.circle(img, tuple(int(v) for v in np.round(d["corners"][0])), 4, col, -1, cv2.LINE_AA)
        txt = f"{NAMES[d['system']].split()[0]} {d['id']}"
        if info and (d["system"], d["id"]) in info:
            txt += "  " + info[(d["system"], d["id"])]
        org = (int(c[:, 0].min()), int(c[:, 1].min()) - 6)
        cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2, cv2.LINE_AA)
    return img


# --- frame sources
def list_images(folder):
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_EXT)


def frames(source, width=None, height=None):
    """Yield (frame BGR, meta) from a camera index ('0'), an image folder (or a capture.py output folder, whose
    frames/ and frames.jsonl are used) or a video file. meta: index, t [s], exposure, gain, name."""
    s = str(source)
    if s.isdigit():
        cap = cv2.VideoCapture(int(s))
        if width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not cap.isOpened():
            raise OSError(f"cannot open camera {s} (macOS: allow the terminal in System Settings > Privacy & "
                          f"Security > Camera)")
        i = 0
        try:
            while True:
                ok, f = cap.read()
                if not ok:
                    return
                yield f, {"index": i, "t": time.time(), "exposure": _prop(cap, cv2.CAP_PROP_EXPOSURE),
                          "gain": _prop(cap, cv2.CAP_PROP_GAIN), "name": f"camera{s}"}
                i += 1
        finally:
            cap.release()
    p = Path(s)
    if p.is_dir():
        log = p / "frames.jsonl"
        if log.exists():                # a capture.py output folder: keep its times and exposures
            for i, line in enumerate(log.read_text().splitlines()):
                m = json.loads(line)
                f = cv2.imread(str(p / m["file"]), cv2.IMREAD_COLOR)
                if f is not None:
                    yield f, {"index": i, "t": m.get("t"), "exposure": m.get("exposure"), "gain": m.get("gain"),
                              "name": m["file"]}
            return
        for i, f in enumerate(list_images(p)):
            img = cv2.imread(str(f), cv2.IMREAD_COLOR)
            if img is not None:
                yield img, {"index": i, "t": os.path.getmtime(f), "exposure": None, "gain": None, "name": f.name}
        return
    if not p.exists():
        raise FileNotFoundError(f"{s}: no such camera index, folder or video file")
    cap = cv2.VideoCapture(s)
    if not cap.isOpened():
        raise OSError(f"cannot open video {s}")
    i = 0
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                return
            yield f, {"index": i, "t": cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, "exposure": None, "gain": None,
                      "name": f"{p.name}#{i}"}
            i += 1
    finally:
        cap.release()


def _prop(cap, prop):
    """A camera property, or None when the backend does not report it (0 or -1 on most backends)."""
    try:
        v = float(cap.get(prop))
    except cv2.error:
        return None
    return None if v in (0.0, -1.0) or not np.isfinite(v) else v
