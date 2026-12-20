"""Scores saved field-test frames: per system the detection rate, the spread of position and angle in static
segments, and the detection rate per blur level in shake videos. SaddleTag is run with and without
set_gamma("srgb") on the same frames ("SaddleTag" and "SaddleTag (linear)").

    uv run --group bench python fieldtest/score.py captures/static_1m --kind static --calib calib.json
    uv run --group bench python fieldtest/score.py shake.mp4 --kind shake --out results/shake
    uv run python fieldtest/score.py shots/ --layout out/sheet/sheet.json --measured-mm 39.6 --no-apriltag

Inputs: a capture.py output folder, an image folder or a video file; every input is scored on its own.
The sheet layout (sheet.json of sheet.py; default: sheet.py's default sheet) gives the tags that should be seen and
where they sit. Every frame is expected to show the whole sheet.

* detection rate = detected sheet tags / (sheet tags of the system x frames); "wrong ID" counts detections whose ID
  is not on the sheet.
* relative position error: the image-to-sheet homography is fitted to the centres of all other detected tags (all
  systems), and the tag's own centre is mapped onto the sheet with it; the error is the distance to where the tag
  really is [mm]. It needs no calibration.
* with --calib every frame is undistorted before detection (saddletag.detect expects undistorted images; --raw
  detects in the raw frames and undistorts only the points).
* static (--kind static): per tag, the standard deviation of the centre [px] and, with --calib, of the position
  [mm, sqrt of the summed variances of x, y, z] and the angle [deg, RMS of the rotation from the mean]; the table
  gives the median over the tags.
* shake (--kind shake): blur level of a frame = E_ref / E with E the mean squared image gradient (Sobel) and E_ref
  its 90th percentile over the input. For an edge blurred by a kernel of width s, E goes as 1 / s, so the level is
  about how many times wider the edges are than in the sharpest frames.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import sheet as sheet_mod  # noqa: E402

BLUR_BINS = (1.0, 1.5, 2.5, 4.0)     # lower edges of the blur-level bins (the last one is open)
POOL = ("saddletag", "apriltag", "aruco")   # systems whose centres feed the homography (one SaddleTag variant)


def gradient_energy(gray):
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.mean(gx * gx + gy * gy))


def _rel_errors(dets, known, calib):
    """{(system, id): error mm} by leave-one-out homography (see the module docstring)."""
    pool = {}
    for d in dets:
        key = (d["system"], d["id"])
        if d["system"] in POOL and key in known and key not in pool:
            pool[key] = d["center"]
    keys = list(pool)
    img = common.undistort(np.array([pool[k] for k in keys]), calib) if keys else np.zeros((0, 2))
    out = {}
    for d in dets:
        key = (common.base_system(d["system"]), d["id"])
        if key not in known or (d["system"], d["id"]) in out:
            continue
        idx = [i for i, k in enumerate(keys) if k != key]
        if len(idx) < 4:
            continue
        src = img[idx]
        dst = np.array([known[keys[i]] for i in idx])
        H, _ = cv2.findHomography(src, dst, cv2.LMEDS if len(idx) >= 6 else 0)
        if H is None:
            continue
        c = common.undistort(d["center"], calib).reshape(1, 1, 2)
        p = cv2.perspectiveTransform(c, H).reshape(2)
        out[(d["system"], d["id"])] = float(np.linalg.norm(p - known[key]))
    return out


def analyze(source, lay, det, calib=None, size_mm=None, every=1, raw=False):
    """Detect in every `every`-th frame (undistorted first when there is a calibration, unless raw).
    Returns per-frame records."""
    und = common.Undistorter(calib) if calib is not None and not raw else None
    if und is not None:
        calib = und.calib
    scale = (size_mm / lay["size_mm"]) if size_mm else 1.0
    known = {(t["system"], t["id"]): np.array(t["center_mm"], float) * scale for t in lay["tags"]}
    recs = []
    for frame, meta in common.frames(source):
        if meta["index"] % every:
            continue
        if und is not None:
            frame = und(frame)
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        dets = det.detect(gray)
        rel = _rel_errors(dets, known, calib)
        found, wrong = {s: {} for s in det.systems}, {s: 0 for s in det.systems}
        for d in dets:
            if (common.base_system(d["system"]), d["id"]) not in known:
                wrong[d["system"]] += 1
                continue
            if d["id"] in found[d["system"]]:
                continue
            r = {"center": d["center"].tolist(), "rel_mm": rel.get((d["system"], d["id"]))}
            if calib is not None:
                rv, tv = common.pose(d, size_mm or lay["size_mm"], calib)
                r["rvec"], r["tvec_mm"] = rv.tolist(), tv.tolist()
            found[d["system"]][d["id"]] = r
        recs.append({"name": meta["name"], "t": meta["t"], "exposure": meta["exposure"],
                     "energy": gradient_energy(gray), "found": found, "wrong": wrong})
    return recs


def _rot_spread(rvecs):
    """RMS angle [deg] between each rotation and their mean (mean taken in the tangent space at the first)."""
    R0 = cv2.Rodrigues(np.asarray(rvecs[0], float))[0]
    v = np.array([cv2.Rodrigues(R0.T @ cv2.Rodrigues(np.asarray(r, float))[0])[0].ravel() for r in rvecs])
    return float(np.degrees(np.sqrt(((v - v.mean(0)) ** 2).sum(1).mean())))


def _med(x):
    return float(np.median(x)) if len(x) else None


def summarize(recs, lay, systems, kind="any"):
    n = len(recs)
    ids = {s: [t["id"] for t in lay["tags"] if t["system"] == common.base_system(s)] for s in systems}
    out = {"frames": n, "systems": {}}
    for s in systems:
        exp = len(ids[s]) * n
        got = sum(len(r["found"][s]) for r in recs)
        rel = [v["rel_mm"] for r in recs for v in r["found"][s].values() if v["rel_mm"] is not None]
        e = {"expected": exp, "detected": got, "rate": got / exp if exp else None,
             "wrong_id": sum(r["wrong"][s] for r in recs),
             "rel_mm_median": _med(rel), "rel_mm_p95": float(np.percentile(rel, 95)) if rel else None}
        if kind == "static":
            per_tag = {}
            for tid in ids[s]:
                hits = [r["found"][s][tid] for r in recs if tid in r["found"][s]]
                if len(hits) < 2:
                    continue
                c = np.array([h["center"] for h in hits])
                pt = {"n": len(hits), "center_px_std": float(np.sqrt(c.var(0).sum()))}
                if "tvec_mm" in hits[0]:
                    t = np.array([h["tvec_mm"] for h in hits])
                    pt["pos_mm_std"] = float(np.sqrt(t.var(0).sum()))
                    pt["pos_mm_std_xyz"] = t.std(0).tolist()       # camera frame: x right, y down, z depth
                    pt["ang_deg_std"] = _rot_spread([h["rvec"] for h in hits])
                    pt["dist_mm"] = float(np.linalg.norm(t.mean(0)))
                per_tag[str(tid)] = pt
            e["static"] = {"tags": per_tag,
                           **{k: _med([p[k] for p in per_tag.values() if k in p])
                              for k in ("center_px_std", "pos_mm_std", "ang_deg_std", "dist_mm")}}
        out["systems"][s] = e
    if kind == "shake" and n:
        en = np.array([r["energy"] for r in recs])
        ref = float(np.percentile(en, 90))
        lvl = np.maximum(ref / np.maximum(en, 1e-9), 1.0)
        for r, v in zip(recs, lvl):
            r["blur_level"] = float(v)
        bins = []
        edges = list(BLUR_BINS) + [np.inf]
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = [r for r, v in zip(recs, lvl) if lo <= v < hi]
            b = {"lo": lo, "hi": None if np.isinf(hi) else hi, "frames": len(sel), "systems": {}}
            for s in systems:
                exp = len(ids[s]) * len(sel)
                rel = [v["rel_mm"] for r in sel for v in r["found"][s].values() if v["rel_mm"] is not None]
                b["systems"][s] = {"rate": sum(len(r["found"][s]) for r in sel) / exp if exp else None,
                                   "rel_mm_median": _med(rel)}
            bins.append(b)
        out["shake"] = {"energy_ref": ref, "bins": bins}
    return out


def _f(v, fmt="{:.2f}"):
    return "-" if v is None else fmt.format(v)


def markdown(path, kind, res, systems, calib):
    """Markdown tables (no '|' inside cells)."""
    L = [f"## {path}", "", f"種類: {kind}、フレーム数: {res['frames']}", "", "### 検出率", "",
         "| 方式 | 検出 / 期待 | 検出率 | 誤 ID | 相対位置誤差 中央値 (mm) | 相対位置誤差 95% (mm) |",
         "|---|---|---|---|---|---|"]
    for s in systems:
        e = res["systems"][s]
        L.append(f"| {common.NAMES[s]} | {e['detected']} / {e['expected']} | {_f(e['rate'], '{:.3f}')} | "
                 f"{e['wrong_id']} | {_f(e['rel_mm_median'])} | {_f(e['rel_mm_p95'])} |")
    if kind == "static":
        L += ["", "### 静止区間のばらつき（タグごとの標準偏差の中央値）", "",
              "| 方式 | タグ数 | 中心 (px) | 位置 (mm) | 角度 (deg) | 距離 (mm) |", "|---|---|---|---|---|---|"]
        for s in systems:
            st_ = res["systems"][s]["static"]
            L.append(f"| {common.NAMES[s]} | {len(st_['tags'])} | {_f(st_['center_px_std'], '{:.3f}')} | "
                     f"{_f(st_['pos_mm_std'], '{:.3f}')} | {_f(st_['ang_deg_std'], '{:.3f}')} | "
                     f"{_f(st_['dist_mm'], '{:.0f}')} |")
        if calib is None:
            L += ["", "位置と角度は --calib（校正ファイル）があるときだけ出す。"]
    if kind == "shake" and "shake" in res:
        L += ["", "### ブレの大きさごとの検出率（括弧内は相対位置誤差の中央値 mm）", "",
              "| ブレ倍率 | フレーム数 | " + " | ".join(common.NAMES[s] for s in systems) + " |",
              "|---|---|" + "---|" * len(systems)]
        for b in res["shake"]["bins"]:
            rng = f"{b['lo']:g} 以上" + ("" if b["hi"] is None else f" {b['hi']:g} 未満")
            cells = [f"{_f(b['systems'][s]['rate'])} ({_f(b['systems'][s]['rel_mm_median'], '{:.1f}')})"
                     if b["frames"] else "-" for s in systems]
            L.append(f"| {rng} | {b['frames']} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


def score(paths, kind="any", layout=None, calib=None, size_mm=None, apriltag=True, every=1, raw=False, tilted=False):
    """Score every input. Returns (markdown, json-able dict)."""
    lay = sheet_mod.load_layout(layout)
    cal = common.load_calib(calib) if isinstance(calib, (str, Path)) else calib
    det = common.Detectors(apriltag=apriltag, gamma="srgb", linear=True, tilted=tilted)
    md = ["# フィールドテストの集計", ""]
    if det.missing:
        md += [f"実行していない方式: {', '.join(det.missing)}", ""]
    out = {"kind": kind, "layout_size_mm": lay["size_mm"], "size_mm": size_mm or lay["size_mm"],
           "calib": None if cal is None else str(calib), "missing": det.missing, "inputs": []}
    for p in paths:
        recs = analyze(p, lay, det, cal, size_mm, every, raw)
        res = summarize(recs, lay, det.systems, kind)
        md.append(markdown(p, kind, res, det.systems, cal))
        out["inputs"].append({"path": str(p), **res,
                              "frames_detail": [{k: r[k] for k in ("name", "t", "exposure", "energy")}
                                                | ({"blur_level": r["blur_level"]} if "blur_level" in r else {})
                                                | {"found": {s: sorted(r["found"][s]) for s in det.systems}}
                                                for r in recs]})
    return "\n".join(md), out


def main(argv=None):
    p = argparse.ArgumentParser(description="Score field-test frames (detection rate, static spread, blur levels).")
    p.add_argument("inputs", nargs="+", help="capture.py output folder, image folder or video file")
    p.add_argument("--kind", choices=("any", "static", "shake"), default="any",
                   help="static = the camera and the sheet did not move; shake = hand-shake video")
    p.add_argument("--layout", help="sheet.json of sheet.py (default: the default sheet)")
    p.add_argument("--calib", help="calibration file (JSON of fieldtest/calibrate.py); needed for position / angle")
    p.add_argument("--measured-mm", type=float, help="measured black border [mm] (tablet, or a printer that scaled)")
    p.add_argument("--no-apriltag", action="store_true", help="leave AprilTag out (it needs pupil_apriltags)")
    p.add_argument("--tilted", action="store_true", help="SaddleTag with detect(tilted=True)")
    p.add_argument("--raw", action="store_true", help="with --calib: detect in the raw frames (default: undistorted)")
    p.add_argument("--every", type=int, default=1, help="use every N-th frame")
    p.add_argument("--out", help="write OUT.md and OUT.json")
    a = p.parse_args(argv)
    try:
        md, js = score(a.inputs, a.kind, a.layout, a.calib, a.measured_mm, not a.no_apriltag, max(1, a.every),
                       a.raw, a.tilted)
    except (OSError, ValueError) as e:
        print(e, file=sys.stderr)
        return 1
    print(md)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out + ".md").write_text(md)
        Path(a.out + ".json").write_text(json.dumps(js, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
