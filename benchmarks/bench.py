"""Accuracy / robustness / speed benchmark on synthetic images: SaddleTag vs ArUco vs AprilTag 3."""
import json, sys, time
import numpy as np, cv2
from pathlib import Path
import saddletag as st
from saddletag import render as rd
RESULTS = Path(__file__).resolve().parent / "results"
from pupil_apriltags import Detector
from env_info import env_info

cv2.setNumThreads(1)
W, H, F = 1280, 720, 920.0
K = np.array([[F, 0, W / 2 - 0.5], [0, F, H / 2 - 0.5], [0, 0, 1]])
SIZE = 0.10
N = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 60   # only the first argument (a seed value is never taken for N)

def _opt(name):
    for i, a in enumerate(sys.argv):
        if a == name and i + 1 < len(sys.argv): return sys.argv[i + 1]
        if a.startswith(name + "="): return a.split("=", 1)[1]
    return None
# --bg-seeds 1,5,30: run the accuracy sweeps once per background seed (no speed section) -> --out (default results_bg.json)
BG_SEEDS = [int(x) for x in _opt("--bg-seeds").split(",")] if _opt("--bg-seeds") else None

AR_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
AP_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
p = cv2.aruco.DetectorParameters(); p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
ARUCO = cv2.aruco.ArucoDetector(AR_DICT, p)
p3 = cv2.aruco.DetectorParameters(); p3.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX; p3.useAruco3Detection = True
ARUCO3 = cv2.aruco.ArucoDetector(AR_DICT, p3)
APRIL = Detector(families="tag36h11", nthreads=1, quad_decimate=2.0, refine_edges=1)
SQ = lambda s: np.array([[-s/2, -s/2, 0], [s/2, -s/2, 0], [s/2, s/2, 0], [-s/2, s/2, 0]])

def mods(d, i):
    m = cv2.aruco.generateImageMarker(d, i, 8, borderBits=1)
    return (m > 127).astype(np.uint8)

def pose4(c):
    ok, r, t = cv2.solvePnP(SQ(SIZE), c.reshape(-1, 1, 2), K, None, flags=cv2.SOLVEPNP_IPPE)
    return cv2.solvePnPRefineLM(SQ(SIZE), c.reshape(-1, 1, 2), K, None, r, t)

def match(c, gt):   # baselines: pick the cyclic order closest to ground truth (favours the baselines)
    cands = [np.roll(x, k, 0) for x in (c, c[::-1]) for k in range(4)]
    return min(cands, key=lambda x: np.abs(x - gt).sum())

def run_saddle(img, tid, Hc, ws, **kw):
    d = [x for x in st.detect(img, work_size=ws, **kw) if x.id == tid]
    if not d: return None
    gt = cv2.perspectiveTransform(d[0].obj_modules.reshape(-1, 1, 2), Hc).reshape(-1, 2)
    r, t = d[0].pose(K, None, SIZE)
    return r, t, np.linalg.norm(gt - d[0].saddles, axis=1).mean()

def run_aruco(img, tid, Hc):
    cs, ids, _ = ARUCO.detectMarkers(img)
    if ids is None or tid not in ids.ravel(): return None
    gt = cv2.perspectiveTransform(np.float64([[[0, 0], [8, 0], [8, 8], [0, 8]]]), Hc)[0]
    c = match(cs[list(ids.ravel()).index(tid)].reshape(4, 2).astype(np.float64), gt)
    r, t = pose4(c)
    return r, t, np.linalg.norm(gt - c, axis=1).mean()

def run_april(img, tid, Hc):
    d = [x for x in APRIL.detect(img) if x.tag_id == tid and x.hamming <= 1]
    if not d: return None
    gt = cv2.perspectiveTransform(np.float64([[[0, 0], [8, 0], [8, 8], [0, 8]]]), Hc)[0]
    c = match(np.asarray(d[0].corners, float) - APRIL_OFF, gt)
    r, t = pose4(c)
    return r, t, np.linalg.norm(gt - c, axis=1).mean()

APRIL_OFF = np.zeros(2)
METHODS = ["SaddleTag", "SaddleTag-full", "ArUco", "AprilTag"]

def trial(rng, bg, dist, tilt, blur, gain, noise=2.0):
    R, t = rd.pose_from(dist, tilt, rng.uniform(0, 360), rng.uniform(0, 360),
                        (rng.uniform(-.25, .25) * dist, rng.uniform(-.12, .12) * dist))
    out = {}
    sid = int(rng.integers(0, len(st.CODES))); aid = int(rng.integers(0, 250))
    img, Hc = rd.render(st.module_matrix(sid), SIZE, K, R, t, bg, rng, blur, noise, gain)
    res = {"SaddleTag": run_saddle(img, sid, Hc, None), "SaddleTag-full": run_saddle(img, sid, Hc, 1280)}
    img, Hc = rd.render(mods(AR_DICT, aid), SIZE, K, R, t, bg, rng, blur, noise, gain)
    res["ArUco"] = run_aruco(img, aid, Hc)
    img, Hc = rd.render(mods(AP_DICT, aid), SIZE, K, R, t, bg, rng, blur, noise, gain)
    res["AprilTag"] = run_april(img, aid, Hc)
    for m, r in res.items():
        if r is None: out[m] = None; continue
        Re, _ = cv2.Rodrigues(r[0])
        ang = np.degrees(np.arccos(np.clip((np.trace(Re.T @ R) - 1) / 2, -1, 1)))
        out[m] = (float(np.linalg.norm(r[1].ravel() - t) * 1000), float(ang),
                  float((r[1].ravel()[2] - t[2]) * 1000), float(r[2]))
    return out

def summarize(rows):
    s = {}
    for m in METHODS:
        ok = np.array([r[m] for r in rows if r[m] is not None])
        s[m] = {"rate": len(ok) / len(rows)}
        if len(ok):
            s[m].update(t_med=float(np.median(ok[:, 0])), t_p95=float(np.percentile(ok[:, 0], 95)),
                        r_med=float(np.median(ok[:, 1])), r_p95=float(np.percentile(ok[:, 1], 95)),
                        z_bias=float(ok[:, 2].mean()), px=float(np.median(ok[:, 3])))
    return s

def accuracy(seed):
    """Accuracy sweeps for one background seed. Returns (results, rng, bg)."""
    global APRIL_OFF
    rng = np.random.default_rng(seed); cv2.setRNGSeed(seed)
    bg = rd.background(W, H, rng)
    # calibrate AprilTag's pixel-centre convention so the baseline is not penalised for it
    offs = []
    for _ in range(30):
        R, t = rd.pose_from(0.6, rng.uniform(0, 30), rng.uniform(0, 360), rng.uniform(0, 360))
        img, Hc = rd.render(mods(AP_DICT, 3), SIZE, K, R, t, bg, rng)
        d = APRIL.detect(img)
        if d:
            gt = cv2.perspectiveTransform(np.float64([[[0, 0], [8, 0], [8, 8], [0, 8]]]), Hc)[0]
            offs.append((np.asarray(d[0].corners) - match(np.asarray(d[0].corners), gt)*0 - gt[np.argsort(np.linalg.norm(gt[:,None]-np.asarray(d[0].corners)[None],axis=2).argmin(1))]).mean(0) if False else (np.asarray(d[0].corners).mean(0) - gt.mean(0)))
    APRIL_OFF = np.round(np.mean(offs, 0) * 2) / 2
    results = {"april_offset": APRIL_OFF.tolist(), "april_offset_raw": np.mean(offs, 0).tolist(), "N": N}
    sweeps = {
        "distance": [dict(dist=d, tilt=None, blur=0.7, gain=1.0) for d in (0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5)],
        "blur":     [dict(dist=0.75, tilt=None, blur=b, gain=1.0) for b in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)],
        "gain":     [dict(dist=0.75, tilt=None, blur=1.0, gain=g) for g in (1.0, 1.2, 1.4, 1.7, 2.0)],
        "gain_blur": [dict(dist=0.75, tilt=None, blur=2.5, gain=g) for g in (1.0, 1.4, 1.7)],
        "tilt":     [dict(dist=0.75, tilt=a, blur=0.7, gain=1.0) for a in (0, 20, 40, 60, 70, 80)],
    }
    for name, conds in sweeps.items():
        results[name] = []
        for c in conds:
            rows = [trial(rng, bg, c["dist"], rng.uniform(0, 50) if c["tilt"] is None else c["tilt"],
                          c["blur"], c["gain"]) for _ in range(N)]
            s = summarize(rows); results[name].append({"cond": c, "res": s})
            print(name, c, {m: (round(v["rate"], 2), round(v.get("t_med", -1), 3), round(v.get("r_med", -1), 3),
                                round(v.get("z_bias", 0), 2), round(v.get("px", -1), 3)) for m, v in s.items()}, flush=True)
    return results, rng, bg


def main():
    if BG_SEEDS:
        out = {"env": env_info(), "N": N, "bg_seeds": BG_SEEDS, "per_seed": {}}
        for sd in BG_SEEDS:
            out["per_seed"][str(sd)] = accuracy(sd)[0]
            print("== bg seed", sd, "done", flush=True)
        json.dump(out, open(RESULTS / (_opt("--out") or "results_bg.json"), "w"), indent=1)
        return
    results, rng, bg = accuracy(1)
    # ---- speed
    results["speed"] = {}
    for (w, h) in ((1280, 720), (1920, 1080)):
        Ks = np.array([[F * w / W, 0, w / 2 - .5], [0, F * w / W, h / 2 - .5], [0, 0, 1]])
        b2 = rd.background(w, h, rng)
        frames = {"s": [], "a": [], "p": []}
        for _ in range(10):
            R, t = rd.pose_from(rng.uniform(0.4, 1.0), rng.uniform(0, 45), rng.uniform(0, 360), rng.uniform(0, 360))
            frames["s"].append(rd.render(st.module_matrix(5), SIZE, Ks, R, t, b2, rng)[0])
            frames["a"].append(rd.render(mods(AR_DICT, 5), SIZE, Ks, R, t, b2, rng)[0])
            frames["p"].append(rd.render(mods(AP_DICT, 5), SIZE, Ks, R, t, b2, rng)[0])
        def tm(fn, fr):
            best = []
            for f in fr:
                ts = []
                for _ in range(5):
                    t0 = time.perf_counter(); fn(f); ts.append(time.perf_counter() - t0)
                best.append(min(ts))
            return float(np.median(best) * 1000)
        ap1 = Detector(families="tag36h11", nthreads=1, quad_decimate=1.0, refine_edges=1)
        results["speed"][f"{w}x{h}"] = {
            "SaddleTag": tm(lambda f: st.detect(f), frames["s"]),     # 既定(作業画像は自動: 720p は 640、1080p は 960)
            "SaddleTag-640": tm(lambda f: st.detect(f, 640), frames["s"]),
            "SaddleTag-full": tm(lambda f: st.detect(f, max(w, h)), frames["s"]),
            "ArUco": tm(lambda f: ARUCO.detectMarkers(f), frames["a"]),
            "ArUco-aruco3": tm(lambda f: ARUCO3.detectMarkers(f), frames["a"]),
            "AprilTag": tm(lambda f: APRIL.detect(f), frames["p"]),
            "AprilTag-decimate1": tm(lambda f: ap1.detect(f), frames["p"]),
        }
        print(w, h, results["speed"][f"{w}x{h}"], flush=True)
    # ---- speed on strongly blurred frames (sigma 2.5 px), 1280x720
    fr = {"s": [], "a": [], "p": []}
    for _ in range(10):
        R, t = rd.pose_from(rng.uniform(0.5, 0.9), rng.uniform(0, 45), rng.uniform(0, 360), rng.uniform(0, 360))
        fr["s"].append(rd.render(st.module_matrix(5), SIZE, K, R, t, bg, rng, 2.5)[0])
        fr["a"].append(rd.render(mods(AR_DICT, 5), SIZE, K, R, t, bg, rng, 2.5)[0])
        fr["p"].append(rd.render(mods(AP_DICT, 5), SIZE, K, R, t, bg, rng, 2.5)[0])
    def tm2(fn, frames):
        return float(np.median([min(_t(fn, f) for _ in range(5)) for f in frames]) * 1000)
    def _t(fn, f):
        t0 = time.perf_counter(); fn(f); return time.perf_counter() - t0
    results["speed"]["1280x720-blur2.5"] = {"SaddleTag": tm2(lambda f: st.detect(f), fr["s"]),
        "ArUco": tm2(lambda f: ARUCO.detectMarkers(f), fr["a"]), "AprilTag": tm2(lambda f: APRIL.detect(f), fr["p"])}
    print(results["speed"]["1280x720-blur2.5"], flush=True)
    results = {"env": env_info(), **results}
    json.dump(results, open(RESULTS / "results.json", "w"), indent=1)
    print("april offset", results["april_offset_raw"], APRIL_OFF)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    import os; os._exit(0)   # pupil_apriltags aborts in its destructor at exit; results are saved
