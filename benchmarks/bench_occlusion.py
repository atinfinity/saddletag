"""Occlusion benchmark: a uniform gray rectangle covers part of the tag.
"SaddleTag" is the default detect() (occluded=None, automatic); "SaddleTag off" is detect(..., occluded=False)
and "SaddleTag occluded" is detect(..., occluded=True), both on the same image."""
import json, sys
import numpy as np, cv2
from pathlib import Path
import saddletag as st
from saddletag import render as rd
from env_info import env_info
RESULTS = Path(__file__).resolve().parent / "results"
import bench as B          # reuse detectors / helpers (bench.main is not run on import)

def occluder(rng, mode, frac):
    """Rectangle of area `frac` (of the tag area), in tag units."""
    asp = rng.uniform(0.5, 2.0)
    w, h = np.sqrt(frac * asp), np.sqrt(frac / asp)
    if mode == "interior":            # stays inside the black border (border = 10-12.5 % of the edge)
        lo, hi = 0.13, 0.87
        w, h = min(w, hi - lo), min(h, hi - lo)
        x = rng.uniform(lo, hi - w); y = rng.uniform(lo, hi - h)
    elif mode == "edge":              # centred on the middle part of one outer edge
        x = rng.uniform(0.2, 0.8) - w / 2; y = -h / 2
    else:                             # corner: square over one corner, `frac` of the tag is hidden
        s = np.sqrt(frac); x, y, w, h = -0.1, -0.1, s + 0.1, s + 0.1
    r = [x, y, x + w, y + h]
    for _ in range(int(rng.integers(0, 4))):          # random side / corner
        r = [1 - r[3], r[0], 1 - r[1], r[2]]
    return (*r, int(rng.integers(60, 200)))

def main(N):
    rng = np.random.default_rng(11); cv2.setRNGSeed(11)
    bg = rd.background(B.W, B.H, rng)
    B.APRIL_OFF = np.array([0.5, 0.5])
    out = {"env": env_info()}
    for mode in ("interior", "edge", "corner"):
        out[mode] = []
        for frac in (0.02, 0.05, 0.10, 0.20, 0.30):
            rows = []
            for _ in range(N):
                R, t = rd.pose_from(0.75, rng.uniform(0, 50), rng.uniform(0, 360), rng.uniform(0, 360),
                                    (rng.uniform(-.18, .18), rng.uniform(-.09, .09)))
                occ = occluder(rng, mode, frac)
                sid = int(rng.integers(0, len(st.CODES))); aid = int(rng.integers(0, 250))
                img, Hc = rd.render(st.module_matrix(sid), B.SIZE, B.K, R, t, bg, rng, occ=occ)
                res = {"SaddleTag off": B.run_saddle(img, sid, Hc, 640, occluded=False),
                       "SaddleTag": B.run_saddle(img, sid, Hc, 640),
                       "SaddleTag occluded": B.run_saddle(img, sid, Hc, 640, occluded=True)}
                img, Hc = rd.render(B.mods(B.AR_DICT, aid), B.SIZE, B.K, R, t, bg, rng, occ=occ)
                res["ArUco"] = B.run_aruco(img, aid, Hc)
                img, Hc = rd.render(B.mods(B.AP_DICT, aid), B.SIZE, B.K, R, t, bg, rng, occ=occ)
                res["AprilTag"] = B.run_april(img, aid, Hc)
                row = {}
                for m, r in res.items():
                    row[m] = None if r is None else float(np.linalg.norm(r[1].ravel() - t) * 1000)
                rows.append(row)
            s = {}
            for m in ("SaddleTag off", "SaddleTag", "SaddleTag occluded", "ArUco", "AprilTag"):
                ok = np.array([r[m] for r in rows if r[m] is not None])
                s[m] = {"rate": len(ok) / N, "t_med": float(np.median(ok)) if len(ok) else None,
                        "t_p95": float(np.percentile(ok, 95)) if len(ok) else None}
            out[mode].append({"frac": frac, "res": s})
            print(mode, frac, {m: (round(v["rate"], 2), None if v["t_med"] is None else round(v["t_med"], 2),
                                   None if v["t_p95"] is None else round(v["t_p95"], 1)) for m, v in s.items()}, flush=True)
    json.dump(out, open(RESULTS / "results_occlusion.json", "w"), indent=1)
    sys.stdout.flush()

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 60)
    import os; os._exit(0)
