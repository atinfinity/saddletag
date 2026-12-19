"""Video-mode benchmark: a tag moving smoothly through the frame; Tracker vs full-frame detection."""
import json, time, numpy as np, cv2
from pathlib import Path
import saddletag as st
from saddletag import render as rd
from env_info import env_info
RESULTS = Path(__file__).resolve().parent / "results"
cv2.setNumThreads(1)

def sequence(w, h, n, rng, speed=1.0):
    f = 920.0 * w / 1280
    K = np.array([[f, 0, w / 2 - .5], [0, f, h / 2 - .5], [0, 0, 1]])
    bg = rd.background(w, h, rng)
    frames = []
    for i in range(n):
        a = i / n * 2 * np.pi * speed
        R, t = rd.pose_from(0.8 + 0.3 * np.sin(a), 25 + 20 * np.sin(1.7 * a), 40 * a, 30 * a,
                            (0.22 * np.cos(a), 0.10 * np.sin(2 * a)))
        img, _ = rd.render(st.module_matrix(7), 0.1, K, R, t, bg, rng)
        frames.append((img, R, t))
    return frames, K

def main():
    rng = np.random.default_rng(3); cv2.setRNGSeed(3)
    out = {"env": env_info()}
    for (w, h) in ((1280, 720), (1920, 1080), (3840, 2160)):
        frames, K = sequence(w, h, 90, rng)
        res = {}
        for name in ("full", "tracker"):
            trk = st.Tracker(redetect_every=0)
            best = None
            for rep in range(3):
                trk = st.Tracker(redetect_every=0)
                ts, errs, miss = [], [], 0
                for img, R, t in frames:
                    t0 = time.perf_counter()
                    ds = trk.update(img) if name == "tracker" else st.detect(img)
                    ts.append(time.perf_counter() - t0)
                    ds = [d for d in ds if d.id == 7]
                    if not ds: miss += 1; continue
                    r, tv = ds[0].pose(K, None, 0.1)
                    errs.append(np.linalg.norm(tv.ravel() - t) * 1000)
                ts = np.array(ts) * 1000
                best = ts if best is None else np.minimum(best, ts)
            res[name] = {"ms_median": float(np.median(best[1:])), "ms_p95": float(np.percentile(best[1:], 95)),
                         "miss": miss, "t_err_med_mm": float(np.median(errs)),
                         "full_frames": trk.full_frames if name == "tracker" else len(frames)}
        out[f"{w}x{h}"] = res
        print(w, h, {k: {a: round(b, 3) for a, b in v.items()} for k, v in res.items()}, flush=True)
    json.dump(out, open(RESULTS / "results_track.json", "w"), indent=1)

if __name__ == "__main__":
    main()
