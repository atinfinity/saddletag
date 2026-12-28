"""Timing only (single thread, min of 7 runs per frame, median over 10 frames)."""
import json, os, sys, time, numpy as np, cv2
sys.argv = ['x', 'robust']
from pathlib import Path
import saddletag as st
from saddletag import render as rd
from env_info import env_info
RESULTS = Path(__file__).resolve().parent / "results"
import bench as B, eval_survey as E
cv2.setNumThreads(1)

def frames(mod, w, h, rng, blur=0.7, motion=0.0, n=10):
    f = 920.0 * w / 1280
    K = np.array([[f, 0, w / 2 - .5], [0, f, h / 2 - .5], [0, 0, 1]])
    bg = rd.background(w, h, rng); out = []
    for _ in range(n):
        R, t = rd.pose_from(rng.uniform(0.5, 0.9), rng.uniform(0, 45), rng.uniform(0, 360), rng.uniform(0, 360))
        img = rd.render(mod, 0.1, K, R, t, bg, rng, blur, 0 if motion else 2.0)[0]
        out.append(E.degrade(img, rng, motion=motion) if motion else img)
    return out

def ms(fn, fr):
    def one(f):
        t0 = time.perf_counter(); fn(f); return time.perf_counter() - t0
    return round(float(np.median([min(one(f) for _ in range(7)) for f in fr]) * 1000), 2)

out = {"env": env_info()}
for name, w, h, kw in (("1280x720 sharp", 1280, 720, {}), ("1920x1080 sharp", 1920, 1080, {}),
                       ("1280x720 gaussian blur 2.5px", 1280, 720, dict(blur=2.5)),
                       ("1280x720 motion blur 12px", 1280, 720, dict(motion=12.0))):
    r = {}
    for m, mod, fn in (("SaddleTag", st.module_matrix(5), lambda f: st.detect(f)),
                       ("SaddleTag tilted=True", st.module_matrix(5), lambda f: st.detect(f, tilted=True)),
                       ("SaddleTag far_tags=True", st.module_matrix(5), lambda f: st.detect(f, far_tags=True)),
                       ("ArUco", B.mods(B.AR_DICT, 5), lambda f: B.ARUCO.detectMarkers(f)),
                       ("AprilTag", B.mods(B.AP_DICT, 5), lambda f: B.APRIL.detect(f))):
        rng = np.random.default_rng(8); cv2.setRNGSeed(8)
        r[m] = ms(fn, frames(mod, w, h, rng, **kw))
    out[name] = r; print(name, r, flush=True)
json.dump(out, open(RESULTS / "results_speed.json", "w"), indent=1); sys.stdout.flush(); os._exit(0)
