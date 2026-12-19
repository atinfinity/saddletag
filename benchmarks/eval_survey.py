"""Evaluation that follows the protocols of recent fiducial-marker comparison papers.

  fmac     : FMAC-style accuracy test (G. J. Laurent, P. Sandoz, "FMAC: a Fair Fiducial Marker Accuracy
             Comparison Software", arXiv:2601.07723, 2026; not a reproduction of the paper):
             640x480 webcam model with lens distortion, 50 mm marker, Halton sampling of the 6 DoF (depth 0.5-1.5 m, roll/pitch
             +-45 deg, yaw 360 deg), detection rate, per-component bias / std / MAE on the poses
             detected by every method.
  neg      : specificity (Jurado-Rodriguez et al. 2023): false positives on marker-free images,
             plus hard negatives (random bordered grids, markers of the other systems).
  robust   : motion blur, shadows, low light (Kalaitzakis et al. 2021; Patru et al. 2023).

Usage: python3 eval_survey.py fmac|neg|robust [N]
"""
import json, os, sys, time
import numpy as np, cv2
from pathlib import Path
import saddletag as st
from saddletag import render as rd
RESULTS = Path(__file__).resolve().parent / "results"
import bench as B
from env_info import env_info

cv2.setNumThreads(1)
from pupil_apriltags import Detector
APRIL1 = Detector(families="tag36h11", nthreads=1, quad_decimate=1.0, refine_edges=1)
OFF = np.array([0.5, 0.5])          # AprilTag pixel-centre convention (measured in bench.py)
SQ = lambda s: np.array([[-s/2, -s/2, 0], [s/2, -s/2, 0], [s/2, s/2, 0], [-s/2, s/2, 0]])


def save(name, obj):
    json.dump({"env": env_info(), **obj}, open(RESULTS / name, "w"), indent=1)
    sys.stdout.flush()


# ------------------------------------------------------------------ FMAC-style
FW, FH = 640, 480
FK = np.array([[4.47 / 0.0083, 0, 319.5], [0, 4.47 / 0.0083, 239.5], [0, 0, 1]])
FD = np.array([-0.286, 0.057, 0.0, 0.0, 0.112])
FSIZE = 0.050
WS = int(os.environ.get('WS', 640))    # native resolution; small candidates get a second look at 2x
REFL = (0.05, 0.90, 0.40)            # black, white, background reflectance (linear)


def oetf709(x):
    x = np.clip(x, 0, 1)
    return np.where(x < 0.018, 4.5 * x, 1.099 * np.power(np.maximum(x, 1e-9), 0.45) - 0.099)


def render_fmac(modules, R, t, blur=0.7):
    """Distorted camera, linear-light blur and area sampling, Rec.709 gamma, 8-bit quantisation, no noise."""
    k, SS, PPM, Q = modules.shape[0], rd.SS, rd.PPM, rd.QUIET
    src = np.kron(np.pad(modules, Q, constant_values=1), np.ones((PPM, PPM), np.float32))
    src = src * (REFL[1] - REFL[0]) + REFL[0]
    half = FSIZE / 2 * (k + 2 * Q) / k
    e = np.linspace(-half, half, 9)
    ring = np.array([[x, y, 0] for x in e for y in (-half, half)] + [[x, y, 0] for y in e for x in (-half, half)])
    rvec, _ = cv2.Rodrigues(R)
    pr = cv2.projectPoints(ring, rvec, t, FK, FD)[0].reshape(-1, 2)
    x0, y0 = np.maximum(np.floor(pr.min(0)).astype(int) - 6, 0)
    x1, y1 = np.minimum(np.ceil(pr.max(0)).astype(int) + 6, (FW, FH))
    img = np.full((FH, FW), int(round(float(oetf709(REFL[2])) * 255)), np.uint8)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return img
    cw, ch = int(x1 - x0), int(y1 - y0)
    gx, gy = np.meshgrid(np.arange(cw * SS), np.arange(ch * SS))
    u = (gx - (SS - 1) / 2.0) / SS + x0
    v = (gy - (SS - 1) / 2.0) / SS + y0
    und = cv2.undistortPoints(np.c_[u.ravel(), v.ravel()].reshape(-1, 1, 2).astype(np.float64), FK, FD, P=FK)
    S = np.array([[1.0 / PPM, 0, 0.5 / PPM - Q], [0, 1.0 / PPM, 0.5 / PPM - Q], [0, 0, 1]])
    Mm = np.array([[FSIZE / k, 0, -FSIZE / 2], [0, FSIZE / k, -FSIZE / 2], [0, 0, 1]])
    Hinv = np.linalg.inv(FK @ np.c_[R[:, 0], R[:, 1], t] @ Mm @ S)          # image px -> source px
    sp = cv2.perspectiveTransform(und, Hinv).reshape(ch * SS, cw * SS, 2).astype(np.float32)
    hi = cv2.remap(src, sp[..., 0], sp[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                   borderValue=REFL[2])
    hi = cv2.GaussianBlur(hi, (0, 0), blur * SS)
    lin = cv2.resize(hi, (cw, ch), interpolation=cv2.INTER_AREA)
    img[y0:y1, x0:x1] = np.round(oetf709(lin) * 255).astype(np.uint8)
    return img


def halton_poses(n, seed=0):
    from scipy.stats import qmc
    h = qmc.Halton(d=6, scramble=True, seed=seed).random(n)
    poses = []
    for a in h:
        z = 0.5 + a[0]
        marg = FSIZE * FK[0, 0] / z * 0.9 + 12                       # keep the whole marker in view
        x = (2 * a[1] - 1) * max(FW / 2 - marg, 0) * z / FK[0, 0]
        y = (2 * a[2] - 1) * max(FH / 2 - marg, 0) * z / FK[0, 0]
        roll, pitch = np.deg2rad(90 * a[3] - 45), np.deg2rad(90 * a[4] - 45)
        yaw = np.deg2rad(360 * a[5])
        R = (cv2.Rodrigues(np.array([roll, 0, 0]))[0] @ cv2.Rodrigues(np.array([0, pitch, 0]))[0]
             @ cv2.Rodrigues(np.array([0, 0, yaw]))[0])
        poses.append((R, np.array([x, y, z])))
    return poses


def err6(r, t, R, tgt):
    Re, _ = cv2.Rodrigues(r)
    rv, _ = cv2.Rodrigues(Re @ R.T)
    return np.r_[(t.ravel() - tgt) * 1000, np.degrees(rv.ravel())]


def pose4(c):
    ok, r, t = cv2.solvePnP(SQ(FSIZE), c.reshape(-1, 1, 2), FK, FD, flags=cv2.SOLVEPNP_IPPE)
    return cv2.solvePnPRefineLM(SQ(FSIZE), c.reshape(-1, 1, 2), FK, FD, r, t)


def gt_corners(R, t):
    return cv2.projectPoints(SQ(FSIZE), cv2.Rodrigues(R)[0], t, FK, FD)[0].reshape(4, 2)


def fmac(N):
    poses = halton_poses(N)
    rng = np.random.default_rng(0)
    methods = ["SaddleTag", "SaddleTag-gamma", "ArUco", "AprilTag", "AprilTag-d1"]
    errs = {m: np.full((N, 6), np.nan) for m in methods}
    tms = {m: [] for m in methods}
    for i, (R, t) in enumerate(poses):
        sid = int(rng.integers(0, len(st.CODES))); aid = int(rng.integers(0, 250))
        img = render_fmac(st.module_matrix(sid), R, t)
        t0 = time.perf_counter(); ds = st.detect(img, work_size=WS); tms["SaddleTag"].append(time.perf_counter() - t0)
        ds = [d for d in ds if d.id == sid]
        if ds:
            errs["SaddleTag"][i] = err6(*ds[0].pose(FK, FD, FSIZE), R, t)
        st.set_gamma("rec709")                  # variant that is told the camera's transfer curve
        t0 = time.perf_counter(); ds = st.detect(img, work_size=WS); tms["SaddleTag-gamma"].append(time.perf_counter() - t0)
        st.set_gamma(None)
        ds = [d for d in ds if d.id == sid]
        if ds:
            errs["SaddleTag-gamma"][i] = err6(*ds[0].pose(FK, FD, FSIZE), R, t)
        gt = gt_corners(R, t)
        img = render_fmac(B.mods(B.AR_DICT, aid), R, t)
        t0 = time.perf_counter(); cs, ids, _ = B.ARUCO.detectMarkers(img); tms["ArUco"].append(time.perf_counter() - t0)
        if ids is not None and aid in ids.ravel():
            c = B.match(cs[list(ids.ravel()).index(aid)].reshape(4, 2).astype(np.float64), gt)
            errs["ArUco"][i] = err6(*pose4(c), R, t)
        img = render_fmac(B.mods(B.AP_DICT, aid), R, t)
        for name, det in (("AprilTag", B.APRIL), ("AprilTag-d1", APRIL1)):
            t0 = time.perf_counter(); d = det.detect(img); tms[name].append(time.perf_counter() - t0)
            d = [x for x in d if x.tag_id == aid and x.hamming <= 1]
            if d:
                errs[name][i] = err6(*pose4(B.match(np.asarray(d[0].corners, float) - OFF, gt)), R, t)
    out = {"N": N, "methods": {}}
    z = np.array([p[1][2] for p in poses])
    common = np.all([~np.isnan(errs[m][:, 0]) for m in ("SaddleTag", "ArUco", "AprilTag-d1")], axis=0)
    out["common"] = int(common.sum())
    for m in methods:
        ok = ~np.isnan(errs[m][:, 0])
        e = errs[m][common & ok]
        out["methods"][m] = {
            "rate": float(ok.mean()),
            "rate_by_depth": [float(ok[(z >= a) & (z < a + 0.25)].mean()) for a in (0.5, 0.75, 1.0, 1.25)],
            "bias": e.mean(0).tolist(), "std": e.std(0).tolist(), "mae": np.abs(e).mean(0).tolist(),
            "p95_abs": np.percentile(np.abs(e), 95, axis=0).tolist(),
            "median_abs": np.median(np.abs(e), axis=0).tolist(),
            "median_abs_near": np.median(np.abs(errs[m][common & ok & (z < 1.0)]), axis=0).tolist(),
            "median_abs_far": np.median(np.abs(errs[m][common & ok & (z >= 1.0)]), axis=0).tolist(),
            "ms": float(np.median(tms[m]) * 1000)}
        r = out["methods"][m]
        print(f"{m:12s} rate {r['rate']:.4f} by depth {np.round(r['rate_by_depth'], 3)} {r['ms']:.2f} ms")
        print("   bias", np.round(r["bias"], 3), "\n   std ", np.round(r["std"], 3), "\n   mae ", np.round(r["mae"], 3),
              "\n   med near", np.round(r["median_abs_near"], 3), "\n   med far ", np.round(r["median_abs_far"], 3))
    print("common", out["common"])
    save("results_fmac.json", out)


# ------------------------------------------------------------------ specificity
def negatives(N):
    from skimage import data
    names = ['astronaut', 'camera', 'coffee', 'chelsea', 'coins', 'page', 'text', 'rocket', 'moon', 'horse',
             'brick', 'grass', 'gravel', 'checkerboard', 'clock', 'cat', 'immunohistochemistry',
             'hubble_deep_field', 'retina', 'colorwheel', 'logo']
    imgs = []
    for n in names:
        im = np.asarray(getattr(data, n)())
        if im.dtype == bool:
            im = im.astype(np.uint8) * 255
        if im.ndim == 3:
            im = cv2.cvtColor(np.ascontiguousarray(im[..., :3]), cv2.COLOR_RGB2GRAY)
        imgs.append(im.astype(np.uint8))
    rng = np.random.default_rng(5); cv2.setRNGSeed(5)
    count = lambda img: (len(st.detect(img)), 0 if (r := B.ARUCO.detectMarkers(img))[1] is None else len(r[1]),
                         len([x for x in B.APRIL.detect(img) if x.hamming <= 1]))
    out = {}
    # (a) natural images: random crop, scale, rotation, to 640x480
    fp = np.zeros(3, int)
    for i in range(N):
        im = imgs[i % len(imgs)]
        s = rng.uniform(0.6, 3.0); ang = rng.uniform(0, 360)
        A = cv2.getRotationMatrix2D((im.shape[1] / 2, im.shape[0] / 2), ang, s)
        A[:, 2] += (320 - im.shape[1] / 2 + rng.uniform(-80, 80), 240 - im.shape[0] / 2 + rng.uniform(-80, 80))
        fp += count(cv2.warpAffine(im, A, (640, 480), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT))
    out["natural"] = {"images": N, "fp": fp.tolist()}
    # (b) synthetic clutter (rectangles and text), 1280x720
    fp = np.zeros(3, int)
    for i in range(N // 10):
        fp += count(rd.background(1280, 720, rng))
    out["clutter"] = {"images": N // 10, "fp": fp.tolist()}
    # (c) hard negatives: black-bordered random grids, and the markers of the other systems
    bg = rd.background(1280, 720, rng)
    for name, gen in (("random 10x10 bordered grid", lambda: np.pad(rng.integers(0, 2, (8, 8)).astype(np.uint8), 1)),
                      ("random 8x8 bordered grid", lambda: np.pad(rng.integers(0, 2, (6, 6)).astype(np.uint8), 1)),
                      ("SaddleTag", lambda: st.module_matrix(int(rng.integers(0, 32)))),
                      ("ArUco 6x6", lambda: B.mods(B.AR_DICT, int(rng.integers(0, 250)))),
                      ("AprilTag 36h11", lambda: B.mods(B.AP_DICT, int(rng.integers(0, 250))))):
        fp = np.zeros(3, int)
        for i in range(N // 4):
            R, t = rd.pose_from(rng.uniform(0.4, 1.5), rng.uniform(0, 50), rng.uniform(0, 360), rng.uniform(0, 360))
            fp += count(rd.render(gen(), 0.1, B.K, R, t, bg, rng)[0])
        out[name] = {"images": N // 4, "detections[SaddleTag,ArUco,AprilTag]": fp.tolist()}
    # (d) dark natural images (x0.06, noise 2): the low-contrast path must not invent tags
    fp = np.zeros(3, int)
    for i in range(N):
        im = imgs[i % len(imgs)]
        s = rng.uniform(0.6, 3.0); ang = rng.uniform(0, 360)
        A = cv2.getRotationMatrix2D((im.shape[1] / 2, im.shape[0] / 2), ang, s)
        A[:, 2] += (320 - im.shape[1] / 2 + rng.uniform(-80, 80), 240 - im.shape[0] / 2 + rng.uniform(-80, 80))
        fp += count(degrade(cv2.warpAffine(im, A, (640, 480), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT),
                            rng, light=0.06))
    out["natural, dimmed x0.06"] = {"images": N, "fp": fp.tolist()}
    for k, v in out.items():
        print(k, v)
    save("results_negatives.json", out)


# ------------------------------------------------------------------ robustness
def degrade(img, rng, motion=0.0, shadow=1.0, light=1.0, noise=2.0):
    """Linear motion blur (px), a soft-edged shadow across the image centre, global dimming, then noise."""
    if motion > 0:
        n = int(np.ceil(motion)) | 1
        ker = np.zeros((n + 2, n + 2), np.float32)
        a = rng.uniform(0, np.pi); c = (n + 1) / 2.0
        d = np.array([np.cos(a), np.sin(a)]) * motion / 2
        cv2.line(ker, tuple(np.round((c - d) * 16).astype(int)), tuple(np.round((c + d) * 16).astype(int)),
                 1.0, 1, cv2.LINE_AA, 4)
        img = cv2.filter2D(img, -1, ker / ker.sum())
    if shadow < 1.0 or light < 1.0:
        h, w = img.shape
        g = np.full((h, w), light, np.float32)
        if shadow < 1.0:
            a = rng.uniform(0, 2 * np.pi)
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            dd = (xx - SH_C[0]) * np.cos(a) + (yy - SH_C[1]) * np.sin(a)
            g *= shadow + (1 - shadow) / (1 + np.exp(-dd / 3.0))      # shadow edge ~ 12 px wide
        img = cv2.multiply(img, g, dtype=cv2.CV_8U)
    n16 = np.empty(img.shape, np.int16); cv2.randn(n16, 0, noise)
    return cv2.add(img, n16, dtype=cv2.CV_8U)


SH_C = (640.0, 360.0)


def robust(N):
    global SH_C
    rng = np.random.default_rng(21); cv2.setRNGSeed(21)
    bg = rd.background(B.W, B.H, rng)
    B.APRIL_OFF = OFF
    sweeps = {"motion_px": [dict(motion=v) for v in (0, 4, 8, 12, 16, 24)],
              "shadow": [dict(shadow=v) for v in (1.0, 0.6, 0.4, 0.25, 0.15)],
              "light": [dict(light=v) for v in (1.0, 0.5, 0.25, 0.12, 0.06)]}
    out = {}
    for name, conds in sweeps.items():
        out[name] = []
        for c in conds:
            rows = []
            tm = {"SaddleTag": [], "ArUco": [], "AprilTag": []}
            for _ in range(N):
                R, t = rd.pose_from(0.75, rng.uniform(0, 50), rng.uniform(0, 360), rng.uniform(0, 360),
                                    (rng.uniform(-.15, .15), rng.uniform(-.08, .08)))
                uv = B.K @ t; SH_C = (uv[0] / uv[2] + rng.uniform(-25, 25), uv[1] / uv[2] + rng.uniform(-25, 25))
                sid = int(rng.integers(0, 32)); aid = int(rng.integers(0, 250))
                row = {}
                for m, mod, run, i in (("SaddleTag", st.module_matrix(sid), lambda im, Hc: B.run_saddle(im, sid, Hc, 640), sid),
                                       ("ArUco", B.mods(B.AR_DICT, aid), lambda im, Hc: B.run_aruco(im, aid, Hc), aid),
                                       ("AprilTag", B.mods(B.AP_DICT, aid), lambda im, Hc: B.run_april(im, aid, Hc), aid)):
                    st0 = rng.bit_generator.state
                    img, Hc = rd.render(mod, B.SIZE, B.K, R, t, bg, rng, noise=0)
                    img = degrade(img, rng, **c)
                    rng.bit_generator.state = st0                     # same blur direction / shadow for all three
                    t0 = time.perf_counter(); r = run(img, Hc); tm[m].append(time.perf_counter() - t0)
                    if r is None:
                        row[m] = None
                    else:
                        Re, _ = cv2.Rodrigues(r[0])
                        row[m] = (float(np.linalg.norm(r[1].ravel() - t) * 1000),
                                  float(np.degrees(np.arccos(np.clip((np.trace(Re.T @ R) - 1) / 2, -1, 1)))))
                rng.random(8)
                rows.append(row)
            s = {}
            for m in ("SaddleTag", "ArUco", "AprilTag"):
                ok = np.array([r[m] for r in rows if r[m] is not None])
                s[m] = {"rate": len(ok) / N, "ms": float(np.median(tm[m]) * 1000)}
                if len(ok):
                    s[m].update(t_med=float(np.median(ok[:, 0])), t_p95=float(np.percentile(ok[:, 0], 95)),
                                r_med=float(np.median(ok[:, 1])))
            out[name].append({"cond": c, "res": s})
            print(name, c, {m: (round(v["rate"], 2), round(v.get("t_med", -1), 2), round(v.get("t_p95", -1), 1),
                                round(v.get("r_med", -1), 3), round(v["ms"], 1)) for m, v in s.items()}, flush=True)
    save("results_robust.json", out)


if __name__ == "__main__":
    what = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else None
    {"fmac": lambda: fmac(n or 2000), "neg": lambda: negatives(n or 2000), "robust": lambda: robust(n or 60)}[what]()
    os._exit(0)      # pupil_apriltags aborts in its destructor at interpreter exit; results are already saved
