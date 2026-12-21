"""False positives on marker-free indoor photographs (#47).

The images are CC0 photographs from Wikimedia Commons, fetched by fetch_commons_cc0.py (not in the
repository). Every detection is a false positive. The views follow the natural-image test of
eval_survey.py (`neg`): random rotation, scale and shift into 640x480, and the same view dimmed
(x0.06, noise 2). Each photograph gives
  full      : the whole photograph as fetched (1280 px wide, or smaller if the original is), and full_dim
  warp0..3  : 4 random views, the scale chosen as in eval_survey.py for a 512 px image, and warpK_dim
so N photographs give N + N whole and 4N + 4N warped views (613 photographs: 6130 views).

Each view runs detect() four times: default, occluded=True, and both again with the score floor
(MIN_SCORE, and SMALL_MIN_SCORE2 of the second look, #132) removed. The last two collect every candidate whose bits decoded, with its score and the
correlation of the inner 8x8 modules with the model (the MIN_INNER check of #11, branch
wip/min-inner-floor, recomputed here; the detector itself is not changed).

Usage: python3 eval_indoor_fp.py IMAGE_DIR [N_IMAGES] [WORKERS] [--tilted]
Writes results/results_indoor_fp.json (counts, distribution summary, every candidate).
--tilted (#123): runs detect(tilted=True) instead, default and occluded=True, and writes results/results_indoor_fp_tilted.json.
"""
import csv, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, cv2
import saddletag as st

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SEED = 47
NWARP = 4
MIN_INNER = 0.5                      # the floor of #11 (wip/min-inner-floor)
CONFIGS = (("default", False, False), ("occluded", True, False),
           ("nofloor", False, True), ("nofloor_occluded", True, True))
CONFIGS_TILTED = (("tilted", False, False), ("tilted_occluded", True, False))


def views(gray, i):
    """(name, image) of every view of photograph i."""
    from eval_survey import degrade
    rng = np.random.default_rng([SEED, i]); cv2.setRNGSeed(SEED * 100003 + i)
    out = [("full", gray), ("full_dim", degrade(gray, rng, light=0.06))]
    h, w = gray.shape
    for k in range(NWARP):
        s = rng.uniform(0.6, 3.0) * 512.0 / max(h, w); ang = rng.uniform(0, 360)
        A = cv2.getRotationMatrix2D((w / 2, h / 2), ang, s)
        A[:, 2] += (320 - w / 2 + rng.uniform(-80, 80), 240 - h / 2 + rng.uniform(-80, 80))
        img = cv2.warpAffine(gray, A, (640, 480), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT)
        out += [(f"warp{k}", img), (f"warp{k}_dim", degrade(img, rng, light=0.06))]
    return out


def inner_corr(gray, d):
    """Correlation (mean removed) of the model of the decoded tag with the image over the inner
    (M-2)x(M-2) modules; the fallback path of _inner_corr in wip/min-inner-floor."""
    M = st.M
    _, mpx, _ = st._geom(d.H)
    g = st._Model(gray, d.id, d.H, mpx, min(1.0, st.GATE_MPX / mpx))
    if not g.ok:
        return None
    if d.blur is not None:
        sig = d.blur[0] * g.scale
        g.L, g.theta = d.blur[1] * g.scale, d.blur[2]
    else:
        sig = max(st.DENSE_FROM * mpx, 0.6) * g.scale
    v = g._model(sig)
    sq = np.array([[1, 1], [M - 1, 1], [M - 1, M - 1], [1, M - 1]], np.float64).reshape(-1, 1, 2)
    p = cv2.perspectiveTransform(sq, g.G @ g.H).reshape(4, 2)
    mk = np.zeros(g.real.shape, np.uint8)
    cv2.fillConvexPoly(mk, np.round(p).astype(np.int32), 255)
    m = mk.astype(bool)
    if m.sum() < 30:
        return None
    a = v[m] - v[m].mean()
    b = g.real[m] - g.real[m].mean()
    return float(a @ b / (np.sqrt((a @ a) * (b @ b)) + 1e-6))


def run_chunk(args):
    files, start, tilted = args
    configs = CONFIGS_TILTED if tilted else CONFIGS
    cv2.setNumThreads(1)
    floor, floor2 = st.MIN_SCORE, st.SMALL_MIN_SCORE2
    counts, cands = {}, []
    for j, f in enumerate(files):
        i = start + j
        gray = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        for vname, img in views(gray, i):
            kind = vname.split("_")[0].rstrip("0123456789") + ("_dim" if vname.endswith("_dim") else "")
            for cname, occ, nofloor in configs:
                st.MIN_SCORE = (-1.0, -1.0) if nofloor else floor
                st.SMALL_MIN_SCORE2 = 0.0 if nofloor else floor2      # #132: the second-look floor is removed too
                try:
                    ds = st.detect(img, occluded=occ, **({"tilted": True} if tilted else {}))
                finally:
                    st.MIN_SCORE, st.SMALL_MIN_SCORE2 = floor, floor2
                c = counts.setdefault(cname, {}).setdefault(kind, [0, 0, 0])   # views, detections, views with any
                c[0] += 1; c[1] += len(ds); c[2] += bool(ds)
                for d in ds:
                    sc = None if d.score is None else float(d.score)
                    inn = inner_corr(img, d) if nofloor else None
                    side = float(np.mean(np.linalg.norm(d.corners - np.roll(d.corners, -1, 0), axis=1)))
                    cands.append(dict(config=cname, image=f.name, i=i, view=vname, id=int(d.id), hamming=int(d.hamming),
                                      score=sc, inner=inn, fit=None if d.fit is None else float(d.fit),
                                      blur=None if d.blur is None else [float(x) for x in d.blur], side_px=round(side, 1),
                                      passes_score=bool(sc is not None and sc >= floor[min(d.hamming, 1)]),
                                      passes_inner=None if inn is None else bool(inn >= MIN_INNER)))
    return counts, cands


def quant(x):
    x = np.asarray([v for v in x if v is not None], float)
    if len(x) == 0:
        return None
    return {"n": int(len(x)), "min": float(x.min()), "p10": float(np.percentile(x, 10)), "median": float(np.median(x)),
            "p90": float(np.percentile(x, 90)), "max": float(x.max())}


def summarise(counts, cands):
    out = {}
    for cname, by in counts.items():
        tot = np.sum(list(by.values()), axis=0)
        out[cname] = {"views": int(tot[0]), "detections": int(tot[1]), "views_with_detection": int(tot[2]),
                      "by_view": {k: dict(views=v[0], detections=v[1], views_with_detection=v[2]) for k, v in sorted(by.items())}}
    dist = {}
    for cname in ("nofloor", "nofloor_occluded"):
        cs = [c for c in cands if c["config"] == cname]
        dist[cname] = {
            "candidates": len(cs), "images": len({c["image"] for c in cs}),
            "score": quant([c["score"] for c in cs]), "inner": quant([c["inner"] for c in cs]),
            "score_hist": np.histogram([c["score"] for c in cs if c["score"] is not None], bins=20, range=(-1, 1))[0].tolist(),
            "inner_hist": np.histogram([c["inner"] for c in cs if c["inner"] is not None], bins=20, range=(-1, 1))[0].tolist(),
            "hist_edges": np.linspace(-1, 1, 21).round(2).tolist(),
            "passes_score": sum(c["passes_score"] for c in cs),
            "passes_score_and_inner": sum(c["passes_score"] and c["passes_inner"] is True for c in cs),
            "passes_score_fails_inner": sum(c["passes_score"] and c["passes_inner"] is False for c in cs),
            "fails_score_passes_inner": sum((not c["passes_score"]) and c["passes_inner"] is True for c in cs),
            "inner_none": sum(c["inner"] is None for c in cs),
            "by_hamming": {h: sum(c["hamming"] == h for c in cs) for h in (0, 1, 2)}}
    return out, dist


def main():
    tilted = "--tilted" in sys.argv
    sys.argv = [a for a in sys.argv if a != "--tilted"]
    src = Path(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 and int(sys.argv[2]) > 0 else None
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else max(1, (os.cpu_count() or 2) // 2)
    rows = list(csv.DictReader(open(src / "manifest.csv", newline="", encoding="utf-8")))[:n]
    files = [src / r["file"] for r in rows]
    step = 20
    jobs = [(files[k:k + step], k, tilted) for k in range(0, len(files), step)]
    counts, cands = {}, []
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        for done, (c, cs) in enumerate(ex.map(run_chunk, jobs), 1):
            for cname, by in c.items():
                for kind, v in by.items():
                    a = counts.setdefault(cname, {}).setdefault(kind, [0, 0, 0])
                    for q in range(3):
                        a[q] += v[q]
            cands += cs
            print(f"{min(done * step, len(files))}/{len(files)} images, {time.time() - t0:.0f} s, candidates {len(cands)}", flush=True)
    fp, dist = summarise(counts, cands)
    outname = "results_indoor_fp_tilted.json" if tilted else "results_indoor_fp.json"
    queries = sorted({r["query"] for r in rows})
    out = {"dataset": {"source": "Wikimedia Commons, CC0 1.0 (fetch_commons_cc0.py)", "images": len(files),
                       "queries": queries, "licenses": sorted({r["license"] for r in rows})},
           "views": {"full": "whole photograph", "warp": f"{NWARP} random views per photograph to 640x480 (as eval_survey.py neg)",
                     "_dim": "x0.06, noise 2"},
           "min_score": list(st.MIN_SCORE), "min_inner": MIN_INNER, "seed": SEED,
           "false_positives": fp, "distribution": dist, "candidates": cands}
    from env_info import env_info
    json.dump({"env": env_info(), **out}, open(RESULTS / outname, "w"), indent=1)
    for k, v in fp.items():
        print(k, v["detections"], "/", v["views"], v["by_view"])
    for k, v in dist.items():
        print(k, {a: b for a, b in v.items() if "hist" not in a})


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    main()
