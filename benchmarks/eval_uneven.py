"""#109: uneven light and lost contrast (tablet screen, steep tilt, glare), synthetic.

A 38 mm tag shown on a screen seen from 0.5 / 1.0 m and 0-75 deg off axis, 1920x1080, f = 1421 px (an iPad
camera): the tag is 54 x 18 px at 1.0 m 70 deg. Three looks per condition:
  ideal      paper: white 215, black 30
  lcd        off-axis loss of an IPS screen (assumed): contrast 1 - 0.5 (tilt / 80)^2, the black rises more than
             the white falls
  lcd+glare  lcd plus a smooth reflection over the screen, up to +45 gray levels
Every condition is run at work_size 1920 (no shrinking, tilted=False), at the default (auto, 960; since #142 with the
automatic look of tilted=None) and at the default with detect(tilted=True) ("auto+tilted", #114), on the same N images. Tilts 0-80 deg.
60 images without a tag (different backgrounds) count the false detections.

  --stages      where a missed tag is lost (binarisation / quad candidate / bits / frame check ...), at work 1920
  --baselines   ArUco and AprilTag on the same poses (needs the bench group)
  --out NAME    result file in results/ (default uneven.json)
  --only SUBSTR run the conditions whose label contains SUBSTR (e.g. "lcd+glare 1.0 m 70"); "none" = only the
                tag-free images. The rows are merged into an existing --out file, so a long run can be split
  N             images per condition (default 100)

Usage: uv run --group bench python eval_uneven.py [N] [--stages] [--baselines] [--out NAME] [--only SUBSTR]
The images do not depend on the options or on the detector: the same file from main and from a branch compares
image by image (`hits` is a 0/1 string per image).
"""
import json, os, sys, time
from collections import Counter
from pathlib import Path
import numpy as np, cv2
import saddletag as st
from saddletag import render as rd
from env_info import env_info

cv2.setNumThreads(1)
RESULTS = Path(__file__).resolve().parent / "results"
W, H, F = 1920, 1080, 1421.0
K = np.array([[F, 0, 963.97], [0, F, 552.19], [0, 0, 1]])
SIZE = 0.038
BLUR = 0.7
BG_SEED = 7
PHOTOS = ("ideal", "lcd", "lcd+glare")
DISTS = (0.5, 1.0)
TILTS = (0, 50, 60, 70, 75, 80)
WORKS = (1920, None)
# the columns: (key, work_size, tilted). "auto+tilted" is the default work size with detect(tilted=True) (#114)
# "1920" is work_size=1920 alone (tilted=False, no automatic look, #142); "auto" is the default (tilted=None)
# "off" is the default work size with tilted=False: the default before #142 (no automatic look)
RUNS = (("1920", 1920, False), ("off", None, False), ("auto", None, None), ("auto+tilted", None, True))
NNONE = 60


def contrast(tilt):
    """Assumed IPS off-axis contrast: 1 at 0 deg, 0.72 at 60 deg, 0.5 at 80 deg."""
    return 1 - 0.5 * (tilt / 80) ** 2


def render(mods, R, t, bg, rng, photo, glare_dir, tilt, K=K, size=SIZE):
    white, black = 215, 30
    if photo in ("lcd", "lcd+glare"):
        d = contrast(tilt)
        span = white - black
        black, white = int(30 + (1 - d) * 0.7 * span), int(215 - (1 - d) * 0.3 * span)
    img, Hc = rd.render(mods, size, K, R, t, bg, rng, BLUR, 0.0, 1.0, white=white, black=black)
    if photo == "lcd+glare":     # smooth reflection over the screen area (tag + quiet zone), up to +45 levels
        k = mods.shape[0]
        q = rd.QUIET
        quad = cv2.perspectiveTransform(np.float64([[[-q, -q], [k + q, -q], [k + q, k + q], [-q, k + q]]]), Hc)[0]
        mask = np.zeros(img.shape, np.uint8)
        cv2.fillConvexPoly(mask, np.round(quad).astype(np.int32), 1)
        yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]].astype(np.float32)
        c = quad.mean(0)
        r = np.linalg.norm(quad[0] - quad[2]) / 2
        g = ((xx - c[0]) * np.cos(glare_dir) + (yy - c[1]) * np.sin(glare_dir)) / r      # -1..1 across the screen
        img = np.where(mask > 0, np.clip(img + 45 * np.clip((g + 1) / 2, 0, 1), 0, 255), img).astype(np.uint8)
    return np.clip(img + rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8), Hc


def condition_images(bg, photo, dist, tilt, n, seed=None):
    """Yield (id, image, homography modules->image, pose R, t, glare direction) for one condition."""
    rng = np.random.default_rng(109 if seed is None else seed)
    for _ in range(n):
        R, t = rd.pose_from(dist, tilt, rng.uniform(0, 360), rng.uniform(0, 360),
                            (rng.uniform(-.2, .2) * dist, rng.uniform(-.1, .1) * dist))
        sid = int(rng.integers(0, len(st.CODES)))
        gd = rng.uniform(0, 2 * np.pi)
        img, Hc = render(st.module_matrix(sid), R, t, bg, rng, photo, gd, tilt)
        yield sid, img, Hc, R, t, gd


# ---- where is a missed tag lost (first stage of detect(), at work 1920) --------------------------------------
def frame_pair(modq, wb):
    """Differential frame check: each ring module against its outward quiet neighbour."""
    n = 0
    Mq = st._MQ
    for i in range(1, Mq - 1):
        for j in range(1, Mq - 1):
            if i in (1, Mq - 2) or j in (1, Mq - 2):
                oi = 0 if i == 1 else (Mq - 1 if i == Mq - 2 else i)
                oj = 0 if j == 1 else (Mq - 1 if j == Mq - 2 else j)
                n += modq[oi, oj] - modq[i, j] > 0.3 * wb
    return n


def _one(img, cnt, tid, gt):
    n = len(cnt)
    if n < 4 * st.M * st.MIN_MODULE_PX:
        return (1, "1 contour too short")
    approx = cv2.approxPolyDP(cnt, 0.03 * n, True)
    if len(approx) != 4 or not cv2.isContourConvex(approx):
        return (2, "2 not a convex 4-gon")
    area = cv2.contourArea(approx, True)
    approx = approx.reshape(4, 2)
    cnt = cnt.reshape(-1, 2)
    if area < 0:
        approx = approx[::-1]
        cnt = cnt[::-1]
    quad = st._fit_quad(cnt, approx)
    if quad is None:
        return (3, "3 _fit_quad rejected")
    Hm = cv2.getPerspectiveTransform(st._SRC_SQ, quad.astype(np.float32))
    patch = cv2.warpPerspective(img, Hm @ st._CAN, (st._MQ * st._Q, st._MQ * st._Q),
                                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    modq = patch.reshape(st._MQ, st._Q, st._MQ, st._Q)[:, 1:3, :, 1:3].astype(np.float32).mean((1, 3))
    mod = modq[1:-1, 1:-1]
    inner = mod[1:-1, 1:-1].reshape(st.N, 2, st.N, 2)
    diag = inner[:, 0, :, 0] + inner[:, 1, :, 1]
    anti = inner[:, 0, :, 1] + inner[:, 1, :, 0]
    v = (diag - anti) * 0.5
    white = np.maximum(diag, anti).mean() * 0.5
    black = np.minimum(diag, anti).mean() * 0.5
    mid = 0.5 * (white + black)
    if white - black < st.MIN_CONTRAST:
        return (4, "4a contrast below minimum")
    nr, nq = int((mod[st._RING] < mid).sum()), int((modq[st._QRING] > mid).sum())
    weak = nr < 32 or nq < 40
    npair = frame_pair(modq, white - black)
    word = st._to_word(v > 0)
    t, _ = st._decode(word, np.abs(v) < st.ERASED_BELOW * (white - black))
    if t < 0:
        return (5, "4b bits do not decode")
    if t != tid:
        return (6, "4c other ID")
    if weak:
        return (7 if npair < 32 else 8, "5a decoded right, frame check fails")
    return (9, "5b decoded, frame ok (dropped later if missed)")


def stage(img, Hc, tid):
    """Furthest stage reached by a contour of the tag's size at the tag (work 1920 = the image itself)."""
    blk = getattr(st, "ADAPT_BLOCK", None) or max(15, (min(img.shape) // 12) | 1)
    binary = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, blk, st.ADAPT_C)
    binary = cv2.bitwise_and(binary, cv2.threshold(cv2.blur(binary, (3, 3)), 255 * 2.5 / 9, 255, cv2.THRESH_BINARY)[1])
    cnts, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    gt = cv2.perspectiveTransform(np.float64([[[0, 0], [10, 0], [10, 10], [0, 10]]]), Hc)[0]
    c0 = gt.mean(0)
    bb = gt.max(0) - gt.min(0)
    best = (0, "0 no contour of the tag's size at the tag")
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        if abs(x + bw / 2 - c0[0]) > 0.3 * bb[0] + 2 or abs(y + bh / 2 - c0[1]) > 0.3 * bb[1] + 2:
            continue
        if not (0.6 * bb[0] < bw < 1.6 * bb[0] and 0.6 * bb[1] < bh < 1.6 * bb[1]):
            continue
        r = _one(img, c, tid, gt)
        if r[0] > best[0]:
            best = r
    return best


# ---- main ----------------------------------------------------------------------------------------------------
def opt(name):
    for i, a in enumerate(sys.argv):
        if a == name and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return None


def main():
    n = next((int(a) for a in sys.argv[1:] if a.isdigit()), 100)
    stages, baselines = "--stages" in sys.argv, "--baselines" in sys.argv
    out_name, only = opt("--out") or "uneven.json", opt("--only")
    if baselines:
        import bench as B
        B.K, B.SIZE = K, SIZE
    bg = rd.background(W, H, np.random.default_rng(BG_SEED))
    rows, t0 = [], time.time()
    prev = json.load(open(RESULTS / out_name)) if only and (RESULTS / out_name).exists() else {}
    for photo in PHOTOS:
        for dist in DISTS:
            for tilt in TILTS:
                label = f"{photo} {dist} m {tilt}"
                if only and only not in label or only == "none":
                    continue
                hits = {k: [] for k, _, _ in RUNS}
                wrong = {k: 0 for k, _, _ in RUNS}
                st_cnt = Counter()
                base = {"ArUco": [], "AprilTag": []}
                for sid, img, Hc, R, t, gd in condition_images(bg, photo, dist, tilt, n):
                    for k, w, tl in RUNS:
                        ds = st.detect(img, work_size=w, tilted=tl)
                        hits[k].append(int(any(d.id == sid for d in ds)))
                        wrong[k] += any(d.id != sid for d in ds)
                    if stages:
                        st_cnt[stage(img, Hc, sid)[1]] += 1
                    if baselines:
                        brng = np.random.default_rng(int(sid) * 7 + 1)
                        aid = int(brng.integers(0, 250))
                        im2, H2 = render(B.mods(B.AR_DICT, aid), R, t, bg, brng, photo, gd, tilt)
                        base["ArUco"].append(int(B.run_aruco(im2, aid, H2) is not None))
                        im2, H2 = render(B.mods(B.AP_DICT, aid), R, t, bg, brng, photo, gd, tilt)
                        base["AprilTag"].append(int(B.run_april(im2, aid, H2) is not None))
                row = {"photo": photo, "dist": dist, "tilt": tilt, "n": n,
                       "rate": {k: sum(hits[k]) / n for k, _, _ in RUNS},
                       "wrong_id": {k: int(wrong[k]) for k, _, _ in RUNS},
                       "hits": {k: "".join(map(str, hits[k])) for k, _, _ in RUNS}}
                if stages:
                    row["stages"] = dict(sorted(st_cnt.items()))
                if baselines:
                    row["baselines"] = {m: sum(v) / n for m, v in base.items()}
                rows.append(row)
                print(label, row["rate"], "wrong", row["wrong_id"], dict(sorted(st_cnt.items())) if stages else "",
                      row.get("baselines", ""), f"{time.time() - t0:.0f} s", flush=True)
    none = prev.get("no_tag", {}).get("detections", {})
    if not only or only == "none":
        none = {k: 0 for k, _, _ in RUNS}
        for i in range(NNONE):
            rng = np.random.default_rng(5000 + i)
            bgi = rd.background(W, H, rng)
            img = np.clip(bgi + rng.normal(0, 2.0, bgi.shape), 0, 255).astype(np.uint8)
            for k, w, tl in RUNS:
                none[k] += len(st.detect(img, work_size=w, tilted=tl))
        print("no tag,", NNONE, "images: detections", none, flush=True)
    keep = [r for r in prev.get("rows", []) if (r["photo"], r["dist"], r["tilt"]) not in {(x["photo"], x["dist"], x["tilt"]) for x in rows}]
    rows = keep + rows
    order = {(p, d, t): i for i, (p, d, t) in enumerate((p, d, t) for p in PHOTOS for d in DISTS for t in TILTS)}
    rows.sort(key=lambda r: order[(r["photo"], r["dist"], r["tilt"])])
    json.dump({"env": env_info(), "n": n, "rows": rows, "no_tag": {"images": NNONE, "detections": none},
               "wrong_id_total": sum(sum(r["wrong_id"].values()) for r in rows)}, open(RESULTS / out_name, "w"), indent=1)
    print("saved", RESULTS / out_name, flush=True)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)      # pupil_apriltags aborts in its destructor at interpreter exit; results are already saved
