"""Time of detect() with the automatic extra looks (#212): the default against the three looks turned off, one OpenCV thread,
the modes one after the other on each image, best of --rep runs. Run it alone on the machine.

    uv run --group bench python benchmarks/speed_auto_look.py [--photos DIR] [--step 6] [--rep 9] [--out OUT.json]

"read by a look": synthetic images that are empty at first and read by one of the looks that ran before #212 as well.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import cv2
import eval_auto_look as ea
import numpy as np

import saddletag as st

MODES = {**ea.MODES, "far_tags=True": dict(strong_blur=False, backlight=False, far_tags=True)}


def scenes(w, h, size, n=6):
    """n frames with one tag of size px, or without a tag (size 0)."""
    r = np.random.default_rng(1)
    return [ea.ec.to_u8(ea.ec.base_image(ea.ec.scene(r, w, h, size or 24, 30), st.module_matrix(i) if size else None, 2, 0, r))
            for i in range(n)]


def late():
    """Images that are read without the new looks, but not by the first pass."""
    out, first, second = [], [], st._second_pass
    st._second_pass = lambda *a, **k: first.append(not a[2]) or second(*a, **k)
    for c in ea.SCREEN + ea.STILL:
        for i in range(3):
            img = ea.image(c, i, 777)[0]
            first.clear()
            if st.detect(img, **ea.OFF) and first and first[0]:
                out.append(img)
    st._second_pass = second
    return out[:60]


def measure(imgs, rep):
    x = np.full((len(imgs), len(MODES)), np.inf)
    for q in range(rep):
        for i, g in enumerate(imgs):
            for j in np.roll(range(len(MODES)), q):
                t = time.perf_counter()
                st.detect(g, **list(MODES.values())[j])
                x[i, j] = min(x[i, j], 1e3 * (time.perf_counter() - t))
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--photos")
    ap.add_argument("--step", type=int, default=6)
    ap.add_argument("--rep", type=int, default=9)
    ap.add_argument("--out")
    a = ap.parse_args()
    cv2.setNumThreads(1)
    sets = {"one tag 720p": scenes(1280, 720, 96), "one tag 1080p": scenes(1920, 1080, 96), "read by a look": late(),
            "no tag 720p": scenes(1280, 720, 0), "no tag 1080p": scenes(1920, 1080, 0)}
    if a.photos:
        files = sorted(p for p in Path(a.photos).expanduser().rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[::a.step]
        gs = [cv2.imread(str(p), 0) for p in files]
        sets["photographs"] = [cv2.resize(g, None, fx=(s := 1280 / max(g.shape)), fy=s, interpolation=cv2.INTER_AREA) for g in gs]
    res = dict(machine=platform.machine(), cpus=st._cpus(), modes=list(MODES), rows={})
    print(" " * 22 + "  ".join(f"{m:>26}" for m in MODES), " (median / p90 / max, ms)")
    for k, imgs in sets.items():
        q = np.round(np.percentile(measure(imgs, a.rep), (50, 90, 100), axis=0), 2).T
        res["rows"][k] = dict(images=len(imgs), ms=q.tolist())
        print(f"{k:16} {len(imgs):4} ", "  ".join(f"{' / '.join(f'{v:.2f}' for v in r):>26}" for r in q), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
