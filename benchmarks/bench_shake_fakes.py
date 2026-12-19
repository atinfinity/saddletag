"""ブレた偽物の誤検出(#50 の続き、#5 の合成画像でできる部分)。黒枠つき格子 2 種・ArUco・AprilTag に、
synth_shake の PSF(line / dwell / arc180 / walk)を掛けて、別の ID(偽物は全部誤検出)が出る枚数を数える。
同じ偽物画像・同じ姿勢・同じ L・同じ乱数で PSF の種類だけ変える。L は 12 / 16 / 24 から画像ごとに選ぶ。
ノイズは PSF の後に 1 回だけ足す(描画は noise=0)。
使い方: python bench_shake_fakes.py --seeds 1,2,3,4 --n 1000 [--out results/results_shake_fakes.json]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

import bench as B
import saddletag as st
import synth_common as C
import synth_shake as sh
from saddletag import render as rd
from env_info import env_info

RESULTS = Path(__file__).resolve().parent / "results"
KINDS = ("line", "dwell", "arc180", "walk")


def run_seed(seed, n):
    rng = np.random.default_rng(1000 + seed)
    cv2.setRNGSeed(1000 + seed)
    bg = rd.background(1280, 720, rng)
    fakes = (("grid10", lambda: np.pad(rng.integers(0, 2, (8, 8)).astype(np.uint8), 1)),
             ("grid8", lambda: np.pad(rng.integers(0, 2, (6, 6)).astype(np.uint8), 1)),
             ("aruco", lambda: B.mods(B.AR_DICT, int(rng.integers(0, 250)))),
             ("april", lambda: B.mods(B.AP_DICT, int(rng.integers(0, 250)))))
    res = {k: {f: {"images": 0, "fp_images": 0, "detections": 0, "by_L": {}} for f, _ in fakes} for k in KINDS}
    for fname, gen in fakes:
        for _ in range(n):
            C.wait_for_file_gone()
            dist, tilt = rng.uniform(0.4, 1.5), rng.uniform(0, 50)
            R, t = rd.pose_from(dist, tilt, rng.uniform(0, 360), rng.uniform(0, 360))
            L = float(rng.choice([12, 16, 24]))
            img = rd.render(gen(), 0.1, B.K, R, t, bg, rng, noise=0)[0]
            psf_seed = int(rng.integers(0, 2**31))
            for kind in KINDS:
                psf, _ = sh.make_psf(kind, L, np.random.default_rng(psf_seed))
                ds = st.detect(sh.apply_psf(img, psf, noise=2.0))
                r = res[kind][fname]
                r["images"] += 1
                r["detections"] += len(ds)
                r["fp_images"] += int(len(ds) > 0)
                b = r["by_L"].setdefault(str(int(L)), [0, 0])
                b[0] += 1
                b[1] += int(len(ds) > 0)
    return dict(seed=seed, n=n, res=res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1,2,3,4")
    ap.add_argument("--n", type=int, default=1000, help="偽物 1 種・乱数シード 1 つあたりの画像数")
    ap.add_argument("--out", default=str(RESULTS / "results_shake_fakes.json"))
    a = ap.parse_args()
    cv2.setNumThreads(1)
    out = [run_seed(int(s), a.n) for s in a.seeds.split(",")]
    json.dump({"env": env_info(), "seeds": out}, open(a.out, "w"), indent=1)
    for d in out:
        print("seed", d["seed"], {k: sum(v["fp_images"] for v in d["res"][k].values()) for k in KINDS}, flush=True)
    sys.stdout.flush()
    os._exit(0)      # pupil_apriltags aborts in its destructor at interpreter exit
