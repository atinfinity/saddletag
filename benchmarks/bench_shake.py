"""曲線・不均一な手ブレのベンチ(Issue #5 の合成画像でできる部分)。位置によらない PSF を畳み込む。

軌跡: line / ramp / dwell / arc90 / arc180 / walk、経路長 L = 8 / 12 / 16 / 24 px。
真値はタグ平面の透視変換(露光中の平均位置 = PSF の重心)。3 手法に同じ PSF を掛ける。
使い方: python bench_shake.py [--n 60] [--seeds 1,2,3,4] [--out results/results_shake.json]
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import cv2
import saddletag as st
from saddletag import render as rd
from env_info import env_info
import bench as B
import synth_shake as sh
import synth_common as C

RESULTS = Path(__file__).resolve().parent / "results"
LENGTHS = (8, 12, 16, 24)
DIST = 0.75
ALL = [(k, L) for k in sh.KINDS for L in LENGTHS]


def run(n, seeds, out_path, kinds=sh.KINDS, lengths=LENGTHS):
    cv2.setNumThreads(1)
    conds = [(k, L) for k in kinds for L in lengths]
    frames = {c: [] for c in conds}
    for seed in seeds:
        bg = rd.background(B.W, B.H, np.random.default_rng(seed))
        for kind, L in conds:
            ci = ALL.index((kind, L))      # 絞り込んでも乱数が全条件実行時と同じになるように
            C.wait_for_file_gone()
            cv2.setRNGSeed(1000 * seed + ci)
            for i in range(n):
                # 姿勢・ID は条件によらず (seed, i) で決まる。PSF だけ条件ごと
                pr = np.random.default_rng([seed, i])
                R, t = rd.pose_from(DIST, pr.uniform(0, 50), pr.uniform(0, 360), pr.uniform(0, 360),
                                    (pr.uniform(-.15, .15) * DIST, pr.uniform(-.08, .08) * DIST))
                sid = int(pr.integers(0, len(st.CODES))); aid = int(pr.integers(0, 250))
                psf, info = sh.make_psf(kind, L, np.random.default_rng([seed, i, ci]))
                row = {}
                for m, mod, tid in (("SaddleTag", st.module_matrix(sid), sid),
                                    ("AprilTag", B.mods(B.AP_DICT, aid), aid),
                                    ("ArUco", B.mods(B.AR_DICT, aid), aid)):
                    img, Hc = rd.render(mod, B.SIZE, B.K, R, t, bg, pr, noise=0)
                    img = sh.apply_psf(img, psf, noise=2.0)
                    gt_fn = lambda p, Hc=Hc: cv2.perspectiveTransform(  # noqa: E731
                        np.asarray(p, np.float64).reshape(-1, 1, 2), Hc).reshape(-1, 2)
                    row[m] = C.detect_and_score(m, img, tid, gt_fn, lambda p: (p, None), B.K, B.SIZE, R, t)
                frames[(kind, L)].append(dict(row=row, seed=seed, diag=info["diag"], straight=info["straight"]))
            print("seed", seed, kind, L, flush=True)
    out = {"env": env_info(), "n_per_seed": n, "seeds": list(seeds), "dist_m": DIST, "conds": []}
    for (kind, L), fr in frames.items():
        rows = [f["row"] for f in fr]
        res = C.summarize(rows)
        by_seed = {str(s): {m: float(np.mean([f["row"][m]["ok"] for f in fr if f["seed"] == s])) for m in C.METHODS}
                   for s in seeds}
        out["conds"].append(dict(
            kind=kind, L=L, res=res, by_seed=by_seed,
            psf=dict(diag_med=float(np.median([f["diag"] for f in fr])),
                     straight_med=float(np.median([f["straight"] for f in fr]))),
            frames=[[round(f["straight"], 3), round(f["diag"], 2)] + [int(f["row"][m]["ok"]) for m in C.METHODS]
                    for f in fr]))
        r = res
        print(kind, L, {m: (round(r[m]["rate"], 3), round(r[m].get("t_med", -1), 3), r[m]["wrong"]) for m in C.METHODS},
              flush=True)
    json.dump(out, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seeds", default="1,2,3,4")
    ap.add_argument("--kinds", default=",".join(sh.KINDS), help="軌跡の種類(カンマ区切り)")
    ap.add_argument("--lengths", default=",".join(map(str, LENGTHS)), help="経路長 px(カンマ区切り)")
    ap.add_argument("--out", default=str(RESULTS / "results_shake.json"))
    a = ap.parse_args()
    run(a.n, [int(s) for s in a.seeds.split(",")], a.out,
        a.kinds.split(","), [int(x) for x in a.lengths.split(",")])
    sys.stdout.flush()
    import os
    os._exit(0)      # pupil_apriltags aborts in its destructor at interpreter exit; results are already saved
