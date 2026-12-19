"""レンズ歪みのベンチ(Issue #4 の合成画像でできる部分)。光線追跡で歪んだタグ画像を作る(synth_distort.py)。

モデル 9 種(1280x720): 歪みなし、Brown(f=920、k1 = -0.2 / -0.1 / +0.1 / +0.2)、広角(k1=-0.30、k2=+0.10)、
等距離射影の魚眼(水平画角 120 / 150 / 180 度)。タグ中心の画面内位置 3 帯(半対角線比 rho が 0〜0.3、0.4〜0.6、
0.7〜0.9)× 見かけの一辺 60 / 120 px。真値は同じ歪みモデルで投影した点。姿勢推定には正しい K と歪み係数を渡す。
--lens で、同じ SaddleTag の画像に detect(..., lens=正しいレンズモデル) を掛けた列 SaddleTag+lens を足す
(描画と乱数の順は変えない)。
使い方: python bench_distortion.py [--n 100] [--seed 31] [--lens] [--out results/results_distortion.json]
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import cv2
import saddletag as st
from saddletag import lens as sl
from saddletag import render as rd
from env_info import env_info
import bench as B
import synth_distort as sd
import synth_common as C

RESULTS = Path(__file__).resolve().parent / "results"
W, H = B.W, B.H
HALF_DIAG = float(np.hypot(W / 2, H / 2))
BANDS = {"center": (0.0, 0.3), "mid": (0.4, 0.6), "edge": (0.7, 0.9)}
SIDES = (60, 120)
MAX_TRIES = 3000


def _fisheye(fov):
    f = (W / 2) / np.deg2rad(fov / 2)
    return sd.Fisheye(np.array([[f, 0, W / 2 - 0.5], [0, f, H / 2 - 0.5], [0, 0, 1]]))


def models():
    """(名前, モデル)。名前は JSON のキー。"""
    return [("none", sd.Brown(B.K, np.zeros(5))),
            ("k1=-0.2", sd.Brown(B.K, [-0.2, 0, 0, 0, 0])), ("k1=-0.1", sd.Brown(B.K, [-0.1, 0, 0, 0, 0])),
            ("k1=+0.1", sd.Brown(B.K, [0.1, 0, 0, 0, 0])), ("k1=+0.2", sd.Brown(B.K, [0.2, 0, 0, 0, 0])),
            ("wide", sd.Brown(B.K, [-0.30, 0.10, 0, 0, 0])),
            ("fisheye120", _fisheye(120)), ("fisheye150", _fisheye(150)), ("fisheye180", _fisheye(180))]


def lib_lens(model):
    """ベンチのモデルと同じ式の saddletag.lens のモデル(detect(..., lens=) に渡す)。"""
    return sl.Brown(model.K, model.dist) if model.kind == "brown" else sl.Fisheye(model.K)


def sample_pose(model, band, side, rng):
    """帯の中に収まり、タグと余白が画面内に見える姿勢を引く。戻り値 (R, t, rho) か None。"""
    lo, hi = BANDS[band]
    for _ in range(MAX_TRIES):
        rho = rng.uniform(lo, hi); az = rng.uniform(0, 2 * np.pi)
        uv = np.array([W / 2 - 0.5 + rho * HALF_DIAG * np.cos(az), H / 2 - 0.5 + rho * HALF_DIAG * np.sin(az)])
        if not (0 <= uv[0] < W and 0 <= uv[1] < H):
            continue
        R, _ = rd.pose_from(1.0, rng.uniform(0, 50), rng.uniform(0, 360), rng.uniform(0, 360))
        t = sd.place_tag(model, B.SIZE, 8, uv, R, side)
        if t is not None and sd.in_view(model, B.SIZE, 8, R, t, W, H):
            return R, t, rho, uv
    return None


def hres(model, R, t):
    """真値の格子点に最もよく合うホモグラフィからの残差 RMS(px): 歪みの強さの目安。"""
    g = np.linspace(0.5, 9.5, 10)
    mods = np.array([[x, y] for x in g for y in g])
    q = sd.project_modules(model, mods, B.SIZE, 10, R, t)
    Hm, _ = cv2.findHomography(mods, q, 0)
    e = cv2.perspectiveTransform(mods.reshape(-1, 1, 2), Hm).reshape(-1, 2) - q
    return float(np.sqrt((e ** 2).sum(1).mean()))


def run(n, seed, out_path, only=None, lens=False):
    cv2.setNumThreads(1)
    methods = C.METHODS + ((C.LENS,) if lens else ())
    out = {"env": env_info(), "n": n, "seed": seed, "conds": []}
    if lens:
        out["lens"] = True
    for mi, (mname, model) in enumerate(models()):
        if only and mname not in only:
            continue
        for bi, band in enumerate(BANDS):
            for si, side in enumerate(SIDES):
                C.wait_for_file_gone()
                rng = np.random.default_rng([seed, mi, bi, si]); cv2.setRNGSeed(seed + 100 * mi + 10 * bi + si)
                bg = rd.background(W, H, np.random.default_rng(seed))
                rows, hr, rhos, sides = [], [], [], []
                failed = False
                for _ in range(n):
                    pose = sample_pose(model, band, side, rng)
                    if pose is None:
                        failed = True
                        break
                    R, t, rho, _ = pose
                    sid = int(rng.integers(0, len(st.CODES))); aid = int(rng.integers(0, 250))
                    row = {}
                    for m, mod, tid in (("SaddleTag", st.module_matrix(sid), sid),
                                        ("AprilTag", B.mods(B.AP_DICT, aid), aid),
                                        ("ArUco", B.mods(B.AR_DICT, aid), aid)):
                        img, proj = sd.render_distorted(mod, B.SIZE, model, R, t, bg, blur=0.7, noise=2.0)
                        Kp = B.K if model.kind == "brown" else model.K
                        row[m] = C.detect_and_score(m, img, tid, proj, model.pose_inputs, Kp, B.SIZE, R, t)
                        if lens and m == "SaddleTag":
                            row[C.LENS] = C.detect_and_score(C.LENS, img, tid, proj, model.pose_inputs, Kp, B.SIZE, R, t,
                                                             lens=lib_lens(model))
                    rows.append(row)
                    hr.append(hres(model, R, t)); rhos.append(rho)
                    sides.append(sd.apparent_side(model, B.SIZE, 8, R, t))
                if failed:
                    out["conds"].append(dict(model=mname, band=band, side=side, infeasible=True, n_done=len(rows)))
                    print(mname, band, side, "INFEASIBLE after", len(rows), flush=True)
                    continue
                res = C.summarize(rows, methods)
                out["conds"].append(dict(model=mname, band=band, side=side, res=res, hres_med=float(np.median(hr)),
                                         hres_max=float(np.max(hr)), rho_med=float(np.median(rhos)),
                                         side_med=float(np.median(sides))))
                print(mname, band, side, "hres %.2f" % np.median(hr),
                      {m: (round(res[m]["rate"], 3), round(res[m].get("r_med", -1), 3), res[m]["wrong"]) for m in methods},
                      flush=True)
    json.dump(out, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--only", default="", help="モデル名をカンマ区切りで(試走用)")
    ap.add_argument("--lens", action="store_true", help="SaddleTag+lens の列を足す")
    ap.add_argument("--out", default=str(RESULTS / "results_distortion.json"))
    a = ap.parse_args()
    run(a.n, a.seed, a.out, [s for s in a.only.split(",") if s], a.lens)
    sys.stdout.flush()
    import os
    os._exit(0)      # pupil_apriltags aborts in its destructor at interpreter exit; results are already saved
