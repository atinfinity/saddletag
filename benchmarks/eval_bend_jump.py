"""静止カメラの動画で、`Tracker.pose()` の値が「円筒の姿勢を使う・使わない」の切り替わりで跳ぶ大きさを測る (#231)。

場面は eval_bend_pose.py と同じ (eval_paper_curve.py の場面)。8 条件 x 乱数ごとに 6 場面 x 30 フレーム。同じ静止画にフレームごと別のノイズ
(σ = 2) を足し、実装後の Tracker と、円筒の合わせを止めた Tracker (`_BEND_RMS` = 0、main と同じ値) を同じ画像で回す。
隣り合う 2 フレームの姿勢の差 (回転の度、位置の % 距離) を、切り替わり (使う・使わないが変わる)・使い続けている間・使っていない間で分ける。
合否は付けない（値を出すだけ）。調整用の乱数 (TUNING_SEEDS) だけを受け付ける。

  PYTHONPATH=<実装の src>:benchmarks python benchmarks/eval_bend_jump.py gen --seeds 777 --out DIR
  PYTHONPATH=<実装の src>:benchmarks python benchmarks/eval_bend_jump.py sum --seeds 777 778 --out DIR

1 つの乱数の gen は数分。
"""
import argparse
import collections
import os
import pickle
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import saddletag as st  # noqa: E402
from eval_bend_pose import TUNING_SEEDS, DataError, ang, cond_of  # noqa: E402

cv2.setNumThreads(1)
SCENES, FRAMES = 6, 30
CFG = (("cyl+0.2@0", 48, 0), ("cyl+0.2@0", 96, 0), ("cyl-0.4@45", 48, 0), ("cyl+0.4@0", 48, 45), ("wave0.02/1@0", 48, 0),
       ("wave0.02/1@0", 96, 0), ("none", 48, 0), ("cyl-0.8@45", 48, 0))


def _rot(r):
    return cv2.Rodrigues(np.asarray(r, float).reshape(3, 1))[0]


def gen(args):
    import eval_defocus as ed
    import eval_paper_curve as pc
    S = pc.SIZE
    for seed in args.seeds:
        out = []
        for spec, size, tilt in CFG:
            cond = cond_of(pc, spec)
            for i in range(args.scenes):
                sc, ids, phi0, sign = pc.scene_of(seed, size, tilt, i)
                g = pc.geometry(sc, cond, phi0, sign, 10)
                if cond and g["graz"] > 85:
                    continue
                tid = ids["SaddleTag"]
                K, Rt = np.array(sc["K"], float), np.array(g["truth"][0], float)
                cv2.setRNGSeed(seed * 1000 + i)
                im = pc.render_curved(ed.modules_of("SaddleTag", tid), sc, g["prof"], g["phi"], g["light"]).astype(np.float32)
                new, plane = st.Tracker(K=K, size=S), st.Tracker(K=K, size=S)
                seq = []

                def mine(trk, gray):
                    return [d for d in trk.update(gray) if d.id == tid and np.linalg.norm(d.corners.mean(0) - g["center"]) < .3 * size]
                for f in range(args.frames):
                    nz = np.empty(im.shape, np.float32)
                    cv2.setRNGSeed(seed * 100003 + i * 101 + f + 1)
                    cv2.randn(nz, 0, 2.0)
                    gray = np.clip(np.rint(im + nz), 0, 255).astype(np.uint8)
                    da = mine(new, gray)
                    old = st._BEND_RMS
                    st._BEND_RMS = 0.0                       # the same frames without the cylinder: what main returns
                    try:
                        db = mine(plane, gray)
                        pb = plane.pose(db[0]) if db else None
                    finally:
                        st._BEND_RMS = old
                    if not da:
                        seq.append(None)
                        continue
                    d, bent = da[0], []
                    d._poses_ev(K, None, S, bent)
                    pa = new.pose(d)
                    seq.append(dict(used=bool(bent), ra=_rot(pa[0]), ta=np.ravel(pa[1]),
                                    rb=None if pb is None else _rot(pb[0]), tb=None if pb is None else np.ravel(pb[1])))
                out.append(dict(spec=spec, size=size, tilt=tilt, i=i, Rt=Rt, seq=seq))
        pickle.dump(dict(seed=seed, scenes=args.scenes, frames=args.frames, rows=out), open(Path(args.out) / f"jump_{seed}.pkl", "wb"))
        print(seed, len(out), flush=True)


def _q(v):
    v = np.array(v)
    if not len(v):
        return "n=0"
    return "n=%d 回転 中央/90%%/最大 %.2f/%.2f/%.2f 度  位置 中央/90%%/最大 %.3f/%.3f/%.3f %%" % (
        len(v), *np.percentile(v[:, 0], [50, 90]), v[:, 0].max(), *np.percentile(v[:, 1], [50, 90]), v[:, 1].max())


def summarize(seeds, out):
    S = []
    for s in seeds:
        fn = Path(out) / f"jump_{s}.pkl"
        if not fn.exists():
            raise DataError(f"missing {fn}")
        S += pickle.load(open(fn, "rb"))["rows"]
    if not S:
        raise DataError("no scenes")
    J, B, stat = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(lambda: [0, 0, 0, 0, 0])
    errn, errm = [], []
    for sc in S:
        k, seq = (sc["spec"], sc["size"], sc["tilt"]), sc["seq"]
        st_ = stat[k]
        us = [x["used"] for x in seq if x]
        st_[0] += 1
        st_[1] += len(us)
        st_[2] += sum(us)
        for x in seq:
            if x:
                errn.append(ang(x["ra"], sc["Rt"]))
                if x["rb"] is not None:
                    errm.append(ang(x["rb"], sc["Rt"]))
        for a, b in zip(seq, seq[1:]):
            if a is None or b is None:
                continue
            cls = "switch" if a["used"] != b["used"] else ("both" if a["used"] else "none")
            st_[3] += cls == "switch"
            J[k, cls].append((ang(a["ra"], b["ra"]), 100 * np.linalg.norm(a["ta"] - b["ta"]) / np.linalg.norm(b["ta"])))
            J["ALL", cls].append(J[k, cls][-1])
            if a["rb"] is not None and b["rb"] is not None:
                B[k].append((ang(a["rb"], b["rb"]), 100 * np.linalg.norm(a["tb"] - b["tb"]) / np.linalg.norm(b["tb"])))
                B["ALL"].append(B[k][-1])
        st_[4] += 0 < sum(us) < len(us)
    lines = [f"乱数 {list(seeds)}、場面 {len(S)}。隣り合う 2 フレームの姿勢の差。switch = 使う・使わないが変わる、both = 両方使う、none = 両方使わない"]
    for k in stat:
        s = stat[k]
        lines.append(f"{k} 場面 {s[0]} フレーム {s[1]} 使用 {s[2]} 切り替わり {s[3]} 使う・使わないの両方がある場面 {s[4]}")
        lines += [f"    {c:>6} {_q(J[k, c])}" for c in ("switch", "both", "none")]
        lines.append(f"    円筒なし (main と同じ) {_q(B[k])}")
    tot = [sum(stat[k][j] for k in stat) for j in range(5)]
    pairs = sum(len(J["ALL", c]) for c in ("switch", "both", "none"))
    lines.append(f"全体: 場面 {tot[0]}、隣り合う対 {pairs} のうち切り替わり {tot[3]}、使う・使わないの両方がある場面 {tot[4]}")
    lines += [f"    {c:>6} {_q(J['ALL', c])}" for c in ("switch", "both", "none")]
    lines.append(f"    円筒なし (main と同じ) {_q(B['ALL'])}")
    en, em = np.array(errn), np.array(errm)
    lines.append("回転の誤差 (真の姿勢との差、度) 中央/90%%: 実装後 %.2f/%.2f、main %.2f/%.2f" % (np.median(en), np.percentile(en, 90), np.median(em), np.percentile(em, 90)))
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("gen", "sum"):
        p = sub.add_parser(nm)
        p.add_argument("--seeds", type=int, nargs="+", required=True)
        p.add_argument("--out", required=True)
        if nm == "gen":
            p.add_argument("--scenes", type=int, default=SCENES)
            p.add_argument("--frames", type=int, default=FRAMES)
    a = ap.parse_args(argv)
    try:
        if any(s not in TUNING_SEEDS for s in a.seeds):
            raise DataError(f"seeds {sorted(set(a.seeds) - set(TUNING_SEEDS))} are not tuning seeds {TUNING_SEEDS}")
        if a.cmd == "gen":
            gen(a)
        else:
            print("\n".join(summarize(a.seeds, a.out)))
    except DataError as e:
        print("ERROR:", e, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
