"""静止カメラの動画で、`Tracker.pose()` の値が「円筒の姿勢を使う・使わない」の切り替わりで跳ぶ大きさを測る (#231、#245)。

場面は eval_bend_pose.py と同じ (eval_paper_curve.py の場面)。8 条件 x 乱数ごとに 12 場面 x 30 フレーム。同じ静止画にフレームごと別のノイズ
(σ = 2) を足し、その tree の Tracker と、円筒の合わせを止めた Tracker (`_BEND_RMS` = 0、平面の姿勢) を同じ画像で回す。
「使った」は Tracker が返した値が、`poses()` のどちらとも違う（= 円筒の姿勢）ことで数える。
隣り合う 2 フレームの姿勢の差 (回転の度、位置の % 距離) を、切り替わり (使う・使わないが変わる)・使い続けている間・使っていない間で分ける。
sum は 0.8.0 (--label main) と実装後 (--label new) の両方を読み、A10・A11 を判定する（1° 超の跳びの対の数）。
調整用の乱数 (TUNING_SEEDS) 以外は --final が要る。最終確認用の乱数 (FINAL_SEEDS) は、sum では両方そろっているときだけ判定する。

  PYTHONPATH=<0.8.0 の src>:benchmarks python benchmarks/eval_bend_jump.py gen --label main --seeds 246801 --out DIR [--cfg 0 1 2]
  PYTHONPATH=<実装の src>:benchmarks python benchmarks/eval_bend_jump.py gen --label new --seeds 246801 --out DIR
  python benchmarks/eval_bend_jump.py sum --seeds 246801 5510011 --out DIR [--final]

gen は条件 (--cfg、0〜7) ごとに分けて回せる。1 つの乱数・1 つの条件で 1 分ほど。sum の終了コード: 0 = A10・A11 が通った、1 = 外れた（表は出す）、2 = データの不備（main と new の場面・フレーム数が違う、
A10・A11 の条件が欠ける、重複、src が同じ、0.8.0 側の対が 0、--final で片方の乱数だけ、など）。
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
SCENES, FRAMES = 12, 30
CFG = (("cyl+0.2@0", 48, 0), ("cyl+0.2@0", 96, 0), ("cyl-0.4@45", 48, 0), ("cyl+0.4@0", 48, 45), ("wave0.02/1@0", 48, 0),
       ("wave0.02/1@0", 96, 0), ("none", 48, 0), ("cyl-0.8@45", 48, 0))


A10_CFG = (4, 5)                  # wave0.02/1@0 (48, 96 px)
A11_CFG = (0, 1, 2, 3, 7)         # the five cylinder settings
A10_RATIO, A11_RATIO = 0.30, 1.10
FINAL_SEEDS = (6620051, 6620063)  # 最終確認用 (動画)。sum の --final では両方がそろっているときだけ判定する


def check_seeds(seeds, final, need_both=False):
    if not seeds:
        raise DataError("--seeds is empty")
    if not final and any(s not in TUNING_SEEDS for s in seeds):
        raise DataError(f"seeds {sorted(set(seeds) - set(TUNING_SEEDS))} are not tuning seeds {TUNING_SEEDS}: pass --final")
    if final and need_both and not set(FINAL_SEEDS) <= set(seeds):
        raise DataError(f"--final needs both {FINAL_SEEDS}, got {sorted(set(seeds))}")


def _rot(r):
    return cv2.Rodrigues(np.asarray(r, float).reshape(3, 1))[0]


def gen(args):
    import eval_defocus as ed
    import eval_paper_curve as pc
    S = pc.SIZE
    for seed in args.seeds:
        out = []
        for j in args.cfg:
            spec, size, tilt = CFG[j]
            cond = cond_of(pc, spec)
            for i in range(args.scenes):
                sc, ids, phi0, sign = pc.scene_of(seed, size, tilt, i)
                g = pc.geometry(sc, cond, phi0, sign, 10)
                if cond and g["graz"] > 85:
                    continue
                tid = ids["SaddleTag"]
                K, Rt = np.array(sc["K"], float), np.array(g["truth"][0], float)
                cv2.setRNGSeed((seed * 1000 + i) % 2147483647)
                im = pc.render_curved(ed.modules_of("SaddleTag", tid), sc, g["prof"], g["phi"], g["light"]).astype(np.float32)
                new, plane = st.Tracker(K=K, size=S), st.Tracker(K=K, size=S)
                seq = []

                def mine(trk, gray):
                    return [d for d in trk.update(gray) if d.id == tid and np.linalg.norm(d.corners.mean(0) - g["center"]) < .3 * size]
                for f in range(args.frames):
                    nz = np.empty(im.shape, np.float32)
                    cv2.setRNGSeed((seed * 100003 + i * 101 + f + 1) % 2147483647)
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
                    d = da[0]
                    pa = new.pose(d)
                    used = not any(np.array_equal(np.ravel(pa[0]), np.ravel(q[0])) for q in d.poses(K, None, S))     # what the Tracker really returned
                    seq.append(dict(used=used, ra=_rot(pa[0]), ta=np.ravel(pa[1]),
                                    rb=None if pb is None else _rot(pb[0]), tb=None if pb is None else np.ravel(pb[1])))
                out.append(dict(spec=spec, size=size, tilt=tilt, i=i, seed=seed, Rt=Rt, seq=seq))
        tag = "" if tuple(args.cfg) == tuple(range(len(CFG))) else "_c" + "".join(map(str, args.cfg))
        pickle.dump(dict(seed=seed, label=args.label, src=st.__file__, scenes=args.scenes, frames=args.frames, rows=out),
                    open(Path(args.out) / f"jump_{args.label}_{seed}{tag}.pkl", "wb"))
        print(args.label, seed, tag, len(out), flush=True)


def _q(v):
    v = np.array(v)
    if not len(v):
        return "n=0"
    return "n=%d 回転 中央/90%%/最大 %.2f/%.2f/%.2f 度  位置 中央/90%%/最大 %.3f/%.3f/%.3f %%" % (
        len(v), *np.percentile(v[:, 0], [50, 90]), v[:, 0].max(), *np.percentile(v[:, 1], [50, 90]), v[:, 1].max())


def load(out, label, seeds, srcs=None):
    """The scenes of the gen files of `label`: one file per seed, or one per seed and `--cfg` group. Each scene gets its `seed`.
    `srcs`, if given, is a set that gets the `saddletag` locations the files were made with. Scenes made twice are an error."""
    S, seen = [], set()
    for s in seeds:
        fs = sorted(Path(out).glob(f"jump_{label}_{s}.pkl")) + sorted(Path(out).glob(f"jump_{label}_{s}_c*.pkl"))
        if not fs:
            raise DataError(f"missing jump_{label}_{s}*.pkl in {out}")
        for fn in fs:
            d = pickle.load(open(fn, "rb"))
            if d.get("label") != label or d.get("seed") != s:
                raise DataError(f"{fn} is not a {label} file of seed {s}")
            if srcs is not None:
                srcs.add(d.get("src"))
            for r in d["rows"]:
                r["seed"] = s
                k = skey(r)
                if k in seen:
                    raise DataError(f"scene {k} of {label} is in the files twice")
                seen.add(k)
                S.append(r)
    if not S:
        raise DataError("no scenes")
    return S


def skey(r):
    return (r["spec"], r["size"], r["tilt"], r["i"], r["seed"])


def check_pair(Sm, Sn, seeds, srcm, srcn, final=False):
    """sum: main and new must be the same scenes with the same frames, have every setting of A10 and A11 for each seed, and come from different trees.
    `final`: every setting of `CFG` has all `SCENES` scenes of `FRAMES` frames for each seed."""
    km, kn = {skey(r): len(r["seq"]) for r in Sm}, {skey(r): len(r["seq"]) for r in Sn}
    if set(km) != set(kn):
        raise DataError(f"main and new do not have the same scenes (only main {len(set(km) - set(kn))}, only new {len(set(kn) - set(km))})")
    if km != kn:
        raise DataError("main and new do not have the same number of frames")
    have = {(k[0], k[1], k[2], k[4]) for k in km}
    for s in seeds:
        for j in A10_CFG + A11_CFG:
            if CFG[j] + (s,) not in have:
                raise DataError(f"no scenes of setting {j} {CFG[j]} for seed {s}: A10 and A11 need all of {A10_CFG + A11_CFG}")
    if final:
        want = {CFG[j] + (i, s) for s in seeds for j in range(len(CFG)) for i in range(SCENES)}
        if set(km) != want or set(km.values()) != {FRAMES}:
            raise DataError(f"--final needs {SCENES} scenes of {FRAMES} frames for every setting and seed")
    if len(srcm) != 1 or len(srcn) != 1 or srcm == srcn:
        raise DataError(f"main and new must each come from one tree and the trees must differ (main {sorted(map(str, srcm))}, new {sorted(map(str, srcn))})")


def over1(S, cfgs):
    """(pairs, pairs whose rotation differs by more than 1 degree, switches, median jump at a switch) of the settings `cfgs`, from the Tracker's values."""
    keys = {CFG[j] for j in cfgs}
    n = o = sw = 0
    J = []
    for sc in S:
        if (sc["spec"], sc["size"], sc["tilt"]) not in keys:
            continue
        for a, b in zip(sc["seq"], sc["seq"][1:]):
            if a is None or b is None:
                continue
            j = ang(a["ra"], b["ra"])
            n += 1
            o += j > 1.0
            if a["used"] != b["used"]:
                sw += 1
                J.append(j)
    return n, int(o), sw, (float(np.median(J)) if J else float("nan"))


def judge(Sm, Sn):
    """A10, A11: the pairs of frames whose rotation jumps by more than 1 degree, 0.8.0 (`Sm`) against the implementation (`Sn`)."""
    res = []
    for nm, cfgs, ratio, text in (("A10", A10_CFG, A10_RATIO, "wave0.02/1 (2 設定): 1 度超の跳びの対が 0.8.0 の %d%% 以下"),
                                  ("A11", A11_CFG, A11_RATIO, "円筒 (5 設定): 1 度超の跳びの対が 0.8.0 の %d%% 以下")):
        m, n = over1(Sm, cfgs), over1(Sn, cfgs)
        if m[0] == 0 or n[0] == 0:
            raise DataError(f"{nm}: no pairs of frames to compare (0.8.0 {m[0]}, new {n[0]})")
        note = " (0.8.0 が 0 なので、実装後も 0 のときだけ合格)" if m[1] == 0 else ""
        res.append((nm, text % round(100 * ratio) + note, f"{m[1]} / {m[0]} 対、切り替わり {m[2]} (跳びの中央値 {m[3]:.2f} 度)",
                    f"{n[1]} / {n[0]} 対、切り替わり {n[2]} (跳びの中央値 {n[3]:.2f} 度)", n[1] <= ratio * m[1]))
    return res


def summarize(seeds, out, label="new"):
    S = load(out, label, seeds)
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
    lines = [f"[{label}] 乱数 {list(seeds)}、場面 {len(S)}。隣り合う 2 フレームの姿勢の差。switch = 使う・使わないが変わる、both = 両方使う、none = 両方使わない"]
    for k in stat:
        s = stat[k]
        lines.append(f"{k} 場面 {s[0]} フレーム {s[1]} 使用 {s[2]} 切り替わり {s[3]} 使う・使わないの両方がある場面 {s[4]}")
        lines += [f"    {c:>6} {_q(J[k, c])}" for c in ("switch", "both", "none")]
        lines.append(f"    円筒なし (平面) {_q(B[k])}")
    tot = [sum(stat[k][j] for k in stat) for j in range(5)]
    pairs = sum(len(J["ALL", c]) for c in ("switch", "both", "none"))
    lines.append(f"全体: 場面 {tot[0]}、隣り合う対 {pairs} のうち切り替わり {tot[3]}、使う・使わないの両方がある場面 {tot[4]}")
    lines += [f"    {c:>6} {_q(J['ALL', c])}" for c in ("switch", "both", "none")]
    lines.append(f"    円筒なし (平面) {_q(B['ALL'])}")
    en, em = np.array(errn), np.array(errm)
    lines.append("回転の誤差 (真の姿勢との差、度) 中央/90%%: %s %.2f/%.2f、平面 %.2f/%.2f" % (label, np.median(en), np.percentile(en, 90), np.median(em), np.percentile(em, 90)))
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("gen", "sum"):
        p = sub.add_parser(nm)
        p.add_argument("--seeds", type=int, nargs="+", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--final", action="store_true", help="調整用でない乱数を許す (sum は FINAL_SEEDS の両方がそろっているときだけ判定)")
        if nm == "gen":
            p.add_argument("--label", choices=("main", "new"), required=True)
            p.add_argument("--cfg", type=int, nargs="+", default=list(range(len(CFG))), choices=range(len(CFG)), help="条件の番号 (0〜7、CFG の順)")
            p.add_argument("--scenes", type=int, default=SCENES)
            p.add_argument("--frames", type=int, default=FRAMES)
    a = ap.parse_args(argv)
    try:
        check_seeds(a.seeds, a.final, need_both=a.cmd == "sum")
        if a.cmd == "gen":
            gen(a)
        else:
            srcm, srcn = set(), set()
            Sm, Sn = load(a.out, "main", a.seeds, srcm), load(a.out, "new", a.seeds, srcn)
            check_pair(Sm, Sn, a.seeds, srcm, srcn, a.final)
            res = judge(Sm, Sn)
            lines = []
            for lab in ("main", "new"):
                lines += summarize(a.seeds, a.out, lab) + [""]
            lines.append("| 基準 | 条件 | 0.8.0 | 実装後 | 合否 |\n|---|---|---|---|---|")
            lines += [f"| {nm} | {cond} | {m} | {n} | {'合格' if ok else '不合格'} |" for nm, cond, m, n, ok in res]
            print("\n".join(lines))
            return 0 if all(r[4] for r in res) else 1
    except DataError as e:
        print("ERROR:", e, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
