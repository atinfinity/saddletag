"""斜めに曲げた紙の上のタグで、`Detection.pose()` の「曲がった面の姿勢」を main と比べる評価 (#231)。

場面は eval_paper_curve.py と同じ（1280x720、タグ 48 / 96 px、傾き 0 / 45 度、11 種の条件 x 25 枚、ノイズ σ = 2）。
乱数 seed ごと・大きさ・傾きごとに 1 つの job に分けて回す（1 job は約 1 分）。同じ場面を main と実装後で回し、
1 枚ごとに姿勢・poses()・pose_cov()・検出の指紋・Tracker の最初のフレームを保存して、全基準をまとめて判定する。

  PYTHONPATH=<main の src>:benchmarks python benchmarks/eval_bend_pose.py gen  --label main --seeds 777 --out DIR [--sizes 48] [--tilts 0]
  PYTHONPATH=<実装の src>:benchmarks python benchmarks/eval_bend_pose.py gen  --label new  --seeds 777 --out DIR
  PYTHONPATH=...                      python benchmarks/eval_bend_pose.py time --label main|new --seeds 777 --out DIR --pass-id 0
  python benchmarks/eval_bend_pose.py agg --seeds 777 778 --out DIR [--skip-time]

time は 1 スレッドで、ほかに CPU を使う処理がない状態で単独で回す（main と new を交互に、3 回ずつ以上）。agg の終了コード: 0 = 全基準が通った、
1 = 基準が外れた（表は出す）、2 = データの欠け・空・指定外の乱数の混入・同じ場面でない。
乱数は --seeds で受け取る。調整用（TUNING_SEEDS）以外は --final が要る。
"""
import argparse
import glob
import hashlib
import os
import pickle
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import saddletag as st  # noqa: E402

cv2.setNumThreads(1)
TUNING_SEEDS = (777, 778, 246801)
FINAL_SEEDS = (204983, 371029)     # 最終確認用。agg の --final では両方がそろっているときだけ判定する
SIZES, TILTS, N_PER = (48, 96), (0, 45), 25
SPECS = ("none", "none+P:blur1", "cyl-0.4@45", "cyl+0.4@0", "cyl-0.8@45", "cyl+0.2@0", "wave0.02/0.5@0", "wave0.02/1@0",
         "lift0.05@0", "wave0.02/0.5@45", "cyl-0.8@0")
FLIP = 20.0                       # 逆向き = 回転の誤差がこれを超える（度）
CHI2_95_3 = 7.815                 # 自由度 3 の 95%
# 基準（設計の表のとおり。測る前に固定）
CRIT = dict(C1_rate=0.10, C1_vs_main=0.5, C2=0, C3=0.02, C4=0.15, C8_ms=3.0, C9_ms=0.05, C9b_ms=3.0, C11_deg=0.6, C15_px=0.5)


class DataError(Exception):
    pass


def ang(a, b):
    return float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))))


def rot(r):
    return cv2.Rodrigues(np.asarray(r, np.float64).reshape(3, 1))[0]


def key(r):
    return (r["spec"], r["size"], r["tilt"], r["seed"], r["i"])


def check_seeds(seeds, final):
    if not seeds:
        raise DataError("--seeds is empty")
    if not final and any(s not in TUNING_SEEDS for s in seeds):
        raise DataError(f"seeds {sorted(set(seeds) - set(TUNING_SEEDS))} are not tuning seeds {TUNING_SEEDS}: pass --final")


def check_final(seeds, final):
    """agg: --final は最終確認用の 2 つの乱数の両方がそろっているときだけ（片方だけでは判定しない）。"""
    if final and not set(FINAL_SEEDS) <= set(seeds):
        raise DataError(f"--final needs both {FINAL_SEEDS}, got {sorted(set(seeds))}")


def gen_srcs(out, label, seeds):
    """gen の pkl が記録した `saddletag` の場所の集合（1 つでなければ混ざっている）。"""
    got = set()
    for seed in seeds:
        for size in SIZES:
            for tilt in TILTS:
                got.add(pickle.load(open(Path(out) / f"gen_{label}_{seed}_{size}_{tilt}.pkl", "rb"))["meta"].get("src"))
    if len(got) != 1 or None in got:
        raise DataError(f"the gen files of {label} are not from one source tree: {sorted(map(str, got))}")
    return got.pop()


def cond_of(pc, cid):
    if cid == "none":
        return None
    if cid in pc.COND:
        return pc.COND[cid]
    a, b = cid.split("@")
    amp, per = a[4:].split("/")
    return pc._cond("wave", (float(amp), float(per)), int(b))


def sig(d):
    """検出の指紋: ID と、四隅・平面の四隅・サドル・H・測った点の全部のバイト列。"""
    h = hashlib.sha1()
    h.update(repr((int(d.id), int(d.hamming))).encode())
    for a in (d.corners, getattr(d, "_plane", None), d.saddles, d.H, *(getattr(d, "_meas", None) or ()), *(getattr(d, "_remeas", None) or ())):
        h.update(b"-" if a is None else np.ascontiguousarray(a, np.float64).tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------ gen
def gen(args):
    import eval_camera_still as ec
    import eval_defocus as ed
    import eval_paper_curve as pc
    S = pc.SIZE
    check_seeds(args.seeds, args.final)
    for seed in args.seeds:
        for size in args.sizes:
            for tilt in args.tilts:
                t0, rows, dets = time.time(), [], []
                for spec in SPECS:
                    cid, _, pert = spec.partition("+P:")
                    cond = cond_of(pc, cid)
                    for i in range(N_PER):
                        sc, ids, phi0, sign = pc.scene_of(seed, size, tilt, i)
                        g = pc.geometry(sc, cond, phi0, sign, 10)
                        if cond and g["graz"] > 85:
                            continue
                        tid = ids["SaddleTag"]
                        cv2.setRNGSeed(seed * 1000 + i)
                        im = pc.render_curved(ed.modules_of("SaddleTag", tid), sc, g["prof"], g["phi"], g["light"])
                        if pert:
                            im = cv2.GaussianBlur(im, (0, 0), float(pert[4:]))
                        cv2.setRNGSeed(seed * 1000 + i)
                        gray = ec.to_u8(im + pc.noise_for(sc["bg"].shape, size, tilt, i, 0))
                        allds = st.detect(gray)
                        hit = [d for d in allds if d.id == tid and np.linalg.norm(d.corners.mean(0) - g["center"]) < .3 * size]
                        if not hit:
                            continue
                        d, K = hit[0], np.array(sc["K"], float)
                        r = dict(spec=spec, size=size, tilt=tilt, seed=seed, i=i, K=K, Rt=np.array(g["truth"][0], float),
                                 tt=np.array(g["truth"][1], float).ravel(), tc=np.array(sc["t"], float).ravel(),
                                 sig=sig(d), sig_all=sorted(sig(o) for o in allds), n_meas=len(d._meas[0]) if d._meas is not None else 0,
                                 bent=bool(getattr(d, "_plane", None) is not None and not np.allclose(d.corners, d._plane)),
                                 Hc=cv2.perspectiveTransform(np.array([[[st.M / 2.0, st.M / 2.0]]]), d.H).reshape(2))
                        bent = []
                        if args.label == "new":
                            d._poses_ev(K, None, S, bent)
                        r["used"] = bool(bent)
                        r["pose"] = tuple(np.ravel(v).copy() for v in d.pose(K, None, S))
                        r["poses"] = [tuple(np.ravel(v).copy() for v in p[:2]) + (float(p[2]),) for p in d.poses(K, None, S)]
                        cov, amb = d.pose_cov(K, None, S)
                        r["cov"], r["amb"] = np.array(cov), bool(amb)
                        trk = st.Tracker(K=K, size=S)
                        t2 = [o for o in trk.update(gray) if o.id == tid and np.linalg.norm(o.corners.mean(0) - g["center"]) < .3 * size]
                        r["trk"] = None
                        if t2:
                            r["trk"] = (tuple(np.ravel(v).copy() for v in trk.pose(t2[0])), tuple(np.ravel(v).copy() for v in t2[0].pose(K, None, S)))
                        rows.append(r)
                        dets.append((key(r), d, K))
                name = f"{args.label}_{seed}_{size}_{tilt}"
                meta = dict(label=args.label, seed=seed, size=size, tilt=tilt, src=st.__file__)
                pickle.dump(dict(meta=meta, rows=rows), open(Path(args.out) / f"gen_{name}.pkl", "wb"))
                if args.label == "new":
                    pickle.dump(dict(meta=meta, dets=dets), open(Path(args.out) / f"dets_{seed}_{size}_{tilt}.pkl", "wb"))
                print(name, len(rows), f"{time.time() - t0:.1f}s", flush=True)


# ------------------------------------------------------------------ time
def time_pass(args):
    """pose() の時間。1 スレッド・単独。保存した Detection を読み、1 枚ごとに 3 回の最小値（ms）を保存する。"""
    check_seeds(args.seeds, args.final)
    import eval_paper_curve as pc
    S = pc.SIZE
    out = {}
    for seed in args.seeds:
        for fn in sorted(glob.glob(str(Path(args.out) / f"dets_{seed}_*.pkl"))):
            for k, d, K in _Loader(open(fn, "rb")).load()["dets"]:
                d.pose(K, None, S)
                best = 1e9
                for _ in range(3):
                    t = time.perf_counter()
                    d.pose(K, None, S)
                    best = min(best, (time.perf_counter() - t) * 1e3)
                out[k] = best
    pickle.dump(dict(label=args.label, seeds=list(args.seeds), src=st.__file__, ms=out), open(Path(args.out) / f"time_{args.label}_{args.pass_id}.pkl", "wb"))
    print(args.label, args.pass_id, len(out), "median %.3f ms" % np.median(list(out.values())), flush=True)


class _Loader(pickle.Unpickler):
    """A source without `_WavePlane` (the one of `main`) reads the same detections: the mark is only an ndarray there."""
    def find_class(self, module, name):
        if name == "_WavePlane":
            try:
                return super().find_class(module, name)
            except AttributeError:
                return np.ndarray
        return super().find_class(module, name)


# ------------------------------------------------------------------ agg
def load_gen(out, label, seeds):
    rows = []
    for seed in seeds:
        for size in SIZES:
            for tilt in TILTS:
                fn = Path(out) / f"gen_{label}_{seed}_{size}_{tilt}.pkl"
                if not fn.exists():
                    raise DataError(f"missing {fn}")
                z = pickle.load(open(fn, "rb"))
                m = z["meta"]
                if (m["label"], m["seed"], m["size"], m["tilt"]) != (label, seed, size, tilt):
                    raise DataError(f"{fn} is for {m}")
                if not z["rows"]:
                    raise DataError(f"{fn} has no rows")
                for r in z["rows"]:
                    if (r["seed"], r["size"], r["tilt"]) != (seed, size, tilt):
                        raise DataError(f"{fn}: a row of another seed / size / tilt {key(r)}")
                rows += z["rows"]
    extra = {Path(f).name for f in glob.glob(str(Path(out) / f"gen_{label}_*.pkl"))} - \
        {f"gen_{label}_{s}_{z}_{t}.pkl" for s in seeds for z in SIZES for t in TILTS}
    if extra:
        raise DataError(f"files of other seeds in {out}: {sorted(extra)}")
    return rows


def same(a, b):
    return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)


def same_row(a, b):
    return (same(a["pose"][0], b["pose"][0]) and same(a["pose"][1], b["pose"][1]) and len(a["poses"]) == len(b["poses"])
            and all(same(p[0], q[0]) and same(p[1], q[1]) and p[2] == q[2] for p, q in zip(a["poses"], b["poses"]))
            and same(a["cov"], b["cov"]) and a["amb"] == b["amb"])


def err(r, which="pose"):
    return ang(rot(r[which][0] if which == "pose" else r["poses"][0][0]), r["Rt"])


def load_time(out, seeds, skip):
    if skip:
        return None
    T = {}
    src = {lab: gen_srcs(out, lab, seeds) for lab in ("main", "new")}
    if src["main"] == src["new"]:
        raise DataError("main and new were generated from the same source tree")
    for label in ("main", "new"):
        fs = sorted(glob.glob(str(Path(out) / f"time_{label}_*.pkl")))
        if len(fs) < 3:
            raise DataError(f"need 3 or more time passes for {label}, have {len(fs)}")
        zs = [pickle.load(open(f, "rb")) for f in fs]
        if any(sorted(z["seeds"]) != sorted(seeds) or z["label"] != label for z in zs):
            raise DataError(f"time passes of {label} are for other seeds")
        if any(z.get("src") != src[label] for z in zs):
            raise DataError(f"time passes of {label} were not run with the source tree gen used for {label}")
        ks = [set(z["ms"]) for z in zs]
        if any(k != ks[0] or not k for k in ks):
            raise DataError(f"time passes of {label} differ in their images or are empty")
        T[label] = {k: min(z["ms"][k] for z in zs) for k in ks[0]}
    return T


def med(v):
    return float(np.median(v)) if len(v) else float("nan")


def judge(M, N, T, seeds, P=None):
    """M, N: main / new の行（同じ順）。T: {'main': {key: ms}, 'new': ...} か None。戻り: (結果の表の行, 詳細の行)。"""
    res, info = [], []
    n = len(N)
    em = np.array([err(r) for r in M])
    en = np.array([err(r) for r in N])
    spec = np.array([r["spec"] for r in N])
    size = np.array([r["size"] for r in N])
    used = np.array([r["used"] for r in N])
    bent = np.array([r["bent"] for r in N])
    flat = np.array([s.startswith("none") for s in spec])
    d = en - em

    def add(name, cond, main, new, ok):
        res.append((name, cond, main, new, bool(ok)))

    c1 = (spec == "cyl-0.8@45") & (size == 48)
    fm, fn = int((em[c1] > FLIP).sum()), int((en[c1] > FLIP).sum())
    add("C1", f"cyl-0.8@45 48px の逆向き (20 度超) {c1.sum()} 枚中 {CRIT['C1_rate']:.2f} 以下かつ main の半分以下", fm, fn,
        c1.sum() and fn <= CRIT["C1_rate"] * c1.sum() and fn <= CRIT["C1_vs_main"] * fm)
    add("C2", "2 度超の悪化の枚数", "-", int((d > 2).sum()), (d > 2).sum() == CRIT["C2"])
    add("C3", f"0.5 度超の悪化 / 全 {n} 枚 {CRIT['C3']:.0%} 以下", "-", f"{int((d > .5).sum())} ({(d > .5).mean():.2%})", (d > .5).mean() <= CRIT["C3"])
    add("C4", f"0.5 度超の改善 / 全 {n} 枚 {CRIT['C4']:.0%} 以上", "-", f"{int((d < -.5).sum())} ({(d < -.5).mean():.2%})", (d < -.5).mean() >= CRIT["C4"])
    fl_same = [same_row(a, b) for a, b in zip(M, N)]
    c5 = flat & ~np.array(fl_same)
    add("C5", "平ら・平ら+ぼけ: 使用 0、pose・poses・pose_cov が main と完全一致 (不一致の枚数)", "-", f"使用 {int(used[flat].sum())}、不一致 {int(c5.sum())} / {int(flat.sum())}",
        used[flat].sum() == 0 and c5.sum() == 0)
    unc = ~bent
    c5b = unc & ~np.array(fl_same)
    add("C5b", "曲がりを確認できなかった全タグ: pose・poses・pose_cov が main と完全一致 (不一致の枚数)", "-", f"{int(c5b.sum())} / {int(unc.sum())}", c5b.sum() == 0)
    c5c = [i for i in range(n) if used[i] and not (
        {tuple(np.round(np.r_[p[0], p[1], p[2]], 12)) for p in M[i]["poses"]} == {tuple(np.round(np.r_[p[0], p[1], p[2]], 12)) for p in N[i]["poses"]}
)]
    add("C5c", "使用したタグ: poses() の 2 解の値は main と同じ (順だけ違ってよい) (不一致の枚数)", "-", f"{len(c5c)} / {int(used.sum())}", not c5c)
    for nm, names in (("C6", ("wave0.02/0.5@0", "wave0.02/0.5@45", "wave0.02/1@0")), ("C7", ("cyl-0.8@0", "cyl-0.4@45", "cyl+0.4@0", "cyl+0.2@0", "lift0.05@0"))):
        a = [int((em[spec == s] > FLIP).sum()) for s in names]
        b = [int((en[spec == s] > FLIP).sum()) for s in names]
        add(nm, "逆向きは main 以下: " + " / ".join(names), "/".join(map(str, a)), "/".join(map(str, b)), all(y <= x for x, y in zip(a, b)))
    # 時間
    kk = [key(r) for r in N]
    if T is None:
        for nm in ("C8", "C9", "C9b"):
            add(nm, "pose() の追加時間 (--skip-time で測っていない)", "-", "未測定", False)
    else:
        if set(kk) != set(T["main"]) or set(kk) != set(T["new"]):
            raise DataError("the time passes are not for the images of gen")
        dt = np.array([T["new"][k] - T["main"][k] for k in kk])
        tm = np.array([T["main"][k] for k in kk])
        att = np.array([r["n_meas"] >= 12 for r in N])
        add("C8", f"使用したタグの pose() の追加時間 (中央値) {CRIT['C8_ms']} ms 以下, {int(used.sum())} 枚", f"{med(tm[used]):.2f} ms", f"+{med(dt[used]):.3f} ms", med(dt[used]) <= CRIT["C8_ms"])
        add("C9", f"確認できていないタグの pose() の差 {CRIT['C9_ms']} ms 以下, {int(unc.sum())} 枚", f"{med(tm[unc]):.2f} ms", f"{med(dt[unc]):+.3f} ms", abs(med(dt[unc])) <= CRIT["C9_ms"])
        nb = bent & ~used
        add("C9b", f"確認できたが使わなかったタグの追加時間 {CRIT['C9b_ms']} ms 以下, {int(nb.sum())} 枚 (うち 12 点以上 {int((nb & att).sum())} 枚: +{med(dt[nb & att]):.3f} ms)",
            f"{med(tm[nb]):.2f} ms", f"+{med(dt[nb]):.3f} ms", med(dt[nb]) <= CRIT["C9b_ms"])
    add("C10", "検出の結果 (指紋) と検出の集合が main と完全に一致 (不一致の枚数)", "-", f"{sum(a['sig'] != b['sig'] or a['sig_all'] != b['sig_all'] for a, b in zip(M, N))} / {n}",
        all(a["sig"] == b["sig"] and a["sig_all"] == b["sig_all"] for a, b in zip(M, N)))
    add("C11", f"cyl-0.8@45 48px の回転の中央値 {CRIT['C11_deg']} 度以下", f"{med(em[c1]):.2f}", f"{med(en[c1]):.2f}", med(en[c1]) <= CRIT["C11_deg"])
    e0m = np.array([err(r, "poses") for r in M])
    e0n = np.array([err(r, "poses") for r in N])
    near_bad = [i for i in range(n) if used[i] and np.trace(rot(N[i]["poses"][0][0]).T @ rot(N[i]["pose"][0])) < np.trace(rot(N[i]["poses"][1][0]).T @ rot(N[i]["pose"][0]))]
    add("C12", "poses()[0] の逆向きの合計は main 以下、使用したタグで pose() に近い方が先頭 (先頭でない枚数)", int((e0m > FLIP).sum()),
        f"{int((e0n > FLIP).sum())}、先頭でない {len(near_bad)} / {int(used.sum())}", (e0n > FLIP).sum() <= (e0m > FLIP).sum() and not near_bad)
    # C13: 使用したタグで、真の回転が pose_cov の 95% の範囲に入る割合。main は平面の解 (pose) を中心
    def cover(rows):
        k = 0
        for r in rows:
            e = cv2.Rodrigues(r["Rt"] @ rot(r["pose"][0]).T)[0].ravel()
            k += float(e @ np.linalg.solve(r["cov"][:3, :3], e)) < CHI2_95_3
        return k / max(len(rows), 1)
    um, un = [r for r, u in zip(M, used) if u], [r for r, u in zip(N, used) if u]
    cm, cn = cover(um), cover(un)
    add("C13", f"使用したタグ {len(un)} 枚: 真の回転が pose_cov (回転の 3x3、95%) に入る割合、main 以上", f"{cm:.3f}", f"{cn:.3f}", cn >= cm)
    tr = [r for r in N if r["trk"] is not None]
    bad = [r for r in tr if not (same(r["trk"][0][0], r["trk"][1][0]) and same(r["trk"][0][1], r["trk"][1][1]))]
    add("C14", f"新しい Tracker の最初のフレーム: Tracker.pose と d.pose() が完全一致 (不一致 / 検出できた {len(tr)} / {n})", "-", f"{len(bad)}", not bad and len(tr) > 0.95 * n)
    # C15
    def proj(r):
        t = np.asarray(r["pose"][1], float).ravel()
        p = r["K"] @ t
        return np.linalg.norm(p[:2] / p[2] - r["Hc"])
    pn_, pm_ = [proj(r) for r in un], [proj(r) for r in um]
    add("C15a", f"使用したタグ: pose() の原点の投影と H の中心の差の中央値 {CRIT['C15_px']} px 以下 (px)", f"{med(pm_):.2f}", f"{med(pn_):.2f}", med(pn_) <= CRIT["C15_px"])
    cyl = [s for s in dict.fromkeys(spec) if s.startswith("cyl")]
    def perr(rows, tkey):
        return [100 * np.linalg.norm(np.asarray(r["pose"][1], float).ravel() - r[tkey]) / np.linalg.norm(r[tkey]) for r in rows]
    a, b = [], []
    for s in cyl:
        ix = [i for i in range(n) if spec[i] == s]
        a.append(med(perr([M[i] for i in ix], "tt")))
        b.append(med(perr([N[i] for i in ix], "tt")))
    add("C15b", "位置の誤差 (中央値、% 距離、真の平面の位置 tt、全枚) どの円筒でも main 以下: " + " / ".join(cyl), " / ".join(f"{x:.3f}" for x in a), " / ".join(f"{x:.3f}" for x in b),
        all(y <= x + 1e-12 for x, y in zip(a, b)))
    a2 = [med(perr([M[i] for i in range(n) if spec[i] == s], "tc")) for s in cyl]
    b2 = [med(perr([N[i] for i in range(n) if spec[i] == s], "tc")) for s in cyl]
    info.append("C15 参考: 真の位置を「紙の上のタグ中心 (tc)」にしたときの中央値 (%): main " + " / ".join(f"{x:.3f}" for x in a2) + " 実装後 " + " / ".join(f"{x:.3f}" for x in b2))
    ua = [med(perr([r for r, u in zip(M, used) if u and r["spec"] == s], "tt")) for s in cyl]
    ub = [med(perr([r for r, u in zip(N, used) if u and r["spec"] == s], "tt")) for s in cyl]
    info.append("C15 参考: 使用したタグだけ、tt (%): main " + " / ".join(f"{x:.3f}" for x in ua) + " 実装後 " + " / ".join(f"{x:.3f}" for x in ub))
    # 参考の内訳
    info.append(f"使用 {int(used.sum())} / {n} 枚、乱数 {list(seeds)}")
    for s in dict.fromkeys(spec):
        for z in SIZES:
            w = (spec == s) & (size == z)
            if w.any():
                info.append(f"  {s:>16} {z:>3}px N={int(w.sum()):>3} 使用={int(used[w].sum()):>3} 逆向き main/new={int((em[w] > FLIP).sum())}/{int((en[w] > FLIP).sum())} "
                            f"中央/90% main={med(em[w]):.2f}/{np.percentile(em[w], 90):.2f} new={med(en[w]):.2f}/{np.percentile(en[w], 90):.2f} 悪化>2/>.5={int((d[w] > 2).sum())}/{int((d[w] > .5).sum())} 改善>.5={int((d[w] < -.5).sum())}")
    for sd in seeds:
        w = np.array([r["seed"] == sd for r in N])
        info.append(f"  乱数 {sd}: N={int(w.sum())} 悪化>.5={int((d[w] > .5).sum())} 改善>.5={int((d[w] < -.5).sum())} 2度超の悪化={int((d[w] > 2).sum())}")
    if P is not None:       # P: PR-B より前の main の行。PR-B で新しく corners が動いたタグ
        nw = np.array([(not p["bent"]) and b for p, b in zip(P, bent)])
        info.append(f"PR-B で新しく corners が動いたタグ {int(nw.sum())} 枚: 使用 {int(used[nw].sum())}、悪化>.5 {int((d[nw] > .5).sum())}、悪化>2 {int((d[nw] > 2).sum())}、"
                    f"改善>.5 {int((d[nw] < -.5).sum())}、使用したうち悪化>.5 {int(((d > .5) & used & nw).sum())}")
        for s_ in dict.fromkeys(spec[nw]):
            w = nw & (spec == s_)
            info.append(f"  PR-B で新しく動いた {s_:>16}: {int(w.sum())} 枚、使用 {int(used[w].sum())}")
    return res, info


def agg(args):
    try:
        check_seeds(args.seeds, args.final)
        check_final(args.seeds, args.final)
        M, N = load_gen(args.out, "main", args.seeds), load_gen(args.out, "new", args.seeds)
        if [key(r) for r in M] != [key(r) for r in N]:
            raise DataError("main and new do not have the same images")
        T = load_time(args.out, args.seeds, args.skip_time)
        P = None
        if args.pre:
            P = load_gen(args.pre, "main", args.seeds)
            if [key(r) for r in P] != [key(r) for r in M]:
                raise DataError("--pre does not have the same images")
        res, info = judge(M, N, T, args.seeds, P)
    except DataError as e:
        print("DATA ERROR:", e, file=sys.stderr)
        return 2
    print("| 基準 | 条件 | main | 実装後 | 合否 |\n|---|---|---|---|---|")
    for nm, cond, m, n_, ok in res:
        print(f"| {nm} | {cond} | {m} | {n_} | {'合格' if ok else '不合格'} |")
    print("\n".join(info))
    return 0 if all(r[4] for r in res) else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("gen", "time", "agg"):
        p = sub.add_parser(nm)
        p.add_argument("--seeds", type=int, nargs="+", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--final", action="store_true", help="調整用でない乱数を許す")
        if nm != "agg":
            p.add_argument("--label", choices=("main", "new"), required=True)
        if nm == "gen":
            p.add_argument("--sizes", type=int, nargs="+", default=list(SIZES), choices=SIZES)
            p.add_argument("--tilts", type=int, nargs="+", default=list(TILTS), choices=TILTS)
        if nm == "time":
            p.add_argument("--pass-id", type=int, required=True)
        if nm == "agg":
            p.add_argument("--skip-time", action="store_true")
            p.add_argument("--pre", help="PR-B より前の main の gen の置き場所 (PR-B で動いたタグを別に数える)")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "agg":
            return agg(a)
        (gen if a.cmd == "gen" else time_pass)(a)
    except DataError as e:
        print("ERROR:", e, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
