"""強くぼけたタグを、直線のブレと読み違えるのを直したか (#248) を、今の main と並べて判定する (C1〜C7・C9)。

合成画像 (640x480、タグ 1 つ、ノイズ 2、傾き 0〜30 度、`eval_dark_edge.scene`)。条件の集合:
  G  ただのぼけ (余白 1/2/3 x 一辺 30/50/80 px x ぼけ 2.0/2.5/3.0/3.5 x 背景 0/110/255)。直線と読むのが誤り (C1・C2)
  R  本物の直線のブレ (余白 1/3、50 px、ぼけ 0.8、線 4/6/8/12/16/24 px x 背景 0/110/255)。(C5)
  N  普通のタグ (余白 1/3 x 30/50/80 px x ぼけ 0.6/1.0/1.5 x 背景 0/110/255)。変わってはいけない (C4)
  C7 小さいタグ (余白 1、背景 110/255、20 px x ぼけ 0.6/1.0、30 px x ぼけ 0.6/1.0/1.5)。向きの取り違え (C7)
乱数ごと・条件ごとに 60 枚 (C7 は 400 枚)。C8 は eval_dark_edge.py (B1〜B5・B10・B11) と、ここの R の線 6/12 の奥行き (C8b)。

同じ画像を main の src と実装後の src で別々の処理で読み (gen)、検出の指紋・四隅・誤差を保存する。sum が 2 つを並べて判定し、基準までの余裕を出す。
  PYTHONPATH=<main の src>:benchmarks python benchmarks/eval_blur_kind.py gen --label main --seeds 777 --sets G R N C7 --out DIR [--part 0/3]
  PYTHONPATH=<実装の src>:benchmarks  python benchmarks/eval_blur_kind.py gen --label new  --seeds 777 --sets G R N C7 --out DIR [--part 0/3]
  PYTHONPATH=<src>:benchmarks         python benchmarks/eval_blur_kind.py fp --label main|new --seeds 777 --out DIR
  PYTHONPATH=<src>:benchmarks         python benchmarks/eval_blur_kind.py time --label main|new --pass-id 0 --out DIR
  python benchmarks/eval_blur_kind.py sum --seeds 777 778 246801 --out DIR [--skip-fp] [--skip-time]

gen の --part I/N は条件を N 組に分けた I 番目 (並列用)。time は 1 スレッドで、ほかに CPU を使う処理がない状態で、main、new、main、new … の順に
3 回以上回す (--pass-id を変える)。sum は乱数を合わせて 1 つの組として判定する (調整用の 3 つと残りの 2 つは別々に呼ぶ)。
調整用でない乱数は --final が要る。使用済みの乱数 (USED) は使えない。
sum の終了コード: 0 = 全部通った、1 = 外れた (表は出す)、2 = データの不備 (乱数・条件・枚数がそろわない、同じ画像でない、main と new を取り違えた、など)。
"""
import argparse
import hashlib
import math
import os
import pickle
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import eval_dark_edge as ev  # noqa: E402
import saddletag as st  # noqa: E402

cv2.setNumThreads(1)
TUNING_SEEDS = (777, 778, 246801, 9910007, 9910019)
USED = (8840013, 8840037, 8840059, 8850017, 8850041, 8850071)     # final-check seeds already spent (and more are in benchmarks/results)
PER = 60
C7_N = 400
FP_N = 6000
MIN_N = 10            # fewer tags than this in a condition: printed, not judged
ISSUE_MARGINS = (1, 2, 3)

# the criteria (fixed before measuring; see the issue)
CRIT = dict(
    C1_mul=0.10, C1_issue_share=0.05,
    C2_rot1=0.5, C2_rot5=0.2, C2_p90=0.7, C2_z1=0.5, C2_worse_px=0.1, C2_worse_share=0.01,
    C3_lost_share=0.001,
    C4_saddle_share=0.005,
    C5_turn_share=0.005,
    C6_mul=1.1, C6_add=3,
    C7_rot=0.03, C7_mul=1.1, C7_add=3, C7_over=5.0,
    C8b_floor=0.05, C8b_add=0.03,
    C9_t50=0.2, C9_t80=0.2, C9_t255=0.2, C9_saddle=0.02, C9_strong=1.3, C9_line=2.3)
TIME_CONDS = (("t50", 1, 50, 1.5, "110", 0), ("t80", 1, 80, 1.5, "110", 0), ("t255", 3, 50, 1.0, "255", 0),
              ("tsaddle", 1, 50, 0.0, "110", 0), ("tstrong", 3, 50, 3.0, "255", 0), ("tline", 3, 50, 0.8, "110", 6))
TIME_PER = 10
MIN_PASSES = 3


class DataError(Exception):
    pass


# ------------------------------------------------------------------ conditions
def cond(m, px, blur, bg, line=0, n=None):
    return ev.Cond(ev._name(m, px, blur, bg, line), float(m), px, blur, str(bg), line, PER if n is None else n, ())


def conds_of(name):
    cs = []
    if name == "G":
        for bg in (0, 110, 255):
            for m in (1, 2, 3):
                for px in (30, 50, 80):
                    cs += [cond(m, px, b, bg) for b in (2.0, 2.5, 3.0, 3.5)]
    elif name == "R":
        for bg in (0, 110, 255):
            for m in (1, 3):
                cs += [cond(m, 50, 0.8, bg, line) for line in (4, 6, 8, 12, 16, 24)]
    elif name == "N":
        for bg in (0, 110, 255):
            for m in (1, 3):
                for px in (30, 50, 80):
                    cs += [cond(m, px, b, bg) for b in (0.6, 1.0, 1.5)]
    elif name == "C7":
        for bg in (110, 255):
            for px, blurs in ((20, (0.6, 1.0)), (30, (0.6, 1.0, 1.5))):
                cs += [cond(1, px, b, bg, n=C7_N) for b in blurs]
    else:
        raise DataError(f"unknown set {name}")
    return cs


SETS = ("G", "R", "N", "C7")


def check_seeds(seeds, final):
    if not seeds or len(set(seeds)) != len(seeds):
        raise DataError(f"--seeds is empty or has a duplicate: {list(seeds)}")
    bad = [s for s in seeds if s in USED]
    if bad:
        raise DataError(f"seeds {bad} were already used for a final check")
    if not final and any(s not in TUNING_SEEDS for s in seeds):
        raise DataError(f"seeds {sorted(set(seeds) - set(TUNING_SEEDS))} are not tuning seeds {TUNING_SEEDS}: pass --final")


# ------------------------------------------------------------------ what is under test
def stamp():
    """The location of `saddletag`, a hash of its sources and whether it has the #248 fix (main must not, new must), so that
    a swapped label is caught by `sum`."""
    h = hashlib.sha256()
    for f in sorted(Path(st.__file__).parent.rglob("*.py")):
        h.update(f.name.encode() + f.read_bytes())
    return dict(src=st.__file__, hash=h.hexdigest(), fixed="_gate_line" in st.Detection.__slots__)


def check_stamps(stamps):
    """`stamps`: {label: set of (src, hash, fixed)}. One tree each, two different trees, and new is the one with the fix."""
    for lab in ("main", "new"):
        if len(stamps[lab]) != 1:
            raise DataError(f"{lab} must come from one tree, made by this eval_blur_kind.py ({sorted(map(str, stamps[lab]))})")
    (sm,), (sn,) = stamps["main"], stamps["new"]
    if sm[0] == sn[0] or sm[1] == sn[1]:
        raise DataError("main and new must come from two different trees")
    if sm[2] or not sn[2]:
        raise DataError(f"main must be the tree without the fix and new the one with it (main has it: {sm[2]}, new has it: {sn[2]})")


# ------------------------------------------------------------------ gen
class Calls:
    """Counts the calls of `motion_search`: the first one of each `_dense` is the blur gate's, the others are the re-judging."""

    def __init__(self):
        self.first = self.total = 0
        self._open = False
        dense, ms = st._dense, st._Model.motion_search

        def _dense(*a, **k):
            self._open = True
            return dense(*a, **k)

        def _ms(model, *a, **k):
            self.total += 1
            self.first += self._open
            self._open = False
            return ms(model, *a, **k)

        st._dense, st._Model.motion_search = _dense, _ms


def fp(d):
    b = None if d.blur is None else tuple(float(v) for v in d.blur)
    f = lambda x: None if x is None else float(x)  # noqa: E731
    return (int(d.id), int(d.hamming), f(d.score), f(d.fit), b, f(d.iso))


def run_one(c, seed, i, calls):
    tid, R, t, img = ev.scene(c, seed, i)
    gt = ev.truth_corners(R, t)
    calls.first = calls.total = 0
    ds = st.detect(img)
    dets = sorted(((fp(d), ev.kind_of(d), np.array(d.corners, np.float64)) for d in ds), key=lambda x: repr(x[0]))
    mine = [d for d in ds if d.id == tid]
    tag = None
    if len(mine) == 1:
        d = mine[0]
        z, rot = ev.depth_rot(d, R, t)
        tag = (ev.kind_of(d), z, rot, ev.corner_err(d.corners, gt))
    return dict(cond=c.name, seed=seed, i=i, tid=tid, h=hashlib.sha1(img.tobytes()).hexdigest(), dets=dets, tag=tag,
                wrong=sum(d.id != tid for d in ds), calls=(calls.first, calls.total))


def gen(args):
    check_seeds(args.seeds, args.final)
    pi, pn = (int(v) for v in args.part.split("/"))
    calls = Calls()
    for seed in args.seeds:
        t0, rows = time.time(), {}
        for s in args.sets:
            cs = [c for j, c in enumerate(conds_of(s)) if j % pn == pi]
            rows[s] = [run_one(c, seed, i, calls) for c in cs for i in range(c.n)]
        pickle.dump(dict(label=args.label, seed=seed, **stamp(), rows=rows),
                    open(Path(args.out) / f"blurkind_{args.label}_{seed}_{'+'.join(args.sets)}_p{pi}of{pn}.pkl", "wb"))
        print(args.label, seed, args.sets, args.part, sum(len(v) for v in rows.values()), f"{time.time() - t0:.1f}s", flush=True)


# ------------------------------------------------------------------ fp
def _fake_word(rng, need):
    while True:
        w = int(rng.integers(0, 1 << 16))
        if min(bin(w ^ int(st._ROTS[tid][k])).count("1") for tid in range(len(st.CODES)) for k in range(4)) >= need:
            return w


def _fake_matrix(w):
    bits = st._to_bits(w)
    m = np.zeros((st.M, st.M), np.uint8)
    for i in range(st.N):
        for j in range(st.N):
            p = bits[i, j]
            r, c = 1 + 2 * i, 1 + 2 * j
            m[r, c] = m[r + 1, c + 1] = p
            m[r, c + 1] = m[r + 1, c] = 1 - p
    return m


def fp_image(seed, i, fake):
    """(kind, image): i % 3 == 0 a tag whose word is >= 2 bits from every code, 1 one that is >= 3 bits away, 2 clutter. Every
    detection is a false positive. The tag is blurred and lit like the real ones (the same `render`)."""
    rng = np.random.default_rng([seed, 7, i])
    kind = ("fake2bit", "fake3bit", "clutter")[i % 3]
    margin, blur = float(rng.choice([1, 2, 3])), float(rng.choice([0.8, 1.5, 2.5, 3.0, 3.5]))
    bg, px = float(rng.choice([0, 110, 255])), int(rng.choice([30, 50, 80]))
    cv2.setRNGSeed(int(rng.integers(1 << 30)))
    if kind != "clutter":
        fake[0] = _fake_matrix(_fake_word(rng, 2 if kind == "fake2bit" else 3))
        R, t = ev.look_pose(rng, 600 * ev.SIZE / px, rng.uniform(0, 30), px * 0.8 + 20)
        return kind, ev.render([(0, np.eye(3), np.zeros(3))], R, t, blur, ev.NOISE, rng, bg, margin)
    img = np.full((ev.H, ev.W), bg, np.float32)
    for _ in range(int(rng.integers(3, 25))):
        x, y = int(rng.integers(0, ev.W)), int(rng.integers(0, ev.H))
        w, h = int(rng.integers(5, 120)), int(rng.integers(5, 120))
        cv2.rectangle(img, (x, y), (x + w, y + h), float(rng.choice([0, 255, 110, 200])), -1 if rng.random() < .5 else int(rng.integers(1, 8)))
    img = cv2.GaussianBlur(img, (0, 0), blur) * 0.75 + 25 + rng.normal(0, 2, img.shape)
    return kind, np.clip(img + .5, 0, 255).astype(np.uint8)


def fake_pass(args):
    """The tag texture is swapped for a fake word while the images are made (`eval_dark_edge.tag_tex` is put back after)."""
    check_seeds(args.seeds, args.final)
    fake, real = [None], ev.tag_tex

    def tex(tid, margin):
        t = np.kron(np.pad(fake[0], 4, constant_values=1), np.ones((ev.PPM, ev.PPM), np.uint8)).astype(np.float32) * 255
        c = int(round((4 - margin) * ev.PPM))
        return t[c:len(t) - c, c:len(t) - c]

    for seed in args.seeds:
        t0, out = time.time(), []
        for i in range(args.n):
            ev.tag_tex = tex
            try:
                kind, img = fp_image(seed, i, fake)
            finally:
                ev.tag_tex = real
            out.append((kind, [(int(d.id), int(d.hamming)) for d in st.detect(img)]))
        pickle.dump(dict(label=args.label, seed=seed, **stamp(), n=args.n, rows=out), open(Path(args.out) / f"blurkind_fp_{args.label}_{seed}.pkl", "wb"))
        print(args.label, seed, "fp", {k: sum(bool(d) for kk, d in out if kk == k) for k in ("fake2bit", "fake3bit", "clutter")}, f"{time.time() - t0:.1f}s", flush=True)


# ------------------------------------------------------------------ time
def time_pass(args):
    out, dense, t_start = {}, {}, time.time()
    for name, m, px, blur, bg, line in TIME_CONDS:
        c = cond(m, px, blur, bg, line, TIME_PER)
        ms, nd = [], 0
        for i in range(TIME_PER):
            img = ev.scene(c, TUNING_SEEDS[3], i)[3]
            st.detect(img)
            best = 1e9
            for _ in range(3):
                t = time.perf_counter()
                ds = st.detect(img)
                best = min(best, (time.perf_counter() - t) * 1e3)
            ms.append(best)
            nd += sum(d.fit is not None for d in ds)
        out[name], dense[name] = ms, nd
    pickle.dump(dict(label=args.label, **stamp(), pass_id=args.pass_id, started=t_start, ms=out, dense=dense),
                open(Path(args.out) / f"blurkind_time_{args.label}_{args.pass_id}.pkl", "wb"))
    print(args.label, args.pass_id, {k: round(float(np.median(v)), 3) for k, v in out.items()}, flush=True)


# ------------------------------------------------------------------ sum: loading
def load(out, label, seeds):
    """(rows[set][(cond, seed, i)], the set of stamps) of the gen files of `label`. A scene made twice is an error."""
    rows, stamps = {s: {} for s in SETS}, set()
    for seed in seeds:
        fs = sorted(Path(out).glob(f"blurkind_{label}_{seed}_*.pkl"))
        if not fs:
            raise DataError(f"missing blurkind_{label}_{seed}_*.pkl in {out}")
        for fn in fs:
            d = pickle.load(open(fn, "rb"))
            if d.get("label") != label or d.get("seed") != seed:
                raise DataError(f"{fn} is not a {label} file of seed {seed}")
            stamps.add((d["src"], d["hash"], d["fixed"]))
            for s, rs in d["rows"].items():
                for r in rs:
                    k = (r["cond"], r["seed"], r["i"])
                    if k in rows[s]:
                        raise DataError(f"scene {k} of {label} is in the files of set {s} twice")
                    rows[s][k] = r
    return rows, stamps


def load_pair(out, seeds):
    Rm, sm = load(out, "main", seeds)
    Rn, sn = load(out, "new", seeds)
    check_stamps({"main": sm, "new": sn})
    for s in SETS:
        if set(Rm[s]) != set(Rn[s]):
            raise DataError(f"set {s}: main and new do not have the same scenes (only main {len(set(Rm[s]) - set(Rn[s]))}, only new {len(set(Rn[s]) - set(Rm[s]))})")
        for k, a in Rm[s].items():
            if a["h"] != Rn[s][k]["h"] or a["tid"] != Rn[s][k]["tid"]:
                raise DataError(f"set {s}: scene {k} is not the same image in main and new")
        for seed in seeds:
            for c in conds_of(s):
                got = {i for (n, sd, i) in Rm[s] if n == c.name and sd == seed}
                if got != set(range(c.n)):
                    raise DataError(f"set {s}: the scenes of {c.name} for seed {seed} are not 0..{c.n - 1} ({len(got)} found)")
    return Rm, Rn


# ------------------------------------------------------------------ sum: numbers
def tg(rows):
    return [r["tag"] for r in rows if r["tag"] is not None]


def arr(rows, j):
    return np.array([t[j] for t in tg(rows)], float)


def med(x):
    return float(np.median(x)) if len(x) else float("nan")


def p90(x):
    return float(np.percentile(x, 90)) if len(x) else float("nan")


def both(Rm, Rn):
    """The scenes (keys) where both trees read the tag, in a fixed order."""
    return [k for k in sorted(Rm) if Rm[k]["tag"] is not None and Rn[k]["tag"] is not None]


class Out:
    """The rows of the judgement: (id, what, main, new, rule, ok, margin). The margin is the room to the limit (limit - value, in
    the unit of the value; more is safer, negative = missed)."""

    def __init__(self):
        self.rows = []

    def add(self, cid, what, old, new, rule, value, limit, judged=True):
        ok = (value <= limit + 1e-12) or not judged
        self.rows.append((cid, what, old, new, rule + ("" if judged else " (参考)"), ok, limit - value))


def by_cond(R, cname):
    return {k: v for k, v in R.items() if k[0] == cname}


def judge(Rm, Rn, seeds, tm=None, fpd=None):
    o = Out()
    c = CRIT
    # C1, C2: forward direction (G)
    Gm, Gn = Rm["G"], Rn["G"]
    km, kn = list(Gm.values()), list(Gn.values())
    lm, ln = sum(t[0] == "line" for t in tg(km)), sum(t[0] == "line" for t in tg(kn))
    o.add("C1", "G: ただのぼけを直線と読んだ数", lm, ln, f"<= 今 x {c['C1_mul']}", ln, c["C1_mul"] * lm)
    for m in ISSUE_MARGINS:
        name = cond(m, 50, 3.0, 255).name
        rn = list(by_cond(Rn["G"], name).values())
        rm = list(by_cond(Rm["G"], name).values())
        nn, nm = len(tg(rn)), len(tg(rm))
        sn_ = sum(t[0] == "line" for t in tg(rn)) / max(nn, 1)
        sm_ = sum(t[0] == "line" for t in tg(rm)) / max(nm, 1)
        o.add("C1", f"余白 {m}・50 px・ぼけ 3.0・背景 255: 直線の割合", f"{sm_ * 100:.1f}% (読めた {nm})", f"{sn_ * 100:.1f}% (読めた {nn})",
              f"<= {c['C1_issue_share'] * 100:g}%", sn_, c["C1_issue_share"], nn >= MIN_N)
    rm_, rn_ = arr(km, 2), arr(kn, 2)
    for what, thr, key in (("回転 1° 超の数", 1.0, "C2_rot1"), ("回転 5° 超の数", 5.0, "C2_rot5")):
        a, b = int((rm_ > thr).sum()), int((rn_ > thr).sum())
        o.add("C2", f"G: {what}", a, b, f"<= 今 x {c[key]}", b, c[key] * a)
    a, b = p90(arr(km, 3)), p90(arr(kn, 3))
    o.add("C2", "G: 四隅の 90% 点 (px)", f"{a:.3f}", f"{b:.3f}", f"<= 今 x {c['C2_p90']}", b, c["C2_p90"] * a)
    a, b = int((np.abs(arr(km, 1)) > 1).sum()), int((np.abs(arr(kn, 1)) > 1).sum())
    o.add("C2", "G: |奥行き| 1% 超の数", a, b, f"<= 今 x {c['C2_z1']}", b, c["C2_z1"] * a)
    ks = both(Gm, Gn)
    worse = sum(Gn[k]["tag"][3] - Gm[k]["tag"][3] > c["C2_worse_px"] for k in ks)
    o.add("C2", f"G: 四隅が {c['C2_worse_px']} px 超悪くなった数 (両方で読めた {len(ks)})", "-", worse, f"<= {c['C2_worse_share'] * 100:g}% = {c['C2_worse_share'] * len(ks):.1f}",
          worse, c["C2_worse_share"] * len(ks))
    # C3: detections and IDs (G, R, N)
    for s in ("G", "R", "N"):
        nm_ = sum(r["tag"] is not None for r in Rm[s].values())
        lost = sum(Rm[s][k]["tag"] is not None and Rn[s][k]["tag"] is None for k in Rm[s])
        gained = sum(Rm[s][k]["tag"] is None and Rn[s][k]["tag"] is not None for k in Rm[s])
        lim = math.ceil(c["C3_lost_share"] * nm_ - 1e-9)
        o.add("C3", f"{s}: 今読めて読めなくなった数 (今の検出 {nm_}、増えた {gained})", "-", lost, f"<= 今の検出の {c['C3_lost_share'] * 100:g}% (切り上げ) = {lim}", lost, lim)
        wm, wn = sum(r["wrong"] for r in Rm[s].values()), sum(r["wrong"] for r in Rn[s].values())
        o.add("C3", f"{s}: 別の ID の検出", wm, wn, "= 0", wn, 0)
    # C4: ordinary tags are unchanged
    bad_iso = n_iso = bad_sad = n_sad = 0
    for s in SETS:
        for k, a in Rm[s].items():
            b = Rn[s][k]
            for fpm, kind, cm in a["dets"]:
                same = any(x[0] == fpm and np.array_equal(x[2], cm) for x in b["dets"])
                if kind == "iso":
                    n_iso += 1
                    bad_iso += not same
            if a["tag"] is not None and a["tag"][0] == "iso":
                bad_iso += b["tag"] != a["tag"]            # its pose errors too
            if a["tag"] is not None and a["tag"][0] == "saddle":
                n_sad += 1
                fpm, _, cm = next(x for x in a["dets"] if x[0][0] == a["tid"])
                bad_sad += not any(x[0] == fpm and np.array_equal(x[2], cm) for x in b["dets"])
    o.add("C4", f"等方と読んだ検出 {n_iso} 個のうち、ID・hamming・score・fit・blur・iso・四隅のどれかが違う数", "-", bad_iso, "= 0", bad_iso, 0)
    cm_, cn_ = sum(r["calls"][0] for r in Rm["N"].values()), sum(r["calls"][0] for r in Rn["N"].values())
    o.add("C4", "N: 直線の探索 (門の 1 回目) の回数", cm_, cn_, "= 今", abs(cn_ - cm_), 0)
    o.add("C4", f"サドル点で読んだタグ {n_sad} 個のうち変わった数", "-", bad_sad, f"<= {c['C4_saddle_share'] * 100:g}% = {c['C4_saddle_share'] * n_sad:.1f}", bad_sad, c["C4_saddle_share"] * n_sad)
    # C5: real straight blur (R)
    Rr_m, Rr_n = Rm["R"], Rn["R"]
    line_m = [k for k in Rr_m if Rr_m[k]["tag"] is not None and Rr_m[k]["tag"][0] == "line"]
    turned = sum(Rr_n[k]["tag"] is not None and Rr_n[k]["tag"][0] != "line" for k in line_m)
    o.add("C5", f"R: 今が直線と読んだ {len(line_m)} 個が等方などに変わった数", "-", turned, f"<= {c['C5_turn_share'] * 100:g}% = {c['C5_turn_share'] * len(line_m):.1f}", turned, c["C5_turn_share"] * len(line_m))
    km, kn = list(Rr_m.values()), list(Rr_n.values())
    n_line = bad_line = 0                                  # a tag the new tree reads as a line is read exactly as before
    for sname in SETS:
        for k, bn in Rn[sname].items():
            am = Rm[sname][k]
            for fpn, kind, cn in bn["dets"]:
                if kind == "line":
                    n_line += 1
                    bad_line += not any(x[0] == fpn and np.array_equal(x[2], cn) for x in am["dets"])
            if bn["tag"] is not None and bn["tag"][0] == "line":
                bad_line += am["tag"] != bn["tag"]
    o.add("C5", f"直線と読んだ検出 {n_line} 個のうち、ID・hamming・score・fit・blur・iso・四隅・誤差のどれかが今と違う数", "-", bad_line, "= 0", bad_line, 0)
    km, kn = list(Rr_m.values()), list(Rr_n.values())
    a, b = p90(arr(km, 3)), p90(arr(kn, 3))
    o.add("C5", "R: 四隅の 90% 点 (px)", f"{a:.3f}", f"{b:.3f}", "<= 今", b, a)
    a, b = int((np.abs(arr(km, 1)) > 1).sum()), int((np.abs(arr(kn, 1)) > 1).sum())
    o.add("C5", "R: |奥行き| 1% 超の数", a, b, "<= 今", b, a)
    # C7: orientation of small tags
    for cc in conds_of("C7"):
        rm, rn = list(by_cond(Rm["C7"], cc.name).values()), list(by_cond(Rn["C7"], cc.name).values())
        nm_, nn_ = len(tg(rm)), len(tg(rn))
        ok_n = min(nm_, nn_) >= MIN_N
        a, b = med(arr(rm, 2)), med(arr(rn, 2))
        if ok_n:
            o.add("C7", f"{cc.name}: 回転の中央値 (°) (読めた {nm_} → {nn_})", f"{a:.3f}", f"{b:.3f}", f"<= 今 + {c['C7_rot']}", b, a + c["C7_rot"])
            ma, mb = int((arr(rm, 2) > c["C7_over"]).sum()), int((arr(rn, 2) > c["C7_over"]).sum())
            o.add("C7", f"{cc.name}: 回転 {c['C7_over']:g}° 超の数", ma, mb, f"<= 今 x {c['C7_mul']} + {c['C7_add']}", mb, c["C7_mul"] * ma + c["C7_add"])
        else:
            o.add("C7", f"{cc.name}: 読めた {nm_} → {nn_} 個 (少なく判定しない)", "-", "-", "参考", 0, 0, False)
    # C8b: depth bias of the isotropic reads of the straight-blur scenes (lines 6 and 12)
    for cc in conds_of("R"):
        if cc.line not in (6, 12):
            continue
        rm, rn = by_cond(Rr_m, cc.name), by_cond(Rr_n, cc.name)
        zm = [r["tag"][1] for r in rm.values() if r["tag"] is not None and r["tag"][0] == "iso"]
        zn = [r["tag"][1] for r in rn.values() if r["tag"] is not None and r["tag"][0] == "iso"]
        if min(len(zm), len(zn)) < MIN_N:
            continue
        a, b = abs(float(np.mean(zm))), abs(float(np.mean(zn)))
        o.add("C8b", f"{cc.name}: 等方と読んだタグの |奥行きの平均| % (n {len(zm)} → {len(zn)})", f"{a:.3f}", f"{b:.3f}",
              f"<= max(今, {c['C8b_floor']}) + {c['C8b_add']}", b, max(a, c["C8b_floor"]) + c["C8b_add"])
    # C6: false positives
    if fpd is not None:
        fm, fn = fpd
        for kind, gate in (("fake3bit", True), ("fake2bit", False), ("clutter", False)):
            a = sum(len(d) for kk, d in fm if kk == kind)
            b = sum(len(d) for kk, d in fn if kk == kind)
            if kind == "clutter":
                o.add("C6", "偽の画像 (散らかした画像): 検出数", a, b, "= 0", b, 0)
            else:
                o.add("C6", f"偽の画像 ({kind}): 検出数", a, b, f"<= 今 x {c['C6_mul']} + {c['C6_add']}", b, c["C6_mul"] * a + c["C6_add"], gate)
    # C9: time
    if tm is not None:
        lim = dict(t50=c["C9_t50"], t80=c["C9_t80"], t255=c["C9_t255"], tstrong=c["C9_strong"], tline=c["C9_line"])
        for name, *_ in TIME_CONDS:
            a, b = tm["main"][name], tm["new"][name]
            if name == "tsaddle":
                o.add("C9", f"{name} (ms、パスごとの中央値の中央値)", f"{a:.3f}", f"{b:.3f}", f"<= 今 x {1 + c['C9_saddle']}", b, a * (1 + c["C9_saddle"]))
            else:
                o.add("C9", f"{name} (ms、パスごとの中央値の中央値)", f"{a:.3f}", f"{b:.3f}", f"<= 今 + {lim[name]} ms", b, a + lim[name])
    return o


def load_fp(out, seeds):
    res, stamps = {}, {}
    for lab in ("main", "new"):
        rows, st_ = [], set()
        for seed in seeds:
            f = Path(out) / f"blurkind_fp_{lab}_{seed}.pkl"
            if not f.exists():
                raise DataError(f"missing {f.name}")
            d = pickle.load(open(f, "rb"))
            if d["label"] != lab or d["seed"] != seed or d["n"] != FP_N:
                raise DataError(f"{f.name}: wrong label, seed or image count ({d['n']} != {FP_N})")
            st_.add((d["src"], d["hash"], d["fixed"]))
            rows += d["rows"]
        res[lab], stamps[lab] = rows, st_
    check_stamps(stamps)
    return res["main"], res["new"]


def load_time(out):
    res, stamps = {}, {"main": set(), "new": set()}
    passes = {"main": [], "new": []}
    for lab in ("main", "new"):
        for f in sorted(Path(out).glob(f"blurkind_time_{lab}_*.pkl")):
            d = pickle.load(open(f, "rb"))
            stamps[lab].add((d["src"], d["hash"], d["fixed"]))
            passes[lab].append((d["pass_id"], d["started"], d["ms"]))
    check_stamps(stamps)
    for lab in passes:
        if len(passes[lab]) < MIN_PASSES:
            raise DataError(f"time: {lab} has {len(passes[lab])} passes, need {MIN_PASSES}")
    pm, pn = sorted(passes["main"]), sorted(passes["new"])
    if [p[0] for p in pm] != [p[0] for p in pn]:
        raise DataError("time: main and new need the same pass ids")
    order = sorted([(p[1], "main") for p in pm] + [(p[1], "new") for p in pn])
    if [lab for _, lab in order] != ["main", "new"] * len(pm):
        raise DataError("time: the passes must alternate main, new, main, new ... in time")
    for lab, ps in (("main", pm), ("new", pn)):
        res[lab] = {name: float(np.median([float(np.median(p[2][name])) for p in ps])) for name, *_ in TIME_CONDS}
    return res


def sum_cmd(args):
    check_seeds(args.seeds, args.final)
    Rm, Rn = load_pair(args.out, args.seeds)
    fpd = None if args.skip_fp else load_fp(args.out, args.seeds)
    tm = None if args.skip_time else load_time(args.out)
    o = judge(Rm, Rn, args.seeds, tm, fpd)
    print(f"seeds {list(args.seeds)}")
    print("項目 | 内容 | 今 | 新 | 基準 | 合否 | 余白 (基準 - 値)")
    for cid, what, old, new, rule, ok, mg in o.rows:
        print(f"{cid} | {what} | {old} | {new} | {rule} | {'合格' if ok else '外れ'} | {mg:+.3f}")
    bad = [r for r in o.rows if not r[5]]
    print(f"\n{len(o.rows)} 項目、外れ {len(bad)}")
    return 1 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("gen", "fp", "time", "sum"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        p.add_argument("--seeds", type=int, nargs="+", default=[])
        p.add_argument("--final", action="store_true")
        if name != "sum":
            p.add_argument("--label", required=True, choices=("main", "new"))
        if name == "gen":
            p.add_argument("--sets", nargs="+", choices=SETS, default=list(SETS))
            p.add_argument("--part", default="0/1")
        if name == "fp":
            p.add_argument("--n", type=int, default=FP_N)
        if name == "time":
            p.add_argument("--pass-id", type=int, required=True)
        if name == "sum":
            p.add_argument("--skip-fp", action="store_true")
            p.add_argument("--skip-time", action="store_true")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "sum":
            return sum_cmd(args)
        fn = dict(gen=gen, fp=fake_pass, time=time_pass)[args.cmd]
        label_ok = stamp()["fixed"] == (args.label == "new")
        if not label_ok:
            raise DataError(f"--label {args.label} does not match the tree on PYTHONPATH ({st.__file__}): main has no `_gate_line` slot, new has it")
        fn(args)
        return 0
    except DataError as e:
        print("DataError:", e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
