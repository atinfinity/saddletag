"""強くぼけたタグを、直線のブレと読み違えるのを直したか (#248) を、今の main と並べて判定する (C1〜C7・C9)。

合成画像 (640x480、タグ 1 つ、ノイズ 2、傾き 0〜30 度、`eval_dark_edge.scene`)。条件の集合:
  G  ただのぼけ (余白 1/2/3 x 一辺 30/50/80 px x ぼけ 2.0/2.5/3.0/3.5 x 背景 0/110/255)。直線と読むのが誤り (C1・C2)
  R  本物の直線のブレ (余白 1/3、50 px、ぼけ 0.8、線 4/6/8/12/16/24 px x 背景 0/110/255)。(C5)
  N  普通のタグ (余白 1/3 x 30/50/80 px x ぼけ 0.6/1.0/1.5 x 背景 0/110/255)。変わってはいけない (C4)
  C7 小さいタグ (余白 1、背景 110/255、20 px x ぼけ 0.6/1.0、30 px x ぼけ 0.6/1.0/1.5)。向きの取り違え (C7)
乱数ごと・条件ごとに 60 枚 (C7 は 400 枚)。C8 は eval_dark_edge.py (B1〜B4・B9〜B11) と、ここの R の線 6/12 の奥行き (C8b)。

同じ画像を main の src と実装後の src で別々の処理で読み、検出の指紋・四隅・誤差を保存して (gen・fp・de・time)、sum が 2 つを並べて判定し、基準までの余裕を出す。
C6 の誤検出は、偽のタグ・散らかした画像 (fp) と、正しいタグを左右に反転した画像 (鏡像: ぼけ 1.5/2.25/3.0 x 背景 0/110/255 x 50 px、100 枚ずつ)。
C8 は eval_dark_edge.py の場面 (de): B1〜B4・B9〜B11 はその judge を main = 直し前の tree で、B5 はここで判定する (もとから等方・サドル点のタグは完全に同じ、
直線 → 等方に変わったタグは奥行きの |平均| 0.40% 以下かつ rms が今の 0.75 倍以下 (条件ごと・10 個未満をまとめた群)、全部では 0.5 倍以下、新しく読めたタグは報告だけ、別の ID は 0)。

--issue 253 は #253 (直線のブレを等方と読む取り違え) の判定 (judge253: criteria.md の A・B・K・G・N・S・F・D・T)。main と new は `MOTION_FROM_DARK` の有無で見分ける。
最終確認 (1 つの命令。乱数 3 つは使ったことのないもの。調整用の乱数で手順を試すときは --rehearsal):
  python benchmarks/eval_blur_kind.py final --seeds A B C --main-src <main の src> --new-src <実装の src> --out <空の DIR> [--lock <ファイル>] [--rehearsal]
tree の確認 (main と new を取り違えていないか)、gen/fp/de を 1 回約 1 分に分けて並列 3 で、time を 1 人で main, new, main, new ... の順に 3 回、最後に sum を回す。
--lock のファイルがあるあいだは新しい処理を始めず、time のあいだだけ自分で作る。使用済みの乱数 (USED と benchmarks/results にある数) は拒否する。
部品: gen / fp / de / time (--label main|new --seeds S --out DIR [--part I/N]; time は --pass-id)、tree、sum (--seeds A B C --out DIR [--skip-fp] [--skip-time] [--skip-de])。
各処理は PYTHONPATH=<そのラベルの src>:benchmarks で回し、1 スレッド。調整用でない乱数は --final が要る。

sum の終了コード: 0 = 全部通った、1 = 外れた (表は出す)、2 = データの不備 (乱数・条件・枚数がそろわない、同じ画像でない、main と new を取り違えた、など)。
main と new は Detection の `_gate_line` のスロットの有無で見分けるので、直しをマージしたあとは main の木がなく、この評価は回せない (結果は benchmarks/results に残す)。

#263 で変えた判定（#253 の最終確認は 4 項目が不合格で、例外としてマージした（記録はそのまま）。）:
  K5（新）と D1 B5: main が等方・直線と読んだ検出が、新でサドル点に変わった数 = 0。
  K6（新）: 組になった検出で、hamming 0 と 1 までの利用者について、失うタグ <= 得るタグ（暗い縁の場面を含む）。
  D1 B4: 新の |平均| <= max(main の |平均|, 0.25) + 0.03 かつ <= 0.40、90% 点は main 以下。
  過去の乱数は benchmarks/results にあり check_seeds が拒否するので、読み直しは results/ を除いた benchmarks の写しで回す。
"""
import argparse
import hashlib
import os
import pickle
import re
import subprocess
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
TUNING_SEEDS = (777, 778, 246801, 9910007, 9910019, 9930001, 9930002, 9930003, 9930004, 9930005, 9920003, 9920021)   # the time passes use [3]: append only
ISSUE = 248           # which fix is judged (--issue): 248 = the first one, 253 = the straight blur read as a plain one
USED = (8840013, 8840037, 8840059, 8850017, 8850041, 8850071)     # final-check seeds already spent (and more are in benchmarks/results)
PER = 60
C7_N = 400
FP_N = 6000
MIRROR_BLURS = (1.5, 2.25, 3.0)
MIRROR_BGS = (0, 110, 255)
MIRROR_PER = 100      # mirrored tags per condition and seed (50 px)
MIRROR_N = len(MIRROR_BLURS) * len(MIRROR_BGS) * MIRROR_PER
MIN_N = 10            # fewer tags than this in a condition: printed, not judged
ISSUE_MARGINS = (1, 2, 3)

# the criteria (fixed before measuring; see the issue)
CRIT = dict(
    C1_mul=0.10, C1_issue_share=0.05,
    C2_rot1=0.5, C2_rot5=0.2, C2_p90=0.7, C2_z1=0.5, C2_worse_px=0.1, C2_worse_share=0.01,
    C5_turn_share=0.005,
    C6_mul=1.1, C6_add=3,
    C7_rot=0.03, C7_mul=1.1, C7_add=3, C7_over=5.0,
    C8_b5_mean=0.40, C8_b5_rms=0.75, C8_b5_rms_all=0.5,
    C8b_floor=0.05, C8b_add=0.03,
    C9_t50=0.2, C9_t80=0.2, C9_t255=0.2, C9_saddle=0.02, C9_strong=1.3, C9_line=2.3)
TIME_CONDS = (("t50", 1, 50, 1.5, "110", 0), ("t80", 1, 80, 1.5, "110", 0), ("t255", 3, 50, 1.0, "255", 0),
              ("tsaddle", 1, 50, 0.0, "110", 0), ("tstrong", 3, 50, 3.0, "255", 0), ("tline", 3, 50, 0.8, "110", 6), ("tline12", 3, 50, 0.8, "110", 12),
              ("tline_m1", 1, 50, 0.8, "110", 6), ("tn30", 1, 30, 1.5, "110", 0))
TIME_NAMES_248 = ("t50", "t80", "t255", "tsaddle", "tstrong", "tline", "tline12")       # the conditions of #248 (`judge` reads these only)
TIME_PER = 10
FP_KINDS = ("fake2bit", "fake3bit", "clutter", "mirror")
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


def seeds_in_results(seeds):
    """The seeds (of `seeds`) that appear as a whole number in a file of benchmarks/results: they were used by an earlier check."""
    pats = {x: re.compile(rf"(?<!\d){x}(?!\d)") for x in seeds}
    hit = set()
    for f in sorted((Path(__file__).resolve().parent / "results").glob("*.json")):
        txt = f.read_text()
        hit |= {x for x, pt in pats.items() if pt.search(txt)}
    return sorted(hit)


def check_seeds(seeds, final):
    """A seed that is not a tuning seed needs --final, and must never have been used for a final check (USED, or a number in
    a file of benchmarks/results)."""
    if not seeds or len(set(seeds)) != len(seeds):
        raise DataError(f"--seeds is empty or has a duplicate: {list(seeds)}")
    bad = [s for s in seeds if s in USED]
    if bad:
        raise DataError(f"seeds {bad} were already used for a final check")
    other = [s for s in seeds if s not in TUNING_SEEDS]
    if other and not final:
        raise DataError(f"seeds {sorted(other)} are not tuning seeds {TUNING_SEEDS}: pass --final")
    bad = seeds_in_results(other)
    if bad:
        raise DataError(f"seeds {bad} are in benchmarks/results: they were already used")


# ------------------------------------------------------------------ what is under test
_DENSE = st._dense      # as imported


def stamp():
    """The location of `saddletag`, a hash of its sources and whether it has the fix (#248: the `_gate_line` slot; #253:
    `MOTION_FROM_DARK`; main must not, new must), so that a swapped label is caught by `sum`."""
    h = hashlib.sha256()
    for f in sorted(Path(st.__file__).parent.rglob("*.py")):
        h.update(f.name.encode() + f.read_bytes())
    if ISSUE == 262:        # #262: both trees have `MOTION_FROM_DARK`; the old tree starts the search below `MOTION_FROM` only on a dark surround
        import inspect
        fixed = "g.dark_on(sigma)" not in inspect.getsource(_DENSE)     # not `st._dense`: `Calls` replaces it while `gen` runs
    else:
        fixed = hasattr(st, "MOTION_FROM_DARK") if ISSUE == 253 else "_gate_line" in st.Detection.__slots__
    return dict(src=st.__file__, hash=h.hexdigest(), fixed=fixed)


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


def mirror_image(seed, j):
    """Image j of the mirror set: a correct tag (50 px) turned left to right, so that it is no longer a tag. Any detection is a
    false positive. 3 blurs x 3 backgrounds x MIRROR_PER images."""
    ci, i = divmod(j, MIRROR_PER)
    blur, bg = MIRROR_BLURS[ci // len(MIRROR_BGS)], MIRROR_BGS[ci % len(MIRROR_BGS)]
    rng = np.random.default_rng([seed, 8, ci, i])
    margin = float(rng.choice([1, 2, 3]))
    tid = int(rng.integers(0, len(st.CODES)))
    R, t = ev.look_pose(rng, 600 * ev.SIZE / 50, rng.uniform(0, 30), 50 * 0.8 + 20)
    cv2.setRNGSeed(int(rng.integers(1 << 30)))
    img = ev.render([(tid, np.eye(3), np.zeros(3))], R, t, blur, ev.NOISE, rng, float(bg), margin)
    return np.ascontiguousarray(img[:, ::-1])


def fake_pass(args):
    """False positives: the tag texture is swapped for a fake word while the images are made (`eval_dark_edge.tag_tex` is put
    back after); then the mirror images. Images j (fake first, mirror after) with j % N == I are made (--part I/N)."""
    check_seeds(args.seeds, args.final)
    fake, real = [None], ev.tag_tex
    pi, pn = (int(v) for v in args.part.split("/"))

    def tex(tid, margin):
        t = np.kron(np.pad(fake[0], 4, constant_values=1), np.ones((ev.PPM, ev.PPM), np.uint8)).astype(np.float32) * 255
        c = int(round((4 - margin) * ev.PPM))
        return t[c:len(t) - c, c:len(t) - c]

    for seed in args.seeds:
        t0, out = time.time(), []
        for j in range(args.n + args.mirror_n):
            if j % pn != pi:
                continue
            if j < args.n:
                ev.tag_tex = tex
                try:
                    kind, img = fp_image(seed, j, fake)
                finally:
                    ev.tag_tex = real
            else:
                kind, img = "mirror", mirror_image(seed, j - args.n)
            out.append((j, kind, [(int(d.id), int(d.hamming)) for d in st.detect(img)]))
        pickle.dump(dict(label=args.label, seed=seed, **stamp(), n=args.n, mirror_n=args.mirror_n, part=(pi, pn), rows=out),
                    open(Path(args.out) / f"blurkind_fp_{args.label}_{seed}_p{pi}of{pn}.pkl", "wb"))
        print(args.label, seed, "fp", args.part, {k: sum(bool(d) for _, kk, d in out if kk == k) for k in FP_KINDS}, f"{time.time() - t0:.1f}s", flush=True)


# ------------------------------------------------------------------ eval_dark_edge scenes (C8)
def de_gen(args):
    """The scenes of `eval_dark_edge.py` (B1 to B5, B9, B11), conditions j % N == I (--part I/N), stamped like the others, so
    that C8 is judged from this script alone."""
    check_seeds(args.seeds, args.final)
    pi, pn = (int(v) for v in args.part.split("/"))
    cs = [c for j, c in enumerate(ev.CONDS) if j % pn == pi]
    for seed in args.seeds:
        t0 = time.time()
        rows = [ev.run_one(c, seed, i) for c in cs for i in range(c.n)]
        pickle.dump(dict(label=args.label, seed=seed, **stamp(), rows=rows), open(Path(args.out) / f"blurkind_de_{args.label}_{seed}_p{pi}of{pn}.pkl", "wb"))
        print(args.label, seed, "de", args.part, len(rows), f"{time.time() - t0:.1f}s", flush=True)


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

    def add_ev(self, r):
        """A row of `eval_dark_edge.judge` (it has no margin of its own: the last value is the worst value of its group)."""
        self.rows.append((r[0], r[1], r[2], r[3], r[4] + ("" if ev.judged(r) else " (参考)"), r[5] or not ev.judged(r), None))


def by_cond(R, cname):
    return {k: v for k, v in R.items() if k[0] == cname}


def judge(Rm, Rn, seeds, tm=None, fpd=None, de=None):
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
        o.add("C3", f"{s}: 今読めて読めなくなった数 (今の検出 {nm_}、増えた {gained})", "-", lost, "= 0", lost, 0)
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
                bad_sad += not any(x[0] == fpm and np.array_equal(x[2], cm) for x in b["dets"]) or b["tag"] != a["tag"]
    o.add("C4", f"等方と読んだ検出 {n_iso} 個のうち、ID・hamming・score・fit・blur・iso・四隅のどれかが違う数", "-", bad_iso, "= 0", bad_iso, 0)
    cm_, cn_ = sum(r["calls"][0] for r in Rm["N"].values()), sum(r["calls"][0] for r in Rn["N"].values())
    o.add("C4", "N: 直線の探索 (門の 1 回目) の回数", cm_, cn_, "= 今", abs(cn_ - cm_), 0)
    o.add("C4", f"サドル点で読んだタグ {n_sad} 個のうち変わった数", "-", bad_sad, "= 0", bad_sad, 0)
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
    judge_c7(o, Rm, Rn)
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
    if fpd is not None:
        judge_fp(o, *fpd)
    if de is not None:
        judge_c8(o, *de)
    # C9: time
    if tm is not None:
        lim = dict(t50=c["C9_t50"], t80=c["C9_t80"], t255=c["C9_t255"], tstrong=c["C9_strong"], tline=c["C9_line"], tline12=c["C9_line"])
        for name in TIME_NAMES_248:
            a, b = tm["main"][name], tm["new"][name]
            if name == "tsaddle":
                o.add("C9", f"{name} (ms、パスごとの中央値の中央値)", f"{a:.3f}", f"{b:.3f}", f"<= 今 x {1 + c['C9_saddle']}", b, a * (1 + c["C9_saddle"]))
            else:
                o.add("C9", f"{name} (ms、パスごとの中央値の中央値)", f"{a:.3f}", f"{b:.3f}", f"<= 今 + {lim[name]} ms", b, a + lim[name])
    return o


def judge_c7(o, Rm, Rn, cid="C7"):
    c = CRIT
    for cc in conds_of("C7"):
        rm, rn = list(by_cond(Rm["C7"], cc.name).values()), list(by_cond(Rn["C7"], cc.name).values())
        nm_, nn_ = len(tg(rm)), len(tg(rn))
        ok_n = min(nm_, nn_) >= MIN_N
        a, b = med(arr(rm, 2)), med(arr(rn, 2))
        if ok_n:
            o.add(cid, f"{cc.name}: 回転の中央値 (°) (読めた {nm_} → {nn_})", f"{a:.3f}", f"{b:.3f}", f"<= 今 + {c['C7_rot']}", b, a + c["C7_rot"])
            ma, mb = int((arr(rm, 2) > c["C7_over"]).sum()), int((arr(rn, 2) > c["C7_over"]).sum())
            o.add(cid, f"{cc.name}: 回転 {c['C7_over']:g}° 超の数", ma, mb, f"<= 今 x {c['C7_mul']} + {c['C7_add']}", mb, c["C7_mul"] * ma + c["C7_add"])
        else:
            o.add(cid, f"{cc.name}: 読めた {nm_} → {nn_} 個 (少なく判定しない)", "-", "-", "参考", 0, 0, False)


def judge_fp(o, fm, fn, cid="C6"):
    c = CRIT
    for kind, gate in (("fake3bit", True), ("fake2bit", False), ("clutter", False), ("mirror", True)):
        a = sum(len(d) for kk, d in fm if kk == kind)
        b = sum(len(d) for kk, d in fn if kk == kind)
        if kind == "clutter":
            o.add(cid, "偽の画像 (散らかした画像): 検出数", a, b, "= 0", b, 0)
        elif kind == "mirror":
            o.add(cid, f"鏡像のタグ ({len([1 for kk, _ in fm if kk == kind])} 枚): 検出数", a, b, f"<= 今 x {c['C6_mul']} + {c['C6_add']}", b, c["C6_mul"] * a + c["C6_add"])
        else:
            o.add(cid, f"偽の画像 ({kind}): 検出数", a, b, f"<= 今 x {c['C6_mul']} + {c['C6_add']}", b, c["C6_mul"] * a + c["C6_add"], gate)


def same_det(a, b):
    return a[0] == b[0] and a[1] == b[1] and np.array_equal(a[2], b[2]) and np.array_equal(a[3], b[3])


def judge_c8(o, Dm, Dn):
    """C8: #246 stays as it was. B1 to B4, B9, B10, B11 are `eval_dark_edge.judge` with main = the tree before the fix. B5 and B6
    are judged here: what main read as isotropic or by saddles is exactly the same; the tags that turned from a line to isotropic
    must have a small depth bias and a smaller rms than main's line read; the newly read tags are only reported."""
    try:
        rows, _, _ = ev.judge(Dm, Dn)
    except ev.DataError as e:
        raise DataError(f"C8: {e}") from e
    for r in rows:
        if r[0] not in ("B5", "B6"):
            o.add_ev(("C8 " + r[0],) + tuple(r[1:]))
    bad_same, n_same, wrong_m, wrong_n, pool, newly, allt = [], 0, 0, 0, ([], []), [], ([], [])
    for c in ev.CONDS:
        if "B5" not in c.groups:
            continue
        ch, nw, bad = ([], []), [], 0
        for k in sorted(k for k in Dm if k[0] == c.name):
            a, b = Dm[k], Dn[k]
            wrong_m += sum(x[0][0] != a["tid"] for x in a["dets"])
            wrong_n += sum(x[0][0] != a["tid"] for x in b["dets"])
            for x in a["dets"]:
                if x[1] != "line":
                    n_same += 1
                    bad += not any(same_det(x, y) for y in b["dets"])
            ta, tb = a["tag"], b["tag"]
            if ta is not None and ta[0] != "line":
                bad += tb != ta
            elif ta is not None and tb is not None and tb[0] != "line":
                ch[0].append(ta[1]), ch[1].append(tb[1])
            elif ta is None and tb is not None:
                nw.append(tb)
        if bad:
            bad_same.append((c.name, bad))
        newly.append((c.name, nw))
        allt[0].extend(ch[0]), allt[1].extend(ch[1])
        if len(ch[0]) >= MIN_N:
            b5_line_to_iso(o, c.name, *ch)
        else:
            pool[0].extend(ch[0]), pool[1].extend(ch[1])
    if pool[0]:
        b5_line_to_iso(o, "10 個未満の条件をまとめた", *pool)
    if allt[0]:
        b5_line_to_iso(o, "全条件の全部", *allt, k=CRIT["C8_b5_rms_all"], mean=False)
    o.add("C8 B5", f"main が等方・サドル点と読んだ検出 {n_same} 個のうち、指紋・四隅・誤差が違う数 (違った条件: {', '.join(f'{n} {b}' for n, b in bad_same) or 'なし'})", "-",
          sum(b for _, b in bad_same), "= 0", sum(b for _, b in bad_same), 0)
    o.add("C8 B5", "別の ID の検出", wrong_m, wrong_n, "= 0", wrong_n, 0)
    for name, nw in newly:
        if nw:
            z, r = np.array([t[1] for t in nw]), np.array([t[2] for t in nw])
            o.add("C8 B5", f"{name}: 新しく読めたタグ {len(nw)} 個 (奥行き平均 {z.mean():+.3f}%、|奥行き| p90 {np.percentile(np.abs(z), 90):.3f}%、回転 中央値 {np.median(r):.2f}° p90 {np.percentile(r, 90):.2f}°)",
                  "-", len(nw), "報告だけ", 0, 0, False)


def b5_line_to_iso(o, name, zm, zn, k=None, mean=True):
    """Tags that main read as a line and the new tree as isotropic: |mean depth error| <= C8_b5_mean, rms <= k x main's rms of the same tags."""
    k = CRIT["C8_b5_rms"] if k is None else k
    zm, zn = np.array(zm), np.array(zn)
    mn, rm_, rn_ = float(np.mean(zn)), float(np.sqrt(np.mean(zm ** 2))), float(np.sqrt(np.mean(zn ** 2)))
    if mean:
        o.add("C8 B5", f"{name}: 直線 → 等方 {len(zm)} 個の |奥行きの平均| %", f"{np.mean(zm):+.3f}", f"{mn:+.3f}", f"<= {CRIT['C8_b5_mean']}", abs(mn), CRIT["C8_b5_mean"])
    o.add("C8 B5", f"{name}: 直線 → 等方 {len(zm)} 個の奥行きの rms %", f"{rm_:.3f}", f"{rn_:.3f}", f"<= 今の {k} 倍", rn_, k * rm_)


# ------------------------------------------------------------------ #253: the straight blur read as a plain one
CRIT253 = dict(
    A1_mul=0.20, A2_share=0.15, A3_mul=0.35, A4_med=0.55, A4_p90=0.60, A5_corner=0.80, A5_depth=0.90,
    B1_mul=0.95, B2_rot1=0.90, B2_rot5_add=3, B3_share=0.004, B4_add=15, B5_mul=0.80,
    K3_move=1.0, K4_share=0.005, G1_mul=1.1, G1_add=3, G1_iso_line=5,
    N1_per=16, N1_of=16200, N1_depth=0.5, N1_rot=1.0, N1_corner=0.15, N2_per=50, N2_of=20000,
    S1_N=2.0, S1_C7=1.2, S1_G=1.05,
    D2_over=5.0, D2_add=2, D2_iso_mul=0.5,
    T_t50=0.7, T_tn30=0.7, T_t80=0.3, T_t255=1.02, T_tsaddle=1.02, T_tstrong=0.2, T_tline=0.5, T_tline12=0.5, T_tline_m1=2.5)
TIME_NAMES_253 = tuple(n for n, *_ in TIME_CONDS)
TARGET = dict(margin=1.0, bgs=("0", "110"), lines=(4, 6, 8))       # "対象": the narrow dark surround with a short line


def r_names(margin=None, bgs=None, lines=None):
    """The names of the conditions of R with this margin, background and line length (None = any)."""
    return {c.name for c in conds_of("R") if (margin is None or c.margin == margin) and (bgs is None or c.bg in bgs) and (lines is None or c.line in lines)}


def sel(R, names):
    return [r for k, r in R.items() if k[0] in names]


def match_dets(a, b):
    """[(main det, the new det of the same id with the nearest corners or None)]. Dets are (fingerprint, kind, corners, ...)."""
    rest, out = list(b), []
    for x in a:
        cand = [y for y in rest if y[0][0] == x[0][0]]
        y = min(cand, key=lambda y: float(np.abs(x[2] - y[2]).max())) if cand else None
        if y is not None:
            rest.remove(y)
        out.append((x, y))
    return out


def kind_moves(Rm, Rn, sets=SETS):
    """How the reading of every detection went from main to new, over the sets: {(old kind, new kind): n}, plus the checks of
    K2 and K3 (bad iso -> iso, bad saddle -> saddle, saddle score-only changes, bad line fingerprints, the largest line move)
    and the (set, key) of the tags that went isotropic -> line."""
    n, bad_iso, bad_sad, sad_fp, bad_line_fp, worst = {}, 0, 0, 0, 0, 0.0
    iso_line = []
    for s in sets:
        for k, a in Rm[s].items():
            b = Rn[s][k]
            for x, y in match_dets(a["dets"], b["dets"]):
                kn = (x[1], "-" if y is None else y[1])
                n[kn] = n.get(kn, 0) + 1
                if y is None:
                    continue
                if kn == ("iso", "iso"):
                    bad_iso += not (x[0] == y[0] and np.array_equal(x[2], y[2]))
                elif kn == ("saddle", "saddle"):
                    bad_sad += not np.array_equal(x[2], y[2])
                    sad_fp += x[0] != y[0]
                elif kn == ("line", "line"):
                    bad_line_fp += x[0] != y[0]
                    worst = max(worst, float(np.abs(x[2] - y[2]).max()))
                elif kn == ("iso", "line"):
                    iso_line.append((s, k))
            ta, tb = a["tag"], b["tag"]
            if ta is not None and tb is not None and ta[0] == tb[0] and ta[0] in ("iso", "saddle"):
                if ta[0] == "iso":
                    bad_iso += ta != tb
                else:
                    bad_sad += ta != tb
    return dict(n=n, bad_iso=bad_iso, bad_sad=bad_sad, sad_fp=sad_fp, bad_line_fp=bad_line_fp, worst=worst, iso_line=iso_line)


def gained_dets(a, b):
    """The dets of b that no det of a was matched to by `match_dets` (a det of an id main did not read, or a second one of an id)."""
    used = {id(y) for _, y in match_dets(a, b) if y is not None}
    return [y for y in b if id(y) not in used]


def ham_balance(Rm, Rn, Dm=None, Dn=None, sets=SETS):
    """K6 (#263): the change of the hamming distance (the corrections) of the same detections, counted for a user who allows h = 0 or 1.
    The pairs (a det of main and the det of the same id of the new tree, by `match_dets`) over the sets and, with Dm and Dn, over the dark-edge scenes,
    and the detections the new tree gained whose id is the shown tag and that main did not read in the scene (a second det of an id main read does not count; one id counts once). lose(h) = main <= h and new > h; gain(h) = the pairs the other way round
    plus the gained detections with hamming <= h. Returns (pairs, gained, {h: (lose, gain)}, the first scenes that lose)."""
    pairs = gained = 0
    lose, gain, where = {0: 0, 1: 0}, {0: 0, 1: 0}, []
    groups = [(f"{s} {k}", a, Rn[s][k]) for s in sets for k, a in Rm[s].items()]
    if Dm is not None:
        groups += [(f"de {k}", a, Dn[k]) for k, a in Dm.items()]
    for name, a, b in groups:
        for x, y in match_dets(a["dets"], b["dets"]):
            if y is None:
                continue
            pairs += 1
            for h in (0, 1):
                if x[0][1] <= h < y[0][1]:
                    lose[h] += 1
                    where.append(f"{name} id {x[0][0]} hamming {x[0][1]} -> {y[0][1]} (h = {h})")
                elif y[0][1] <= h < x[0][1]:
                    gain[h] += 1
        ids_a = {x[0][0] for x in a["dets"]}
        new_hams = {}
        for y in gained_dets(a["dets"], b["dets"]):
            if y[0][0] == a["tid"] and y[0][0] not in ids_a:       # main がその場面で読んでいない、見せたタグだけ。同じ ID は 1 つと数える（hamming は大きいほう）
                new_hams[y[0][0]] = max(new_hams.get(y[0][0], 0), y[0][1])
        for hm in new_hams.values():
            gained += 1
            for h in (0, 1):
                gain[h] += hm <= h
    return pairs, gained, {h: (lose[h], gain[h]) for h in (0, 1)}, where[:10]


def _cnt(x, thr):
    return int((np.asarray(x) > thr).sum())


def judge253(Rm, Rn, seeds, tm=None, fpd=None, de=None):
    """The criteria of criteria.md of #253: A (the confusion is fewer), B (the real straight blur as a whole), K (what must stay),
    G, N, S, F, D and T. One sample over all the seeds. The margin is the room to the limit."""
    o = Out()
    c = CRIT253
    Rr_m, Rr_n = Rm["R"], Rn["R"]
    tgt = r_names(TARGET["margin"], TARGET["bgs"], TARGET["lines"])
    l46 = r_names(TARGET["margin"], TARGET["bgs"], (4, 6))
    l6 = r_names(TARGET["margin"], TARGET["bgs"], (6,))
    m1_110 = r_names(1.0, ("110",))

    def tags(R, names):
        return tg(sel(R, names))

    def col(R, names, j):
        return np.array([t[j] for t in tags(R, names)], float)
    # A
    im, i_n = sum(t[0] == "iso" for t in tags(Rr_m, tgt)), sum(t[0] == "iso" for t in tags(Rr_n, tgt))
    o.add("A1", "対象 (余白 1・背景 0/110・線 4/6/8 px) で等方と読んだ数", im, i_n, f"<= 今 x {c['A1_mul']}", i_n, c["A1_mul"] * im)
    tm6, tn6 = tags(Rr_m, l6), tags(Rr_n, l6)
    sm_, sn_ = sum(t[0] == "iso" for t in tm6) / max(len(tm6), 1), sum(t[0] == "iso" for t in tn6) / max(len(tn6), 1)
    o.add("A2", "線 6 px (余白 1・背景 0/110) で等方と読んだ割合", f"{sm_ * 100:.1f}% (読めた {len(tm6)})", f"{sn_ * 100:.1f}% (読めた {len(tn6)})",
          f"<= {c['A2_share'] * 100:g}%", sn_, c["A2_share"], len(tn6) >= MIN_N)
    for bg in TARGET["bgs"]:
        nm_ = r_names(1.0, (bg,), (6,))
        a_, b_ = tags(Rr_m, nm_), tags(Rr_n, nm_)
        o.add("A2", f"  (参考) 背景 {bg}", f"{sum(t[0] == 'iso' for t in a_) / max(len(a_), 1) * 100:.1f}%", f"{sum(t[0] == 'iso' for t in b_) / max(len(b_), 1) * 100:.1f}%", "参考", 0, 0, False)
    rm_, rn_ = col(Rr_m, l46, 2), col(Rr_n, l46, 2)
    a, b = _cnt(rm_, 1.0), _cnt(rn_, 1.0)
    o.add("A3", "線 4・6 px (対象) の回転 1° 超の数", a, b, f"<= 今 x {c['A3_mul']}", b, c["A3_mul"] * a)
    a, b = med(rm_), med(rn_)
    o.add("A4", "線 4・6 px の回転の中央値 (°)", f"{a:.3f}", f"{b:.3f}", f"<= 今 x {c['A4_med']}", b, c["A4_med"] * a)
    a, b = p90(rm_), p90(rn_)
    o.add("A4", "線 4・6 px の回転の 90% 点 (°)", f"{a:.3f}", f"{b:.3f}", f"<= 今 x {c['A4_p90']}", b, c["A4_p90"] * a)
    a, b = med(col(Rr_m, l46, 3)), med(col(Rr_n, l46, 3))
    o.add("A5", "線 4・6 px の四隅の誤差の中央値 (px)", f"{a:.3f}", f"{b:.3f}", f"<= 今 x {c['A5_corner']}", b, c["A5_corner"] * a)
    a, b = med(np.abs(col(Rr_m, l46, 1))), med(np.abs(col(Rr_n, l46, 1)))
    o.add("A5", "線 4・6 px の |奥行き| 誤差の中央値 (%)", f"{a:.3f}", f"{b:.3f}", f"<= 今 x {c['A5_depth']}", b, c["A5_depth"] * a)
    a, b = _cnt(col(Rr_m, tgt, 3), 0.5), _cnt(col(Rr_n, tgt, 3), 0.5)
    o.add("A6", "対象の四隅 0.5 px 超の数", a, b, "<= 今", b, a)
    a, b = _cnt(np.abs(col(Rr_m, tgt, 1)), 1.0), _cnt(np.abs(col(Rr_n, tgt, 1)), 1.0)
    o.add("A6", "対象の |奥行き| 1% 超の数", a, b, "<= 今", b, a)
    # B
    allr = {c_.name for c_ in conds_of("R")}
    for j, what, thr in ((3, "四隅 0.5 px 超", 0.5), (1, "|奥行き| 1% 超", 1.0)):
        a, b = _cnt(np.abs(col(Rr_m, allr, j)), thr), _cnt(np.abs(col(Rr_n, allr, j)), thr)
        o.add("B1", f"R: {what}の数", a, b, f"<= 今 x {c['B1_mul']}", b, c["B1_mul"] * a)
    rm_, rn_ = col(Rr_m, allr, 2), col(Rr_n, allr, 2)
    a, b = _cnt(rm_, 1.0), _cnt(rn_, 1.0)
    o.add("B2", "R: 回転 1° 超の数", a, b, f"<= 今 x {c['B2_rot1']}", b, c["B2_rot1"] * a)
    a, b = _cnt(rm_, 5.0), _cnt(rn_, 5.0)
    o.add("B2", "R: 回転 5° 超の数", a, b, f"<= 今 + {c['B2_rot5_add']}", b, a + c["B2_rot5_add"])
    ks = both(Rr_m, Rr_n)
    for what, fn_ in (("四隅が 0.1 px 超", lambda m, n: n[3] - m[3] > 0.1), ("|奥行き| が 0.5% 超", lambda m, n: abs(n[1]) - abs(m[1]) > 0.5),
                      ("回転が 1° 超", lambda m, n: n[2] - m[2] > 1.0)):
        w = sum(fn_(Rr_m[k]["tag"], Rr_n[k]["tag"]) for k in ks)
        o.add("B3", f"R: 同じ検出 {len(ks)} 個で{what}悪くなった数", "-", w, f"<= {c['B3_share'] * 100:g}% = {c['B3_share'] * len(ks):.1f}", w, c["B3_share"] * len(ks))
    a, b = _cnt(col(Rr_m, m1_110, 3), 0.5), _cnt(col(Rr_n, m1_110, 3), 0.5)
    o.add("B4", "余白 1・背景 110: 四隅 0.5 px 超の数", a, b, f"<= 今 + {c['B4_add']}", b, a + c["B4_add"])
    a, b = _cnt(np.abs(col(Rr_m, m1_110, 1)), 1.0), _cnt(np.abs(col(Rr_n, m1_110, 1)), 1.0)
    o.add("B4", "余白 1・背景 110: |奥行き| 1% 超の数", a, b, f"<= 今 + {c['B4_add']}", b, a + c["B4_add"])
    a, b = med(col(Rr_m, m1_110, 3)), med(col(Rr_n, m1_110, 3))
    o.add("B5", "余白 1・背景 110: 四隅の誤差の中央値 (px)", f"{a:.3f}", f"{b:.3f}", f"<= 今 x {c['B5_mul']}", b, c["B5_mul"] * a)
    a, b = med(np.abs(col(Rr_m, m1_110, 1))), med(np.abs(col(Rr_n, m1_110, 1)))
    o.add("B5", "余白 1・背景 110: |奥行き| 誤差の中央値 (%)", f"{a:.3f}", f"{b:.3f}", f"<= 今 x {c['B5_mul']}", b, c["B5_mul"] * a)
    # K
    for s in SETS:
        lost = sum(Rm[s][k]["tag"] is not None and Rn[s][k]["tag"] is None for k in Rm[s])
        gained = sum(Rm[s][k]["tag"] is None and Rn[s][k]["tag"] is not None for k in Rm[s])
        o.add("K1", f"{s}: 今読めて読めなくなった数 (増えた {gained})", "-", lost, "= 0", lost, 0)
        wm, wn = sum(r["wrong"] for r in Rm[s].values()), sum(r["wrong"] for r in Rn[s].values())
        o.add("K1", f"{s}: 別の ID の検出", wm, wn, "= 0", wn, 0)
    km = kind_moves(Rm, Rn)
    n = km["n"]
    o.add("K2", f"等方 → 等方 {n.get(('iso', 'iso'), 0)} 個のうち、指紋・四隅・誤差が違う数", "-", km["bad_iso"], "= 0", km["bad_iso"], 0)
    o.add("K2", f"サドル点 → サドル点 {n.get(('saddle', 'saddle'), 0)} 個のうち、四隅・誤差が違う数", "-", km["bad_sad"], "= 0", km["bad_sad"], 0)
    o.add("K2", "  (参考) サドル点で指紋 (score など) だけ変わった数", "-", km["sad_fp"], "報告だけ", 0, 0, False)
    o.add("K3", f"直線 → 直線 {n.get(('line', 'line'), 0)} 個のうち、指紋が違う数", "-", km["bad_line_fp"], "= 0", km["bad_line_fp"], 0)
    o.add("K3", "直線 → 直線の四隅の動きの最大 (px)", "-", f"{km['worst']:.3f}", f"<= {c['K3_move']}", km["worst"], c["K3_move"])
    line_r = sum(1 for k, a in Rr_m.items() for x in a["dets"] if x[1] == "line")
    turned_r = 0
    for k, a in Rr_m.items():
        for x, y in match_dets(a["dets"], Rr_n[k]["dets"]):
            turned_r += x[1] == "line" and y is not None and y[1] != "line"
    o.add("K4", f"R: 今が直線と読んだ {line_r} 個が直線でなくなった数", "-", turned_r, f"<= {c['K4_share'] * 100:g}% = {c['K4_share'] * line_r:.1f}", turned_r, c["K4_share"] * line_r)
    # K5 (#263): an isotropic or straight reading must not become a saddle point (the same definition as XB1 of eval_pose_cov.py)
    dense = sum(v for (x_, y_), v in n.items() if x_ in ("iso", "line") and y_ != "-")
    to_saddle = n.get(("iso", "saddle"), 0) + n.get(("line", "saddle"), 0)
    o.add("K5", f"等方・直線と読んでいた検出 {dense} 個（新でも読めた組）のうち、新でサドル点に変わった数。組が 0 個は不合格", "-", to_saddle, "= 0", to_saddle if dense else max(to_saddle, 1), 0)
    pairs_h, gained_h, bal, where_h = ham_balance(Rm, Rn, *(de if de is not None else (None, None)))
    o.add("K6", f"hamming（訂正の数）の変化。突き合わせた組 {pairs_h}{'（暗い縁を含む）' if de is not None else ''}と、増えた検出のうち見せたタグ {gained_h} 個。"
          f"h = 0・1 のそれぞれで、失う（今が h 以下で新が h 超）が得る（今が h 超で新が h 以下の組 + 増えた検出で h 以下）以下。組が 0 個は不合格",
          "-", f"h0 失う {bal[0][0]} 得る {bal[0][1]}、h1 失う {bal[1][0]} 得る {bal[1][1]}", "失う <= 得る（h = 0・1）",
          max(bal[0][0] - bal[0][1], bal[1][0] - bal[1][1]) if pairs_h else 1, 0)
    for w in where_h:
        o.add("K6", f"  (参考) 失う: {w}", "-", "-", "報告だけ", 0, 0, False)
    o.add("K", "  (参考) 読みの移り変わり (今 → 新: 個数)", "-", ", ".join(f"{a}→{b} {v}" for (a, b), v in sorted(n.items())), "報告だけ", 0, 0, False)
    # G
    Gm, Gn = Rm["G"], Rn["G"]
    lm, ln = sum(t[0] == "line" for t in tg(list(Gm.values()))), sum(t[0] == "line" for t in tg(list(Gn.values())))
    o.add("G1", "G: ただのぼけを直線と読んだ数", lm, ln, f"<= 今 x {c['G1_mul']} + {c['G1_add']}", ln, c["G1_mul"] * lm + c["G1_add"])
    g_il = sum(1 for s, k in km["iso_line"] if s == "G")
    o.add("G1", "G: 等方 → 直線に変わった数", "-", g_il, f"<= {c['G1_iso_line']}", g_il, c["G1_iso_line"])
    # N
    Nm, Nn = Rm["N"], Rn["N"]
    nl = [k for k, r in Nn.items() if r["tag"] is not None and r["tag"][0] == "line"]
    lim = c["N1_per"] * len(Nn) / c["N1_of"]
    o.add("N1", f"N ({len(Nn)} 枚): 普通のタグを直線と読んだ数", sum(r["tag"] is not None and r["tag"][0] == "line" for r in Nm.values()), len(nl),
          f"<= {c['N1_per']} / {c['N1_of']} 枚 = {lim:.1f}", len(nl), lim)
    pairs = [(Nm[k]["tag"], Nn[k]["tag"]) for k in nl if Nm[k]["tag"] is not None and Nm[k]["tag"][0] != "line"]
    for what, key, fn_ in (("奥行き", "N1_depth", lambda m, n: abs(n[1]) - abs(m[1])), ("回転", "N1_rot", lambda m, n: n[2] - m[2]), ("四隅", "N1_corner", lambda m, n: n[3] - m[3])):
        w = sum(fn_(m, n) > c[key] for m, n in pairs)
        o.add("N1", f"N: 直線と読んだ {len(pairs)} 個で{what}が {c[key]:g} 超悪くなった数", "-", w, "= 0", w, 0)
    C7m, C7n = Rm["C7"], Rn["C7"]
    cl = sum(r["tag"] is not None and r["tag"][0] == "line" for r in C7n.values())
    lim = c["N2_per"] * len(C7n) / c["N2_of"]
    o.add("N2", f"C7 ({len(C7n)} 枚): 小さいタグを直線と読んだ数", sum(r["tag"] is not None and r["tag"][0] == "line" for r in C7m.values()), cl,
          f"<= {c['N2_per']} / {c['N2_of']} 枚 = {lim:.1f}", cl, lim)
    judge_c7(o, Rm, Rn, "N2")
    # S
    for s, key in (("N", "S1_N"), ("C7", "S1_C7"), ("G", "S1_G")):
        a, b = sum(r["calls"][0] for r in Rm[s].values()), sum(r["calls"][0] for r in Rn[s].values())
        o.add("S1", f"{s}: 直線の探索 (門の 1 回目) の回数", a, f"{b} ({b / max(a, 1):.2f} 倍)", f"<= 今 x {c[key]}", b, c[key] * a)
    if fpd is not None:
        judge_fp(o, *fpd, cid="F1")
    if de is not None:
        judge_c8_253(o, *de)
    if tm is not None:
        for name in TIME_NAMES_253:
            a, b = tm["main"][name], tm["new"][name]
            v = c["T_" + name]
            if name in ("t255", "tsaddle"):
                o.add("T", f"{name} (ms、パスごとの中央値の中央値)", f"{a:.3f}", f"{b:.3f}", f"<= 今 x {v}", b, a * v)
            else:
                o.add("T", f"{name} (ms、パスごとの中央値の中央値)", f"{a:.3f}", f"{b:.3f}", f"<= 今 + {v} ms", b, a + v)
    return o


def judge_c8_253(o, Dm, Dn):
    """D: #246 stays. B1 to B4, B10, B11 are `eval_dark_edge.judge(line_moves=True)` against main. B5 and B6 here: what main
    read as isotropic or by saddles is exactly the same when the new tree reads the same kind (the ones that turned into a line are
    counted and their errors reported). B9 (D2): the real straight blur: the rotation median is not worse, over 5 degrees at most
    2 more, and the isotropic reads at most half of main's."""
    try:
        rows, _, _ = ev.judge(Dm, Dn, line_moves=True)
    except ev.DataError as e:
        raise DataError(f"D: {e}") from e
    for r in rows:
        if r[0] not in ("B5", "B6", "B9"):
            o.add_ev(("D1 " + r[0],) + tuple(r[1:]))
    n_same = bad = to_line = to_other = to_saddle = wrong_m = wrong_n = 0
    err = ([], [], [], [])                                   # corner error and depth of the tags that turned iso -> line: main, new
    for c in ev.CONDS:
        if "B5" not in c.groups and "B6" not in c.groups:
            continue
        for k in sorted(k for k in Dm if k[0] == c.name):
            a, b = Dm[k], Dn[k]
            wrong_m += sum(x[0][0] != a["tid"] for x in a["dets"])
            wrong_n += sum(x[0][0] != a["tid"] for x in b["dets"])
            for x, y in match_dets(a["dets"], b["dets"]):
                if y is not None and x[1] in ("iso", "line") and y[1] == "saddle":
                    to_saddle += 1
                if x[1] not in ("iso", "saddle") or y is None:
                    continue
                if y[1] == x[1]:
                    n_same += 1
                    bad += not same_det(x, y)
                elif y[1] == "line" and x[1] == "iso":
                    to_line += 1
                else:
                    to_other += 1
            ta, tb = a["tag"], b["tag"]
            if ta is not None and tb is not None and ta[0] == tb[0] and ta[0] in ("iso", "saddle"):
                bad += ta != tb
            elif ta is not None and tb is not None and ta[0] == "iso" and tb[0] == "line":
                err[0].append(ta[3]), err[1].append(tb[3]), err[2].append(ta[1]), err[3].append(tb[1])
    o.add("D1 B5", f"main が等方・サドル点と読み新も同じ種類の検出 {n_same} 個のうち、指紋・四隅・誤差が違う数", "-", bad, "= 0", bad, 0)
    o.add("D1 B5", "別の ID の検出", wrong_m, wrong_n, "= 0", wrong_n, 0)
    o.add("D1 B5", "main が等方・直線と読み新がサドル点に変わった検出の数", "-", to_saddle, "= 0", to_saddle, 0)
    o.add("D1 B5", f"等方 → 直線に変わった検出 {to_line} 個 (等方・サドル点が別の種類になった {to_other} 個)", "-", "-", "報告だけ", 0, 0, False)
    if err[0]:
        z0, z1 = np.abs(err[2]), np.abs(err[3])
        o.add("D1 B5", f"等方 → 直線 {len(err[0])} 個の四隅の誤差の中央値 px と |奥行き| の中央値 %", f"{np.median(err[0]):.3f} px, {np.median(z0):.3f}%",
              f"{np.median(err[1]):.3f} px, {np.median(z1):.3f}%", "報告だけ", 0, 0, False)
    pools = {c.name for c in ev.CONDS if "B9" in c.groups}
    tm_ = [Dm[k]["tag"] for k in Dm if k[0] in pools and Dm[k]["tag"] is not None]
    tn_ = [Dn[k]["tag"] for k in Dn if k[0] in pools and Dn[k]["tag"] is not None]
    if not tm_ or not tn_:
        raise DataError("D2: no tags of the conditions of B9")
    rm_, rn_ = np.array([t[2] for t in tm_]), np.array([t[2] for t in tn_])
    a, b = float(np.median(rm_)), float(np.median(rn_))
    o.add("D2", f"B9 (本物の直線のブレ): 回転の中央値 (°) (読めた {len(tm_)} → {len(tn_)})", f"{a:.3f}", f"{b:.3f}", "<= 今", b, a)
    a, b = _cnt(rm_, CRIT253["D2_over"]), _cnt(rn_, CRIT253["D2_over"])
    o.add("D2", f"B9: 回転 {CRIT253['D2_over']:g}° 超の数", a, b, f"<= 今 + {CRIT253['D2_add']}", b, a + CRIT253["D2_add"])
    a, b = sum(t[0] == "iso" for t in tm_), sum(t[0] == "iso" for t in tn_)
    o.add("D2", "B9: 等方と読んだ数", a, b, f"<= 今 x {CRIT253['D2_iso_mul']}", b, CRIT253["D2_iso_mul"] * a, a >= MIN_N)


def load_de(out, label, seeds):
    rows, stamps = {}, set()
    for seed in seeds:
        fs = sorted(Path(out).glob(f"blurkind_de_{label}_{seed}_p*of*.pkl"))
        if not fs:
            raise DataError(f"missing blurkind_de_{label}_{seed}_p*of*.pkl")
        for f in fs:
            d = pickle.load(open(f, "rb"))
            if d.get("label") != label or d.get("seed") != seed:
                raise DataError(f"{f.name} is not a {label} file of seed {seed}")
            stamps.add((d["src"], d["hash"], d["fixed"]))
            for r in d["rows"]:
                k = (r["cond"], r["seed"], r["i"])
                if k in rows or r["seed"] != seed or r["cond"] not in ev.BY_NAME:
                    raise DataError(f"{f.name}: scene {k} twice, of another seed or of an unknown condition")
                rows[k] = r
    return rows, stamps


def load_de_pair(out, seeds):
    Dm, sm = load_de(out, "main", seeds)
    Dn, sn = load_de(out, "new", seeds)
    check_stamps({"main": sm, "new": sn})
    if set(Dm) != set(Dn):
        raise DataError(f"C8: main and new do not have the same scenes (only main {len(set(Dm) - set(Dn))}, only new {len(set(Dn) - set(Dm))})")
    for k, a in Dm.items():
        if a["h"] != Dn[k]["h"] or a["tid"] != Dn[k]["tid"]:
            raise DataError(f"C8: scene {k} is not the same image in main and new")
    for seed in seeds:
        for c in ev.CONDS:
            got = {i for (n, sd, i) in Dm if n == c.name and sd == seed}
            if got != set(range(c.n)):
                raise DataError(f"C8: the scenes of {c.name} for seed {seed} are not 0..{c.n - 1} ({len(got)} found)")
    return Dm, Dn


def load_fp(out, seeds):
    res, stamps = {}, {}
    for lab in ("main", "new"):
        rows, st_ = [], set()
        for seed in seeds:
            fs = sorted(Path(out).glob(f"blurkind_fp_{lab}_{seed}_p*of*.pkl"))
            if not fs:
                raise DataError(f"missing blurkind_fp_{lab}_{seed}_p*of*.pkl")
            got = {}
            for f in fs:
                d = pickle.load(open(f, "rb"))
                if d["label"] != lab or d["seed"] != seed or d["n"] != FP_N or d["mirror_n"] != MIRROR_N:
                    raise DataError(f"{f.name}: wrong label, seed or image count ({d['n']} + {d['mirror_n']} != {FP_N} + {MIRROR_N})")
                st_.add((d["src"], d["hash"], d["fixed"]))
                for j, kind, dets in d["rows"]:
                    if j in got:
                        raise DataError(f"{f.name}: false-positive image {j} twice")
                    got[j] = (kind, dets)
            if set(got) != set(range(FP_N + MIRROR_N)):
                raise DataError(f"blurkind_fp_{lab}_{seed}: images are missing ({len(got)} of {FP_N + MIRROR_N})")
            rows += [got[j] for j in sorted(got)]
        res[lab], stamps[lab] = rows, st_
    check_stamps(stamps)
    return res["main"], res["new"]


def load_time(out, names=None):
    names = TIME_NAMES_248 if names is None else names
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
        res[lab] = {name: float(np.median([float(np.median(p[2][name])) for p in ps])) for name in names}
    return res


def sum_cmd(args):
    check_seeds(args.seeds, args.final)
    Rm, Rn = load_pair(args.out, args.seeds)
    fpd = None if args.skip_fp else load_fp(args.out, args.seeds)
    tm = None if args.skip_time else load_time(args.out, TIME_NAMES_253 if ISSUE in (253, 262) else None)
    de = None if args.skip_de else load_de_pair(args.out, args.seeds)
    o = (judge253 if ISSUE in (253, 262) else judge)(Rm, Rn, args.seeds, tm, fpd, de)
    print(f"seeds {list(args.seeds)}")
    print("項目 | 内容 | 今 | 新 | 基準 | 合否 | 余白 (基準 - 値)")
    for cid, what, old, new, rule, ok, mg in o.rows:
        print(f"{cid} | {what} | {old} | {new} | {rule} | {'合格' if ok else '外れ'} | {'-' if mg is None else format(mg, '+.3f')}")
    bad = [r for r in o.rows if not r[5]]
    print(f"\n{len(o.rows)} 項目、外れ {len(bad)}")
    return 1 if bad else 0


# ------------------------------------------------------------------ final: the whole check, from this script alone
GEN_PARTS, FP_PARTS, DE_PARTS, TIME_PASSES = 4, 2, 2, 3


def wait_lock(lock):
    while lock and Path(lock).exists():
        time.sleep(20)


def other_python():
    """Lines of `ps` for python processes that are not this process or one of its parents (other people's compute, a test run, ...).
    ssh, rtk and the shell snapshot of the harness are not compute."""
    out = subprocess.run(["ps", "-axo", "pid=,ppid=,command="], capture_output=True, text=True).stdout
    rows = {}
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
            rows[int(parts[0])] = (int(parts[1]), parts[2])
    mine, pid = set(), os.getpid()
    while pid in rows and pid not in mine:
        mine.add(pid)
        pid = rows[pid][0]
    mine.add(pid)
    return [c for p, (_, c) in rows.items() if p not in mine and "python" in c.lower()
            and not any(w in c for w in ("ssh", "rtk", "shell-snapshots")) and "ps -axo" not in c]


def wait_alone(quiet=6, every=10):
    """Wait until no other python process has been running for `quiet` checks in a row (the time passes must run alone)."""
    n, told = 0, False
    while n < quiet:
        others = other_python()
        n = 0 if others else n + 1
        if others and not told:
            print(f"waiting for {len(others)} other python process(es) before the time passes", flush=True)
            told = True
        time.sleep(every)


def run_tasks(tasks, jobs, lock):
    """tasks: [(name, src, argv)]. At most `jobs` at a time, each one process (one thread). The first failure stops the rest."""
    here = Path(__file__).resolve()
    pending, running, failed = list(tasks), [], None
    while (pending or running) and not failed:
        while pending and len(running) < jobs:
            wait_lock(lock)
            name, src, argv = pending.pop(0)
            env = dict(os.environ, PYTHONPATH=f"{src}{os.pathsep}{here.parent}")
            running.append((name, subprocess.Popen([sys.executable, str(here), *argv], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)))
        time.sleep(1)
        for t in list(running):
            if t[1].poll() is not None:
                running.remove(t)
                text = t[1].stdout.read().strip()
                print(f"[{t[1].returncode}] {t[0]}: {text.splitlines()[-1] if text else ''}", flush=True)
                if t[1].returncode:
                    failed = (t[0], text)
    for _, pr in running:
        pr.terminate()
    if failed:
        raise DataError(f"{failed[0]} failed:\n{failed[1]}")


def final_cmd(args):
    """tree check, gen / fp / de for both trees in parallel (about a minute each), the time passes alone, then sum."""
    want = 5 if ISSUE in (253, 262) else 3
    if len(args.seeds) != want:
        raise DataError(f"--seeds needs {want} seeds")
    if args.rehearsal:
        if any(s not in TUNING_SEEDS for s in args.seeds):
            raise DataError("--rehearsal takes tuning seeds only")
    elif any(s in TUNING_SEEDS for s in args.seeds):
        raise DataError("a final check takes seeds that were never used (tuning seeds only with --rehearsal)")
    check_seeds(args.seeds, not args.rehearsal)
    srcs = {"main": Path(args.main_src).resolve(), "new": Path(args.new_src).resolve()}
    if srcs["main"] == srcs["new"]:
        raise DataError("--main-src and --new-src are the same folder")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("blurkind_*.pkl")):
        raise DataError(f"{out} has results of an earlier run: use an empty folder")
    fin = [] if args.rehearsal else ["--final"]
    iss = ["--issue", str(ISSUE)]
    for lab, src in srcs.items():
        run_tasks([(f"tree {lab}", src, ["tree", "--label", lab, "--out", str(out), *iss])], 1, None)
    seeds = [str(s) for s in args.seeds]
    tasks = []
    for seed in seeds:
        for lab, src in srcs.items():
            common = ["--label", lab, "--seeds", seed, "--out", str(out), *fin, *iss]
            tasks += [(f"gen {lab} {seed} {k}/{GEN_PARTS}", src, ["gen", *common, "--part", f"{k}/{GEN_PARTS}"]) for k in range(GEN_PARTS)]
            tasks += [(f"fp {lab} {seed} {k}/{FP_PARTS}", src, ["fp", *common, "--part", f"{k}/{FP_PARTS}"]) for k in range(FP_PARTS)]
            tasks += [(f"de {lab} {seed} {k}/{DE_PARTS}", src, ["de", *common, "--part", f"{k}/{DE_PARTS}"]) for k in range(DE_PARTS)]
    run_tasks(tasks, args.jobs, args.lock)
    # the time passes: alone, main, new, main, new ... (the lock keeps other jobs of ours away while they run)
    if args.wait_alone:
        wait_alone()
    mine = args.lock and not Path(args.lock).exists()
    if mine:
        Path(args.lock).write_text("eval_blur_kind final: timing\n")
    try:
        for pid in range(TIME_PASSES):
            for lab, src in srcs.items():
                run_tasks([(f"time {lab} pass {pid}", src, ["time", "--label", lab, "--pass-id", str(pid), "--out", str(out), *fin, *iss, "--seeds", seeds[0]])], 1, None)
    finally:
        if mine:
            Path(args.lock).unlink()
    return sum_cmd(argparse.Namespace(out=str(out), issue=ISSUE, seeds=args.seeds, final=not args.rehearsal, skip_fp=False, skip_time=False, skip_de=False))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("gen", "fp", "de", "time", "sum", "tree", "final"):
        p = sub.add_parser(name)
        p.add_argument("--out", required=True)
        p.add_argument("--seeds", type=int, nargs="+", default=[])
        p.add_argument("--final", action="store_true")
        p.add_argument("--issue", type=int, choices=(248, 253, 262), default=248, help="何の直しを判定するか。253 は直線のブレを等方と読む取り違え (criteria.md の A・B・K・G・N・S・F・D・T)")
        if name not in ("sum", "final"):
            p.add_argument("--label", required=True, choices=("main", "new"))
        if name == "gen":
            p.add_argument("--sets", nargs="+", choices=SETS, default=list(SETS))
        if name in ("gen", "fp", "de"):
            p.add_argument("--part", default="0/1")
        if name == "fp":
            p.add_argument("--n", type=int, default=FP_N)
            p.add_argument("--mirror-n", type=int, default=MIRROR_N)
        if name == "time":
            p.add_argument("--pass-id", type=int, required=True)
        if name == "sum":
            p.add_argument("--skip-fp", action="store_true")
            p.add_argument("--skip-time", action="store_true")
            p.add_argument("--skip-de", action="store_true")
        if name == "final":
            p.add_argument("--main-src", required=True, help="the src folder of main (the tree before the fix)")
            p.add_argument("--new-src", required=True, help="the src folder with the fix")
            p.add_argument("--rehearsal", action="store_true", help="tuning seeds, for trying the procedure")
            p.add_argument("--jobs", type=int, default=3)
            p.add_argument("--lock", help="a file: nothing is started while it exists; the time passes make it while they run")
            p.add_argument("--wait-alone", action="store_true", help="before the time passes, wait until no other python process is running (they need the machine to themselves)")
    args = ap.parse_args(argv)
    global ISSUE
    ISSUE = args.issue
    try:
        if args.cmd == "sum":
            return sum_cmd(args)
        if args.cmd == "final":
            return final_cmd(args)
        label_ok = stamp()["fixed"] == (args.label == "new")        # #253: main has `_gate_line` too, `MOTION_FROM_DARK` tells
        if not label_ok:
            raise DataError(f"--label {args.label} does not match the tree on PYTHONPATH ({st.__file__}): main has no `_gate_line` slot (--issue 253: no `MOTION_FROM_DARK`), new has it")
        if args.cmd == "tree":
            print(args.label, stamp()["src"])
            return 0
        dict(gen=gen, fp=fake_pass, de=de_gen, time=time_pass)[args.cmd](args)
        return 0
    except DataError as e:
        print("DataError:", e, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
