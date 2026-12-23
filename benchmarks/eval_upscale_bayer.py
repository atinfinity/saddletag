"""拡大された低解像度画像とベイヤー補間を通した静止画での評価、静止画の節 (#186)。

撮る解像度を 640x360 に固定し、そこから z 倍に拡大する（出力は 960x540 / 1280x720 / 1920x1080 / 2560x1440）。
順序は 描画（eval_defocus.render、基本ぼけ 0.7 px は撮る画素で） → ノイズ → ベイヤー補間 → 拡大 → 最後に 1 回だけ 8 bit に丸める。
基準は「拡大する前の 640x360 の画像そのもの」（同じ画素、同じノイズ。違いは補間だけ）。
無彩色の場面なので、モザイクは「ノイズを足したグレー画像」をそのまま使う（白バランスが合っていれば各画素はグレーの値）。
色つきの背景・白バランスのずれ・色ごとのノイズの差は範囲外。入力は 256 倍した uint16（8 bit の丸めを増やさない）。配列の位相 4 通りは画像番号 % 4。
座標: cv2.resize は画素の中心を合わせる。出力 = z * (元 + 0.5) - 0.5。四隅と中心はこの式で移す（nearest は整数倍だけ。z = 1.5 は +0.25 px ずれる）。
四隅のずれは撮る画素の単位（出力のずれ / z）で残す。L2・L3 のしきい値の一辺も拡大前の s。AprilTag の april_off は出力の画素でそのまま引く。姿勢は測らない。

条件の表（N = 100 枚/セル）: 拡大前の一辺 s = 10 / 12 / 16 / 24 / 32 / 48 px × 傾き 0 / 45 / 60° × ノイズ σ 2 / 8 = 36 セル。
処理 16: none、bayer-bil、bayer-ea、x1.5 linear / cubic、x2 nearest / linear / cubic、x3 linear / cubic、
         bil + x2 linear、bil + x2 cubic、ea + x2 cubic、bil + x3 cubic、参考値 x4 nearest / x4 cubic。
タグなし: 300 枚 x σ 2 / 8 x 全処理（W4）。N = 100 は本測定の前に決めた値（試しで時間を外挿してから確定）。

判定の規則（本測定の前に固定。#180 の L1〜L3、W1〜W4 と同じ。W5 は使わない）。セル = 拡大前の一辺 x 傾き x σ。基準 = 処理 none の同じ画像。
基準の検出率が 80% 未満のセルは判定しない。対象は現実の範囲（x4 以外）だけ。参考値（x4）は数字だけ。
  L1 検出率が基準より 10 ポイント以上低い。
  L2 共通集合（基準でも処理後でも正解）が 50 枚以上で、四隅のずれの中央値が基準より max(0.5 px, 0.01 s) 以上大きい。
  L3 共通集合のうち、基準では大外れでなく処理後に大外れ（5 px 超、または 0.05 s 超）になった画像が 2% 以上。
  W1 L1 に当たり、検出率が ArUco と AprilTag の良いほうより 10 ポイント以上低い。
  W2 L2 または L3 に当たり、共通集合 50 枚以上の ArUco と AprilTag のうち良いほうより、ずれの中央値（L3 は割合）が悪い。
  W3 基準にはなかった別 ID が、SaddleTag で 1 枚でも出る。
  W4 タグなしの画像で、基準では検出がなく処理後に検出がある画像が 2 枚以上（1 枚なら「限界」）。
  H1（仮説の確認。弱点ではない）「拡大前の大きさで説明できる」= 現実の範囲のすべての（セル x 拡大）で、SaddleTag の検出率の差
     |拡大後 - 基準| が 10 ポイント未満。基準 80% 未満のセルも含めて数える。外れたセルは一覧にする。拡大のない処理（bayer-bil、bayer-ea）は含めない。
  H2 「見かけの大きさでは説明できない」= 等倍の一辺 s*z のセル（処理 none）の検出率 - 拡大後（s、z、補間、傾き、σ）が 10 ポイント以上の組の数
     （s*z が表にある組: 12x2、16x1.5、16x2、16x3、24x2、32x1.5。ベイヤーなしの拡大だけ）。
  G1 （所見）拡大後 - 基準 が +10 ポイント以上なら「拡大すると読める」と書く。issue は作らず、ユーザーに報告する。
10 ポイント、50 枚、2%、0.5 px は設計者の判断で決めた値（実機の要求からではない）。
AprilTag は quad_decimate=2.0 なので、拡大すると縮小が打ち消されて検出率が上がる（大半はこれで説明できるが全部ではない）。
SaddleTag は auto_work_size で長辺 1280 以上の画像だけを整数で割って縮める（640→640、960→960、1280→640、1920→960、2560→853）。

  uv run --group bench python benchmarks/eval_upscale_bayer.py run   --out OUT.jsonl [--n 100] [--nfree 300] [--workers 3] [--budget 55] [--root DIR]
  uv run --group bench python benchmarks/eval_upscale_bayer.py table OUT.jsonl [--rep REP.jsonl] [--write]
  uv run --group bench python benchmarks/eval_upscale_bayer.py figure OUT.jsonl --out DIR

`run` は何度でも再開できる（OUT.jsonl に終わった塊を足していく。1 塊 = 1 セルの chunk 枚）。
追試: `--seed-base 4321 --cells 16,0,2 24,45,8`（場面の seed を替えて同じセルだけ）。
OUT.jsonl の 1 行 = 1 塊。画像ごとに、処理 x 手法の [ok, wrong, far, 四隅の最大のずれ（撮る画素）] を残す。
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_camera_still as ec  # noqa: E402
import eval_defocus as ed  # noqa: E402

RESULTS = HERE / "results"
METHODS = ed.METHODS
W0, H0 = 640, 360                          # 撮る解像度
ISSUE = 186
N_DEFAULT, NFREE_DEFAULT, CHUNK = 100, 300, 50
SEED_BASE = 1234                           # 場面の seed（追試は 4321）
NOISE_SEED = ec.NOISE_SEED

# ---- 条件の表（数字は推測）
SIZES = (10, 12, 16, 24, 32, 48)           # 拡大前の一辺 [px]
TILTS = (0, 45, 60)
SIGMAS = (2.0, 8.0)
INTERP = dict(nearest=cv2.INTER_NEAREST, linear=cv2.INTER_LINEAR, cubic=cv2.INTER_CUBIC)
BIL = [cv2.COLOR_BayerBG2BGR, cv2.COLOR_BayerGB2BGR, cv2.COLOR_BayerRG2BGR, cv2.COLOR_BayerGR2BGR]
EA = [cv2.COLOR_BayerBG2BGR_EA, cv2.COLOR_BayerGB2BGR_EA, cv2.COLOR_BayerRG2BGR_EA, cv2.COLOR_BayerGR2BGR_EA]
DEMOSAIC = dict(bil=BIL, ea=EA)

# 処理の表。段は ("bayer", "bil" / "ea") / ("up", z, 補間)。順序は ベイヤー → 拡大。
PROCS = [
    ("none", []),
    ("bayer-bil", [("bayer", "bil")]), ("bayer-ea", [("bayer", "ea")]),
    ("x1.5 linear", [("up", 1.5, "linear")]), ("x1.5 cubic", [("up", 1.5, "cubic")]),
    ("x2 nearest", [("up", 2, "nearest")]), ("x2 linear", [("up", 2, "linear")]), ("x2 cubic", [("up", 2, "cubic")]),
    ("x3 linear", [("up", 3, "linear")]), ("x3 cubic", [("up", 3, "cubic")]),
    ("bil+x2 linear", [("bayer", "bil"), ("up", 2, "linear")]), ("bil+x2 cubic", [("bayer", "bil"), ("up", 2, "cubic")]),
    ("ea+x2 cubic", [("bayer", "ea"), ("up", 2, "cubic")]), ("bil+x3 cubic", [("bayer", "bil"), ("up", 3, "cubic")]),
    ("x4 nearest", [("up", 4, "nearest")]), ("x4 cubic", [("up", 4, "cubic")]),
]
PROC = dict(PROCS)
PROC_NAMES = [p[0] for p in PROCS]
REF_PROCS = ("x4 nearest", "x4 cubic")     # 参考値。判定の対象にしない
JUDGED = [p for p in PROC_NAMES if p != "none" and p not in REF_PROCS]


def zoom_of(steps):
    z = 1.0
    for s in steps:
        if s[0] == "up":
            z = s[1]
    return z


def has_up(steps):
    return any(s[0] == "up" for s in steps)


# ---------------------------------------------------------------- 処理
def up(img, z, interp):
    """cv2.resize の z 倍。nearest は整数倍だけ（z = 1.5 は +0.25 px ずれる）。"""
    assert interp != "nearest" or float(z).is_integer(), "nearest is only for integer zoom"
    h, w = img.shape[:2]
    return cv2.resize(img, (int(round(w * z)), int(round(h * z))), interpolation=INTERP[interp])


def bayer(img, kind, phase):
    """float32 のグレー画像（0..255）をモザイクとみなして補間し、グレーに戻す。256 倍した uint16 で処理する（8 bit の丸めを増やさない）。"""
    m = np.clip(np.rint(img * 256), 0, 65535).astype(np.uint16)
    rgb = cv2.cvtColor(m, DEMOSAIC[kind][phase % 4])
    return cv2.cvtColor(rgb.astype(np.float32), cv2.COLOR_BGR2GRAY) / 256


def apply_proc(base, steps, phase=0):
    """基準（float32）に段を順に掛け、最後に 1 回だけ uint8 にする。処理なしは clip と rint だけ。"""
    img = base
    for s in steps:
        img = bayer(img, s[1], phase) if s[0] == "bayer" else up(img, s[1], s[2])
    return ec.to_u8(img)


def to_out(pts, z):
    """撮る画素の座標 → 出力の座標（cv2.resize は画素の中心を合わせる）。"""
    return z * (np.asarray(pts, float) + 0.5) - 0.5


def judge(method, img, tid, sc, size, z, april_off):
    """出力の座標で判定し、四隅のずれは撮る画素に直して返す。"""
    r = ec.classify(ec.detect_corners(method, img, april_off), tid, to_out(sc["center"], z), to_out(sc["corners"], z), size * z)
    if r[3] is not None:
        r[3] = round(r[3] / z, 3)
    return r


# ---------------------------------------------------------------- 1 塊
def run_task(a):
    """a: dict(size, tilt, sigma, chunk, n, seed, april_off)。n は 1 塊の枚数。size == 0 はタグなし。"""
    size, tilt, sigma, chunk, n, seed = a["size"], a["tilt"], a["sigma"], a["chunk"], a["n"], a["seed"]
    ed.detectors()
    t0 = time.time()
    imgs = []
    for i in range(chunk * n, (chunk + 1) * n):
        if size == 0:                                   # タグなし: 手法に依らず同じ画像（背景 + ノイズ）。検出の個数を残す
            r = np.random.default_rng(np.random.SeedSequence([seed, ISSUE, 99, i]))
            sc = dict(bg=ec.rd.background(W0, H0, r))
            rn = np.random.default_rng(np.random.SeedSequence([NOISE_SEED, ISSUE, 99, int(sigma * 10), i]))
            base = ec.base_image(sc, None, sigma, 0.0, rn)
            imgs.append({p: {m: len(ec.detect_corners(m, apply_proc(base, PROC[p], i % 4), a["april_off"])) for m in METHODS}
                         for p in PROC_NAMES})
            continue
        r = np.random.default_rng(np.random.SeedSequence([seed, ISSUE, size, tilt, i]))
        sc = ec.scene(r, W0, H0, size, tilt)
        ids = {m: int(r.integers(0, ed.n_ids(m))) for m in METHODS}
        rn = np.random.default_rng(np.random.SeedSequence([NOISE_SEED, ISSUE, size, tilt, int(sigma * 10), i]))
        rec = {p: {} for p in PROC_NAMES}
        for m in METHODS:
            base = ec.base_image(sc, ed.modules_of(m, ids[m]), sigma, 0.0, rn)      # 1 場面 1 手法に 1 回だけ
            for p in PROC_NAMES:
                steps = PROC[p]
                rec[p][m] = judge(m, apply_proc(base, steps, i % 4), ids[m], sc, size, zoom_of(steps), a["april_off"])
        imgs.append(rec)
    return dict(size=size, tilt=tilt, sigma=sigma, chunk=chunk, n=n, seed=seed, procs=PROC_NAMES,
                april_off=a["april_off"], imgs=imgs, sec=round(time.time() - t0, 1))


# ---------------------------------------------------------------- 走らせる
def key_of(j):
    return (j["size"], j["tilt"], j["sigma"], j["chunk"], j["n"], j["seed"])


def cells_of(sizes=SIZES, tilts=TILTS):
    return list(itertools.product(sizes, tilts, SIGMAS))


def tasks_of(n, nfree, chunk=CHUNK, seed=SEED_BASE, cells=None, april_off=(0.0, 0.0)):
    """cells が None なら表の全部（タグなしを含む）。cells は (size, tilt, sigma) の列。"""
    cs = cells_of() + [(0, 0, sg) for sg in SIGMAS] if cells is None else list(cells)
    t = []
    for s, tl, sg in cs:
        total = nfree if s == 0 else n
        k = min(chunk, total)
        t += [dict(size=s, tilt=tl, sigma=sg, chunk=c, n=k, seed=seed, april_off=april_off) for c in range(-(-total // k))]
    return t


def cmd_run(a):
    import os
    out = Path(a.out)
    root = Path(a.root) if a.root else Path("/nonexistent")      # --root なしなら排他は見ない
    lock, heavy = root / "SPEED_LOCK", root / "HEAVY" / a.tag
    done = set()
    if out.exists():
        done = {key_of(json.loads(line)) for line in open(out)}
    cells = None
    if a.cells:
        cells = [tuple(float(x) if j >= 2 else int(x) for j, x in enumerate(c.split(","))) for c in a.cells]
    tasks = [t for t in tasks_of(a.n, a.nfree, a.chunk, a.seed_base, cells) if key_of(t) not in done]
    print(f"{len(tasks)} tasks left", flush=True)
    if not tasks:
        return
    while lock.exists():
        print("SPEED_LOCK present, waiting", flush=True)
        time.sleep(60)
    if a.root:
        heavy.parent.mkdir(exist_ok=True)
        heavy.write_text(str(os.getpid()))
    t0 = time.time()
    import multiprocessing as mp
    try:
        april_off = ec.measure_april_off(seed=a.seed_base)
        print("april_off", april_off, flush=True)
        for t in tasks:
            t["april_off"] = april_off
        with mp.get_context("spawn").Pool(a.workers) as pool, open(out, "a") as f:
            it = iter(tasks)
            pending = []

            def feed():
                while len(pending) < a.workers and time.time() - t0 < a.budget and not lock.exists():
                    try:
                        t = next(it)
                    except StopIteration:
                        return
                    pending.append(pool.apply_async(run_task, (t,)))
            feed()
            while pending:
                time.sleep(0.5)
                for p in [p for p in pending if p.ready()]:
                    pending.remove(p)
                    r = p.get()
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                    print(r["size"], r["tilt"], r["sigma"], r["chunk"], f"{r['sec']:.0f}s", flush=True)
                feed()
    finally:
        heavy.unlink(missing_ok=True)
    print(f"stopped after {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- 集計と判定
load = ec.load
EPS = ec.EPS


def group_cells(rows):
    """行（塊）を、セル (size, tilt, sigma) ごとに画像の列（chunk 順）へまとめる。"""
    g = {}
    for r in sorted(rows, key=lambda r: (r["size"], r["tilt"], r["sigma"], r["chunk"])):
        g.setdefault((r["size"], r["tilt"], r["sigma"]), []).extend(r["imgs"])
    return g


def rates_of(rows):
    """(method, size, tilt, sigma, proc) -> (ok, n)。タグありのセルだけ。"""
    out = {}
    for (size, tilt, sigma), imgs in group_cells(rows).items():
        if size == 0:
            continue
        for p in imgs[0]:
            for m in METHODS:
                out[(m, size, tilt, sigma, p)] = (sum(im[p][m][0] for im in imgs), len(imgs))
    return out


def judge_cells(rows):
    """L1〜L3、W1〜W4。戻り値: dict(cells=[…], w3=[…], free=[…])。SaddleTag の判定と ArUco / AprilTag の数字。"""
    out = dict(cells=[], w3=[], free=[])
    g = group_cells(rows)
    for (size, tilt, sigma), imgs in g.items():
        if size == 0:
            continue
        for p in JUDGED:
            if p not in imgs[0]:
                continue
            st_ = ec.cell_proc_stats(imgs, size, p, "SaddleTag")
            others = {m: ec.cell_proc_stats(imgs, size, p, m) for m in METHODS[1:]}
            base_rate = st_["base_ok"] / st_["n"]
            rate = st_["ok"] / st_["n"]
            e = dict(size=size, tilt=tilt, sigma=sigma, proc=p, n=st_["n"], base_rate=base_rate, rate=rate,
                     st=st_, others=others, rules=[], skipped=base_rate < 0.8 - EPS)
            if st_["new_wrong"]:
                out["w3"].append(dict(size=size, tilt=tilt, sigma=sigma, proc=p, new_wrong=st_["new_wrong"], n=st_["n"]))
            if not e["skipped"]:
                l1 = base_rate - rate >= 0.10 - EPS
                cn = st_["common_n"]
                l2 = cn >= 50 and st_["common_err_med"] - st_["common_base_err_med"] >= max(0.5, 0.01 * size) - EPS
                l3 = cn > 0 and st_["common_l3_frac"] >= 0.02 - EPS
                better = [o for o in others.values() if o["common_n"] >= 50]
                best_rate = max(o["ok"] / o["n"] for o in others.values())
                if l1:
                    e["rules"].append("L1")
                if l2:
                    e["rules"].append("L2")
                if l3:
                    e["rules"].append("L3")
                if l1 and rate <= best_rate - 0.10 + EPS:
                    e["rules"].append("W1")
                if l2 and better and st_["common_err_med"] > min(o["common_err_med"] for o in better):
                    e["rules"].append("W2")
                if l3 and better and st_["common_l3_frac"] > min(o["common_l3_frac"] for o in better):
                    e["rules"].append("W2")
            out["cells"].append(e)
    for (size, tilt, sigma), imgs in g.items():
        if size != 0:
            continue
        for p in JUDGED + list(REF_PROCS):
            if p not in imgs[0]:
                continue
            for m in METHODS:
                new = sum(1 for im in imgs if im["none"][m] == 0 and im[p][m] >= 1)
                rule = ("W4" if new >= 2 else "limit" if new == 1 else None) if m == "SaddleTag" and p in JUDGED else None
                out["free"].append(dict(sigma=sigma, proc=p, method=m, n=len(imgs), base_images=sum(im["none"][m] >= 1 for im in imgs),
                                        images=sum(im[p][m] >= 1 for im in imgs), dets=sum(im[p][m] for im in imgs), new=new, rule=rule))
    return out


def hit_keys(j):
    """判定に当たったセル x 処理 x 規則の集合（追試との突き合わせ用）"""
    k = {(e["size"], e["tilt"], e["sigma"], e["proc"], r) for e in j["cells"] for r in set(e["rules"])}
    k |= {(0, 0, f["sigma"], f["proc"], f["rule"]) for f in j["free"] if f["rule"] and f["method"] == "SaddleTag"}
    k |= {(w["size"], w["tilt"], w["sigma"], w["proc"], "W3") for w in j["w3"]}
    return k


def diff_list(rates, method="SaddleTag"):
    """拡大のある処理（現実の範囲）の (size, tilt, sigma, proc, 基準の率, 拡大後の率, 差)。"""
    out = []
    for (m, size, tilt, sigma, p), (ok, n) in rates.items():
        if m != method or p == "none" or p in REF_PROCS or not has_up(PROC[p]):
            continue
        bo, bn = rates[(m, size, tilt, sigma, "none")]
        out.append((size, tilt, sigma, p, bo / bn, ok / n, ok / n - bo / bn))
    return sorted(out, key=lambda t: (t[3], t[0], t[1], t[2]))


def hypotheses(rates):
    """H1・H2・G1（規則は docstring）。SaddleTag の検出率で。"""
    d = diff_list(rates)
    h1_out = [x for x in d if abs(x[6]) >= 0.10 - EPS]
    g1 = [x for x in d if x[6] >= 0.10 - EPS]
    h2 = []
    n_pairs = 0
    for size, tilt, sigma, p, br, r, df in d:
        steps = PROC[p]
        if any(s[0] == "bayer" for s in steps):
            continue
        z = zoom_of(steps)
        big = size * z
        if not float(big).is_integer() or int(big) not in SIZES:
            continue
        n_pairs += 1
        eo, en = rates[("SaddleTag", int(big), tilt, sigma, "none")]
        if eo / en - r >= 0.10 - EPS:
            h2.append((size, z, p, tilt, sigma, eo / en, r))
    return dict(n=len(d), h1_holds=not h1_out, h1_out=h1_out, g1=g1, h2=h2, h2_pairs=n_pairs,
                max_abs_diff=max((abs(x[6]) for x in d), default=None))


def pooled(rates, method, size, proc):
    ok = n = 0
    for (m, s, tl, sg, p), (o, k) in rates.items():
        if (m, s, p) == (method, size, proc):
            ok += o
            n += k
    return ok, n


def cmd_table(a):
    rows = load(a.cur)
    offs = {tuple(r["april_off"]) for r in rows}
    assert len(offs) == 1, offs
    j = judge_cells(rows)
    rates = rates_of(rows)
    hy = hypotheses(rates)
    ncell = len({(r["size"], r["tilt"], r["sigma"]) for r in rows if r["size"] > 0})
    print(f"セル {ncell}、塊 {len(rows)}、AprilTag の画素中心のずれ {list(offs)[0]}")
    for m in METHODS:
        print(f"\n{m}: 拡大前の一辺 x 処理の検出 %（傾き・σ をまとめた）" + ("（AprilTag は quad_decimate=2 なので拡大で率が上がる）" if m == "AprilTag" else ""))
        print("一辺 | " + " | ".join(PROC_NAMES))
        for s in SIZES:
            cs = [pooled(rates, m, s, p) for p in PROC_NAMES]
            print(f"{s} | " + " | ".join("-" if not n else f"{100 * o / n:.0f}" for o, n in cs))
    print("\n拡大後のずれ中央（撮る画素、SaddleTag、傾き・σ をまとめた）")
    g = group_cells(rows)
    print("一辺 | " + " | ".join(PROC_NAMES))
    for s in SIZES:
        v = []
        for p in PROC_NAMES:
            e = [im[p]["SaddleTag"][3] for (sz, _, _), ims in g.items() if sz == s for im in ims if im[p]["SaddleTag"][0]]
            v.append("-" if not e else f"{np.median(e):.3f}")
        print(f"{s} | " + " | ".join(v))
    print(f"\nH1: 拡大のある（セル x 処理）{hy['n']} 件、差の最大 {hy['max_abs_diff']}、10 ポイント以上の外れ {len(hy['h1_out'])} 件 -> {'説明できる' if hy['h1_holds'] else '説明できない'}")
    for x in hy["h1_out"]:
        print("  外れ", f"一辺 {x[0]} 傾き {x[1]} σ {x[2]} {x[3]}: 基準 {100 * x[4]:.0f}% -> {100 * x[5]:.0f}%")
    print(f"G1: +10 ポイント以上（拡大すると読める）{len(hy['g1'])} 件")
    for x in hy["g1"]:
        print("  G1", f"一辺 {x[0]} 傾き {x[1]} σ {x[2]} {x[3]}: 基準 {100 * x[4]:.0f}% -> {100 * x[5]:.0f}%")
    print(f"H2: 等倍 s*z の検出率が拡大後より 10 ポイント以上高い組 {len(hy['h2'])} / {hy['h2_pairs']}")
    for x in hy["h2"]:
        print("  H2", f"一辺 {x[0]} x{x[1]} {x[2]} 傾き {x[3]} σ {x[4]}: 等倍 {100 * x[5]:.0f}% 拡大 {100 * x[6]:.0f}%")
    hits = hit_keys(j)
    rep = hit_keys(judge_cells(load(a.rep))) if a.rep else None
    print(f"\n判定: 判定したセル x 処理 {len(j['cells'])}、基準 80% 未満で見送り {sum(e['skipped'] for e in j['cells'])}")
    for k in sorted(hits, key=str):
        print("当たり", k, "" if rep is None else ("追試でも当たり" if k in rep else "追試では当たらず"))
    if not hits:
        print("当たったセルなし")
    if a.write:
        from env_info import env_info
        RESULTS.mkdir(exist_ok=True)
        jp = RESULTS / "upscale_bayer.json"
        rate_tab = {m: {str(s): {p: list(pooled(rates, m, s, p)) for p in PROC_NAMES} for s in SIZES} for m in METHODS}
        json.dump(dict(env=env_info(), model=model_dict(offs), rates=rate_tab,
               rates_by_cell=[[*k, *v] for k, v in sorted(rates.items(), key=str)],
               hypotheses=hy, judgement=dict(cells=j["cells"], w3=j["w3"], free=j["free"]),
               hits=sorted(map(list, hits), key=str), replication=None if rep is None else sorted(map(list, hits & rep), key=str)),
                  open(jp, "w"), indent=1, ensure_ascii=False)
        print("wrote", jp)


def model_dict(offs=None):
    return dict(sizes=list(SIZES), tilts=list(TILTS), sigmas=list(SIGMAS), procs=PROCS, ref_procs=list(REF_PROCS), judged=JUDGED,
                seed_base=SEED_BASE, noise_seed=NOISE_SEED, res=[W0, H0], base_sigma=ed.BASE_SIGMA, chunk=CHUNK,
                april_off=list(offs)[0] if offs else None)


# ---------------------------------------------------------------- 図（合成画像だけ。PR に gh --attach で付ける）
def make_case(size, tilt, sigma, i, proc, seed=SEED_BASE, april_off=(0.0, 0.0)):
    """run_task と同じ手順で SaddleTag の 1 枚を作り直す。戻り値 (基準 u8, 処理後 u8, z, 正解の四隅（出力）, 検出（出力）, 判定)。"""
    r = np.random.default_rng(np.random.SeedSequence([seed, ISSUE, size, tilt, i]))
    sc = ec.scene(r, W0, H0, size, tilt)
    ids = {m: int(r.integers(0, ed.n_ids(m))) for m in METHODS}
    rn = np.random.default_rng(np.random.SeedSequence([NOISE_SEED, ISSUE, size, tilt, int(sigma * 10), i]))
    for m in METHODS:                                             # SaddleTag は先頭。ノイズの並びを run_task と同じにする
        base = ec.base_image(sc, ed.modules_of(m, ids[m]), sigma, 0.0, rn)
        if m == "SaddleTag":
            break
    steps = PROC[proc]
    z = zoom_of(steps)
    img = apply_proc(base, steps, i % 4)
    dets = ec.detect_corners("SaddleTag", img)
    res = judge("SaddleTag", img, ids["SaddleTag"], sc, size, z, april_off)
    return dict(base=ec.to_u8(base), img=img, z=z, gt=to_out(sc["corners"], z), center=to_out(sc["center"], z),
                dets=[c for d, c in dets if d == ids["SaddleTag"]], res=res)


def pick_examples(rows):
    """図 1 の選び方（先に決めた規則）。成功例: 最も強い現実の条件（bil+x3 cubic）で SaddleTag の検出率 80% 以上のセルのうち、
    大きさ 小・中・大（その一辺の一覧の最小・中央・最大）ごとに検出率が最も低いセル（同率は傾き・σ の小さい順）、そのセルで四隅のずれの中央値に最も近い画像。
    失敗例: L1〜L3 に当たったセルのうち z が最も小さい処理（同じなら表の順、セルは一辺・傾き・σ の小さい順）から、失敗した画像を画像番号の小さい順に 3 枚。
    当たりがなければ参考値（x4）のセルから「参考」として。失敗が 1 枚もなければ失敗例なし。"""
    g = group_cells(rows)
    j = judge_cells(rows)
    strongest = "bil+x3 cubic"
    cand = {}
    for (size, tilt, sigma), imgs in g.items():
        if size == 0:
            continue
        rate = sum(im[strongest]["SaddleTag"][0] for im in imgs) / len(imgs)
        if rate >= 0.8 - EPS:
            cand.setdefault(size, []).append((rate, tilt, sigma))
    sizes = sorted(cand)
    chosen = [sizes[0], sizes[len(sizes) // 2], sizes[-1]] if sizes else []
    succ = []
    for s in dict.fromkeys(chosen):
        rate, tilt, sigma = min(cand[s])
        imgs = g[(s, tilt, sigma)]
        errs = [(im[strongest]["SaddleTag"][3], k) for k, im in enumerate(imgs) if im[strongest]["SaddleTag"][0]]
        m = float(np.median([e for e, _ in errs]))
        k = min(errs, key=lambda t: (abs(t[0] - m), t[1]))[1]
        succ.append(dict(size=s, tilt=tilt, sigma=sigma, proc=strongest, i=k, err=imgs[k][strongest]["SaddleTag"][3], rate=rate))
    hits = [e for e in j["cells"] if {"L1", "L2", "L3"} & set(e["rules"])]
    ref = False
    if hits:
        pool = hits
    else:
        ref = True
        pool = [dict(size=s, tilt=t, sigma=sg, proc=p) for (s, t, sg) in g if s for p in REF_PROCS]
    order = {p: k for k, p in enumerate(PROC_NAMES)}
    pool.sort(key=lambda e: (zoom_of(PROC[e["proc"]]), order[e["proc"]], e["size"], e["tilt"], e["sigma"]))
    fail = []
    for e in pool:
        imgs = g[(e["size"], e["tilt"], e["sigma"])]
        bad = [k for k, im in enumerate(imgs) if not im[e["proc"]]["SaddleTag"][0] or im[e["proc"]]["SaddleTag"][3] > 5.0]
        if bad:
            fail = [dict(size=e["size"], tilt=e["tilt"], sigma=e["sigma"], proc=e["proc"], i=k) for k in bad[:3]]
            break
    return dict(success=succ, failure=fail, reference=ref and bool(fail))


def cmd_figure(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["font.sans-serif"] = ["Hiragino Sans", "Hiragino Maru Gothic Pro", "Arial Unicode MS", "Noto Sans CJK JP",
                                              "IPAexGothic", "Yu Gothic", "DejaVu Sans"]
    rows = load(a.cur)
    off = list(rows[0]["april_off"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ex = pick_examples(rows)
    print(json.dumps(ex, ensure_ascii=False))
    cases = [(c, "成功") for c in ex["success"]] + [(c, "参考の失敗" if ex["reference"] else "失敗") for c in ex["failure"]]
    cases = cases[:6]
    fig, axs = plt.subplots(2, 3, figsize=(15, 9.5))
    for ax, (c, kind) in zip(axs.ravel(), cases):
        d = make_case(c["size"], c["tilt"], c["sigma"], c["i"], c["proc"], april_off=off)
        z, cen = d["z"], d["center"]
        half = int(round(c["size"] * z))                          # 一辺の 2 倍 = 中心から一辺
        x0, y0 = int(round(cen[0])) - half, int(round(cen[1])) - half
        def cut(im, x0, y0, h):
            ys, xs = slice(max(y0, 0), min(y0 + 2 * h, im.shape[0])), slice(max(x0, 0), min(x0 + 2 * h, im.shape[1]))
            o = np.full((2 * h, 2 * h), 128, np.uint8)
            o[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0] = im[ys, xs]
            return o
        after = cut(d["img"], x0, y0, half)
        bx0, by0 = int(round(d["center"][0] / z)) - int(round(c["size"])), int(round(d["center"][1] / z)) - int(round(c["size"]))
        before = cv2.resize(cut(d["base"], bx0, by0, int(round(c["size"]))), (2 * half, 2 * half), interpolation=cv2.INTER_NEAREST)
        panel = np.hstack([before, np.full((2 * half, 4), 255, np.uint8), after])
        ax.imshow(panel, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        gt0 = d["gt"] - [x0, y0]
        gtb = (d["gt"] / z - [bx0, by0]) * z
        for pts, dx in ((gtb, 0), (gt0, 2 * half + 4)):
            ax.plot(*np.r_[pts, pts[:1]].T + [[dx], [0]], color="lime", lw=1)
        for cc in d["dets"]:
            p = cc - [x0, y0] + [2 * half + 4, 0]
            ax.plot(*np.r_[p, p[:1]].T, color="red", lw=1)
        e = d["res"][3]
        ax.set_title(f"{kind}: 一辺 {c['size']} 傾き {c['tilt']} σ {c['sigma']:g} {c['proc']} 画像 {c['i']}\n"
                     f"検出 {'あり' if d['res'][0] else 'なし'} ずれ {'-' if e is None else f'{e:.2f}'} px（撮る画素）  左: 基準 右: 処理後", fontsize=9)
        ax.axis("off")
    for ax in axs.ravel()[len(cases):]:
        ax.axis("off")
    note = "緑: 正解の四隅  赤: SaddleTag の検出（成功例では緑が赤の下に重なる）"
    fig.suptitle(note if ex["failure"] else "失敗例なし（成功例だけ）。" + note, fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "upscale_examples.png", dpi=110)
    plt.close(fig)
    # 図 2: 横軸 = 倍率（拡大のみの処理を倍率ごとに）、縦軸 = 検出率（上段）とずれの中央値（下段）
    g = group_cells(rows)
    series = [("none", 1), ("x1.5 cubic", 1.5), ("x2 cubic", 2), ("x3 cubic", 3), ("x4 cubic", 4)]
    fig, axs = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for k, s in enumerate((12, 16, 24)):
        for m, col in zip(METHODS, ("C3", "C0", "C2")):
            lab = "AprilTag 3" if m == "AprilTag" else m
            rr, ee = [], []
            for p, z in series:
                ok = n = 0
                err = []
                for (sz, _, _), ims in g.items():
                    if sz == s:
                        for im in ims:
                            n += 1
                            ok += im[p][m][0]
                            if im[p][m][0]:
                                err.append(im[p][m][3])
                rr.append(100 * ok / n)
                ee.append(np.median(err) if err else np.nan)
            axs[0, k].plot([z for _, z in series], rr, "o-", color=col, label=lab)
            axs[1, k].plot([z for _, z in series], ee, "o-", color=col, label=m)
        for ax in axs[:, k]:
            ax.axvline(3.5, color="gray", ls="--")
        axs[0, k].set_title(f"拡大前の一辺 {s} px（傾き・σ をまとめた、x4 は参考値）")
        axs[0, k].set_ylabel("検出率 [%]")
        axs[1, k].set_ylabel("四隅のずれの中央値 [撮る画素]")
        axs[1, k].set_xlabel("倍率（cubic）")
    axs[0, 2].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "upscale_chart.png", dpi=110)
    plt.close(fig)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--n", type=int, default=N_DEFAULT, help="1 セルの枚数")
    r.add_argument("--nfree", type=int, default=NFREE_DEFAULT, help="タグなし 1 条件の枚数")
    r.add_argument("--chunk", type=int, default=CHUNK, help="再開の単位（枚）")
    r.add_argument("--workers", type=int, default=3)
    r.add_argument("--budget", type=float, default=55)
    r.add_argument("--seed-base", type=int, default=SEED_BASE, help="場面の seed（追試は 4321）")
    r.add_argument("--cells", nargs="*", default=None, help="size,tilt,sigma の列（追試で同じセルだけ測る）")
    r.add_argument("--root", default="", help="SPEED_LOCK と HEAVY/ のある所（他の重い処理と排他にするとき）")
    r.add_argument("--tag", default="186")
    t = sub.add_parser("table")
    t.add_argument("cur")
    t.add_argument("--rep", default="", help="追試の JSONL（当たりが再現したか）")
    t.add_argument("--write", action="store_true", help="benchmarks/results/upscale_bayer.json に書く")
    f = sub.add_parser("figure")
    f.add_argument("cur")
    f.add_argument("--out", required=True)
    a = ap.parse_args()
    a.budget = min(getattr(a, "budget", 0), 580)
    {"run": cmd_run, "table": cmd_table, "figure": cmd_figure}[a.cmd](a)


if __name__ == "__main__":
    main()
