"""カメラ内部の画像処理（ノイズ除去・鮮鋭化・JPEG）を通した静止画での評価、静止画の節 (#180)。

場面（位置・姿勢・背景・ID）、動きブレ、ノイズは処理の前まで同じにして、処理だけを変える（対応のある比較）。
1 場面 1 手法につき float32 の基準画像（描画 → 動きブレ → ノイズ）を 1 回だけ作り、全処理をそれに掛ける。
基準は「処理なし」（= 基準画像を clip と rint しただけ）。順序は ブレ → ノイズ → ノイズ除去 → 鮮鋭化 → JPEG。
描画は eval_defocus.py（レンズの基本ぼけ 0.7 px を含む）。判定の規則は #180 のコメント（測定の前に固定）。
画像はグレースケール（色、ベイヤー補間は範囲外）。条件の数字は推測（実機では測っていない）。

  uv run --group bench python benchmarks/eval_camera_still.py run   --out OUT.jsonl [--n 200] [--nfree 300] [--workers 3] [--budget 55] [--root DIR]
  uv run --group bench python benchmarks/eval_camera_still.py table OUT.jsonl [--rep REP.jsonl] [--write]

`run` は何度でも再開できる（OUT.jsonl に終わった塊を足していく。1 塊 = 1 セルの chunk 枚）。
追試: `--seed-base 4321 --cells 48,0,2,0 80,45,8,0`（場面の seed を替えて同じセルだけ）。
強い組の 1 段抜き: `--ablate`（処理は none / all strong / 強い組から 1 段抜いた 3 通りだけ）。
OUT.jsonl の 1 行 = 1 塊。画像ごとに、処理 × 手法の [ok, wrong, far, 四隅の最大のずれ px] を残す。
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from saddletag import render as rd

cv2.setNumThreads(1)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_backlight as eb  # noqa: E402
import eval_defocus as ed  # noqa: E402
import synth_shake as sk  # noqa: E402

RESULTS = HERE / "results"
METHODS = ed.METHODS                       # SaddleTag, ArUco, AprilTag
W0, H0 = 1280, 720
N_DEFAULT, NFREE_DEFAULT, CHUNK = 200, 300, 50
SEED_BASE = 1234                           # 場面の seed（追試は 4321）
NOISE_SEED = 5678

# ---- 条件の表（数字は推測）
SIZES = (24, 32, 48, 80, 160)              # S1・S2: タグの一辺 [px]
SIZES_BLUR = (48, 80, 160)                 # S3
TILTS = (0, 45, 60)
SIGMAS = (2.0, 8.0)                        # ノイズ σ（8 bit の画素値）
BLUR = 6.0                                 # S3 の動きブレの長さ [px]（向きは場面ごとに乱数）

# 処理の表。段は ("denoise", 強さ) / ("sharpen", 強さ) / ("jpeg", 品質)。
DENOISE = dict(weak=(5, 12.0, 1.5), strong=(9, 30.0, 3.0))       # bilateralFilter(d, sigmaColor, sigmaSpace)
SHARPEN = dict(weak=(0.5, 1.0), strong=(1.5, 1.5))               # (量 a, σ s)
WEAK = [("denoise", "weak"), ("sharpen", "weak"), ("jpeg", 75)]
STRONG = [("denoise", "strong"), ("sharpen", "strong"), ("jpeg", 30)]
PROCS = [
    ("none", []),
    ("jpeg95", [("jpeg", 95)]), ("jpeg75", [("jpeg", 75)]), ("jpeg50", [("jpeg", 50)]),
    ("jpeg30", [("jpeg", 30)]), ("jpeg15", [("jpeg", 15)]),
    ("denoise weak", [("denoise", "weak")]), ("denoise strong", [("denoise", "strong")]),
    ("sharpen weak", [("sharpen", "weak")]), ("sharpen strong", [("sharpen", "strong")]),
    ("all weak", WEAK), ("all strong", STRONG),
]
ABLATE = [("strong -denoise", STRONG[1:]), ("strong -sharpen", [STRONG[0], STRONG[2]]), ("strong -jpeg", STRONG[:2])]
PROC = dict(PROCS + ABLATE)
PROC_NAMES = [p[0] for p in PROCS]
BLUR_PROCS = ["none", "all weak", "all strong"]
ABLATE_PROCS = ["none", "all strong"] + [a[0] for a in ABLATE]
REF_PROCS = ("jpeg15",)                    # 参考値（負荷試験）。判定の対象にしない
JUDGED = [p for p in PROC_NAMES if p != "none" and p not in REF_PROCS]


# ---------------------------------------------------------------- 画像
def scene(rng, W, H, S, tilt):
    """ed.scene と同じ位置・姿勢・背景。真値の四隅は render と同じ式（eb.tag_quad）。"""
    sc = ed.scene(rng, W, H, S, tilt)
    sc["corners"] = eb.tag_quad(sc)
    return sc


def base_image(sc, modules, sigma, blur, rng_noise, psf=None):
    """基準の float32 画像: 描画（ノイズなし） → 動きブレ（psf、blur > 0 のとき） → ノイズ。modules が None ならタグなし。"""
    if modules is not None:
        img = ed.render(modules, sc["S"], sc["K"], sc["R"], sc["t"], sc["bg"], ("gauss", 0.0))
    else:
        img = cv2.GaussianBlur(sc["bg"].astype(np.float32), (0, 0), ed.BASE_SIGMA)
    if blur > 0:
        img = cv2.filter2D(img, -1, psf.astype(np.float32), borderType=cv2.BORDER_REPLICATE)
    n = np.empty(img.shape, np.float32)
    cv2.setRNGSeed(int(rng_noise.integers(1, 2 ** 31 - 1)))        # cv2.randn は cv2 の乱数を使うので、画像ごとに固定する
    cv2.randn(n, 0, sigma)
    return (img + n).astype(np.float32)


def to_u8(img):
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def denoise(img, level):
    d, sc, ss = DENOISE[level]
    return cv2.bilateralFilter(img.astype(np.float32), d, sc, ss)


def sharpen(img, level):
    a, s = SHARPEN[level]
    f = img.astype(np.float32)
    return np.clip(f + a * (f - cv2.GaussianBlur(f, (0, 0), s)), 0, 255)


def jpeg(img, quality):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    assert ok
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def apply_proc(base, steps):
    """基準（float32）に段を順に掛け、最後に uint8 にする。JPEG は uint8 に直してから。処理なしは clip と rint だけ。"""
    img = base
    for kind, v in steps:
        if kind == "jpeg":
            img = jpeg(to_u8(img), v)
        else:
            img = {"denoise": denoise, "sharpen": sharpen}[kind](img, v)
    return to_u8(img)


def overshoot():
    """段差 30 → 215 に基本ぼけ 0.7 を掛けたものへ各処理を掛けたときの行き過ぎ量（段差 185 に対する %）。"""
    x = np.full((64, 64), 30, np.float32)
    x[:, 32:] = 215
    x = cv2.GaussianBlur(x, (0, 0), ed.BASE_SIGMA)
    out = {}
    for name, steps in PROCS + ABLATE:
        y = apply_proc(x, steps)[8:-8, 8:-8].astype(float)
        out[name] = dict(over_pct=round(float((y.max() - 215) / 185 * 100), 2), under_pct=round(float((30 - y.min()) / 185 * 100), 2))
    return out


# ---------------------------------------------------------------- 検出と判定
def detect_corners(method, img, april_off=(0.0, 0.0)):
    """[(id, 4x2)]。SaddleTag は既定（work_size なし）、ArUco は CORNER_REFINE_SUBPIX、AprilTag は hamming ≤ 1 で四隅から april_off を引く。"""
    if method == "SaddleTag":
        import saddletag as st
        return [(int(d.id), np.asarray(d.corners, float)) for d in st.detect(img)]
    ds = ed.detectors()
    out = []
    if method == "ArUco":
        cs, ids, _ = ds["aruco"].detectMarkers(img)
        if ids is not None:
            out = [(int(i), c.reshape(4, 2).astype(float)) for c, i in zip(cs, ids.ravel())]
    else:
        out = [(int(d.tag_id), np.asarray(d.corners, float) - np.asarray(april_off)) for d in ds["april"].detect(img) if d.hamming <= 1]
    return out


def corner_max_err(c, gt):
    """4 隅の最大の距離 [px]。巡回順（と逆回り）は、平均距離が最小になるものを選ぶ（bench.match と同じ）。"""
    best = None
    for x in (c, c[::-1]):
        for k in range(4):
            d = np.linalg.norm(np.roll(x, k, 0) - gt, axis=1)
            if best is None or d.mean() < best[0]:
                best = (d.mean(), d.max())
    return float(best[1])


def classify(dets, tid, center, gt, S):
    """正解: 中心が 0.3 辺未満で ID 一致。別 ID: 0.5 辺未満で ID 違い（0.3〜0.5 辺の正しい ID も含む）。遠方: それ以外の個数。
    戻り値 [ok, wrong, far, 四隅の最大のずれ（正解のうち最良、なければ None）]"""
    ok = wrong = False
    far, err = 0, None
    for did, c in dets:
        dist = float(np.linalg.norm(c.mean(0) - center))
        if dist < 0.3 * S and did == tid:
            ok = True
            e = corner_max_err(c, gt)
            err = e if err is None else min(err, e)
        elif dist < 0.5 * S:
            wrong = True
        else:
            far += 1
    return [int(ok), int(wrong), far, None if err is None else round(err, 3)]


def judge(method, img, tid, sc, S, april_off=(0.0, 0.0)):
    return classify(detect_corners(method, img, april_off), tid, sc["center"], sc["corners"], S)


def measure_april_off(n=30, W=W0, H=H0, seed=SEED_BASE):
    """基準の 160 px・傾き 0・ノイズ σ 2・ブレなしの先頭 n 枚で、AprilTag の四隅の平均のずれ（検出 − 真値）を 0.5 px に丸める。"""
    ed.detectors()
    offs = []
    for i in range(n):
        r = np.random.default_rng(np.random.SeedSequence([seed, 160, 0, i]))
        sc = scene(r, W, H, 160, 0)
        ids = {m: int(r.integers(0, ed.n_ids(m))) for m in METHODS}
        rn = np.random.default_rng(np.random.SeedSequence([NOISE_SEED, 160, 0, 20, 0, i]))
        base = None
        for m in METHODS:
            b = base_image(sc, ed.modules_of(m, ids[m]), 2.0, 0.0, rn)
            if m == "AprilTag":
                base = b
        for tid, c in detect_corners("AprilTag", to_u8(base)):
            if tid == ids["AprilTag"] and np.linalg.norm(c.mean(0) - sc["center"]) < 0.3 * 160:
                best = min(((np.roll(x, k, 0) - sc["corners"]) for x in (c, c[::-1]) for k in range(4)),
                           key=lambda d: np.linalg.norm(d, axis=1).mean())
                offs.append(best.mean(0))
    assert len(offs) >= n // 2, "AprilTag が基準の 160 px を読めない"
    return [float(v) for v in np.round(np.median(offs, 0) * 2) / 2]


# ---------------------------------------------------------------- 1 塊
def procs_for(blur, ablate):
    if ablate:
        return ABLATE_PROCS
    return BLUR_PROCS if blur > 0 else PROC_NAMES


def run_task(a):
    """a: dict(size, tilt, sigma, blur, chunk, n, seed, ablate, april_off, W, H)。n は 1 塊の枚数。"""
    size, tilt, sigma, blur, chunk, n = a["size"], a["tilt"], a["sigma"], a["blur"], a["chunk"], a["n"]
    seed, W, H = a["seed"], a["W"], a["H"]
    procs = procs_for(blur, a["ablate"])
    ed.detectors()
    t0 = time.time()
    imgs = []
    for i in range(chunk * n, (chunk + 1) * n):
        if size == 0:                                   # タグなし: 手法に依らず同じ画像（背景 + ノイズ）。検出の個数を残す
            r = np.random.default_rng(np.random.SeedSequence([seed, 99, i]))
            sc = dict(bg=rd.background(W, H, r))
            rn = np.random.default_rng(np.random.SeedSequence([NOISE_SEED, 99, int(sigma * 10), i]))
            base = base_image(sc, None, sigma, 0.0, rn)
            imgs.append({p: {m: len(detect_corners(m, apply_proc(base, PROC[p]), a["april_off"])) for m in METHODS} for p in procs})
            continue
        r = np.random.default_rng(np.random.SeedSequence([seed, size, tilt, i]))
        sc = scene(r, W, H, size, tilt)
        ids = {m: int(r.integers(0, ed.n_ids(m))) for m in METHODS}
        psf = None
        if blur > 0:
            psf, _ = sk.make_psf("line", blur, np.random.default_rng(np.random.SeedSequence([seed, 7, size, tilt, i])))
        rn = np.random.default_rng(np.random.SeedSequence([NOISE_SEED, size, tilt, int(sigma * 10), int(blur * 10), i]))
        rec = {p: {} for p in procs}
        for m in METHODS:
            base = base_image(sc, ed.modules_of(m, ids[m]), sigma, blur, rn, psf)      # 1 場面 1 手法に 1 回だけ
            for p in procs:
                rec[p][m] = judge(m, apply_proc(base, PROC[p]), ids[m], sc, size, a["april_off"])
        imgs.append(rec)
    return dict(size=size, tilt=tilt, sigma=sigma, blur=blur, chunk=chunk, n=n, seed=seed, ablate=a["ablate"], procs=procs,
                april_off=a["april_off"], imgs=imgs, sec=round(time.time() - t0, 1))


# ---------------------------------------------------------------- 走らせる
def key_of(j):
    return (j["size"], j["tilt"], j["sigma"], j["blur"], j["chunk"], j["n"], j["seed"], j.get("ablate", False))


def cells_of(sizes=SIZES, tilts=TILTS, sizes_blur=SIZES_BLUR):
    c = [(s, t, sg, 0.0) for s, t, sg in itertools.product(sizes, tilts, SIGMAS)]
    c += [(s, t, sg, BLUR) for s, t, sg in itertools.product([x for x in sizes_blur if x in sizes], tilts, SIGMAS)]
    return c


def tasks_of(n, nfree, chunk=CHUNK, seed=SEED_BASE, ablate=False, cells=None, april_off=(0.0, 0.0), W=W0, H=H0):
    """cells が None なら表の全部（タグなし S0 を含む）。cells は (size, tilt, sigma, blur) の列。"""
    cs = list(cells_of()) + [(0, 0, sg, 0.0) for sg in SIGMAS] if cells is None else list(cells)
    t = []
    for s, tl, sg, bl in cs:
        total = nfree if s == 0 else n
        k = min(chunk, total)
        t += [dict(size=s, tilt=tl, sigma=sg, blur=bl, chunk=c, n=k, seed=seed, ablate=ablate, april_off=april_off, W=W, H=H)
              for c in range(-(-total // k))]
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
    tasks = [t for t in tasks_of(a.n, a.nfree, a.chunk, a.seed_base, a.ablate, cells)
             if key_of(t) not in done]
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
        april_off = measure_april_off(seed=a.seed_base)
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
                    print(r["size"], r["tilt"], r["sigma"], r["blur"], r["chunk"], f"{r['sec']:.0f}s", flush=True)
                feed()
    finally:
        heavy.unlink(missing_ok=True)
    print(f"stopped after {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- 集計と判定
def load(path):
    return [json.loads(line) for line in open(path)]


def med(v):
    return float(np.median(v)) if len(v) else None


def p95(v):
    return float(np.percentile(v, 95)) if len(v) else None


def group_cells(rows):
    """行（塊）を、セル (size, tilt, sigma, blur) ごとに画像の列（chunk 順）へまとめる。"""
    g = {}
    for r in sorted(rows, key=lambda r: (r["size"], r["tilt"], r["sigma"], r["blur"], r["chunk"])):
        g.setdefault((r["size"], r["tilt"], r["sigma"], r["blur"]), []).extend(r["imgs"])
    return g


def is_big(e, size, kind):
    return e > 5.0 if kind == "px" else e > 0.05 * size


def cell_proc_stats(imgs, size, proc, method):
    """1 セル 1 処理 1 手法。共通集合 = 基準でも処理後でも正解だった画像。"""
    pr = [(im[proc][method], im["none"][method]) for im in imgs if proc in im]
    ok = [x for x, _ in pr if x[0]]
    both = [(x[3], b[3]) for x, b in pr if x[0] and b[0]]
    l3 = sum((is_big(e, size, "px") and not is_big(b, size, "px")) or (is_big(e, size, "rel") and not is_big(b, size, "rel"))
             for e, b in both)
    return dict(n=len(pr), ok=len(ok), base_ok=sum(b[0] for _, b in pr), wrong=sum(x[1] for x, _ in pr),
                new_wrong=sum(1 for x, b in pr if x[1] and not b[1]), far=sum(x[2] for x, _ in pr),
                err_med=med([x[3] for x in ok]), err_p95=p95([x[3] for x in ok]),
                err_gt5=sum(x[3] > 5.0 for x in ok), common_n=len(both),
                common_err_med=med([e for e, _ in both]), common_base_err_med=med([b for _, b in both]),
                common_err_p95=p95([e for e, _ in both]), common_base_err_p95=p95([b for _, b in both]),
                common_l3=l3, common_l3_frac=l3 / len(both) if both else None)


EPS = 1e-9          # 0.95 - 0.85 is 0.0999...: a drop of exactly 10 points must count


def judge_cells(rows):
    """判定の規則（#180 のコメントの L1〜L3、W1〜W4）。戻り値: dict(cells=[…], w3=[…], free=[…])。SaddleTag の判定と ArUco / AprilTag の数字。"""
    out = dict(cells=[], w3=[], free=[])
    for (size, tilt, sigma, blur), imgs in group_cells(rows).items():
        if size == 0:
            continue
        for p in JUDGED:
            if p not in imgs[0]:
                continue
            st_ = cell_proc_stats(imgs, size, p, "SaddleTag")
            others = {m: cell_proc_stats(imgs, size, p, m) for m in METHODS[1:]}
            base_rate = st_["base_ok"] / st_["n"]
            rate = st_["ok"] / st_["n"]
            e = dict(size=size, tilt=tilt, sigma=sigma, blur=blur, proc=p, n=st_["n"], base_rate=base_rate, rate=rate,
                     st=st_, others=others, rules=[], skipped=base_rate < 0.8 - EPS)
            if st_["new_wrong"]:
                out["w3"].append(dict(size=size, tilt=tilt, sigma=sigma, blur=blur, proc=p, new_wrong=st_["new_wrong"], n=st_["n"]))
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
    for (size, tilt, sigma, blur), imgs in group_cells(rows).items():
        if size != 0:
            continue
        for p in JUDGED:
            if p not in imgs[0]:
                continue
            for m in METHODS:
                new = sum(1 for im in imgs if im["none"][m] == 0 and im[p][m] >= 1)
                out["free"].append(dict(sigma=sigma, proc=p, method=m, n=len(imgs), base_images=sum(im["none"][m] >= 1 for im in imgs),
                                        images=sum(im[p][m] >= 1 for im in imgs), dets=sum(im[p][m] for im in imgs), new=new,
                                        rule=("W4" if new >= 2 else "limit" if new == 1 else None) if m == "SaddleTag" else None))
    return out


def hit_keys(j):
    """判定に当たったセル×処理×規則の集合（追試との突き合わせ用）"""
    k = {(e["size"], e["tilt"], e["sigma"], e["blur"], e["proc"], r) for e in j["cells"] for r in set(e["rules"])}
    k |= {(0, 0, f["sigma"], 0.0, f["proc"], f["rule"]) for f in j["free"] if f["rule"] and f["method"] == "SaddleTag"}
    k |= {(w["size"], w["tilt"], w["sigma"], w["blur"], w["proc"], "W3") for w in j["w3"]}
    return k


def summary_of(rows, blurred=False):
    """処理 × 手法の全体の集計（タグあり、ブレなし（S1・S2）かブレあり（S3）か。現実の範囲と参考値の区別は REF_PROCS）。"""
    g = {k: v for k, v in group_cells(rows).items() if (k[3] > 0) == blurred}
    out = {}
    for p in PROC_NAMES + [a[0] for a in ABLATE]:
        for m in METHODS:
            imgs = [(im[p][m], im["none"][m], size) for (size, _, _, blur), ims in g.items() if size > 0 for im in ims if p in im]
            if not imgs:
                continue
            ok = [x for x, _, _ in imgs if x[0]]
            both = [(x[3], b[3]) for x, b, _ in imgs if x[0] and b[0]]
            out.setdefault(p, {})[m] = dict(
                n=len(imgs), ok=len(ok), wrong=sum(x[1] for x, _, _ in imgs), far=sum(x[2] for x, _, _ in imgs),
                err_med=med([x[3] for x in ok]), err_p95=p95([x[3] for x in ok]), err_gt5=sum(x[3] > 5.0 for x in ok),
                common_n=len(both), common_err_med=med([e for e, _ in both]), common_base_err_med=med([b for _, b in both]))
    return out


def cmd_table(a):
    rows = load(a.cur)
    offs = {tuple(r["april_off"]) for r in rows}
    assert len(offs) == 1, offs
    j = judge_cells(rows)
    s = summary_of(rows)
    sb = summary_of(rows, True)
    ncell = len({(r["size"], r["tilt"], r["sigma"], r["blur"]) for r in rows if r["size"] > 0})
    print(f"セル {ncell}、塊 {len(rows)}、AprilTag の画素中心のずれ {list(offs)[0]}")
    for m in METHODS:
        print(f"\n{m}（ブレなし S1・S2）\n処理 | 画像 | 検出 % | 別 ID | 遠方 | ずれ中央 | p95 | >5px | 共通n | 共通 中央 (基準)")
        for p in PROC_NAMES + [x[0] for x in ABLATE]:
            e = s.get(p, {}).get(m)
            if not e:
                continue
            f = lambda v: "-" if v is None else f"{v:.2f}"   # noqa: E731
            print(f"{p} | {e['n']} | {100 * e['ok'] / e['n']:.1f} | {e['wrong']} | {e['far']} | {f(e['err_med'])} | {f(e['err_p95'])} | "
                  f"{e['err_gt5']} | {e['common_n']} | {f(e['common_err_med'])} ({f(e['common_base_err_med'])})")
    print("\nブレあり S3（SaddleTag）: 処理 | 画像 | 検出 % | ずれ中央 | 共通n")
    for p, v in sb.items():
        e = v["SaddleTag"]
        print(f"{p} | {e['n']} | {100 * e['ok'] / e['n']:.1f} | {e['err_med']} | {e['common_n']}")
    hits = hit_keys(j)
    rep = None
    if a.rep:
        rep = hit_keys(judge_cells(load(a.rep)))
    print(f"\n判定: 判定したセル×処理 {len(j['cells'])}、基準 80% 未満で見送り {sum(e['skipped'] for e in j['cells'])}")
    for k in sorted(hits, key=str):
        print("当たり", k, "" if rep is None else ("追試でも当たり" if k in rep else "追試では当たらず"))
    if not hits:
        print("当たったセルなし")
    if a.write:
        from env_info import env_info
        RESULTS.mkdir(exist_ok=True)
        jp = RESULTS / "camera_still.json"
        cells = [dict(e, st=e["st"], others=e["others"]) for e in j["cells"]]
        json.dump(dict(env=dict(env_info(), cv2_jpeg=cv2.getBuildInformation().split("JPEG:")[1].split("\n")[0].strip()),
                       model=model_dict(offs), summary=s, summary_blur=sb, judgement=dict(cells=cells, w3=j["w3"], free=j["free"]),
                       hits=sorted(map(list, hits), key=str), replication=None if rep is None else sorted(map(list, hits & rep), key=str)),
                  open(jp, "w"), indent=1, ensure_ascii=False)
        print("wrote", jp)


def model_dict(offs=None):
    return dict(sizes=list(SIZES), sizes_blur=list(SIZES_BLUR), tilts=list(TILTS), sigmas=list(SIGMAS), blur=BLUR,
                procs=PROCS, ablate=ABLATE, denoise=DENOISE, sharpen=SHARPEN, overshoot=overshoot(), seed_base=SEED_BASE,
                noise_seed=NOISE_SEED, res=[W0, H0], base_sigma=ed.BASE_SIGMA, chunk=CHUNK, april_off=list(offs)[0] if offs else None,
                ref_procs=list(REF_PROCS), judged=JUDGED)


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
    r.add_argument("--cells", nargs="*", default=None, help="size,tilt,sigma,blur の列（追試で同じセルだけ測る）")
    r.add_argument("--ablate", action="store_true", help="強い組の 1 段抜きの処理だけ")
    r.add_argument("--root", default="", help="SPEED_LOCK と HEAVY/ のある所（他の重い処理と排他にするとき）")
    r.add_argument("--tag", default="180a")
    t = sub.add_parser("table")
    t.add_argument("cur")
    t.add_argument("--rep", default="", help="追試の JSONL（当たりが再現したか）")
    t.add_argument("--write", action="store_true", help="benchmarks/results/camera_still.json に書く")
    a = ap.parse_args()
    a.budget = min(getattr(a, "budget", 0), 580)
    {"run": cmd_run, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    main()
