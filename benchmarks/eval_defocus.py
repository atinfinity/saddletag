"""円盤状のピンぼけ（絞りの形のぼけ）で誤った ID を返さないことの評価 (#113)。

合成の仕方は #98 の realism 調査と同じ（画像と seed が同じ）: 平らなタグを透視変換で描き、タグ面で円盤（または
ガウス）のぼけを掛け、さらにレンズの基本ぼけ（ガウス 0.7 px）とノイズ（σ=3）を足す。ぼけの強さは 1 モジュール
（= 一辺/10 px）を単位にした半径 r で与える。

  uv run --group bench benchmarks/eval_defocus.py run   --out OUT.jsonl [--baselines] [--margins] [--budget 540]
  uv run --group bench benchmarks/eval_defocus.py table OUT.jsonl [BASE.jsonl]    # 集計して results/defocus.json にも書く
  uv run --group bench benchmarks/eval_defocus.py ideal                           # 理想の正面像で反転するブロック

`run` は何度でも再開できる（OUT.jsonl に終わった条件を足していく）。重い処理なので 1 回の run は --budget 秒で区切る。
work_size は渡さない（detect の既定の自動）。
"""
import argparse
import itertools
import json
import sys
import time
import zlib
from pathlib import Path

import cv2
import numpy as np

import saddletag as st
from saddletag import render as rd

cv2.setNumThreads(1)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RESULTS = HERE / "results"

SIZE = 0.10                 # タグの一辺 [m]
SS, PPM, QUIET = rd.SS, rd.PPM, rd.QUIET
BASE_SIGMA = 0.7            # レンズの基本ぼけ（bench.py と同じ）
NOISE = 3.0
RES = [(1280, 720), (1920, 1080)]
SIZES = [40, 80, 160]
TILTS = [0, 45, 60]
DISK_R = (0.5, 0.6, 0.7, 0.75, 0.85, 0.9, 0.95, 1.0, 1.1, 1.25)
LEVELS = [("sharp", ("gauss", 0.0))] + [(f"gauss s={s:.3f}", ("gauss", s)) for s in (0.375, 0.5)] + \
         [(f"disk r={r}", ("pill", r)) for r in DISK_R]
METHODS = ("SaddleTag", "ArUco", "AprilTag")
_dets = {}


def crc(s):
    return zlib.crc32(s.encode())


# ---------------------------------------------------------------- 描画（realism/lib.py から移した）
def disk(r):
    """半径 r px の円盤核（縁は 8 倍のサブピクセルで平均）"""
    n = int(np.ceil(r)) + 1
    o = 8
    ax = np.arange(-n * o, n * o + 1) / o
    yy, xx = np.meshgrid(ax, ax, indexing="ij")
    k = (xx ** 2 + yy ** 2 <= r * r).astype(np.float32)
    k = cv2.resize(k, (2 * n + 1, 2 * n + 1), interpolation=cv2.INTER_AREA)
    return k / k.sum()


def render(modules, S_px, K, R, tvec, bg, lens):
    """st.render.render と同じ作りでノイズなし。lens は ('gauss', σpx) か ('pill', 半径 px)（基本ぼけの前に掛ける）。"""
    k = modules.shape[0]
    src = np.kron(np.pad(modules, QUIET, constant_values=1), np.ones((PPM, PPM), np.uint8))
    src = (src * (215 - 30) + 30).astype(np.uint8)
    S = np.array([[1.0 / PPM, 0, 0.5 / PPM - QUIET], [0, 1.0 / PPM, 0.5 / PPM - QUIET], [0, 0, 1]])
    Mm = np.array([[SIZE / k, 0, -SIZE / 2], [0, SIZE / k, -SIZE / 2], [0, 0, 1]])
    Hc = K @ np.c_[R[:, 0], R[:, 1], tvec] @ Mm
    H = Hc @ S
    hs, ws = src.shape
    cs = cv2.perspectiveTransform(np.float64([[[0, 0], [ws, 0], [ws, hs], [0, hs]]]) - 0.5, H)[0]
    hh, ww = bg.shape
    extra = lens[1] * (1.0 if lens[0] == "pill" else 3.0)
    pad = int(6 + 4 * BASE_SIGMA + extra + 2)
    x0 = int(max(0, np.floor(cs[:, 0].min()) - pad))
    y0 = int(max(0, np.floor(cs[:, 1].min()) - pad))
    x1 = int(min(ww, np.ceil(cs[:, 0].max()) + pad))
    y1 = int(min(hh, np.ceil(cs[:, 1].max()) + pad))
    cw, ch = x1 - x0, y1 - y0
    A = np.array([[SS, 0, (SS - 1) / 2.0], [0, SS, (SS - 1) / 2.0], [0, 0, 1]])
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])
    Hh = A @ T @ H
    hi = cv2.resize(bg[y0:y1, x0:x1], (cw * SS, ch * SS), interpolation=cv2.INTER_LINEAR)
    cv2.warpPerspective(src, Hh, (cw * SS, ch * SS), dst=hi, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
    hi = hi.astype(np.float32)
    if lens[0] == "pill" and lens[1] > 0:
        hi = cv2.filter2D(hi, -1, disk(lens[1] * SS), borderType=cv2.BORDER_REPLICATE)
    elif lens[0] == "gauss" and lens[1] > 0:
        hi = cv2.GaussianBlur(hi, (0, 0), lens[1] * SS)
    hi = cv2.GaussianBlur(hi, (0, 0), BASE_SIGMA * SS)
    crop = cv2.resize(hi, (cw, ch), interpolation=cv2.INTER_AREA)
    img = bg.astype(np.float32)
    img[y0:y1, x0:x1] = crop
    return img


def scene(rng, W, H, S_px, tilt):
    """位置・姿勢・背景。どの方式・どの強さでも同じ（対応のある比較）。"""
    F = 920.0 * W / 1280
    K = np.array([[F, 0, W / 2 - 0.5], [0, F, H / 2 - 0.5], [0, 0, 1]])
    dist = F * SIZE / S_px
    m = 0.75 * S_px + 12
    cx, cy = rng.uniform(m, W - m), rng.uniform(m, H - m)
    off = ((cx - (W / 2 - .5)) * dist / F, (cy - (H / 2 - .5)) * dist / F)
    R, t = rd.pose_from(dist, tilt, rng.uniform(0, 360), rng.uniform(0, 360), off)
    bg = rd.background(W, H, rng)
    return dict(K=K, R=R, t=t, bg=bg, center=np.array([cx, cy]), S=S_px)


def make_image(sc, modules, lens, rng_noise):
    """modules が None ならタグなしの画像。lens のぼけの強さは 1 モジュールを単位にした値。"""
    bg = sc["bg"]
    if modules is not None:
        lens = (lens[0], lens[1] * sc["S"] / 10.0)
        img = render(modules, sc["S"], sc["K"], sc["R"], sc["t"], bg, lens)
    else:
        img = cv2.GaussianBlur(bg.astype(np.float32), (0, 0), BASE_SIGMA)
    n = np.empty(img.shape, np.float32)
    cv2.setRNGSeed(int(rng_noise.integers(1, 2 ** 31 - 1)))      # cv2.randn は cv2 の乱数を使うので、画像ごとに固定する
    cv2.randn(n, 0, NOISE)
    return np.clip(np.rint(img + n), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- 検出器
def detectors():
    if not _dets:
        from pupil_apriltags import Detector
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        _dets["ar_dict"] = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
        _dets["ap_dict"] = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
        _dets["aruco"] = cv2.aruco.ArucoDetector(_dets["ar_dict"], p)
        _dets["april"] = Detector(families="tag36h11", nthreads=1, quad_decimate=2.0, refine_edges=1)
    return _dets


def modules_of(method, tid):
    if method == "SaddleTag":
        return st.module_matrix(tid)
    d = detectors()["ar_dict" if method == "ArUco" else "ap_dict"]
    return (cv2.aruco.generateImageMarker(d, int(tid), 8, borderBits=1) > 127).astype(np.uint8)


def n_ids(method):
    return len(st.CODES) if method == "SaddleTag" else (250 if method == "ArUco" else 587)


def detect(method, img):
    ds = detectors()
    out = []
    if method == "SaddleTag":
        for d in st.detect(img):                       # work_size は渡さない（既定の自動）
            out.append((int(d.id), d.corners.mean(0), d))
    elif method == "ArUco":
        cs, ids, _ = ds["aruco"].detectMarkers(img)
        if ids is not None:
            for c, i in zip(cs, ids.ravel()):
                out.append((int(i), c.reshape(4, 2).mean(0), None))
    else:
        for d in ds["april"].detect(img):
            if d.hamming <= 1:
                out.append((int(d.tag_id), np.asarray(d.corners).mean(0), None))
    return out


# ---------------------------------------------------------------- 差（自分 − ほか）の測定（--margins）
# 検出した ID の型紙（ぼけ核つき）との相関を、全 ID と比べる。#113 の検査と同じ核の組。main でも動くよう自前で作る。
_KG = (0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75)
_KD = (0.5, 0.65, 0.8, 0.9, 1.0, 1.1, 1.25)
_MT = {}


def _margin_tables(Q=8, R=4):
    if _MT:
        return _MT["T"], _MT["ids"]
    K = st.M + 2
    ids, x = [], []
    for tid in range(len(st.CODES)):
        m0 = st.module_matrix(tid)
        for r in range(4):
            ids.append(tid)
            x.append((np.pad(np.rot90(m0, r), 1, constant_values=1).astype(np.float32) - 1.0).ravel())
    x = np.array(x, np.float32)
    ii, jj = np.divmod(np.arange(K * K), K)
    di, dj = ii[:, None] - ii[None, :], jj[:, None] - jj[None, :]
    near = (np.abs(di) <= R) & (np.abs(dj) <= R)
    sz = (2 * R + 1) * Q
    imp = np.zeros((sz, sz), np.float32)
    imp[R * Q:(R + 1) * Q, R * Q:(R + 1) * Q] = 1
    T = []
    for kind, r in [("gauss", s) for s in _KG] + [("pill", r) for r in _KD]:
        g = imp
        if kind == "pill":
            g = cv2.filter2D(imp, -1, disk(r * Q), borderType=cv2.BORDER_REPLICATE)
        elif r > 0:
            g = cv2.GaussianBlur(imp, (0, 0), r * Q)
        resp = g.reshape(2 * R + 1, Q, 2 * R + 1, Q)[:, Q // 4:Q - Q // 4, :, Q // 4:Q - Q // 4].mean((1, 3))
        A = np.where(near, resp[np.clip(di + R, 0, 2 * R), np.clip(dj + R, 0, 2 * R)], 0.0).astype(np.float32)
        t = (x @ A.T).reshape(-1, K, K)[:, 2:-2, 2:-2].reshape(len(x), -1)
        t = t - t.mean(1, keepdims=True)
        T.append(t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9))
    _MT["T"], _MT["ids"] = np.array(T), np.array(ids)
    return _MT["T"], _MT["ids"]


def _hook_detect():
    """detect の中で復号した直後の modq を記録するよう差し替える（返した検出ごとの modq が分かる）。"""
    import inspect
    if hasattr(st, "_RET"):
        return                                            # 同じ worker で 2 回目
    src = inspect.getsource(st.detect)
    b = "        out.append(d)\n"
    assert src.count(b) == 1
    src = src.replace(b, "        _RET.append((d, modq.copy()))\n" + b)
    st._RET = []
    exec(compile(src, "detect_hooked", "exec"), st.__dict__)


def margin_of(modq, tid):
    T, ids = _margin_tables()
    o = modq[2:-2, 2:-2].ravel().astype(np.float32)
    o = o - o.mean()
    o /= np.linalg.norm(o) + 1e-9
    c = (T @ o).max(0)
    return float(c[ids == tid].max() - c[ids != tid].max())


# ---------------------------------------------------------------- 1 条件
def run_task(args):
    li, ri, size, tilt, n, baselines, margins = args
    name, lens = LEVELS[li]
    W, H = RES[ri]
    methods = METHODS if baselines else METHODS[:1]
    if baselines:
        detectors()
    if margins:
        _hook_detect()
    res = {m: dict(ok=0, wrong=0, extra=0, n=0) for m in methods}
    t0 = time.time()
    if size == 0:                                         # タグなし
        for i in range(n):
            r = np.random.default_rng(np.random.SeedSequence([99, ri, i]))
            sc = dict(bg=rd.background(W, H, r))
            img = make_image(sc, None, lens, np.random.default_rng(np.random.SeedSequence([7, crc(name), ri, i])))
            for m in methods:
                d = detect(m, img)
                res[m]["n"] += 1
                res[m]["extra"] += len(d)
                res[m]["wrong"] += bool(d)                # 検出が 1 つでもあった画像
        return dict(level=name, res=ri, size=0, tilt=0, n=n, r=res, sec=time.time() - t0)
    chars, wrongs, mrg = [], [], []
    for i in range(n):
        r = np.random.default_rng(np.random.SeedSequence([1234, ri, size, tilt, i]))
        sc = scene(r, W, H, size, tilt)
        ids = {m: int(r.integers(0, n_ids(m))) for m in METHODS}
        rn = np.random.default_rng(np.random.SeedSequence([5678, crc(name), ri, size, tilt, i]))
        for m in methods:
            img = make_image(sc, modules_of(m, ids[m]), lens, rn)
            if margins and m == "SaddleTag":
                st._RET.clear()
            ds = detect(m, img)
            e = res[m]
            e["n"] += 1
            ok = wrong = False
            for did, c, d in ds:
                dist = np.linalg.norm(np.asarray(c) - sc["center"])
                if dist < 0.3 * size and did == ids[m]:
                    ok, kind = True, "ok"
                elif dist < 0.5 * size:
                    wrong, kind = True, "wrong"
                    if m == "SaddleTag":
                        wrongs.append([i, ids[m], did, int(d.hamming)])
                else:
                    e["extra"] += 1
                    kind = "far"
                if margins and m == "SaddleTag":
                    rec = [x for x in st._RET if x[0] is d]
                    if rec:
                        mrg.append([i, kind, ids[m], did, int(d.hamming), round(margin_of(rec[0][1], did), 4)])
            e["ok"] += ok
            e["wrong"] += wrong
            if m == "SaddleTag":
                chars.append("B" if ok and wrong else "O" if ok else "W" if wrong else "-")
    return dict(level=name, res=ri, size=size, tilt=tilt, n=n, r=res, img="".join(chars), wrongs=wrongs,
                margins=mrg, sec=time.time() - t0)


# ---------------------------------------------------------------- 走らせる / 集計
def cmd_run(a):
    import os
    out = Path(a.out)
    root = Path(a.root) if a.root else Path("/nonexistent")       # --root なしなら排他は見ない
    lock, heavy = root / "SPEED_LOCK", root / "HEAVY" / a.tag
    done = set()
    if out.exists():
        for l in open(out):
            j = json.loads(l)
            done.add((j["level"], j["res"], j["size"], j["tilt"]))
    tasks = []
    for li, (name, _) in enumerate(LEVELS):
        for ri in range(len(RES)):
            if (name, ri, 0, 0) not in done:
                tasks.append((li, ri, 0, 0, a.nfree, a.baselines, a.margins))
            for size, tilt in itertools.product(SIZES, TILTS):
                if (name, ri, size, tilt) not in done:
                    tasks.append((li, ri, size, tilt, a.n, a.baselines, a.margins))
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
                    print(r["level"], r["res"], r["size"], r["tilt"], f"{r['sec']:.0f}s", flush=True)
                feed()
    finally:
        heavy.unlink(missing_ok=True)
    print(f"stopped after {time.time() - t0:.0f}s", flush=True)


def load(path):
    return [json.loads(l) for l in open(path)]


def agg(rows, method="SaddleTag"):
    """強さごと: 画像数、検出、誤 ID、遠方の誤検出、タグなしで検出のあった画像"""
    out = {}
    for r in rows:
        if method not in r["r"]:
            continue
        e = out.setdefault(r["level"], dict(n=0, ok=0, wrong=0, extra=0, free_n=0, free_det=0, free_dets=0))
        x = r["r"][method]
        if r["size"] == 0:
            e["free_n"] += x["n"]
            e["free_det"] += x["wrong"]
            e["free_dets"] += x["extra"]
        else:
            e["n"] += x["n"]
            e["ok"] += x["ok"]
            e["wrong"] += x["wrong"]
            e["extra"] += x["extra"]
    return out


def cmd_table(a):
    cur = load(a.cur)
    base = load(a.base) if a.base else None
    ca = agg(cur)
    ba = agg(base) if base else None
    print("強さ | 画像 | 検出 % | 誤 ID | 遠方 | タグなし検出" + (" | main 検出 % | main 誤 ID | main 遠方 | main タグなし" if ba else ""))
    summary = {}
    for name, _ in LEVELS:
        if name not in ca:
            continue
        e = ca[name]
        row = dict(n=e["n"], det=e["ok"] / max(e["n"], 1), wrong=e["wrong"], far=e["extra"], free=e["free_det"], free_n=e["free_n"])
        s = f"{name} | {e['n']} | {100 * row['det']:.1f} | {e['wrong']} | {e['extra']} | {e['free_det']}/{e['free_n']}"
        if ba and name in ba:
            b = ba[name]
            row["main"] = dict(det=b["ok"] / max(b["n"], 1), wrong=b["wrong"], far=b["extra"], free=b["free_det"])
            s += f" | {100 * b['ok'] / max(b['n'], 1):.1f} | {b['wrong']} | {b['extra']} | {b['free_det']}"
        summary[name] = row
        print(s)
    # 1 条件ごとの検出率の差（-3 pt を超える条件）と誤 ID の出た条件
    worst = []
    cb = {(r["level"], r["res"], r["size"], r["tilt"]): r for r in base} if base else {}
    for r in cur:
        if r["size"] == 0:
            continue
        k = (r["level"], r["res"], r["size"], r["tilt"])
        x = r["r"]["SaddleTag"]
        if x["wrong"]:
            print("誤 ID:", k, x["wrong"], "main:", cb[k]["r"]["SaddleTag"]["wrong"] if k in cb else None, r.get("wrongs"))
        if k in cb:
            d = 100 * (x["ok"] - cb[k]["r"]["SaddleTag"]["ok"]) / x["n"]
            worst.append((d, k))
    worst.sort()
    print("検出率の差が小さい条件（pt）:", [(round(d, 1), k) for d, k in worst[:6]])
    if base:
        print("main で誤 ID の条件:", [(k, v["r"]["SaddleTag"]["wrong"]) for k, v in cb.items() if v["r"]["SaddleTag"]["wrong"]])
    from env_info import env_info
    RESULTS.mkdir(exist_ok=True)
    jp = RESULTS / "defocus.json"
    conds = [dict(level=r["level"], res=r["res"], size=r["size"], tilt=r["tilt"], n=r["n"],
                  ok=r["r"]["SaddleTag"]["ok"], wrong=r["r"]["SaddleTag"]["wrong"], far=r["r"]["SaddleTag"]["extra"])
             for r in cur if r["size"] > 0]
    if a.write:
        json.dump({"env": env_info(), "summary": summary, "conditions": conds, "worst_vs_main": [[d, list(k)] for d, k in worst[:10]]},
                  open(jp, "w"), indent=1, ensure_ascii=False)
        print("wrote", jp)
    # 基準線
    for m in ("ArUco", "AprilTag"):
        ma = agg(cur, m)
        if ma:
            print(m, {k: (f"{100 * v['ok'] / max(v['n'], 1):.1f}", v["wrong"]) for k, v in ma.items()})
    # 差の分布
    mr = [(r["level"], x) for r in cur for x in r.get("margins", [])]
    if mr:
        for kind in ("ok", "wrong"):
            v = [x[-1] for _, x in mr if x[1] == kind]
            if v:
                print(f"差 {kind}: 件数 {len(v)}, 最小 {min(v):+.3f}, 最大 {max(v):+.3f}")
        by = {}
        for lv, x in mr:
            if x[1] in ("ok", "wrong"):
                by.setdefault((lv, x[1]), []).append(x[-1])
        for k in sorted(by):
            print("  ", k, len(by[k]), f"{min(by[k]):+.3f} .. {max(by[k]):+.3f}")


def cmd_ideal(a):
    """理想の正面像（1 モジュール 16 px、ノイズなし）に円盤・ガウスのぼけを掛けて 12x12 を読み、
    隣の同じビットの数ごとに反転するブロックを数える。"""
    P = 16

    def vread(tid, kind, r):
        m = np.pad(st.module_matrix(tid), 1, constant_values=1).astype(np.float32)
        img = np.kron(m, np.ones((P, P), np.float32))
        if kind == "pill" and r > 0:
            img = cv2.filter2D(img, -1, disk(r * P), borderType=cv2.BORDER_REPLICATE)
        if kind == "gauss" and r > 0:
            img = cv2.GaussianBlur(img, (0, 0), r * P)
        modq = img.reshape(12, P, 12, P)[:, P // 4:P - P // 4, :, P // 4:P - P // 4].mean((1, 3))
        inner = modq[2:-2, 2:-2].reshape(4, 2, 4, 2)
        return (inner[:, 0, :, 0] + inner[:, 1, :, 1] - inner[:, 0, :, 1] - inner[:, 1, :, 0]) * 0.5, modq

    for kind, rs in (("pill", (0.5, 0.75, 0.85, 0.9, 1.0, 1.1, 1.25)), ("gauss", (0.375, 0.5, 0.6))):
        for r in rs:
            flips = np.zeros(5, int)
            tot = np.zeros(5, int)
            wrong = {}
            ok = 0
            for tid in range(len(st.CODES)):
                v, _ = vread(tid, kind, r)
                b = np.asarray(st._to_bits(st.CODES[tid])).reshape(4, 4).astype(int)
                bp = np.pad(b, 1, constant_values=-1)
                same = sum((np.roll(bp, s, ax)[1:-1, 1:-1] == b) for s, ax in ((1, 0), (-1, 0), (1, 1), (-1, 1)))
                fl = (v > 0).astype(int) != b
                for k in range(5):
                    tot[k] += (same == k).sum()
                    flips[k] += (fl & (same == k)).sum()
                w = int(st._to_word(v > 0))
                g = int(st._LUT_ID[w])
                if g == tid:
                    ok += 1
                elif g >= 0:
                    wrong[tid] = g
            print(f"{kind} r={r}: 隣の同じビットが 0..4 個のブロックの反転/総数 {list(zip(flips.tolist(), tot.tolist()))} 正解 {ok} 別 ID {wrong}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--n", type=int, default=100)
    r.add_argument("--nfree", type=int, default=100)
    r.add_argument("--workers", type=int, default=3)
    r.add_argument("--budget", type=float, default=540)
    r.add_argument("--baselines", action="store_true")
    r.add_argument("--margins", action="store_true")
    r.add_argument("--root", default="", help="SPEED_LOCK と HEAVY/ のある所（他の重い処理と排他にするとき）")
    r.add_argument("--tag", default="113")
    t = sub.add_parser("table")
    t.add_argument("cur")
    t.add_argument("base", nargs="?")
    t.add_argument("--write", action="store_true", help="benchmarks/results/defocus.json に書く")
    sub.add_parser("ideal")
    a = ap.parse_args()
    a.budget = min(getattr(a, "budget", 0), 580)
    {"run": cmd_run, "table": cmd_table, "ideal": cmd_ideal}[a.cmd](a)


if __name__ == "__main__":
    main()
