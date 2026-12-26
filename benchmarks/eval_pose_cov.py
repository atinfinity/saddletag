"""姿勢の誤差の見積もり（Detection.pose_cov、Layout.pose の cov）を、合成画像の実際の誤差と比べる評価 (#229)。

場面: 640x480、f = 600、タグ 50 mm 1 枚。一辺 20 / 24 / 30 / 40 / 55 / 80 / 130 / 200 px、傾き 0〜5 / 20 / 40 / 60 度（±5 度）、
ぼけ 0.6 / 1.5、ノイズ 2 / 5、背景 255 / 110 / 30 を一様に引く。背景は一様な明るさ、実機の画像は使わない。
場面 i の乱数は default_rng([seed, i]) で、部分に分けて回しても、全体を 1 本で回しても同じ場面になる。
誤差 e = (R_推定 R_真^T の回転ベクトル, t_推定 - t_真) を共分散で測った値を d2 = e^T cov^-1 e（自由度 6）とする。

  python benchmarks/eval_pose_cov.py run --what single --seed S --n 3200 [--offset 0] --out 部分.jsonl
  python benchmarks/eval_pose_cov.py run --what occ    --seed S --n 600 --out ...      （C7: 枠の 1 辺か角を灰色で隠す、55〜200 px）
  python benchmarks/eval_pose_cov.py run --what layout --seed S --n 1000 --out ...     （C9: eval_layout.py の場面）
  python benchmarks/eval_pose_cov.py run --what calib  --seed S --n 800 --out ...      （報告だけ: 焦点距離を 1% 違えた K を渡す）
  python benchmarks/eval_pose_cov.py run --what line   --seed S --n 800 --out ...      （報告だけ: 直線ブレ）
  python benchmarks/eval_pose_cov.py table 部分1.jsonl ... [--speed speed.json] [--write]
  python benchmarks/eval_pose_cov.py speed [--out speed.json] [--n 300]

C8（Tracker）と C10（今の動作）は tests/test_pose_cov.py と既存の試験で見る。C11 は speed。1 行 = 1 場面。
table は seed ごとに集計し、全部の seed で満たしたものを合格とする。
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

for _v in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):    # numpy を読む前に 1 スレッドにする
    os.environ[_v] = "1"

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import saddletag as st  # noqa: E402
import eval_layout as L  # noqa: E402

cv2.setNumThreads(1)
RESULTS = Path(__file__).resolve().parent / "results"
K, SIZE, M = L.K, 0.05, st.M
CHI95, CHI999 = 12.59, 22.46
PX = (20, 24, 30, 40, 55, 80, 130, 200)
TILT = (0, 20, 40, 60)
BLUR = (0.6, 1.5)
NOISE = (2, 5)
BG = (255, 110, 30)
ROT_BAD = 5.0
I3, Z3 = np.eye(3), np.zeros(3)
GRAY = 128.0
FINAL_SEEDS = (293641, 915382)     # 最終の判定に使う乱数。調整には使わない
SCENES = {"single": 3200, "occ": 600, "layout": 1000}
SPEED_EXTRA_MS = 0.15              # C11: pose_cov は poses() の中央値 + この値以下

# 受け入れ基準（issue #229 に貼った表と同じ値）
CRIT = {
    "C1": dict(lo=0.90, hi=0.99),
    "C2": dict(small=0.84, mid=0.87, big=0.93),
    "C3": dict(each=0.88),
    "C4": dict(comp_lo=0.4, comp_hi=1.4, med_d2=0.3),
    "C5": dict(unflagged=0.002, flagged=0.85),
    "C6": dict(px40=0.03, px80=0.005),
    "C7": dict(cover=0.85),
    "C9": dict(lo=0.85, hi=0.995),
}


def rodr(v):
    return cv2.Rodrigues(np.asarray(v, float).reshape(3, 1))[0]


def logR(R):
    return cv2.Rodrigues(R)[0].ravel()


def err6(r, t, R0, t0):
    return np.r_[logR(rodr(r) @ R0.T), np.ravel(t) - np.ravel(t0)]


def _d2(C, e):
    return float(e @ np.linalg.solve(C, e))


# ------------------------------------------------------------------ 場面
def _draw(rng, px, tilt, blur, noise, bg):
    tid = int(rng.integers(0, 32))
    R0, t0 = L.look_pose(rng, L.F * SIZE / px, tilt + rng.uniform(-5, 5) if tilt else rng.uniform(0, 5), px * 0.8 + 10)
    return tid, R0, t0


def _poly(R0, t0, xs, ys):
    """タグの面の多角形（モジュール単位、中心が原点）の画素座標。"""
    X = np.array([[x, y, 0.0] for x, y in zip(xs, ys)]) * (SIZE / M)
    q = (X @ R0.T + t0) @ K.T
    return (q[:, :2] / q[:, 2:]).astype(np.float32)


def occlude(img, R0, t0, rng, noise):
    """枠の 1 辺（枠 1 モジュール + 外側 0.5）か角（2x2 モジュール）を、灰色（128 + ノイズ）で隠す。"""
    h = M / 2 + 0.5
    k = int(rng.integers(4))
    if rng.random() < 0.5:                                     # 辺
        poly = [(-h, -h), (h, -h), (h, -M / 2 + 1.0), (-h, -M / 2 + 1.0)]
    else:                                                      # 角
        poly = [(-h, -h), (-M / 2 + 1.5, -h), (-M / 2 + 1.5, -M / 2 + 1.5), (-h, -M / 2 + 1.5)]
    c, s = np.cos(k * np.pi / 2), np.sin(k * np.pi / 2)
    xs = [c * x - s * y for x, y in poly]
    ys = [s * x + c * y for x, y in poly]
    m = np.zeros(img.shape, np.uint8)
    cv2.fillConvexPoly(m, np.round(_poly(R0, t0, xs, ys) * 16).astype(np.int32), 1, cv2.LINE_8, 4)
    out = img.astype(np.float64)
    out[m > 0] = GRAY + rng.normal(0, noise, int(m.sum()))
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def line_blur(img, rng):
    """直線ブレ: 長さ 5〜9 px、向きは乱数の一様なカーネル。"""
    n = int(rng.integers(5, 10))
    ker = np.zeros((n, n), np.float32)
    ker[n // 2, :] = 1.0 / n
    a = rng.uniform(0, 180)
    Mx = cv2.getRotationMatrix2D(((n - 1) / 2, (n - 1) / 2), a, 1.0)
    ker = cv2.warpAffine(ker, Mx, (n, n), flags=cv2.INTER_LINEAR)
    return cv2.filter2D(img, -1, ker / ker.sum(), borderType=cv2.BORDER_REPLICATE)


def single_scene(seed, i, what):
    rng = np.random.default_rng([seed, i])
    pxs = tuple(p for p in PX if p >= 55) if what == "occ" else PX
    px = float(rng.choice(pxs))
    tilt = float(rng.choice(TILT))
    blur, noise, bg = float(rng.choice(BLUR)), float(rng.choice(NOISE)), float(rng.choice(BG))
    tid, R0, t0 = _draw(rng, px, tilt, blur, noise, bg)
    img = L.render([(tid, I3, Z3, SIZE)], R0, t0, blur, noise, rng, bg)
    if what == "occ":
        img = occlude(img, R0, t0, rng, noise)
    elif what == "line":
        img = line_blur(img, rng)
    return img, tid, R0, t0, dict(seed=seed, i=i, what=what, px=px, tilt=tilt, blur=blur, noise=noise, bg=bg)


def run_single(seed, i, what):
    img, tid, R0, t0, row = single_scene(seed, i, what)
    ds = [d for d in st.detect(img) if d.id == tid]
    row["det"] = len(ds)
    if len(ds) != 1:
        return row
    d = ds[0]
    Kc = K.copy()
    if what == "calib":                                         # 焦点距離を ±1% 違えた K を渡す（向きは乱数）
        Kc[:2, :2] *= 1.01 if np.random.default_rng([seed, i, 7]).random() < 0.5 else 0.99
    sols = d.poses(Kc, None, SIZE)
    C, amb = d.pose_cov(Kc, None, SIZE)
    e = err6(sols[0][0], sols[0][1], R0, t0)
    row.update(d2=_d2(C, e), z=(e / np.sqrt(np.diag(C))).tolist(), amb=bool(amb),
               rot=[float(np.degrees(np.linalg.norm(err6(s[0], s[1], R0, t0)[:3]))) for s in sols],
               sd_rot=float(np.degrees(np.sqrt(np.trace(C[:3, :3])))), sd_tz=float(np.sqrt(C[5, 5]) / t0[2] * 100),
               tz=float(e[5] / t0[2] * 100), meas=bool(st._cov._is_measured(d)), weak=bool(getattr(d, "_weak", False)))
    return row


def run_layout(seed, i):
    img, lay, R0, t0, vis, row, rng = L.scene(seed, i)
    row["what"] = "layout"
    dets = st.detect(img)
    good = [d for d in dets if d.id in vis]
    row["ndet"] = len(good)
    p = lay.pose(dets, K) if len(good) >= 2 else None
    if p is None:
        return row
    shown = {d.id for d in good}
    row["used"] = len([k for k in p.ids if k in shown])
    e = np.r_[logR(rodr(p.rvec) @ R0.T), p.tvec.ravel() - t0]
    row.update(d2=_d2(p.cov, e), z=(e / np.sqrt(np.diag(p.cov))).tolist(), amb=bool(p.ambiguous),
               rot=float(np.degrees(np.linalg.norm(e[:3]))))
    return row


def cmd_run(a):
    t0 = time.time()
    with open(a.out, "w") as f:
        for i in range(a.offset, a.offset + a.n):
            row = run_layout(a.seed, i) if a.what == "layout" else run_single(a.seed, i, a.what)
            f.write(json.dumps(row) + "\n")
            f.flush()
    print(f"seed {a.seed} {a.what} scenes {a.offset}..{a.offset + a.n - 1}: {time.time() - t0:.0f} s -> {a.out}")


# ------------------------------------------------------------------ 集計と判定
def _stats(S):
    """曖昧でない検出 S（行のリスト）の d2 の割合などの数字。"""
    if not S:
        return dict(n=0, cover=float("nan"), cover999=float("nan"), med_d2=float("nan"), comp=[float("nan")] * 6)
    d2 = np.array([r["d2"] for r in S])
    z = np.array([r["z"] for r in S])
    return dict(n=len(S), cover=float(np.mean(d2 <= CHI95)), cover999=float(np.mean(d2 <= CHI999)),
                med_d2=float(np.median(d2) / 5.35), comp=[float(v) for v in np.sqrt(np.median(z ** 2, 0) / 0.455)])


def _cov_of(S, lo=0, hi=1e9):
    return _stats([r for r in S if lo <= r["px"] <= hi]) if any(lo <= r["px"] <= hi for r in S) else None


def judge_single(rows):
    """C1〜C6（what = single の行、検出できた場面）。戻り値: {番号: dict(values=..., passed=...)} と報告だけの数字。"""
    D = [r for r in rows if r["det"] == 1]
    U = [r for r in D if not r["amb"]]
    out = {}
    s = _stats(U)
    out["C1"] = dict(values=dict(cover=s["cover"], n=s["n"]), passed=CRIT["C1"]["lo"] <= s["cover"] <= CRIT["C1"]["hi"])
    sm, mi, bg = _cov_of(U, 20, 30), _cov_of(U, 40, 55), _cov_of(U, 80, 200)
    c2 = CRIT["C2"]
    out["C2"] = dict(values=dict(small=sm["cover"], mid=mi["cover"], big=bg["cover"]),
                     passed=sm["cover"] >= c2["small"] and mi["cover"] >= c2["mid"] and bg["cover"] >= c2["big"])
    per_bg = {b: _stats([r for r in U if r["bg"] == b])["cover"] for b in BG}
    out["C3"] = dict(values={f"bg{int(b)}": v for b, v in per_bg.items()}, passed=min(per_bg.values()) >= CRIT["C3"]["each"])
    c4 = CRIT["C4"]
    out["C4"] = dict(values=dict(comp_min=min(s["comp"]), comp_max=max(s["comp"]), med_d2=s["med_d2"]),
                     passed=min(s["comp"]) >= c4["comp_lo"] and max(s["comp"]) <= c4["comp_hi"] and s["med_d2"] >= c4["med_d2"])
    sw = [r for r in D if len(r["rot"]) == 2 and r["rot"][0] > ROT_BAD and r["rot"][1] < ROT_BAD]
    unfl = sum(not r["amb"] for r in sw)
    c5 = CRIT["C5"]
    fl = 1 - unfl / len(sw) if sw else 1.0
    out["C5"] = dict(values=dict(unflagged_frac=unfl / len(U), swaps=len(sw), flagged=fl),
                     passed=unfl / len(U) <= c5["unflagged"] and fl >= c5["flagged"])
    a40 = [r["amb"] for r in D if r["px"] >= 40]
    a80 = [r["amb"] for r in D if r["px"] >= 80]
    out["C6"] = dict(values=dict(amb40=float(np.mean(a40)), amb80=float(np.mean(a80))),
                     passed=float(np.mean(a40)) <= CRIT["C6"]["px40"] and float(np.mean(a80)) <= CRIT["C6"]["px80"])
    rep = dict(cover999=s["cover999"], comp=s["comp"], n_det=len(D), n_scenes=len(rows),
               amb_by_px={int(p): float(np.mean([r["amb"] for r in D if r["px"] == p])) for p in PX if any(r["px"] == p for r in D)},
               cover_by_bg=per_bg, measured_frac=float(np.mean([r["meas"] for r in D])),
               tz_ratio_by_bg={int(b): float(np.sqrt(np.mean([r["z"][5] ** 2 for r in U if r["bg"] == b]))) for b in BG},
               cover_from_H=_stats([r for r in U if not r["meas"]])["cover"], cover_measured=_stats([r for r in U if r["meas"]])["cover"])
    return out, rep


def judge_other(rows, what):
    """C7 and C9 are judged as the criteria are worded: every detection with a `d2` (C7), every detection of a scene with
    2 or more tags detected (C9), `ambiguous` or not. The numbers without the ambiguous ones are reported next to them."""
    D = [r for r in rows if r.get("d2") is not None]
    if not D:
        return None, {}
    U = [r for r in D if not r["amb"]]
    cov_all = lambda S: float(np.mean([r["d2"] <= CHI95 for r in S])) if S else float("nan")
    if what == "occ":
        return dict(values=dict(cover=cov_all(D), n=len(D), cover_unflagged=cov_all(U), amb=float(np.mean([r["amb"] for r in D]))),
                    passed=cov_all(D) >= CRIT["C7"]["cover"]), {}
    if what == "layout":
        D2 = [r for r in D if r["ndet"] >= 2]
        U2 = [r for r in D2 if not r["amb"]]
        if not D2:
            return None, {}
        c = CRIT["C9"]
        s2 = _stats(D2)
        return dict(values=dict(cover=cov_all(D2), n=len(D2), cover_unflagged=cov_all(U2), amb=float(np.mean([r["amb"] for r in D2])),
                                comp_max=max(s2["comp"])), passed=c["lo"] <= cov_all(D2) <= c["hi"]), {}
    if not U:
        return None, {}
    s = _stats(U)
    return None, dict(cover=s["cover"], cover999=s["cover999"], comp=s["comp"], n=s["n"], n_all=len(D),
                      amb=float(np.mean([r["amb"] for r in D])))


def cmd_table(a):
    rows = [json.loads(line) for p in a.files for line in open(p) if line.strip()]
    if not rows:
        sys.exit("測定の行が 1 つもない")
    seeds = sorted({r["seed"] for r in rows})
    res = {}
    for sd in seeds:
        res[sd] = {}
        for what in ("single", "occ", "layout", "calib", "line"):
            S = [r for r in rows if r["seed"] == sd and r["what"] == what]
            if not S:
                continue
            ids = [r["i"] for r in S]
            if len(set(ids)) != len(ids):
                sys.exit(f"seed {sd} {what}: 同じ場面が重複している")
            if what == "single":
                j, rep = judge_single(S)
                res[sd]["single"] = dict(scenes=len(S), judge=j, report=rep)
            else:
                j, rep = judge_other(S, what)
                res[sd][what] = dict(scenes=len(S), judge=j, report=rep)
    print("| 番号 | " + " | ".join(f"seed {sd}" for sd in seeds) + " | 合否 |")
    print("|---|" + "---|" * (len(seeds) + 1))
    allpass, seen = True, []

    def line(name, getj):
        nonlocal allpass
        cells, ok = [], True
        for sd in seeds:
            j = getj(sd)
            if j is None:
                cells.append("未測定")
                ok = False
                continue
            ok &= j["passed"]
            cells.append(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in j["values"].items()))
        allpass &= ok
        seen.append((name, ok))
        print(f"| {name} | " + " | ".join(cells) + f" | {'合格' if ok else '不合格'} |")

    for c in ("C1", "C2", "C3", "C4", "C5", "C6"):
        line(c, lambda sd, c=c: res[sd].get("single", {}).get("judge", {}).get(c))
    line("C7", lambda sd: res[sd].get("occ", {}).get("judge"))
    print("| C8 | tests/test_pose_cov.py |" + " |" * len(seeds))
    line("C9", lambda sd: res[sd].get("layout", {}).get("judge"))
    print("| C10 | 既存の試験と差分 |" + " |" * len(seeds))
    speed = json.load(open(a.speed)) if a.speed else None
    if speed:
        keys = ("detect_ratio", "tracker_ratio")
        if all(k in speed for k in keys):
            ok = speed["extra_ms"] <= SPEED_EXTRA_MS and all(abs(speed[k] - 1) <= 0.02 for k in keys)
            note = ""
        else:
            ok, note = False, "（detect と Tracker.update の main との比が未測定）"
        allpass &= ok
        print("| C11 | " + ", ".join(f"{k}={v:.4g}" for k, v in speed.items() if k != "calls") + note + " |"
              + " |" * len(seeds) + f" {'合格' if ok else '不合格'} |")
    else:
        print("| C11 | 未測定（--speed がない） |" + " |" * len(seeds))
    full = tuple(seeds) == tuple(sorted(FINAL_SEEDS)) and all(
        {r["i"] for r in rows if r["seed"] == sd and r["what"] == w} == set(range(n)) for sd in seeds for w, n in SCENES.items())
    print("C1〜C7・C9 と C11（測った場合）の合否:", "全部合格" if allpass else "不合格あり", "(最終の乱数、全部の場面)" if full else "(最終の乱数の全部の場面ではない)")
    print("報告だけの数字:")
    for sd in seeds:
        print(f"-- seed {sd}")
        for what, v in res[sd].items():
            if v["report"]:
                print(f"  {what}: {json.dumps(v['report'], ensure_ascii=False)}")
    if a.write:
        out = dict(criteria=CRIT, seeds={str(sd): res[sd] for sd in seeds}, speed=speed)
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "pose_cov.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
        print("wrote", RESULTS / "pose_cov.json")


# ------------------------------------------------------------------ 時間 (C11)
def _load_main(src):
    """main の saddletag（`src` は saddletag/ を含む dir）を別名 stmain で読む。"""
    import importlib.util
    d = Path(src) / "saddletag"
    sp = importlib.util.spec_from_file_location("stmain", d / "__init__.py", submodule_search_locations=[str(d)])
    mod = importlib.util.module_from_spec(sp)
    sys.modules["stmain"] = mod
    sp.loader.exec_module(mod)
    return mod


def cmd_speed(a):
    """C11。d.poses() と d.pose_cov() の呼び出し時間（各検出を 7 回、全部の呼び出しの中央値。pose_cov は poses を含む）。
    --main-src（main の saddletag/ を含む dir）があれば、detect と Tracker.update（K あり）を main と交互に測った比
    （各画像の中央値の比の中央値）と、Layout.pose の時間（main 相当と今）も測る。なければ detect_ratio、tracker_ratio は
    出さず、table は C11 を未測定（不合格）にする。1 スレッドで、ほかの計算がない Mac で単独に回すこと。"""
    rng = np.random.default_rng(a.seed)
    tp, tc = [], []
    for i in range(a.n):
        px = float(rng.choice([30, 55, 130]))
        tid, R0, t0 = _draw(rng, px, float(rng.choice(TILT)), 1.0, 2, 110.0)
        img = L.render([(tid, I3, Z3, SIZE)], R0, t0, 0.8, 2, rng, 110.0)
        ds = [d for d in st.detect(img) if d.id == tid]
        if len(ds) != 1:
            continue
        d = ds[0]
        for _ in range(7):
            a0 = time.perf_counter()
            d.poses(K, None, SIZE)
            a1 = time.perf_counter()
            d.pose_cov(K, None, SIZE)
            a2 = time.perf_counter()
            tp.append((a1 - a0) * 1000)
            tc.append((a2 - a1) * 1000)
    out = dict(calls=len(tp), poses_ms=float(np.median(tp)), pose_cov_ms=float(np.median(tc)),
               extra_ms=float(np.median(tc) - np.median(tp)))
    if a.main_src:
        sm = _load_main(a.main_src)
        import stmain.layout as ml
        rng = np.random.default_rng(777)
        cv2.setRNGSeed(777)
        c = time.perf_counter
        imgs = []
        for px in (30, 55, 130):
            for bl in (0.6, 1.5):
                tid, R0, t0 = _draw(rng, px, 20, bl, 2, 110.0)
                imgs.append([L.render([(tid, I3, Z3, SIZE)], R0, t0, bl, 2, rng, 110.0) for _ in range(6)])
        r = []
        for cl in imgs:
            for g in cl:
                m_, n_ = [], []
                for k in range(41):
                    for f, lst in ((sm.detect, m_), (st.detect, n_))[::1 if k % 2 else -1]:
                        t1 = c()
                        f(g)
                        lst.append(c() - t1)
                r.append((np.median(m_), np.median(n_)))
        r = np.array(r) * 1e3
        out["detect_main_ms"], out["detect_ratio"] = float(np.median(r[:, 0])), float(np.median(r[:, 1] / r[:, 0]))
        r = []
        for cl in imgs:
            m_, n_ = [], []
            for k in range(41):
                for mod, lst in ((sm, m_), (st, n_))[::1 if k % 2 else -1]:
                    T = mod.Tracker(K=K, size=SIZE)
                    T.update(cl[0])
                    for g in cl[1:]:
                        t1 = c()
                        T.update(g)
                        lst.append(c() - t1)
            r.append((np.median(m_), np.median(n_)))
        r = np.array(r) * 1e3
        out["tracker_main_ms"], out["tracker_ratio"] = float(np.median(r[:, 0])), float(np.median(r[:, 1] / r[:, 0]))
        r = []
        for i in range(12):
            img, lay, *_ = L.scene(777, i)
            A = st.detect(img)
            old = ml.Layout.__new__(ml.Layout)
            old.__dict__.update(lay.__dict__)
            m_, n_ = [], []
            for k in range(21):
                for mod, lst in ((old, m_), (lay, n_))[::1 if k % 2 else -1]:
                    t1 = c()
                    mod.pose(A, K)
                    lst.append(c() - t1)
            r.append((np.median(m_), np.median(n_)))
        r = np.array(r) * 1e3
        out["layout_pose_main_ms"], out["layout_pose_ms"] = float(np.median(r[:, 0])), float(np.median(r[:, 1]))
    print(out)
    if a.out:
        Path(a.out).write_text(json.dumps(out))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--what", choices=("single", "occ", "layout", "calib", "line"), default="single")
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--n", type=int, default=1000)
    r.add_argument("--offset", type=int, default=0)
    r.add_argument("--out", required=True)
    t = sub.add_parser("table")
    t.add_argument("files", nargs="+")
    t.add_argument("--speed", default="", help="speed の出力（C11）")
    t.add_argument("--write", action="store_true", help="benchmarks/results/pose_cov.json に書く")
    s = sub.add_parser("speed")
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--n", type=int, default=300)
    s.add_argument("--out", default="")
    s.add_argument("--main-src", default="", help="main の saddletag/ を含む dir（detect、Tracker.update、Layout.pose の比較）")
    a = ap.parse_args()
    {"run": cmd_run, "table": cmd_table, "speed": cmd_speed}[a.cmd](a)


if __name__ == "__main__":
    main()
