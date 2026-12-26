"""タグの配置 Layout で複数のタグから 1 つの姿勢を求める合成評価 (#228)。

場面（乱数ごとに 1 場面 = 1 枚の画像）: 640x480、f = 600、タグ 40 mm・すき間 10 mm。配置は 2x2・2x3 の平面と、
2 面が 90 度で交わる屋根形（各面 2 枚）。タグの一辺 16 / 22 / 30 / 45 px、ぼけ 0.6 / 1.2、ノイズ 2、背景 255 / 110 / 30、
傾き（平面 0〜60 度、屋根形 0〜30 度）、見せる枚数は乱数。背景は一様な明るさ、実機の画像は使わない。
場面 i の乱数は default_rng([seed, i]) で、部分に分けて回しても、全体を 1 本で回しても同じ場面になる。

測るもの（検出できたタグが 2 枚以上の場面）:
  - 1 枚ずつ: 同じ場面の各検出の Detection.pose() を配置の座標系へ移したもの
  - layout: Layout.pose
  - bad1: 検出が 3 枚以上の場面で、配置の 1 枚を 1 ピッチ（size + gap）ずらして渡す（ID の誤りの代わり）
  - pitch1.02 / pitch1.05: タグの中心の間隔（位置。gap ではない）を 1.02 / 1.05 倍にして渡す。size1.02: size だけ 1.02 倍
誤差は 回転（度）と 位置（真の距離に対する %）。

判定の規則 M1〜M9（本測定の前に固定、#228 の issue に掲載。値は design の表と同じ）は CRIT に書いてある。
各乱数ごとに満たすこと。M10（1 枚・0 枚・関係ない ID）は tests/test_layout.py、M12（今の動作）は既存の試験と差分で見る。
M11（時間）は speed で測る（この Mac、1 スレッド）。

  python benchmarks/eval_layout.py run   --seed S --n 1000 [--offset 0] --out 部分.jsonl
  python benchmarks/eval_layout.py table 部分1.jsonl 部分2.jsonl ... [--speed speed.json] [--write]
  python benchmarks/eval_layout.py speed [--out speed.json] [--n 300]

部分に分けるとき: 同じ --seed で --offset 0 / 1000 / 2000 と --n 1000 を 3 本（同時に 3 本まで）。
1 行 = 1 場面。table は seed ごとに集計して、全部の seed で満たしたものを合格とする。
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

cv2.setNumThreads(1)
RESULTS = Path(__file__).resolve().parent / "results"
M = st.M
W, H = 640, 480
F = 600.0
K = np.array([[F, 0, 319.5], [0, F, 239.5], [0, 0, 1]])
SIZE, GAP = 0.04, 0.01
PPM, SS = 16, 3
PX = (16, 22, 30, 45)
BLUR = (0.6, 1.2)
BG = (255, 110, 30)
KINDS = ("g22", "g23", "tent")
ROT_BAD = 5.0                      # 回転の「取り違え」とみなす角度

# 受け入れ基準（design.md の 5 節の表と同じ値）。キー = M 番号。
CRIT = {
    "M1": dict(bad=0.020, rel=0.4),                     # 2 枚以上: 5 度超が 2.0% 以下、かつ 1 枚ずつの 0.4 倍以下
    "M2": dict(med_rel=0.6),                            # 3 枚以上: 回転の中央値が 1 枚ずつの 0.6 倍以下
    "M3": dict(med_rel=1.0),                            # ちょうど 2 枚: 1 枚ずつ以下
    "M4": dict(pos_med_rel=0.3, pos_p95=1.0),           # 2 枚以上: 位置の中央値 0.3 倍以下、95% 点 1.0% 以下
    "M5": dict(bad=0.05, rel=0.5),                      # 16〜22 px、2 枚以上
    "M6": dict(bad=0.03, pos_med_rel=0.3),              # 屋根形、2 枚以上
    "M7": dict(bad=0.02, dropped=0.97, kept=0.97),      # 3 枚以上、1 枚ずらす
    "M8": dict(kept=0.995),                             # 外れなし、2 枚以上
    "M9": dict(bad=0.020, rel=0.4, med_rel=1.3),        # 中心の間隔 1.02 倍
}
M11_MS = 2.0
SCENES = 3000          # 乱数ごとの場面の数
FINAL_SEEDS = (640219, 731846)       # 最終の判定に使う乱数。この 2 つがそろったときだけ全部の合否を出す
NAMES = {"M9": "（中心の間隔 1.02 倍）"}


# ------------------------------------------------------------------ 場面
def rodr(v):
    return cv2.Rodrigues(np.asarray(v, float).reshape(3, 1))[0]


def logR(R):
    return cv2.Rodrigues(R)[0].ravel()


def render(tags, R, t, blur, noise, rng, bg):
    """tags: [(id, Rb, tb, size)]、配置の座標でのタグの姿勢。R, t: 配置 -> カメラ。3 倍で描いて縮め、ぼかし、ノイズを足す。"""
    Ks = K.copy()
    Ks[:2] *= SS
    Ks[0, 2] = SS * K[0, 2] + (SS - 1) / 2
    Ks[1, 2] = SS * K[1, 2] + (SS - 1) / 2
    img = np.full((H * SS, W * SS), bg, np.float32)
    for tid, Rb, tb, size in sorted(tags, key=lambda g: -(R @ g[2] + t)[2]):
        Rc, tc = R @ Rb, R @ tb + t
        u = size / M / PPM
        A = np.array([[u, 0, (0.5 / PPM - 1 - M / 2) * size / M], [0, u, (0.5 / PPM - 1 - M / 2) * size / M], [0, 0, 1]])
        G = Ks @ np.c_[Rc[:, 0], Rc[:, 1], tc] @ A
        c = cv2.perspectiveTransform(np.float64([[[0, 0]], [[PPM, 0]], [[0, PPM]]]), G).reshape(-1, 2)
        mpx = min(np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[2] - c[0]))
        tex = st.draw(tid, PPM, 1).astype(np.float32)
        mini = PPM / max(mpx, 1e-3)
        if mini > 1.2:
            tex = cv2.GaussianBlur(tex, (0, 0), 0.45 * mini)
        n = tex.shape[0]
        w = cv2.warpPerspective(tex, G, (W * SS, H * SS), flags=cv2.INTER_LINEAR, borderValue=-1)
        m = cv2.warpPerspective(np.ones((n, n), np.float32), G, (W * SS, H * SS), flags=cv2.INTER_LINEAR)
        img = img * (1 - m) + np.where(w < 0, 0, w) * m
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    if blur > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    img = img * 0.75 + 25
    if noise > 0:
        img = img + rng.normal(0, noise, img.shape)
    return np.clip(img + 0.5, 0, 255).astype(np.uint8)


def look_pose(rng, dist_m, tilt_deg, margin):
    """板の中心を画面の中ほどに置き、指定の傾き（向きは乱数）、面内回転も乱数。"""
    az, roll = rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi)
    R = rodr(np.array([np.cos(az), np.sin(az), 0.0]) * np.radians(tilt_deg)) @ rodr([0, 0, roll])
    u, v = rng.uniform(margin, W - margin), rng.uniform(margin, H - margin)
    return R, np.linalg.inv(K) @ np.array([u, v, 1.0]) * dist_m


def make_layout(kind, ids):
    if kind == "g22":
        return st.Layout.grid([ids[:2], ids[2:4]], SIZE, GAP)
    if kind == "g23":
        return st.Layout.grid([ids[:3], ids[3:6]], SIZE, GAP)
    pitch = SIZE + GAP
    tags = {}
    for f, sg in enumerate((-1, 1)):
        rv = np.array([0, sg * np.pi / 4, 0.0])
        Rf = rodr(rv)
        for j in range(2):
            tags[ids[2 * f + j]] = (rv, Rf @ np.array([sg * pitch * 0.5, (j - 0.5) * pitch, 0.0]), SIZE)
    return st.Layout(tags)


def variant(lay, fn):
    """配置の各タグ (R, t, size) を fn(id, R, t, size) で変えた Layout。"""
    out = {}
    for i in lay.ids:
        R, t, size = lay._tags[i]
        R, t, size = fn(i, R, t, size)
        out[i] = (cv2.Rodrigues(R)[0], t, size)
    return st.Layout(out)


def errs(p, R0, t0):
    if p is None:                                         # 使えるタグが 0 枚（同じ ID の 2 枚だけ、など）: 失敗として数える
        return [180.0, 100.0]
    return [float(np.degrees(np.linalg.norm(logR(rodr(p.rvec) @ R0.T)))),
            float(np.linalg.norm(p.tvec.ravel() - t0) / np.linalg.norm(t0) * 100)]


def single_pose(lay, d):
    """1 枚ずつ: Detection.pose() を配置の座標系へ移したもの。"""
    Rb, tb, size = lay._tags[d.id]
    r, t = d.pose(K, None, size)
    Rc = rodr(r) @ Rb.T
    return Rc, np.ravel(t) - Rc @ tb


def scene(seed, i):
    """場面 i（乱数 seed）の (画像, 配置、真の姿勢、見せたタグ、行の初期値)。"""
    rng = np.random.default_rng([seed, i])
    kind = str(rng.choice(KINDS))
    px = float(rng.choice(PX))
    blur = float(rng.choice(BLUR))
    ids = [int(v) for v in rng.choice(32, 6, replace=False)]
    lay = make_layout(kind, ids[:4] if kind != "g23" else ids[:6])
    tilt = float(rng.uniform(0, 60) if kind != "tent" else rng.uniform(0, 30))
    R0, t0 = look_pose(rng, F * SIZE / px, tilt, px * 2.2 + 10)
    nvis = int(rng.integers(2, len(lay.ids) + 1))
    vis = [int(v) for v in rng.choice(list(lay.ids), nvis, replace=False)]
    tags = []
    for tid in vis:
        Rb, tb, _ = lay._tags[tid]
        if (R0 @ Rb)[:, 2] @ (R0 @ tb + t0) > 0:          # 裏向きのタグは描かない
            tags.append((tid, Rb, tb, SIZE))
    bg = float(rng.choice(BG))
    img = render(tags, R0, t0, blur, 2, rng, bg)
    row = dict(seed=seed, i=i, bg=bg, kind=kind, px=px, blur=blur, tilt=tilt, nvis=len(tags))
    return img, lay, R0, t0, vis, row, rng


def run_scene(seed, i):
    img, lay, R0, t0, vis, row, rng = scene(seed, i)
    dets = st.detect(img)
    good = [d for d in dets if d.id in vis]
    row["ndet"] = len(good)
    if len(good) < 2:
        return row
    row["single"] = []
    for d in good:
        Rc, tc = single_pose(lay, d)
        row["single"].append([float(np.degrees(np.linalg.norm(logR(Rc @ R0.T)))),
                              float(np.linalg.norm(tc - t0) / np.linalg.norm(t0) * 100)])
    shown = {d.id for d in good}
    p = lay.pose(dets, K)                                 # 検出は全部渡す（見せていない ID の読み違いも混ざる）
    row["layout"] = errs(p, R0, t0)
    row["used"] = len([k for k in p.ids if k in shown]) if p else 0
    row["rejected"], row["scale"], row["rms"] = (len(p.rejected), p.scale, p.rms) if p else (0, 1.0, 0.0)
    if len(good) >= 3:                                    # 配置の 1 枚を 1 ピッチずらす
        j = good[int(rng.integers(len(good)))].id
        pitch = SIZE + GAP
        lay2 = variant(lay, lambda k, R, t, s: (R, t + R @ np.array([pitch, 0, 0]) if k == j else t, s))
        q = lay2.pose(dets, K)
        row["bad1"] = errs(q, R0, t0)
        row["bad1_dropped"] = bool(q is not None and j in q.rejected)
        row["bad1_good_kept"] = int(sum(1 for k in q.ids if k != j and k in shown)) if q else 0
        row["bad1_good"] = len(good) - 1
    for name, fn in (("pitch1.02", lambda k, R, t, s: (R, t * 1.02, s)), ("pitch1.05", lambda k, R, t, s: (R, t * 1.05, s)),
                     ("size1.02", lambda k, R, t, s: (R, t, s * 1.02))):
        q = variant(lay, fn).pose(dets, K)
        row[name] = errs(q, R0, t0)
        row[name + "_used"] = len([k for k in q.ids if k in shown]) if q else 0
    return row


def cmd_run(a):
    t0 = time.time()
    with open(a.out, "w") as f:
        for i in range(a.offset, a.offset + a.n):
            f.write(json.dumps(run_scene(a.seed, i)) + "\n")
            f.flush()
    print(f"seed {a.seed} scenes {a.offset}..{a.offset + a.n - 1}: {time.time() - t0:.0f} s -> {a.out}")


# ------------------------------------------------------------------ 集計と判定
def _arr(v):
    return np.asarray(list(v), float)


def _frac(v, thr=ROT_BAD):
    v = _arr(v)
    return float((v > thr).mean()) if len(v) else float("nan")


def _med(v):
    v = _arr(v)
    return float(np.median(v)) if len(v) else float("nan")


def judge(rows):
    """1 つの乱数の行から M1〜M9 の値と合否を作る。戻り値: {M: {"values": {...}, "pass": bool}}。"""
    D = [r for r in rows if r.get("ndet", 0) >= 2]
    out = {}

    def sing(S, k):
        return [s[k] for r in S for s in r["single"]]

    def lay(S, k, key="layout"):
        return [r[key][k] for r in S]

    def put(m, values, ok):
        out[m] = dict(values={k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in values.items()},
                      passed=bool(ok))

    # M1
    c = CRIT["M1"]
    b, sb = _frac(lay(D, 0)), _frac(sing(D, 0))
    put("M1", dict(scenes=len(D), bad=b, single_bad=sb, rel=b / sb if sb > 0 else float("inf") if b > 0 else 0.0),
        len(D) > 0 and b <= c["bad"] and b <= c["rel"] * sb)
    # M2
    S = [r for r in D if r["ndet"] >= 3]
    c = CRIT["M2"]
    m, ms = _med(lay(S, 0)), _med(sing(S, 0))
    put("M2", dict(scenes=len(S), med=m, single_med=ms, rel=m / ms), len(S) > 0 and m <= c["med_rel"] * ms)
    # M3
    S = [r for r in D if r["ndet"] == 2]
    c = CRIT["M3"]
    m, ms = _med(lay(S, 0)), _med(sing(S, 0))
    put("M3", dict(scenes=len(S), med=m, single_med=ms, rel=m / ms), len(S) > 0 and m <= c["med_rel"] * ms)
    # M4
    c = CRIT["M4"]
    pm, pms = _med(lay(D, 1)), _med(sing(D, 1))
    p95 = float(np.percentile(lay(D, 1), 95))
    put("M4", dict(scenes=len(D), pos_med=pm, single_pos_med=pms, rel=pm / pms, pos_p95=p95),
        len(D) > 0 and pm <= c["pos_med_rel"] * pms and p95 <= c["pos_p95"])
    # M5
    S = [r for r in D if r["px"] <= 22]
    c = CRIT["M5"]
    b, sb = _frac(lay(S, 0)), _frac(sing(S, 0))
    put("M5", dict(scenes=len(S), bad=b, single_bad=sb), len(S) > 0 and b <= c["bad"] and b <= c["rel"] * sb)
    # M6
    S = [r for r in D if r["kind"] == "tent"]
    c = CRIT["M6"]
    b = _frac(lay(S, 0))
    pm, pms = _med(lay(S, 1)), _med(sing(S, 1))
    put("M6", dict(scenes=len(S), bad=b, pos_med=pm, single_pos_med=pms, rel=pm / pms),
        len(S) > 0 and b <= c["bad"] and pm <= c["pos_med_rel"] * pms)
    # M7
    S = [r for r in D if "bad1" in r]
    c = CRIT["M7"]
    b = _frac(lay(S, 0, "bad1"))
    dr = float(np.mean([r["bad1_dropped"] for r in S])) if S else float("nan")
    kt = sum(r["bad1_good_kept"] for r in S) / max(1, sum(r["bad1_good"] for r in S))
    put("M7", dict(scenes=len(S), bad=b, dropped=dr, kept=kt),
        len(S) > 0 and b <= c["bad"] and dr >= c["dropped"] and kt >= c["kept"])
    # M8
    c = CRIT["M8"]
    kt = sum(r["used"] for r in D) / max(1, sum(r["ndet"] for r in D))
    put("M8", dict(scenes=len(D), kept=kt), len(D) > 0 and kt >= c["kept"])
    # M9
    c = CRIT["M9"]
    b, sb = _frac(lay(D, 0, "pitch1.02")), _frac(sing(D, 0))
    m, m0 = _med(lay(D, 0, "pitch1.02")), _med(lay(D, 0))
    put("M9", dict(scenes=len(D), bad=b, single_bad=sb, med=m, med_correct=m0, med_rel=m / m0),
        len(D) > 0 and b <= c["bad"] and b <= c["rel"] * sb and m <= c["med_rel"] * m0)
    return out


def report(rows):
    """合否のない数字（枚数ごと・背景ごとの内訳、pitch1.05、size1.02、scale の分布）。"""
    D = [r for r in rows if r.get("ndet", 0) >= 2]
    rep = {}

    def blk(S, key="layout"):
        if not S:
            return None
        return dict(scenes=len(S), rot_med=_med([r[key][0] for r in S]), rot_bad=_frac([r[key][0] for r in S]),
                    pos_med=_med([r[key][1] for r in S]), pos_p95=float(np.percentile([r[key][1] for r in S], 95)))

    for k in (2, 3, 4):
        S = [r for r in D if (r["ndet"] == k if k < 4 else r["ndet"] >= 4)]
        rep[f"ndet{'>=' if k == 4 else '='}{k}"] = dict(layout=blk(S), single_rot_bad=_frac([s[0] for r in S for s in r["single"]]),
                                                       single_rot_med=_med([s[0] for r in S for s in r["single"]]),
                                                       single_pos_med=_med([s[1] for r in S for s in r["single"]]))
    for bg in BG:
        rep[f"bg{int(bg)}"] = blk([r for r in D if r["bg"] == bg])
    for nm in ("pitch1.02", "pitch1.05", "size1.02"):
        rep[nm] = blk([r for r in D if nm in r], nm)
    sc = [r["scale"] for r in D]
    if sc:
        rep["scale"] = dict(median=float(np.median(sc)), p5=float(np.percentile(sc, 5)), p95=float(np.percentile(sc, 95)))
    return rep


def cmd_table(a):
    rows = [json.loads(line) for p in a.files for line in open(p) if line.strip()]
    seeds = sorted({r["seed"] for r in rows})
    res = {}
    for sd in seeds:
        S = [r for r in rows if r["seed"] == sd]
        ids = sorted(r["i"] for r in S)
        if len(set(ids)) != len(ids):
            sys.exit(f"seed {sd}: 同じ場面が重複している")
        res[sd] = dict(scenes=len(S), judge=judge(S), report=report(S))
    names = sorted(CRIT, key=lambda m: int(m[1:]))
    print("| 番号 | " + " | ".join(f"seed {sd} ({res[sd]['scenes']} 場面)" for sd in seeds) + " | 合否 |")
    print("|---|" + "---|" * (len(seeds) + 1))
    allpass = True
    for m in names:
        cells, ok = [], True
        for sd in seeds:
            j = res[sd]["judge"][m]
            ok &= j["passed"]
            cells.append(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in j["values"].items()
                                  if k != "scenes"))
        allpass &= ok
        print(f"| {m}{NAMES.get(m, '')} | " + " | ".join(cells) + f" | {'合格' if ok else '不合格'} |")
    speed = json.load(open(a.speed)) if a.speed else None
    if speed:
        ok = speed["median_ms"] <= M11_MS
        allpass &= ok
        cells = [f"median_ms={speed['median_ms']:.3g} p95_ms={speed['p95_ms']:.3g}"] + [""] * (len(seeds) - 1)
        print("| M11 | " + " | ".join(cells) + f" | {'合格' if ok else '不合格'} |")
    else:
        print("| M11 | 未測定（--speed がない） |" + " |" * len(seeds))
    full = (speed is not None and tuple(seeds) == tuple(sorted(FINAL_SEEDS))
            and all({r["i"] for r in rows if r["seed"] == sd} == set(range(SCENES)) for sd in seeds))
    allpass &= full
    print("全部の基準:", "合格" if allpass else "不合格" if full else f"判定できない（M11 と、乱数 {FINAL_SEEDS} だけの各 {SCENES} 場面が要る）")
    print("報告だけの数字:")
    for sd in seeds:
        print(f"-- seed {sd}")
        for k, v in res[sd]["report"].items():
            print(f"  {k}: {json.dumps(v, ensure_ascii=False)}")
    if a.write:
        out = dict(criteria=CRIT, m11_ms=M11_MS, seeds={str(sd): res[sd] for sd in seeds}, speed=speed, all_pass=bool(allpass))
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / "layout.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
        print("wrote", RESULTS / "layout.json")


# ------------------------------------------------------------------ 時間 (M11)
def cmd_speed(a):
    """6 枚が見える 2x3 の場面（傾きは乱数）での Layout.pose の時間。各場面を 7 回呼び、全部の呼び出しの中央値。"""
    lay = st.Layout.grid([[0, 1, 2], [3, 4, 5]], SIZE, GAP)
    rng = np.random.default_rng(a.seed)
    ts = []                                               # 全部の呼び出しの時間（場面ごとの最小は取らない）
    for _ in range(a.n):
        px = float(rng.choice([30, 45]))
        R0, t0 = look_pose(rng, F * SIZE / px, float(rng.uniform(0, 45)), px * 3.5)
        tags = [(i,) + lay._tags[i][:2] + (SIZE,) for i in lay.ids]
        dets = st.detect(render(tags, R0, t0, 0.8, 2, rng, 110.0))
        if len([d for d in dets if d.id in lay.ids]) != 6:
            continue
        for _ in range(7):
            t1 = time.perf_counter()
            lay.pose(dets, K)
            ts.append((time.perf_counter() - t1) * 1000)
    out = dict(calls=len(ts), median_ms=float(np.median(ts)), p95_ms=float(np.percentile(ts, 95)))
    print(out)
    if a.out:
        Path(a.out).write_text(json.dumps(out))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--n", type=int, default=1000)
    r.add_argument("--offset", type=int, default=0)
    r.add_argument("--out", required=True)
    t = sub.add_parser("table")
    t.add_argument("files", nargs="+")
    t.add_argument("--speed", default="", help="speed の出力（M11）")
    t.add_argument("--write", action="store_true", help="benchmarks/results/layout.json に書く")
    s = sub.add_parser("speed")
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--n", type=int, default=200)
    s.add_argument("--out", default="")
    a = ap.parse_args()
    {"run": cmd_run, "table": cmd_table, "speed": cmd_speed}[a.cmd](a)


if __name__ == "__main__":
    main()
