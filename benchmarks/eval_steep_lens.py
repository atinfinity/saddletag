"""`detect(..., lens=, tilted="steep")` の評価(#231, PR-A2)。魚眼の端で、`lens=` のビューの切り抜きの中の引き伸ばした読みが
何枚増やすか、何も壊さないか、いくらかかるかを、合成画像(synth_distort.py の光線追跡)で測る。

画像は bench_distortion.py と同じ作り方(モデル・帯・見かけの一辺 side)。同じ画像を 3 通りで読む:
  lens        detect(img, lens=L)
  lens_true   detect(img, lens=L, tilted=True)
  lens_steep  detect(img, lens=L, tilted="steep")        (lens_true に足すだけ)

サブコマンド(すべて 1 プロセス 1 条件。並列は呼び出し側で最大 4):
  gen    --seed S --model fisheye180 --band edge --side 60 --n 100 --out DIR   条件ごとの行(見込み角、読んだもの)
  fp     --kind bg|word3|word2|grid --seed S --n N --out DIR                  タグのない画像・別 ID の偽物の余分な検出
  digest --seed S --n N --out FILE                                             画像ごとの結果の要約(main との完全一致用)
  time   --kind edge60|edge120|center|bg --seed S --n N --out FILE            時間(1 スレッド、単独で実行する)
  agg    --dir DIR --seeds S ... --time FILE ... --digest-a FILE ... --digest-b FILE ... --tree-a NAME --tree-b NAME
                                                                                L1〜L6 の判定。--seeds 以外の乱数のファイルがある・行がない・
                                                                                条件がそろわない・件数が足りないときは失敗(終了コード 1)

裏向き(最大の見込み角が 89° 以上)のタグは検出率の分母から除く。見込み角の帯は、タグの 9x9 の格子点の見込み角の最大。
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import cv2
import saddletag as st
from saddletag import render as rd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench as B  # noqa: E402
import bench_distortion as bd  # noqa: E402
import synth_distort as sd  # noqa: E402

LOCK = os.environ.get("SPEED_LOCK", "")                 # この名前のファイルがある間は、gen / fp / digest は待つ(時間の測定とぶつけないため)
SQ = np.float64([[0, 0], [10, 0], [10, 10], [0, 10]])
MODES = ("lens", "lens_true", "lens_steep")
BACK = 89.0                                            # 最大の見込み角がこれ以上のタグは裏向き(読めない)
BANDS = ((0, 60), (60, 70), (70, 75), (75, 80), (80, 85), (85, BACK))
MIN_VISIBLE = 40                                       # L1・L2: 1 つの乱数・条件で、裏向きを除いて最低これだけの枚数
MIN_GEN, MIN_TIME, REPS = 150, 40, 3                    # 条件・乱数ごとの検出の枚数、種類・乱数ごとの時間の枚数と繰り返し(これより少ないと失敗)
MIN_LOW = 150                                          # L3: 見込み角 75° 未満の帯の最低枚数(乱数 1 つあたり、全条件の合計)
L5_MEDIAN, L5_P95 = 16.0, 24.0                         # L5: steep − lens だけの増加(ms。画像ごとに繰り返しの最小値どうしの差)の中央値と 95% 点の上限(種類ごと)
KINDS = ("edge60", "edge120", "center", "bg")
CELLS = [(m, "edge", s) for m in ("fisheye180", "fisheye150") for s in (60, 120)] + \
        [(m, "mid", s) for m in ("fisheye180", "fisheye150") for s in (60, 120)]


def _kw(mode, L):
    return dict(lens=L) if mode == "lens" else dict(lens=L, tilted=True) if mode == "lens_true" else dict(lens=L, tilted="steep")


def _digest(d):
    h = hashlib.sha1()
    for a in (d.corners, d.saddles, d.H, d.obj_modules):
        h.update(np.ascontiguousarray(a, np.float64).tobytes())
    for x in (d.id, d.hamming, d.score, d.blur, d.iso, d.fit):
        h.update(repr(x).encode())
    for name in ("_meas", "_remeas", "_plane"):
        v = getattr(d, name, None)
        if v is None:
            h.update(b"-")
        elif isinstance(v, tuple):
            h.update(np.ascontiguousarray(v[0], np.float64).tobytes() + np.ascontiguousarray(v[1], np.float64).tobytes())
        else:
            h.update(np.ascontiguousarray(v, np.float64).tobytes())
    return h.hexdigest()[:16]


def _digests(ds):
    return [_digest(d) for d in ds]


def _wait_lock():
    while os.path.exists(LOCK):
        time.sleep(5)


def _setup(seed, mname, band, side):
    ms = bd.models()
    mi = [m[0] for m in ms].index(mname)
    model = ms[mi][1]
    bi = list(bd.BANDS).index(band)
    si = list(bd.SIDES).index(side)
    rng = np.random.default_rng([seed, mi, bi, si])
    bg = rd.background(bd.W, bd.H, np.random.default_rng(seed))
    return model, bd.lib_lens(model), rng, bg


def _vmax(R, t):
    g = np.linspace(-.5, .5, 9) * B.SIZE
    P = np.array([[x, y, 0] for x in g for y in g]) @ R.T + np.ravel(t)
    return float(np.degrees(np.arccos(np.clip((P @ R[:, 2]) / np.linalg.norm(P, axis=1), -1, 1))).max())


def _score(ds, sid, gt, side):
    """(正しい読みの番号か None, 別 ID か場所違いの数)"""
    ok = [i for i, d in enumerate(ds) if d.id == sid and np.linalg.norm(d.corners.mean(0) - gt.mean(0)) < .4 * side]
    return (ok[0] if ok else None), len(ds) - len(ok)


def _cerr(d, gt):
    """四隅の誤差(px、最大)。四隅の順は ID の向きで決まり真値の順と同じとは限らないので、各隅に最も近い真値の隅との距離を使う。"""
    c = np.asarray(d.corners)
    return float(max(np.linalg.norm(gt - p, axis=1).min() for p in c))


def cmd_gen(a):
    cv2.setNumThreads(1)
    model, L, rng, bg = _setup(a.seed, a.model, a.band, a.side)
    rows = []
    for _ in range(a.n):
        _wait_lock()
        pose = bd.sample_pose(model, a.band, a.side, rng)
        if pose is None:
            break
        R, t, rho, uv = pose
        sid = int(rng.integers(0, len(st.CODES)))
        rng.integers(0, 250)
        cv2.setRNGSeed(int(rng.integers(1 << 30)))
        img, proj = sd.render_distorted(st.module_matrix(sid), B.SIZE, model, R, t, bg, blur=.7, noise=2.)
        gt = proj(SQ)
        row = dict(vmax=_vmax(R, t), sid=sid)
        for m in MODES:
            ds = st.detect(img, **_kw(m, L))
            i, wrong = _score(ds, sid, gt, a.side)
            row[m] = dict(ok=i is not None, wrong=wrong, n=len(ds), dig=_digests(ds), err=None if i is None else _cerr(ds[i], gt),
                          hit=None if i is None else _digest(ds[i]))
        rows.append(row)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(dict(seed=a.seed, model=a.model, band=a.band, side=a.side, n_asked=a.n, rows=rows),
              open(out / f"gen_{a.model}_{a.band}_{a.side}_{a.seed}.json", "w"))
    print("gen", a.model, a.band, a.side, a.seed, len(rows))


def _fake_mods(kind, rng):
    if kind == "grid":
        return np.pad(rng.integers(0, 2, (8, 8)).astype(np.uint8), 1)
    n_bits = {"word3": 3, "word2": 2}[kind]
    words = set()
    for r in st._ROTS:
        words |= {int(x) for x in r}
    while True:
        w = int(rng.integers(0, 65536))
        if min(bin(w ^ x).count("1") for x in words) == n_bits:
            break
    m = st.module_matrix(0).copy()
    bits = st._to_bits(w).reshape(4, 4)
    b0 = st._to_bits(int(st._ROTS[0][0])).reshape(4, 4)
    p = m.shape[0] // 2 - 4
    for r in range(4):
        for c in range(4):
            if bits[r, c] != b0[r, c]:
                m[p + 2 * r:p + 2 * r + 2, p + 2 * c:p + 2 * c + 2] ^= 1
    return m


def cmd_fp(a):
    """タグのない画像(bg)と偽物(word3: 辞書から 3 ビット違う、word2: 2 ビット違う、grid: 乱数の格子)に魚眼の端の姿勢で写す。
    lens_true と lens_steep の検出数を数える(余分 = lens_steep が足した数)。"""
    cv2.setNumThreads(1)
    ms = dict(bd.models())
    model = ms["fisheye180"]
    L = bd.lib_lens(model)
    rng = np.random.default_rng([a.seed, 7, ["bg", "word3", "word2", "grid"].index(a.kind)])
    tot = dict(n=0, true=0, steep=0, extra=0, lens=0, extra_ids=[])
    for k in range(a.n):
        _wait_lock()
        cv2.setRNGSeed(int(rng.integers(1 << 30)))
        if a.kind == "bg":
            img = rd.background(bd.W, bd.H, np.random.default_rng(int(rng.integers(1 << 30))))
            if k % 2:                                              # 画面の端に細かい模様を足した雑然とした背景
                img = cv2.add(img, (rng.integers(0, 40, img.shape)).astype(np.uint8))
        else:
            mods = _fake_mods(a.kind, rng)
            pose = bd.sample_pose(model, "edge", (60, 120)[k % 2], rng)
            if pose is None:
                continue
            R, t, _, _ = pose
            bg = rd.background(bd.W, bd.H, np.random.default_rng(int(rng.integers(1 << 30))))
            img, _ = sd.render_distorted(mods, B.SIZE, model, R, t, bg, blur=.7, noise=2.)
        d0 = st.detect(img, lens=L)
        d1 = st.detect(img, lens=L, tilted=True)
        d2 = st.detect(img, lens=L, tilted="steep")
        old = set(_digests(d1))
        extra = [d for d, g in zip(d2, _digests(d2)) if g not in old]
        tot["n"] += 1
        tot["lens"] += len(d0)
        tot["true"] += len(d1)
        tot["steep"] += len(d2)
        tot["extra"] += len(extra)
        tot["extra_ids"] += [int(d.id) for d in extra]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(dict(kind=a.kind, seed=a.seed, n_asked=a.n, **tot), open(out / f"fp_{a.kind}_{a.seed}.json", "w"))
    print("fp", a.kind, a.seed, {k: v for k, v in tot.items() if k != "extra_ids"})


def cmd_digest(a):
    """main と同じ結果かを画像ごとに照らす要約: lens= だけ、lens= なし(既定・True・"steep")、lens= と True。"""
    cv2.setNumThreads(1)
    out = {}
    cells = [("fisheye180", "edge", 60), ("fisheye180", "mid", 120), ("fisheye150", "edge", 120), ("wide", "edge", 120), ("none", "mid", 60)]
    for mname, band, side in cells:
        model, L, rng, bg = _setup(a.seed, mname, band, side)
        for k in range(a.n):
            _wait_lock()
            pose = bd.sample_pose(model, band, side, rng)
            if pose is None:
                break
            R, t, _, _ = pose
            sid = int(rng.integers(0, len(st.CODES)))
            rng.integers(0, 250)
            cv2.setRNGSeed(int(rng.integers(1 << 30)))
            img, _ = sd.render_distorted(st.module_matrix(sid), B.SIZE, model, R, t, bg, blur=.7, noise=2.)
            key = f"{mname}/{band}/{side}/{k}"
            out[key] = dict(lens=_digests(st.detect(img, lens=L)), lens_true=_digests(st.detect(img, lens=L, tilted=True)),
                            none=_digests(st.detect(img)), true=_digests(st.detect(img, tilted=True)),
                            steep=_digests(st.detect(img, tilted="steep")))
    cv2.setRNGSeed(a.seed)
    rng = np.random.default_rng(a.seed)
    for k in range(a.n):                                              # タグのない背景
        img = rd.background(bd.W, bd.H, np.random.default_rng(int(rng.integers(1 << 30))))
        L = bd.lib_lens(dict(bd.models())["fisheye180"])
        out[f"bg/{k}"] = dict(lens=_digests(st.detect(img, lens=L)), none=_digests(st.detect(img)), steep=_digests(st.detect(img, tilted="steep")),
                              lens_true=_digests(st.detect(img, lens=L, tilted=True)), true=_digests(st.detect(img, tilted=True)))
    json.dump(dict(src=st.__file__, seed=a.seed, rows=out), open(a.out, "w"))
    print("digest", a.seed, len(out), st.__file__)


def cmd_time(a):
    """画像の種類ごとに、同じ画像を lens / lens_true / lens_steep の順を回して読む時間(ms)。SPEED_LOCK は呼び出し側が置く。"""
    cv2.setNumThreads(1)
    ms = dict(bd.models())
    model = ms["fisheye180"]
    L = bd.lib_lens(model)
    band, side = dict(edge60=("edge", 60), edge120=("edge", 120), center=("center", 120), bg=(None, None))[a.kind]
    rng = np.random.default_rng([a.seed, 5])
    bg0 = rd.background(bd.W, bd.H, np.random.default_rng(a.seed))
    imgs = []
    for k in range(a.n):
        cv2.setRNGSeed(int(rng.integers(1 << 30)))
        if band is None:
            imgs.append(rd.background(bd.W, bd.H, np.random.default_rng(int(rng.integers(1 << 30)))))
            continue
        pose = bd.sample_pose(model, band, side, rng)
        R, t, _, _ = pose
        sid = int(rng.integers(0, len(st.CODES)))
        imgs.append(sd.render_distorted(st.module_matrix(sid), B.SIZE, model, R, t, bg0, blur=.7, noise=2.)[0])
    T = {m: [] for m in MODES}
    for rep in range(a.reps):
        for k, img in enumerate(imgs):
            order = MODES if (k + rep) % 2 == 0 else MODES[::-1]
            for m in order:
                t0 = time.perf_counter()
                st.detect(img, **_kw(m, L))
                T[m].append((k, rep, (time.perf_counter() - t0) * 1e3))
    json.dump(dict(kind=a.kind, seed=a.seed, n=a.n, reps=a.reps, T=T), open(a.out, "w"))
    print("time", a.kind, {m: round(float(np.median([x[2] for x in T[m]])), 2) for m in MODES})


# ---------------------------------------------------------------------------------------------- 集計
class Fail(Exception):
    pass


def _need(cond, msg):
    if not cond:
        raise Fail(msg)


def _rate(rows, m):
    return float(np.mean([r[m]["ok"] for r in rows]))


def agg(a):
    seeds = tuple(a.seeds)
    _need(len(seeds) >= 1 and len(set(seeds)) == len(seeds), "--seeds が空か重複している")
    _need(a.time and a.digest_a and a.digest_b and a.tree_a and a.tree_b, "--time, --digest-a, --digest-b, --tree-a, --tree-b が必要")
    d = Path(a.dir)
    cells = {}
    for f in sorted(d.glob("gen_*.json")):
        j = json.load(open(f))
        _need(j["seed"] in seeds, f"--seeds にない乱数のファイル: {f.name}")
        cells[(j["model"], j["band"], j["side"], j["seed"])] = j
    out, res = [], {}
    for mname, band, side in CELLS:
        for s in seeds:
            _need((mname, band, side, s) in cells, f"行がない: {mname} {band} {side} seed {s}")
    for k, j in cells.items():
        _need(len(j["rows"]) == j["n_asked"] and j["n_asked"] >= MIN_GEN, f"件数が足りない: {k} {len(j['rows'])}/{j['n_asked']} (最低 {MIN_GEN})")
    # L1・L2: 乱数ごとに +0.04 以上
    for label, side in (("L1", 60), ("L2", 120)):
        ok = True
        for s in seeds:
            rows = [r for r in cells[("fisheye180", "edge", side, s)]["rows"] if r["vmax"] < BACK]
            _need(len(rows) >= MIN_VISIBLE, f"{label} seed {s}: 裏向きを除いて {len(rows)} 枚 < {MIN_VISIBLE}")
            a0, at, a1 = _rate(rows, "lens"), _rate(rows, "lens_true"), _rate(rows, "lens_steep")
            good = a1 - a0 >= 0.04
            ok &= good
            out.append(f"{label} fisheye180 端 {side}px seed {s}: n={len(rows)} lens {a0:.2f} lens+True {at:.2f} lens+steep {a1:.2f} (+{a1 - a0:.2f}) {'ok' if good else 'NG'}")
        res[label] = bool(ok)
    # L3: 見込み角 75° 未満の帯(全条件の合計)。lens だけと lens+True のどちらと比べても検出が減らず、読めたタグの結果が lens+True と一致
    # ("steep" は True の見直しを含むので、lens だけとの違いは True の見直しの違い。その枚数は出すだけ)
    low = [r for j in cells.values() for r in j["rows"] if r["vmax"] < 75]
    _need(len(low) >= MIN_LOW * len(seeds), f"L3: 75° 未満の帯が {len(low)} 枚 < {MIN_LOW * len(seeds)}")
    l3 = {}
    for base in ("lens", "lens_true"):
        lost = sum(r[base]["ok"] and not r["lens_steep"]["ok"] for r in low)
        changed = sum(r[base]["ok"] and r["lens_steep"]["ok"] and r[base]["hit"] != r["lens_steep"]["hit"] for r in low)
        l3[base] = (lost, changed)
    gain = sum(r["lens_steep"]["ok"] and not r["lens_true"]["ok"] for r in low)
    res["L3"] = l3["lens"][0] == 0 and l3["lens_true"] == (0, 0)
    out.append(f"L3 見込み角 <75°: n={len(low)} lens {_rate(low, 'lens'):.3f} lens+True {_rate(low, 'lens_true'):.3f} lens+steep {_rate(low, 'lens_steep'):.3f} "
               f"lens だけと比べて 失った {l3['lens'][0]} 変わった {l3['lens'][1]}; lens+True と比べて 失った {l3['lens_true'][0]} 変わった {l3['lens_true'][1]}; "
               f"増えた {gain} {'ok' if res['L3'] else 'NG'}")
    # 足すだけ: 全画像で、lens+True の検出の並びが、値も順番も lens+steep の先頭にそのまま残る
    every = [r for j in cells.values() for r in j["rows"]]
    broke = sum(r["lens_steep"]["dig"][:len(r["lens_true"]["dig"])] != r["lens_true"]["dig"] for r in every)
    res["add_only"] = broke == 0
    out.append(f"足すだけ(全 {len(every)} 枚、lens+True の検出が lens+steep の先頭に値も順番も同じで残る): 崩れた {broke} {'ok' if broke == 0 else 'NG'}")
    # 帯ごとの表(参考)
    for lo, hi in BANDS:
        rows = [r for r in every if lo <= r["vmax"] < hi]
        if rows:
            out.append(f"   帯 {lo}-{hi}°: n={len(rows)} lens {_rate(rows, 'lens'):.2f} lens+True {_rate(rows, 'lens_true'):.2f} lens+steep {_rate(rows, 'lens_steep'):.2f}")
    # L4: 別 ID・場所違いが lens だけより増えない(lens+True より増えないことも見る)
    w = {m: sum(r[m]["wrong"] for r in every) for m in MODES}
    res["L4"] = w["lens_steep"] <= w["lens"] and w["lens_steep"] <= w["lens_true"]
    out.append(f"L4 別 ID・場所違いの読み(全 {len(every)} 枚): lens {w['lens']} lens+True {w['lens_true']} lens+steep {w['lens_steep']} {'ok' if res['L4'] else 'NG'}")
    # 四隅の誤差(増えた読み)
    ne = [r["lens_steep"]["err"] for r in every if r["lens_steep"]["ok"] and not r["lens_true"]["ok"]]
    if ne:
        out.append(f"   増えた読みの四隅の誤差 px(中央値/90%/最大): {np.median(ne):.2f} / {np.percentile(ne, 90):.2f} / {max(ne):.2f}  n={len(ne)}")
    # 誤検出: 種類ごとに、--seeds の乱数がすべてそろう
    fpd = {}
    for f in sorted(d.glob("fp_*.json")):
        j = json.load(open(f))
        _need(j["seed"] in seeds, f"--seeds にない乱数のファイル: {f.name}")
        _need(j["n_asked"] >= MIN_GEN and j["n"] >= 0.9 * j["n_asked"], f"fp 件数が足りない: {f.name} {j['n']}/{j['n_asked']}")
        fpd.setdefault(j["kind"], {})[j["seed"]] = j
    for kind in ("bg", "word3", "word2", "grid"):
        _need(kind in fpd and set(fpd[kind]) == set(seeds), f"fp 行がない: {kind} seeds {sorted(fpd.get(kind, {}))}")
        js = list(fpd[kind].values())
        n = sum(j["n"] for j in js)
        e = sum(j["extra"] for j in js)
        out.append(f"誤検出 {kind}: {n} 枚 lens {sum(j['lens'] for j in js)} lens+True {sum(j['true'] for j in js)} "
                   f"lens+steep {sum(j['steep'] for j in js)} 余分(lens+steep が足した) {e}")
        res["fp_" + kind] = e == 0 if kind in ("bg", "word3", "grid") else True
    # L5: 時間。画像ごとに繰り返しの最小値を取り(ほかの負荷の影響を除く)、種類ごとに、steep − lens だけ の増加(ms)の中央値 <= L5_MEDIAN かつ 95% 点 <= L5_P95
    inc, tseen = {}, []
    for f in a.time:
        _need(os.path.exists(f), f"時間の行がない: {f}")
        j = json.load(open(f))
        _need(j["kind"] in KINDS and j["seed"] in seeds, f"時間の種類か乱数が違う: {f}")
        T = j["T"]
        _need(all(len(T[m]) == j["n"] * j["reps"] for m in MODES) and j["n"] >= MIN_TIME and j["reps"] >= REPS,
              f"時間の件数が足りない: {f} (最低 {MIN_TIME} 枚 x {REPS} 回)")
        x = {(k, r): v for k, r, v in T["lens"]}
        y = {(k, r): v for k, r, v in T["lens_steep"]}
        _need(set(x) == set(y) and len(x) == j["n"] * j["reps"], f"時間の組がそろわない: {f}")
        tseen.append((j["kind"], j["seed"]))
        lo = {m: {} for m in MODES}
        for m in MODES:
            for k, _, v in T[m]:
                lo[m][k] = min(v, lo[m].get(k, v))
        inc.setdefault(j["kind"], []).append((np.array([lo["lens_steep"][k] - lo["lens"][k] for k in lo["lens"]]),
                                              [np.median(list(lo[m].values())) for m in MODES]))
    _need(sorted(tseen) == sorted((k, s) for k in KINDS for s in seeds), f"L5 の種類と乱数の組がそろわない: {sorted(tseen)}")
    res["L5"] = True
    for kind in KINDS:
        df = np.concatenate([x[0] for x in inc[kind]])
        med = np.mean([x[1] for x in inc[kind]], axis=0)
        m50, m95 = float(np.median(df)), float(np.percentile(df, 95))
        good = m50 <= L5_MEDIAN and m95 <= L5_P95
        res["L5"] &= good
        out.append(f"L5 {kind}: 画像 {len(df)} 枚 中央値 lens {med[0]:.1f} true {med[1]:.1f} steep {med[2]:.1f} ms | steep-lens 増加 中央値 {m50:.2f} 95% {m95:.2f} "
                   f"(基準 {L5_MEDIAN:g} / {L5_P95:g}) {'ok' if good else 'NG'}")
    res["L5"] = bool(res["L5"])
    # L6: 比べる作業ツリーとの画像ごとの完全一致(lens+True も含む 5 通りすべて)
    _need(len(a.digest_a) == len(a.digest_b) >= 1, "L6: digest の組がそろわない")
    rows_a, rows_b, dseeds = {}, {}, []
    for fa, fb in zip(a.digest_a, a.digest_b):
        A, Bj = json.load(open(fa)), json.load(open(fb))
        _need(a.tree_a in Path(A["src"]).parts and a.tree_b not in Path(A["src"]).parts, f"digest-a の元が {a.tree_a} でない: {A['src']}")
        _need(a.tree_b in Path(Bj["src"]).parts and a.tree_a not in Path(Bj["src"]).parts, f"digest-b の元が {a.tree_b} でない: {Bj['src']}")
        _need(A["seed"] == Bj["seed"] and A["seed"] in seeds and set(A["rows"]) == set(Bj["rows"]), f"L6 画像の組か乱数が違う: {fa}")
        dseeds.append(A["seed"])
        rows_a.update({(A["seed"], k): v for k, v in A["rows"].items()})
        rows_b.update({(Bj["seed"], k): v for k, v in Bj["rows"].items()})
    _need(sorted(dseeds) == sorted(seeds), f"L6 の乱数が --seeds と合わない: {sorted(dseeds)}")
    _need(len(rows_a) >= 150 * len(seeds), f"L6 件数が足りない: {len(rows_a)}")
    D5 = ("lens", "lens_true", "none", "true", "steep")
    _need(all(set(r) >= set(D5) for r in list(rows_a.values()) + list(rows_b.values())), "L6 の行に 5 通りがそろっていない")
    n_read = {m: sum(len(r[m]) > 0 for r in rows_a.values()) for m in D5}
    _need(n_read["lens"] >= 25 * len(seeds) and n_read["steep"] >= 25 * len(seeds), f"L6 読めた画像が少なすぎる: {n_read}")
    diff = {m: [key for key, ra in rows_a.items() if ra[m] != rows_b[key][m]] for m in D5}
    res["L6"] = not any(diff.values())
    out.append(f"L6 {a.tree_b} との一致: {len(rows_a)} 枚（読めた画像 {n_read}）。lens だけ・lens+True・lens なし・True・steep(lens なし)の違い "
               f"{ {m: len(v) for m, v in diff.items()} } {'ok' if res['L6'] else 'NG'}")
    print("\n".join(out))
    print(json.dumps(res))
    if not all(res.values()):
        raise Fail("NG: " + ", ".join(k for k, v in res.items() if not v))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--seed", type=int, required=True)
    g.add_argument("--model", required=True)
    g.add_argument("--band", required=True)
    g.add_argument("--side", type=int, required=True)
    g.add_argument("--n", type=int, default=MIN_GEN)
    g.add_argument("--out", required=True)
    f = sub.add_parser("fp")
    f.add_argument("--kind", required=True, choices=["bg", "word3", "word2", "grid"])
    f.add_argument("--seed", type=int, required=True)
    f.add_argument("--n", type=int, default=MIN_GEN)
    f.add_argument("--out", required=True)
    di = sub.add_parser("digest")
    di.add_argument("--seed", type=int, required=True)
    di.add_argument("--n", type=int, default=30)
    di.add_argument("--out", required=True)
    t = sub.add_parser("time")
    t.add_argument("--kind", required=True, choices=["edge60", "edge120", "center", "bg"])
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--n", type=int, default=MIN_TIME)
    t.add_argument("--reps", type=int, default=REPS)
    t.add_argument("--out", required=True)
    ag = sub.add_parser("agg")
    ag.add_argument("--dir", required=True)
    ag.add_argument("--seeds", type=int, nargs="+", required=True)
    ag.add_argument("--digest-a", dest="digest_a", nargs="+", required=True)
    ag.add_argument("--digest-b", dest="digest_b", nargs="+", required=True)
    ag.add_argument("--time", nargs="+", required=True)
    ag.add_argument("--tree-a", dest="tree_a", required=True, help="作業ツリーの名前(digest-a の src のパスの 1 要素。例 wtA2)")
    ag.add_argument("--tree-b", dest="tree_b", required=True, help="比べる側の名前(digest-b の src のパスの 1 要素。例 main)")
    a = ap.parse_args()
    try:
        if a.cmd == "agg":
            agg(a)
        else:
            {"gen": cmd_gen, "fp": cmd_fp, "digest": cmd_digest, "time": cmd_time}[a.cmd](a)
    except Fail as e:
        print("失敗:", e)
        sys.stdout.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)      # the comparison library that bench.py loads aborts in its destructor at interpreter exit; results are already saved
