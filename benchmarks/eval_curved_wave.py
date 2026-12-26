"""波打った紙の四隅（_curved._wave）の受け入れ基準 B1〜B12 を、main と同じ画像どうしで測って判定する評価 (#231)。

画像は (乱数, 条件, i) だけで決まる（noise は cv2.setRNGSeed で固定）。main と実装後は別のプロセスで同じ画像を作り、
画像の md5 が全部一致することを table が確かめる。画像は保存しない。
条件の組 = 形（平ら・円筒・波）× 擾乱（なし・ぼけ・動きぶれ・隠れ・雑音）× 大きさ 48 / 96 px × 傾き 0 / 45°（1280x720、タグ 1 枚）。
誤差は 4 隅の大きい方の距離（px）。正解は紙の上の四隅の投影（eval_paper_curve.geometry の gt）。

  PYTHONPATH=<main の src> python benchmarks/eval_curved_wave.py gen   --label main --seeds 777 --part 0/3 --out DIR
  PYTHONPATH=<実装後の src> python benchmarks/eval_curved_wave.py gen --label new  --seeds 777 --part 0/3 --out DIR
  PYTHONPATH=<実装後の src> python benchmarks/eval_curved_wave.py time --main <main の src> --out DIR/time.json
  python benchmarks/eval_curved_wave.py table --seeds 777 778 246801 --dir DIR --time DIR/time.json

gen は 1 つの (label, seed, part) を DIR/rows_<label>_<seed>.<part>.jsonl へ書く（1 行目は meta）。table は全部の seed の全部の part が
そろっていること、main と実装後が同じ画像であることを確かめ、B1〜B12 を判定する。B13（既存テスト）は pytest で見る。
終了コード: 0 = 全部合格、1 = 基準に届かないものがある、2 = データの欠け・空・違う乱数の混入・画像の不一致（判定しない）。
最終確認の乱数 FINAL_SEEDS は --final を付けたときだけ、調整用の乱数 TUNE_SEEDS は --final なしのときだけ使える。
"""
import argparse
import hashlib
import json
import os
import sys
import time
import zlib
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):    # numpy を読む前に 1 スレッドにする
    os.environ[_v] = "1"

import cv2  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_camera_still as ec  # noqa: E402
import eval_defocus as ed  # noqa: E402
import eval_paper_curve as pc  # noqa: E402
import saddletag as st  # noqa: E402

cv2.setNumThreads(1)
TUNE_SEEDS = (777, 778, 246801)          # 調整用
FINAL_SEEDS = (518903, 736241)           # 最終確認用（--final のときだけ）
N_FINAL, N_FLAT_FINAL = 40, 100          # 最終確認の最低の枚数
N_DEFAULT, N_FLAT_DEFAULT = 40, 40       # 1 条件の組あたりの枚数（最終確認は平らな組 100）
HIT_R = 0.3                              # 検出の中心が正解の中心から一辺のこの倍以内
WAVES = ("wave0.02/0.5@0", "wave0.02/0.5@45", "wave0.01/0.5@0")
SIZE_TILT = ((96, 0), (96, 45), (48, 0), (48, 45))
CYLS = ("cyl+0.4@0", "cyl-0.8@45", "cyl+0.8@0")
CYL_AT = ((48, 0), (96, 0), (96, 45))
FLAT_PERT = ("blur1", "blur2", "mot9")
NOISE_PERT = ("noise5", "noise10")
BAD_PX = 0.1                             # B8 / B10: これを超えて悪くなった画像は 0
TIME_EXTRA_MS = 0.15                     # B12


def _groups():
    g = []                                                                    # (形, 擾乱, 大きさ, 傾き)
    g += [(w, "", s, t) for w in WAVES for s, t in SIZE_TILT]                  # B1〜B7（B8 にも入る）
    g += [(w, "", 96, 0) for w in ("wave0.01/1@0", "wave0.02/1@0")]
    g += [(c, "", s, t) for c in CYLS for s, t in CYL_AT]
    g += [("flat", "", s, t) for s, t in SIZE_TILT]
    g += [("flat", "occ8", s, t) for s, t in SIZE_TILT] + [("wave0.02/0.5@0", "occ8", 96, 0)]
    g += [("flat", p, s, t) for p in FLAT_PERT for s, t in SIZE_TILT]          # B9
    g += [("flat", p, s, t) for p in NOISE_PERT for s, t in SIZE_TILT]         # B10
    return g


GROUPS = _groups()
assert len(set(GROUPS)) == len(GROUPS)


def key_of(g):
    return "%s|%s|%d|%d" % g


def n_of(g, n, n_flat):
    return n_flat if g[0] == "flat" else n


def cond_of(shape):
    if shape == "flat":
        return None
    if shape in pc.COND:
        return pc.COND[shape]
    a, phi = shape.split("@")
    amp, per = a[4:].split("/")
    return pc._cond("wave", (float(amp), float(per)), int(phi))


# ---------------------------------------------------------------- 画像
def _perturb(im, pert, gt, size, rng):
    if pert.startswith("blur"):
        return cv2.GaussianBlur(im, (0, 0), float(pert[4:]))
    if pert.startswith("mot"):
        n = int(pert[3:])
        k = np.zeros((n, n), np.float32)
        a, c = rng.uniform(0, np.pi), (n - 1) / 2
        cv2.line(k, (int(round(c - c * np.cos(a))), int(round(c - c * np.sin(a)))),
                 (int(round(c + c * np.cos(a))), int(round(c + c * np.sin(a)))), 1)
        return cv2.filter2D(im, -1, k / k.sum())
    if pert.startswith("occ"):           # 指やテープ: 辺か角の上の円（一辺の p%）
        s, f = int(rng.integers(4)), rng.uniform(0, 1)
        c = gt[s] * (1 - f) + gt[(s + 1) % 4] * f
        im = im.copy()
        cv2.circle(im, tuple(int(v) for v in np.round(c * 16)), int(16 * size * float(pert[3:]) / 100),
                   float(rng.choice([40., 120, 200])), -1, cv2.LINE_AA, 4)
        return im
    return im


def make_image(seed, g, i, W=pc.W0, H=pc.H0):
    """(uint8 画像, 正解 dict, タグの id)。紙が 85 度を超えて寝る画像は None。"""
    shape, pert, size, tilt = g
    cond = cond_of(shape)
    sc, ids, phi0, sign = pc.scene_of(seed, size, tilt, i, W, H)
    geo = pc.geometry(sc, cond, phi0, sign, 10)
    if cond and geo["graz"] > pc.GRAZING_DEG:
        return None
    tid = ids["SaddleTag"]
    im = pc.render_curved(ed.modules_of("SaddleTag", tid), sc, geo["prof"], geo["phi"], geo["light"])
    rng = np.random.default_rng([seed, i, size, zlib.crc32(key_of(g).encode())])
    im = _perturb(im, pert, geo["gt"], size, rng)
    sigma = float(pert[5:]) if pert.startswith("noise") else pc.SIGMA
    return ec.to_u8(im + pc.noise_for(sc["bg"].shape, size, tilt, i, 0, sigma)), geo, tid


def _h(*a):
    m = hashlib.md5()
    for x in a:
        m.update(np.ascontiguousarray(x, np.float64).tobytes() if not isinstance(x, (bytes, str)) else (x if isinstance(x, bytes) else x.encode()))
    return m.hexdigest()


def read_row(seed, g, i, det=None):
    """1 枚を読んだ行。det(img, **kw) は検出関数（省略は st.detect）。"""
    det = det or st.detect
    made = make_image(seed, g, i)
    row = dict(key=key_of(g), seed=seed, i=i)
    if made is None:
        return dict(row, skip=True)
    img, geo, tid = made
    size = g[2]
    ds = det(img)
    ds_nc = det(img, curved=False)
    ok = [d for d in ds if d.id == tid and np.linalg.norm(d.corners.mean(0) - geo["center"]) < HIT_R * size]
    row.update(skip=False, md5=hashlib.md5(img.tobytes()).hexdigest(), hit=bool(ok),
               dsig=[_h(str(d.id), np.asarray(d.H, float), np.asarray(d.saddles, float)) for d in ds],
               adopted=[bool(not np.allclose(d.corners, d._plane, atol=0, rtol=0)) for d in ds],
               csig=[_h(np.asarray(d.corners, float)) for d in ds],
               ncsig=[_h(str(d.id), np.asarray(d.corners, float)) for d in ds_nc])
    if ok:
        d = ok[0]
        row.update(corners=np.asarray(d.corners, float).tolist(), err=float(np.linalg.norm(d.corners - geo["gt"], axis=1).max()),
                   err_plane=float(np.linalg.norm(d._plane - geo["gt"], axis=1).max()))
    return row


# ---------------------------------------------------------------- gen
def _check_seeds(seeds, final):
    allowed = FINAL_SEEDS if final else TUNE_SEEDS
    bad = [s for s in seeds if s not in allowed]
    if bad or not seeds or len(set(seeds)) != len(seeds):
        sys.exit(f"乱数 {bad or seeds} は使えない（{'最終確認用' if final else '調整用'}は {allowed}）")


def _check_n(n, n_flat, final):
    """最終確認は、決めた枚数（1 組 40 枚以上、平らな組は 100 枚以上）でなければ始めない・判定しない。"""
    if final and (n < N_FINAL or n_flat < N_FLAT_FINAL):
        sys.exit(f"--final は --n {N_FINAL} 以上、--n-flat {N_FLAT_FINAL} 以上が要る（今は {n}、{n_flat}）")


def rows_path(out, label, seed, part):
    return Path(out) / f"rows_{label}_{seed}.{part[0]}of{part[1]}.jsonl"


def parse_part(s):
    k, _, m = s.partition("/")
    k, m = int(k), int(m)
    if not 0 <= k < m:
        sys.exit(f"--part {s}: k/m（0 <= k < m）で指定する")
    return k, m


def apply_set(items):
    """調べ用: _curved の WAVE_* 定数を一時的に変える（--set WAVE_SIG=4）。table は変えた行を受け付けない。"""
    from saddletag import _curved
    for it in items or ():
        name, _, v = it.partition("=")
        if not name.startswith("WAVE_") or not hasattr(_curved, name):
            sys.exit(f"--set {it}: _curved の WAVE_* だけ変えられる")
        setattr(_curved, name, float(v))


def cmd_gen(a):
    _check_seeds(a.seeds, a.final)
    _check_n(a.n, a.n_flat, a.final)
    apply_set(a.set)
    part = parse_part(a.part)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    mine = [g for j, g in enumerate(GROUPS) if j % part[1] == part[0] and (not a.only or a.only in key_of(g))]
    for seed in a.seeds:
        path = rows_path(a.out, a.label, seed, part)
        meta = dict(meta=True, label=a.label, seed=seed, part=list(part), n=a.n, n_flat=a.n_flat, only=a.only or "", set=list(a.set or ()),
                    src=str(Path(st.__file__).resolve()), keys=[key_of(g) for g in mine])
        t0 = time.time()
        with open(str(path) + ".tmp", "w") as f:
            f.write(json.dumps(meta) + "\n")
            for g in mine:
                for i in range(n_of(g, a.n, a.n_flat)):
                    f.write(json.dumps(read_row(seed, g, i)) + "\n")
        os.replace(str(path) + ".tmp", path)
        print(f"{path.name}: {sum(n_of(g, a.n, a.n_flat) for g in mine)} 枚 {time.time() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------- time
def load_main(src):
    """main の src を `saddletag_main` という名前で読む（同じプロセスで交互に測るため）。"""
    import importlib.util
    init = Path(src) / "saddletag" / "__init__.py"
    spec = importlib.util.spec_from_file_location("saddletag_main", init, submodule_search_locations=[str(init.parent)])
    m = importlib.util.module_from_spec(spec)
    sys.modules["saddletag_main"] = m
    spec.loader.exec_module(m)
    if Path(m.__file__).resolve() == Path(st.__file__).resolve():
        sys.exit("--main が実装後と同じソースを指している")
    return m


def cmd_time(a):
    _check_seeds([a.seed], a.final)
    old = load_main(a.main)
    out = {}
    for name, g in (("flat96", ("flat", "", 96, 0)), ("wave96", ("wave0.02/0.5@0", "", 96, 0))):
        imgs = []
        i = 0
        while len(imgs) < a.imgs:
            m = make_image(a.seed, g, i)
            i += 1
            if m is not None:
                imgs.append(m[0])
        for im in imgs[:2]:                                              # 温め
            old.detect(im)
            st.detect(im)
        T = {"main": [], "new": []}
        for rep in range(a.reps):
            for im in imgs:
                for w in ((old, "main"), (st, "new")) if rep % 2 == 0 else ((st, "new"), (old, "main")):
                    t = time.perf_counter()
                    w[0].detect(im)
                    T[w[1]].append(time.perf_counter() - t)
        out[name] = {k: float(np.median(v) * 1e3) for k, v in T.items()} | dict(n=len(T["main"]))
        out[name]["diff"] = out[name]["new"] - out[name]["main"]
    out["env"] = dict(seed=a.seed, imgs=a.imgs, reps=a.reps, threads=os.environ.get("OMP_NUM_THREADS"),
                      new=str(Path(st.__file__).resolve()), main=str(Path(old.__file__).resolve()))
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


# ---------------------------------------------------------------- table
class DataError(Exception):
    pass


def load_rows(d, label, seeds, n, n_flat):
    """{seed: {key: {i: row}}}。欠け・空・違う乱数・重複・part の食い違いは DataError。"""
    d = Path(d)
    files = sorted(d.glob(f"rows_{label}_*.jsonl"))
    if not files:
        raise DataError(f"{d} に rows_{label}_*.jsonl がない")
    seen = {int(f.name.split("_")[2].split(".")[0]) for f in files}
    if seen != set(seeds):
        raise DataError(f"{label}: ディレクトリの乱数 {sorted(seen)} が --seeds {sorted(seeds)} と違う")
    out = {}
    for seed in seeds:
        parts = {}
        for f in sorted(d.glob(f"rows_{label}_{seed}.*of*.jsonl")):
            lines = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
            if not lines or not lines[0].get("meta"):
                raise DataError(f"{f.name}: 空か meta がない")
            meta, body = lines[0], lines[1:]
            if meta["label"] != label or meta["seed"] != seed or meta["n"] != n or meta["n_flat"] != n_flat or meta["only"] or meta["set"]:
                raise DataError(f"{f.name}: meta が合わない {({k: v for k, v in meta.items() if k != 'keys'})}")
            k, m = meta["part"]
            if (k, m) in parts or f.name != rows_path("", label, seed, (k, m)).name:
                raise DataError(f"{f.name}: part の重複か名前の食い違い")
            want = [g for j, g in enumerate(GROUPS) if j % m == k]
            if meta["keys"] != [key_of(g) for g in want] or len(body) != sum(n_of(g, n, n_flat) for g in want):
                raise DataError(f"{f.name}: 条件の組か枚数が合わない")
            for r in body:
                if r["seed"] != seed or r["key"] not in meta["keys"]:
                    raise DataError(f"{f.name}: 違う乱数か条件の行が混ざっている")
            parts[(k, m)] = (meta, body)
        ms = {m for _, m in parts}
        if len(ms) != 1 or {k for k, _ in parts} != set(range(ms.copy().pop())):
            raise DataError(f"{label} seed {seed}: part がそろっていない {sorted(parts)}")
        by = {}
        for meta, body in parts.values():
            for r in body:
                if r["i"] in by.setdefault(r["key"], {}):
                    raise DataError(f"{label} seed {seed} {r['key']} i={r['i']} が重複している")
                by[r["key"]][r["i"]] = r
        for g in GROUPS:
            if set(by.get(key_of(g), {})) != set(range(n_of(g, n, n_flat))):
                raise DataError(f"{label} seed {seed} {key_of(g)}: 枚数が合わない")
        out[seed] = by
        out[seed, "src"] = sorted({m["src"] for m, _ in parts.values()})
    return out


def _q(x):
    return (float(np.percentile(x, 50)), float(np.percentile(x, 90))) if len(x) else (float("nan"), float("nan"))


def pair(R0, R1, seed, key):
    """main と実装後で、どちらも読めた画像の (誤差 main, 誤差 new, 行 main, 行 new)。"""
    a, b = R0[seed][key], R1[seed][key]
    ii = [i for i in sorted(a) if not a[i]["skip"] and a[i]["hit"] and b[i]["hit"]]
    return (np.array([a[i]["err"] for i in ii]), np.array([b[i]["err"] for i in ii]), [a[i] for i in ii], [b[i] for i in ii])


def judge(R0, R1, seeds, n, n_flat, tm=None):
    """[(番号, 基準, main, 実装後, 合否)] と、合否 {番号: bool | None}。"""
    rows, ok = [], {}

    def add(b, crit, vmain, vnew, passed):
        rows.append((b, crit, vmain, vnew, passed))
        ok[b] = passed

    def stat(keys):          # 乱数ごと・条件ごとの (main, new) の中央値 / 90% 点
        out = []
        for s in seeds:
            for k in keys:
                e0, e1, _, _ = pair(R0, R1, s, k)
                out.append((s, k, len(e0), _q(e0), _q(e1)))
        return out

    def fmt(v):
        return "/".join(f"{x:.2f}" for x in v)

    def span(S, i):
        return fmt((min(x[3 + i][0] for x in S), max(x[3 + i][0] for x in S))) + "(中央値 最小/最大)"

    def p90(S, i):
        return " 90%%点最大 %.2f" % max(x[3 + i][1] for x in S)

    def kk(w, s, t, p=""):
        return f"{w}|{p}|{s}|{t}"
    W0, W45, W01 = WAVES
    # B1〜B7
    S = stat([kk(W0, 96, 0)])
    add("B1", "波 .02/.5/0° 96 px 傾き 0°: 0.40 / 0.80 以下", span(S, 0), span(S, 1) + p90(S, 1),
        all(x[4][0] <= .40 and x[4][1] <= .80 for x in S))
    S = stat([kk(W45, 96, 0)])
    add("B2", "波 .02/.5/45° 96 px 傾き 0°: 0.25 / 0.40 以下", span(S, 0), span(S, 1) + p90(S, 1),
        all(x[4][0] <= .25 and x[4][1] <= .40 for x in S))
    S = stat([kk(W45, 96, 45)])
    add("B3", "波 .02/.5/45° 96 px 傾き 45°: 中央値 0.50 以下、90% 点は main 以下", span(S, 0) + p90(S, 0),
        span(S, 1) + p90(S, 1), all(x[4][0] <= .50 and x[4][1] <= x[3][1] for x in S))
    S = stat([kk(W0, 96, 45)])
    add("B4", "波 .02/.5/0° 96 px 傾き 45°: 中央値・90% 点とも main 以下", span(S, 0) + p90(S, 0),
        span(S, 1) + p90(S, 1), all(x[4][0] <= x[3][0] and x[4][1] <= x[3][1] for x in S))
    S = stat([kk(W0, 48, 0), kk(W45, 48, 0)])
    add("B5", "波 .02/.5（0° と 45°）48 px 傾き 0°: 中央値 0.18 以下", span(S, 0), span(S, 1), all(x[4][0] <= .18 for x in S))
    S96 = stat([kk(W01, 96, 0)])
    S45 = stat([kk(W01, 96, 45)])
    add("B6", "波 .01/.5/0° 96 px 傾き 0° と 45°: 中央値 0.35、0.45 以下", span(S96, 0) + " ; " + span(S45, 0), span(S96, 1) + " ; " + span(S45, 1),
        all(x[4][0] <= .35 for x in S96) and all(x[4][0] <= .45 for x in S45))
    S = stat([kk(w, 48, 45) for w in WAVES])
    add("B7", "48 px 傾き 45°（3 つの波）: 中央値が main + 0.03 以下", span(S, 0), span(S, 1),
        all(x[4][0] <= x[3][0] + .03 for x in S))
    # B8: 波・円筒・平ら・隠れ 8%（擾乱は隠れだけ）
    keys8 = [key_of(g) for g in GROUPS if g[1] in ("", "occ8")]
    worse, tot, mx = [], 0, 0.0
    for s in seeds:
        for k in keys8:
            e0, e1, _, _ = pair(R0, R1, s, k)
            tot += len(e0)
            mx = max(mx, float((e1 - e0).max(initial=0.0)))
            worse += [(s, k) for _ in range(int((e1 > e0 + BAD_PX).sum()))]
    add("B8", "波・円筒・平ら・隠れ 8%: 0.1 px を超えて悪くなる画像 0", f"{tot} 枚", f"悪化 {len(worse)} 枚 最大 +{mx:.2f} px", not worse)
    # B9: 完全一致
    keys9 = [key_of(g) for g in GROUPS if g[1] in FLAT_PERT]
    diff, tot = 0, 0
    for s in seeds:
        for k in keys9:
            _, _, a, b = pair(R0, R1, s, k)
            tot += len(a)
            diff += sum(x["corners"] != y["corners"] for x, y in zip(a, b))
    add("B9", "平ら + ぼけ 1〜2 px、動きぶれ 9 px: 四隅が main と完全に一致", f"{tot} 枚", f"違う {diff} 枚", tot > 0 and diff == 0)
    # B10: 雑音
    parts = []
    for p in NOISE_PERT:
        w, t, mx = 0, 0, 0.0
        for s in seeds:
            for k in [key_of(g) for g in GROUPS if g[1] == p]:
                e0, e1, _, _ = pair(R0, R1, s, k)
                t += len(e0)
                w += int((e1 > e0 + BAD_PX).sum())
                mx = max(mx, float((e1 - e0).max(initial=0.0)))
        parts.append((p, t, w, mx))
    add("B10", "平ら + 雑音 σ5 と σ10（48・96 px、傾き 0°・45°）: 0.1 px を超えて悪くなる画像 0", " ".join(f"{p}:{t} 枚" for p, t, _, _ in parts),
        " ".join(f"{p}:悪化 {w} 最大+{m:.2f}" for p, _, w, m in parts), all(t > 0 and w == 0 for _, t, w, _ in parts))
    # B11: 検出の集合
    bad, tot, adopted = [], 0, 0
    for s in seeds:
        for g in GROUPS:
            k = key_of(g)
            for i in range(n_of(g, n, n_flat)):
                a, b = R0[s][k][i], R1[s][k][i]
                if a["skip"] != b["skip"]:
                    bad.append((s, k, i, "skip"))
                if a["skip"]:
                    continue
                tot += 1
                if a["md5"] != b["md5"]:
                    raise DataError(f"seed {s} {k} i={i}: main と実装後で画像が違う")
                if a["hit"] != b["hit"] or a["dsig"] != b["dsig"] or a["ncsig"] != b["ncsig"]:
                    bad.append((s, k, i, "検出の集合・H・saddles・curved=False の四隅"))
                for x, y, c0, c1 in zip(a["adopted"], b["adopted"], a["csig"], b["csig"]):
                    if x:
                        adopted += 1
                        if not y or c0 != c1:
                            bad.append((s, k, i, "今の補正の四隅"))
    add("B11", "検出の集合（ID・H・saddles・curved=False の四隅）が全部一致、今の補正が採用された四隅も一致",
        f"{tot} 枚（今の補正の採用 {adopted} 件）", f"食い違い {len(bad)} 件" + (f" 例 {bad[:2]}" if bad else ""), tot > 0 and not bad)
    # B12
    if tm is None:
        add("B12", f"時間 detect の中央値の差 {TIME_EXTRA_MS} ms 以下", "未測定", "未測定", None)
    else:
        d = [tm[k]["diff"] for k in ("flat96", "wave96")]
        add("B12", f"時間 detect の中央値の差 {TIME_EXTRA_MS} ms 以下（平ら 96 px・波 96 px）",
            " / ".join(f"{tm[k]['main']:.2f} ms" for k in ("flat96", "wave96")), " / ".join(f"{tm[k]['new']:.2f} ms" for k in ("flat96", "wave96")),
            all(x <= TIME_EXTRA_MS for x in d))
    add("B13", "既存テスト変更なしで全部通る", "pytest で見る", "pytest で見る", None)
    return rows, ok


def detail(R0, R1, seeds):
    """条件ごとの参考値（判定しない）: 乱数ごとの中央値 / 90% 点 main -> 実装後と、四隅が変わった枚数・悪化の枚数。"""
    lines = []
    for g in GROUPS:
        k = key_of(g)
        cells, ch, wo = [], 0, 0
        for s in seeds:
            e0, e1, a, b = pair(R0, R1, s, k)
            cells.append(f"{s}: n{len(e0)} {_q(e0)[0]:.2f}/{_q(e0)[1]:.2f} -> {_q(e1)[0]:.2f}/{_q(e1)[1]:.2f}")
            ch += sum(x["corners"] != y["corners"] for x, y in zip(a, b))
            wo += int((e1 > e0 + BAD_PX).sum())
        lines.append(f"{k:34s} 変化 {ch:3d} 悪化 {wo:2d} | " + " | ".join(cells))
    return lines


def cmd_table(a):
    _check_seeds(a.seeds, a.final)
    _check_n(a.n, a.n_flat, a.final)
    try:
        R0 = load_rows(a.dir, "main", a.seeds, a.n, a.n_flat)
        R1 = load_rows(a.dir, "new", a.seeds, a.n, a.n_flat)
        for s in a.seeds:
            if set(R0[s, "src"]) & set(R1[s, "src"]):
                raise DataError(f"seed {s}: main と実装後が同じソース {R0[s, 'src']}")
        tm = None
        if a.time:
            tm = json.loads(Path(a.time).read_text())
            if not all(k in tm and tm[k].get("n", 0) > 0 for k in ("flat96", "wave96")):
                raise DataError(f"{a.time}: 時間のデータが空か欠けている")
        rows, ok = judge(R0, R1, a.seeds, a.n, a.n_flat, tm)
        lines = detail(R0, R1, a.seeds)
    except DataError as e:
        print("データの誤り:", e, file=sys.stderr)
        sys.exit(2)
    except KeyError as e:
        print("データの誤り: 欠けた項目", e, file=sys.stderr)
        sys.exit(2)
    print(f"乱数 {a.seeds}、1 組 {a.n} 枚（平ら {a.n_flat} 枚）、四隅の誤差の大きい方 px")
    print("| 番号 | 基準 | main | 実装後 | 合否 |")
    print("|---|---|---|---|---|")
    for b, crit, m0, m1, p in rows:
        print(f"| {b} | {crit} | {m0} | {m1} | {'未測定' if p is None else '合格' if p else '不合格'} |")
    print()
    print("\n".join(lines))
    if any(p is False for p in ok.values()):
        sys.exit(1)
    sys.exit(0 if all(p for b, p in ok.items() if b != "B13") else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--label", choices=("main", "new"), required=True)
    g.add_argument("--seeds", type=int, nargs="+", required=True)
    g.add_argument("--part", default="0/1")
    g.add_argument("--n", type=int, default=N_DEFAULT)
    g.add_argument("--n-flat", type=int, default=N_FLAT_DEFAULT)
    g.add_argument("--only", default="", help="条件の組の名前に含まれる文字列（調べ用。table は受け付けない）")
    g.add_argument("--set", nargs="*", help="調べ用: WAVE_SIG=4 のように _curved の定数を変える（table は受け付けない）")
    g.add_argument("--final", action="store_true")
    g.add_argument("--out", required=True)
    t = sub.add_parser("time")
    t.add_argument("--main", required=True, help="main の src（saddletag の親）")
    t.add_argument("--seed", type=int, default=777)
    t.add_argument("--imgs", type=int, default=12)
    t.add_argument("--reps", type=int, default=15)
    t.add_argument("--final", action="store_true")
    t.add_argument("--out", required=True)
    b = sub.add_parser("table")
    b.add_argument("--seeds", type=int, nargs="+", required=True)
    b.add_argument("--dir", required=True)
    b.add_argument("--time")
    b.add_argument("--n", type=int, default=N_DEFAULT)
    b.add_argument("--n-flat", type=int, default=N_FLAT_DEFAULT)
    b.add_argument("--final", action="store_true")
    a = ap.parse_args()
    {"gen": cmd_gen, "time": cmd_time, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    main()
