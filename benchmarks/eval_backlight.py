"""紙に印刷したタグを窓や照明を背にして撮る（逆光）合成画像での評価 (#162)。

場面を線形の輝度（センサーの飽和 = 1.0）で作り、クリップ前の輝度に PSF（芯 + ブルーム + ベーリンググレア）を掛け、
電子数でノイズを足してから飽和させ、sRGB にして 8 bit にする。定数の大半は推測（実機では測っていない）。
強さは「タグの白が飽和より何段暗いか（EV）」「窓の輝度 / タグの白（Rw）」「グレア g」で振る。検出器まわりは
eval_defocus.py のものを使う（SaddleTag の既定、ArUco、AprilTag 3）。紙は不透明な板に貼ってある仮定（透過は扱わない）。

  uv run --group bench python benchmarks/eval_backlight.py run   --out OUT.jsonl [--baselines] [--n 30] [--nfree 50] [--workers 3] [--only SUBSTR]
  uv run --group bench python benchmarks/eval_backlight.py table OUT.jsonl [--write]    # 集計して results/backlight.json にも書く

列は SaddleTag（見直しなし: `strong_blur`・`backlight`・`far_tags`・`occluded` を False。#212 より前の既定と同じ）、SaddleTag default（同じ画像を引数なしの `detect(img)` で読む。#212 の自動の見直しと、強い逆光の暗いタグの見直し #216 を含む今の既定）、SaddleTag backlight=True（同じ画像を `detect(backlight=True)` で読む、#165。#216 の見直しは検出があるフレームにも走る）、ArUco、AprilTag。
`run` は何度でも再開できる（OUT.jsonl に終わった条件を足していく）。画像は検出器にもオプションにも依らない
（`hits` は画像ごとの 0/1 で、ブランチ間で 1 枚ずつ比べられる）。時間は測らない。
"""
import argparse
import itertools
import json
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np

from saddletag import render as rd

cv2.setNumThreads(1)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_defocus as ed  # noqa: E402

RESULTS = HERE / "results"
BACKLIGHT = "SaddleTag backlight=True"   # 同じ画像・同じ ID を `detect(backlight=True)` で読む列（#165）
DEFAULT = "SaddleTag default"          # 同じ画像・同じ ID を引数なしの `detect(img)` で読む列（#216）
OWN = (ed.METHODS[0], DEFAULT, BACKLIGHT)             # SaddleTag の 3 列（画像は SaddleTag の列のもの）
METHODS = OWN + ed.METHODS[1:]     # SaddleTag, SaddleTag default, SaddleTag backlight=True, ArUco, AprilTag
SIZE = ed.SIZE                        # タグの一辺 [m]
W0, H0 = 1280, 720
SIZES = (48, 96)                      # 一辺 [px]（距離 1.9 / 0.96 m）
TILTS = (0, 45, 60)
LAYOUTS = ("behind", "side")
N_DEFAULT, NFREE_DEFAULT = 30, 50
CONTROL_N_FACTOR = 2                  # control は配置がないので 1 条件あたりの枚数を 2 倍にする

# ---- 物理モデルの定数（推測を含む。JSON の model に書き出す）
PAPER_WHITE, PAPER_BLACK = 0.80, 0.04      # 反射率。render の white=204, black=10 に対応
EXPOSE_WHITE = 0.69                         # EV=0 でタグの白の線形輝度（sRGB 216）
CORE_SIGMA = 0.7                            # 芯 [px]
BLOOM_FRAC, BLOOM_SIGMA = 0.03, 4.0         # ブルーム: 光量の割合と σ [px]
GLARE_SIGMAS = (0.02, 0.08, 0.32)           # ベーリンググレアの σ（画像幅に対する割合）
GLARE_WEIGHTS = (0.4, 0.3, 0.3)
GLARE_DOWN = 8                              # かぶりは 1/8 に縮小して畳み込む
FULL_WELL = 3000.0                          # 飽和の電子数 [e-]
READ_NOISE = 3.0                            # 読み出しノイズ σ [e-]
WIN_AREA = (0.25, 0.45)                     # 窓の面積（画像に対する割合）
WIN_VARIATION = 0.10                        # 窓の輝度のむら（±）
MULLION = (4, 10)                           # 桟の幅 [px]
SIDE_GAP = (0.2, 1.0)                       # side: 窓の最寄りの辺と紙の縁の距離（タグの一辺単位）
PAPER_MARGIN = 0.25                         # 紙の縁の目安（タグの一辺単位。余白 2 モジュール相当）

# name, ev, rw, g（rw=None は窓なし）
LEVELS = [
    ("control", 0, None, 0.01),
    ("EV-2", -2, 64, 0.01), ("EV-3", -3, 64, 0.01), ("EV-4", -4, 64, 0.01), ("EV-5", -5, 64, 0.01),
    ("EV-6", -6, 64, 0.01),
    ("EV-4 g0", -4, 64, 0.0), ("EV-4 g4%", -4, 64, 0.04), ("EV-6 g4%", -6, 64, 0.04),
    ("EV-6 Rw256", -6, 256, 0.01), ("EV-8 Rw256", -8, 256, 0.01),
]
LEVEL = {n: dict(name=n, ev=ev, rw=rw, glare=g) for n, ev, rw, g in LEVELS}
SEEDS = dict(scene=162, noise=1620, free_scene=1621, free_noise=1622)


def crc(s):
    return zlib.crc32(s.encode())


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


# ---------------------------------------------------------------- 場面（強さ・方式に依らない）
def tag_quad(sc, margin=0.0):
    """タグの外枠（margin だけ外へ広げた正方形）の画像上の 4 隅"""
    h = (0.5 + margin) * SIZE
    P = np.array([[-h, -h, 0], [h, -h, 0], [h, h, 0], [-h, h, 0]], float)
    Q = (sc["K"] @ (sc["R"] @ P.T + sc["t"][:, None])).T
    return Q[:, :2] / Q[:, 2:3]


def make_window(rng, sc, W, H, layout, direction=None):
    """窓の長方形・むら・桟。紙（外枠 + 余白）の bbox に対して layout で置く。"""
    S = sc["S"]
    q = tag_quad(sc, PAPER_MARGIN)
    x0, y0 = q.min(0)
    x1, y1 = q.max(0)
    area = rng.uniform(*WIN_AREA) * W * H
    aspect = rng.uniform(0.8, 1.6)
    w = np.sqrt(area * aspect)
    h = area / w
    d = int(rng.integers(0, 4))                                          # 0 右 1 左 2 下 3 上（side のみ）
    gap = rng.uniform(*SIDE_GAP) * S
    fx, fy = rng.uniform(0.2, 0.8, 2)
    if layout == "behind":
        w, h = max(w, x1 - x0 + 2 * S + 1), max(h, y1 - y0 + 2 * S + 1)
        wx0 = rng.uniform(x1 + S - w, x0 - S)
        wy0 = rng.uniform(y1 + S - h, y0 - S)
    else:
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if d == 0:
            wx0, wy0 = x1 + gap, cy - fy * h
        elif d == 1:
            wx0, wy0 = x0 - gap - w, cy - fy * h
        elif d == 2:
            wx0, wy0 = cx - fx * w, y1 + gap
        else:
            wx0, wy0 = cx - fx * w, y0 - gap - h
    rect = (int(round(wx0)), int(round(wy0)), int(round(wx0 + w)), int(round(wy0 + h)))
    var = rng.uniform(1 - WIN_VARIATION, 1 + WIN_VARIATION, (3, 4)).astype(np.float32)
    mw, mh = rng.integers(MULLION[0], MULLION[1] + 1, 2)
    mx = rng.uniform(rect[0] + 0.2 * w, rect[2] - 0.2 * w)
    my = rng.uniform(rect[1] + 0.2 * h, rect[3] - 0.2 * h)
    return dict(rect=rect, var=var, mullion=(int(round(mx)), int(round(my)), int(mw), int(mh)),
                direction=("right", "left", "down", "up")[d] if layout == "side" else None, layout=layout)


def scene(rng, W, H, S, tilt, layout):
    sc = ed.scene(rng, W, H, S, tilt)
    sc["corners"] = tag_quad(sc)
    sc["win"] = make_window(rng, sc, W, H, layout)
    return sc


def window_mask(sc, W, H):
    """窓のうち見えている部分（桟を除く）の 0/1 float32 画像"""
    x0, y0, x1, y1 = sc["win"]["rect"]
    m = np.zeros((H, W), np.float32)
    cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if cx1 > cx0 and cy1 > cy0:
        m[cy0:cy1, cx0:cx1] = 1
    mx, my, mw, mh = sc["win"]["mullion"]
    m[:, max(mx - mw // 2, 0):max(mx - mw // 2 + mw, 0)] = 0
    m[max(my - mh // 2, 0):max(my - mh // 2 + mh, 0), :] = 0
    # 桟は窓の中だけの十字（窓の外は元から 0）
    return m


def window_variation(sc, W, H):
    v = cv2.resize(sc["win"]["var"], (W, H), interpolation=cv2.INTER_LINEAR)
    return v


# ---------------------------------------------------------------- 画像
def paper_alpha(modules, sc, W, H):
    """紙（タグ + 余白）の面積の割合 0..1（アンチエイリアス付き）"""
    one = np.ones_like(modules)
    img, _ = rd.render(one, SIZE, sc["K"], sc["R"], sc["t"], np.zeros((H, W), np.uint8), None,
                       blur=0, noise=0, white=255, black=255)
    return img.astype(np.float32) / 255.0


def psf(L, W, g):
    """クリップ前の線形輝度に PSF: 芯 + ブルーム + ベーリンググレア"""
    L = cv2.GaussianBlur(L, (0, 0), CORE_SIGMA)
    L = (1 - BLOOM_FRAC) * L + BLOOM_FRAC * cv2.GaussianBlur(L, (0, 0), BLOOM_SIGMA)
    if g > 0:
        h, w = L.shape
        sm = cv2.resize(L, (w // GLARE_DOWN, h // GLARE_DOWN), interpolation=cv2.INTER_AREA)
        veil = np.zeros_like(sm)
        for s, wt in zip(GLARE_SIGMAS, GLARE_WEIGHTS):
            veil += wt * cv2.GaussianBlur(sm, (0, 0), s * W / GLARE_DOWN, borderType=cv2.BORDER_REFLECT)
        veil = cv2.resize(veil, (w, h), interpolation=cv2.INTER_LINEAR)
        L = (1 - g) * L + g * veil
    return L


def make_image(sc, modules, level, rng_noise, view=None):
    """modules が None ならタグなし。level は LEVEL の 1 項目。uint8 のグレー画像。
    view: 窓の外の景色（窓の輝度に掛ける H×W の割合、空 = 1）。None なら一様（評価はすべてこれ）。"""
    bg = sc["bg"]
    H, W = bg.shape
    ev = level["ev"]
    scale = EXPOSE_WHITE * 2.0 ** ev / PAPER_WHITE
    if modules is not None:
        refl, _ = rd.render(modules, SIZE, sc["K"], sc["R"], sc["t"], bg, None, blur=0, noise=0,
                            white=round(PAPER_WHITE * 255), black=round(PAPER_BLACK * 255))
        alpha = paper_alpha(modules, sc, W, H)
    else:
        refl, alpha = bg, None
    L = refl.astype(np.float32) / 255.0 * np.float32(scale)
    if level["rw"] is not None:
        vis = window_mask(sc, W, H)
        if alpha is not None:
            vis = vis * (1 - alpha)
        Lw = np.float32(EXPOSE_WHITE * 2.0 ** ev * level["rw"]) * window_variation(sc, W, H)
        if view is not None:
            Lw = Lw * np.float32(view)
        L = L * (1 - vis) + Lw * vis
    L = psf(L, W, level["glare"])
    e = L * FULL_WELL
    e = rng_noise.poisson(np.maximum(e, 0)).astype(np.float32) + rng_noise.normal(0, READ_NOISE, e.shape).astype(np.float32)
    e = np.clip(e, 0, FULL_WELL) / FULL_WELL
    return np.clip(np.rint(srgb(e) * 255), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- 検出と判定
def detect_corners(method, img):
    """[(id, corners 4x2)]。AprilTag は hamming ≤ 1、角は +0.5 px の補正（synth_common と同じ）。"""
    out = []
    if method in OWN:      # pupil_apriltags が無くても動く（CI）
        import saddletag as st
        if method == DEFAULT:
            return [(int(d.id), np.asarray(d.corners, float)) for d in st.detect(img)]
        return [(int(d.id), np.asarray(d.corners, float)) for d in st.detect(img, strong_blur=False, backlight=method == BACKLIGHT, far_tags=False, occluded=False)]
    ds = ed.detectors()
    if method == "ArUco":
        cs, ids, _ = ds["aruco"].detectMarkers(img)
        if ids is not None:
            for c, i in zip(cs, ids.ravel()):
                out.append((int(i), c.reshape(4, 2).astype(float)))
    else:
        for d in ds["april"].detect(img):
            if d.hamming <= 1:
                out.append((int(d.tag_id), np.asarray(d.corners, float) - 0.5))
    return out


def corner_error(c, gt):
    """巡回順（逆回りも）は最も近いものを選んだ 4 隅の平均距離。AprilTag の隅は逆回りで返るため（bench.match と同じ）。"""
    return min(float(np.linalg.norm(np.roll(x, k, 0) - gt, axis=1).mean()) for x in (c, c[::-1]) for k in range(4))


LOOSE_PX = 3.0


def classify(dets, true_id, center, corners, S):
    """1 枚の判定。ok: 正しい ID で中心が 0.3 辺以内（隅の誤差は最良のもの）。wrong: 中心から 0.5 辺以内に正しくない
    検出（距離 0.3〜0.5 辺の正しい ID も含む、ピンぼけの節と同じ）。far: それより外の検出の個数。"""
    ok = wrong = False
    far = 0
    err = None
    for did, c in dets:
        dist = float(np.linalg.norm(c.mean(0) - center))
        if dist < 0.3 * S and did == true_id:
            ok = True
            e = corner_error(c, corners)
            err = e if err is None else min(err, e)
        elif dist < 0.5 * S:
            wrong = True
        else:
            far += 1
    return dict(ok=ok, wrong=wrong, far=far, err=err, loose=bool(ok and err > LOOSE_PX))


# ---------------------------------------------------------------- 1 条件
def level_noise_rng(kind, name, *k):
    return np.random.default_rng(np.random.SeedSequence([SEEDS[kind], crc(name), *k]))


def run_task(a):
    li, layout, size, tilt, n, baselines, W, H = a
    level = LEVELS[li]
    level = LEVEL[level[0]]
    methods = METHODS if baselines else OWN
    if baselines:
        ed.detectors()
    res = {m: dict(ok=0, wrong=0, far=0, loose=0, errs=[]) for m in methods}
    hits = {m: [] for m in methods}
    if size == 0:                                       # タグなし: layout は交互、窓・桟・かぶりは強さに共通
        res = {m: dict(images=0, dets=0) for m in methods}
        for i in range(n):
            lay = i % 2
            r = np.random.default_rng(np.random.SeedSequence([SEEDS["free_scene"], lay, i]))
            S = SIZES[(i // 2) % 2]
            sc = scene(r, W, H, S, TILTS[i % 3], LAYOUTS[lay])
            img = make_image(sc, None, level, np.random.default_rng(
                np.random.SeedSequence([SEEDS["free_noise"], crc(level["name"]), i])))
            for m in methods:
                d = detect_corners(m, img)
                res[m]["images"] += bool(d)
                res[m]["dets"] += len(d)
        return dict(level=level["name"], layout="free", size=0, tilt=0, n=n, r=res)
    lay = LAYOUTS.index(layout) if layout in LAYOUTS else 0
    for i in range(n):
        r = np.random.default_rng(np.random.SeedSequence([SEEDS["scene"], lay, size, tilt, i]))
        sc = scene(r, W, H, size, tilt, LAYOUTS[lay])
        ids = {m: int(r.integers(0, ed.n_ids(m))) for m in ed.METHODS}
        ids[BACKLIGHT] = ids[DEFAULT] = ids["SaddleTag"]
        rn = level_noise_rng("noise", level["name"], lay, size, tilt, i)
        for m in methods:
            if m not in (BACKLIGHT, DEFAULT):           # この 2 列は直前の SaddleTag と同じ画像（ノイズの乱数は進めない）
                img = make_image(sc, ed.modules_of(m, ids[m]), level, rn)
            c = classify(detect_corners(m, img), ids[m], sc["center"], sc["corners"], size)
            e = res[m]
            e["ok"] += c["ok"]
            e["wrong"] += c["wrong"]
            e["far"] += c["far"]
            e["loose"] += c["loose"]
            if c["err"] is not None:
                e["errs"].append(round(c["err"], 3))
            hits[m].append("1" if c["ok"] else "0")
    return dict(level=level["name"], layout=layout, size=size, tilt=tilt, n=n, r=res,
                hits={m: "".join(h) for m, h in hits.items()})


def tasks_of(n, nfree, baselines, W=W0, H=H0, only=""):
    t = []
    for li, (name, _, rw, _) in enumerate(LEVELS):
        if only and only not in name:
            continue
        if rw is None:
            t += [(li, "none", s, tl, n * CONTROL_N_FACTOR, baselines, W, H) for s, tl in itertools.product(SIZES, TILTS)]
        else:
            t += [(li, lay, s, tl, n, baselines, W, H) for lay, s, tl in itertools.product(LAYOUTS, SIZES, TILTS)]
        t.append((li, "free", 0, 0, nfree, baselines, W, H))
    return t


def cmd_run(a):
    out = Path(a.out)
    done = set()
    if out.exists():
        for line in open(out):
            j = json.loads(line)
            done.add((j["level"], j["layout"], j["size"], j["tilt"]))
    todo = [t for t in tasks_of(a.n, a.nfree, a.baselines, only=a.only) if (LEVELS[t[0]][0], t[1], t[2], t[3]) not in done]
    print(f"{len(todo)} tasks left", flush=True)
    if not todo:
        return
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(a.workers) as pool, open(out, "a") as f:
        for r in pool.imap_unordered(run_task, todo):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(r["level"], r["layout"], r["size"], r["tilt"], flush=True)


# ---------------------------------------------------------------- 集計
def load(path):
    return [json.loads(line) for line in open(path)]


def median(v):
    return float(np.median(v)) if v else None


def summarize(rows, methods):
    summary, by_layout, conds = {}, {}, []
    for lv in LEVELS:
        name = lv[0]
        rs = [r for r in rows if r["level"] == name]
        if not rs:
            continue
        summary[name] = {}
        by_layout[name] = {}
        for m in methods:
            tag = [r for r in rs if r["size"] > 0 and m in r["r"]]
            free = [r for r in rs if r["size"] == 0 and m in r["r"]]
            n = sum(r["n"] for r in tag)
            ok = sum(r["r"][m]["ok"] for r in tag)
            errs = [e for r in tag for e in r["r"][m]["errs"]]
            summary[name][m] = dict(
                n=n, ok=ok, rate=ok / n if n else None, wrong=sum(r["r"][m]["wrong"] for r in tag),
                far=sum(r["r"][m]["far"] for r in tag), loose=sum(r["r"][m]["loose"] for r in tag),
                corner_px_med=median(errs), free_n=sum(r["n"] for r in free),
                free_images=sum(r["r"][m]["images"] for r in free), free_dets=sum(r["r"][m]["dets"] for r in free))
            for lay in LAYOUTS:
                x = [r for r in tag if r["layout"] == lay]
                if x:
                    by_layout[name].setdefault(lay, {})[m] = sum(r["r"][m]["ok"] for r in x) / sum(r["n"] for r in x)
        for r in rs:
            if r["size"] == 0:
                continue
            conds.append(dict(level=name, layout=r["layout"], size=r["size"], tilt=r["tilt"], n=r["n"],
                              r={m: dict(ok=x["ok"], wrong=x["wrong"], far=x["far"], loose=x["loose"],
                                         corner_px_med=median(x["errs"])) for m, x in r["r"].items()},
                              hits=r["hits"]))
    return summary, by_layout, conds


def model_dict():
    return dict(
        paper_white=PAPER_WHITE, paper_black=PAPER_BLACK, expose_white_linear=EXPOSE_WHITE,
        core_sigma_px=CORE_SIGMA, bloom_frac=BLOOM_FRAC, bloom_sigma_px=BLOOM_SIGMA,
        glare_sigma_frac_of_width=list(GLARE_SIGMAS), glare_weights=list(GLARE_WEIGHTS), glare_downscale=GLARE_DOWN,
        full_well_e=FULL_WELL, read_noise_e=READ_NOISE, window_area=list(WIN_AREA), window_variation=WIN_VARIATION,
        mullion_px=list(MULLION), side_gap_sides=list(SIDE_GAP), paper_margin_sides=PAPER_MARGIN,
        image=[W0, H0], focal_px=920, tag_m=SIZE, sizes_px=list(SIZES), tilts_deg=list(TILTS), layouts=list(LAYOUTS),
        seeds=dict(scene="[162, layout, size, tilt, i] (shared by levels and methods)",
                   noise="[1620, crc32(level), layout, size, tilt, i]",
                   free_scene="[1621, layout, i]", free_noise="[1622, crc32(level), i]"),
        loose_px=LOOSE_PX, control_n_factor=CONTROL_N_FACTOR)


def cmd_table(a):
    rows = load(a.cur)
    methods = [m for m in METHODS if any(m in r["r"] for r in rows)]
    summary, by_layout, conds = summarize(rows, methods)
    print("level | method | n | rate | wrong | far | loose | corner med | free images/n | free dets")
    for lv, d in summary.items():
        for m, e in d.items():
            cm = "-" if e["corner_px_med"] is None else f"{e['corner_px_med']:.2f}"
            print(f"{lv} | {m} | {e['n']} | {100 * e['rate']:.1f} | {e['wrong']} | {e['far']} | {e['loose']} | {cm} | "
                  f"{e['free_images']}/{e['free_n']} | {e['free_dets']}")
    if a.write:
        from env_info import env_info
        n = max((r["n"] for r in rows if r["size"] > 0 and r["layout"] in LAYOUTS), default=0)
        RESULTS.mkdir(exist_ok=True)
        path = RESULTS / "backlight.json"
        json.dump(dict(env=env_info(), model=model_dict(), n=n,
                       levels=[dict(name=nm, ev=ev, rw=rw, glare=g) for nm, ev, rw, g in LEVELS],
                       methods=methods, summary=summary, by_layout=by_layout, conditions=conds),
                  open(path, "w"), indent=1, ensure_ascii=False)
        print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--n", type=int, default=N_DEFAULT)
    r.add_argument("--nfree", type=int, default=NFREE_DEFAULT)
    r.add_argument("--workers", type=int, default=3)
    r.add_argument("--baselines", action="store_true")
    r.add_argument("--only", default="", help="強さの名前にこの文字列を含むものだけ")
    t = sub.add_parser("table")
    t.add_argument("cur")
    t.add_argument("--write", action="store_true", help="benchmarks/results/backlight.json に書く")
    a = ap.parse_args()
    {"run": cmd_run, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    main()
