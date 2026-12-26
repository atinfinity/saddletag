"""Tracker(rolling_shutter=...) の姿勢の補正の合成評価 (#223)。

`eval_rolling_shutter.py`（#184）の描画と正解の考え方をそのまま使い、動きの時間の形（一定・急停止・急発進・急反転・揺れ）、
タグ自身の動き、面内回転、接近を足す。本物の `Tracker(K=K, size=SIZE, rolling_shutter=r)` に 3 フレーム（または 8 フレーム）を
入れ、`Tracker.pose(d)` を、そのフレームでタグ中心の行が読まれた時刻の姿勢（正解）と比べる。「補正なし」は同じ画像の列を
`rolling_shutter` なしの `Tracker` で読んだもの。検出の点は後から動かさない。

動きの名前は M の表（`--list`）。h72 = 横に読み出し 1 回あたり 72 px（D）。stop / start / rev / sine は、読み出し 1 回あたり D の
動きの時間の形（phase）。r = 読み出し時間 / フレーム間隔（`Tracker` に渡す値と、描画の値は同じ）。

評価は 1 回約 1 分に分けて走らせ、最後に `--merge` で受け入れ基準 A1〜A8・A10 の合否を出す（A9 の時間は `bench_rs_correct.py`）。
乱数は開発では 777・778 だけ。最終確認は、固定したコードで 1 回だけ別の乱数を使う。

  # 動きの組（約 1 分）。3 フレーム: A1〜A7。8 フレーム: A8、A10
  python benchmarks/eval_rs_correct.py --seed 777 --mo h72 down72 up72 --out OUT/a.jsonl
  python benchmarks/eval_rs_correct.py --seed 777 --mo h72 --frames 8 --out OUT/b.jsonl
  python benchmarks/eval_rs_correct.py --seed 777 --mo h72 --ratio-scale 0.8 --out OUT/c.jsonl   # 比の間違い（報告だけ）
  python benchmarks/eval_rs_correct.py --merge OUT/*.jsonl [--json OUT.json]
  python benchmarks/eval_rs_correct.py --plan        # 全部を 1 分ずつに分けた、走らせるコマンドの一覧

OUT.jsonl の 1 行 = 1 場面。ev = 3 番目以降のフレームごとの [回転 補正なし, 回転 補正あり, 並進% 補正なし, 並進% 補正あり,
2 つの姿勢の回転の差, 直前 2 フレームでもタグを見つけたか（1 = 補正が働く条件）]（度）、見つからなかったら None。
3 フレームの評価（A1〜A7）は、直前 2 フレームでもタグを見つけた場面だけを数える（1 フレーム目・2 フレーム目は補正しない
のが設計。動いてきて最初の 2 フレームでは画像の外にいた場面がある）。数えなかった場面の数と、
除かずに数えた値も報告に出す。この数え方は受け入れ基準 (#223) の文にはなく、開発用の乱数で測ったあとに決めた（基準の値を
決めた調査の数え方と同じ）。8 フレームの評価（A10）は全部を数える。
"""
import argparse
import glob
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import saddletag as st

cv2.setNumThreads(1)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_defocus as ed  # noqa: E402
import eval_rolling_shutter as rs  # noqa: E402

RESULTS = HERE / "results"
W, H = rs.W0, rs.H0
SIZE = rs.SIZE
SIZES = (48, 80, 160)
TILTS = (0, 45, 60)
SIGMA = 2.0
CENTER = np.float64([[st.M / 2, st.M / 2]])
FRAMES = {3: (-2, -1, 0), 8: (-4, -3, -2, -1, 0, 1, 2, 3)}     # 8 フレームは、タグが画像の外へ出にくいように中ほどに 0 を置く
CHUNK = 5

# 名前 -> (種類, D[px/読み出し], 向き, r=読み出し/フレーム間隔, 時間の形)
M = {"static": ("pan", 0, "h", 1, "const")}
for _d in (18, 36, 72):
    for _k in ("h", "down", "up"):
        M[f"{_k}{_d}"] = ("pan", _d, _k, 1, "const")
M["h36 r.5"] = ("pan", 36, "h", 0.5, "const")
for _d in (36, 72):
    for _p in ("stop", "start", "rev", "sine"):
        M[f"h{_d} {_p}"] = ("pan", _d, "h", 1, _p)
M["down72 stop"] = ("pan", 72, "down", 1, "stop")
M["down72 rev"] = ("pan", 72, "down", 1, "rev")
M["h72 r-1"] = ("pan", 72, "h", -1, "const")      # 下の行から先に読むカメラ（比が負）。報告だけ
M["tagmove h72"] = ("move", 72, "h", 1, "const")
M["tag spin"] = ("spin", 6, "h", 1, "const")        # 面内 6 度 / フレーム
M["tag yaw"] = ("yaw", 3, "h", 1, "const")          # 縦軸まわり 3 度 / フレーム
M["approach"] = ("near", 4, "h", 1, "const")        # 距離の 4 % / フレーム

# 受け入れ基準が使う動き
A1_MO = ("h72", "down72", "up72")
A2_MO = ("h18", "h36", "h72", "down72", "up72", "tagmove h72", "h36 r.5")
A47 = (("A4", "h72 stop", 0.32, None), ("A5", "h72 start", 0.32, 0.03), ("A6", "h72 rev", 0.6, 0.08), ("A7", "h72 sine", 0.2, 0.04))
A10_MO = ("h72", "static")
CORE3 = ("static",) + tuple(dict.fromkeys(A1_MO + A2_MO)) + tuple(m for _, m, _, _ in A47)


def phase(p, s, psi):
    """時間の形: 時刻 s（フレーム、タグ中心の行 = 0）での、一定の動きの時刻に直した値。s = 0 で 0、傾き 1（stop の前は -0.5 まで）。"""
    s = np.asarray(s, float)
    if p == "const":
        return s
    if p == "stop":
        return np.minimum(s, -0.5) + 0.5
    if p == "start":
        return np.maximum(s + 0.5, 0) - 0.5
    if p == "rev":
        return 0.5 - np.abs(s + 0.5)
    a = 10 / (2 * np.pi)
    return a * (np.sin(s / a + psi) - np.sin(psi))


class Scene:
    """1 場面の、動く世界。時刻 s は フレーム単位（フレーム 0 のタグ中心の行が読まれる時刻 = 0）。"""

    def __init__(self, sc, mo, psi, ratio_scale=1.0):
        self.sc, self.mo, self.psi = sc, mo, psi
        self.kind, self.D, self.dir, r, self.p = M[mo]
        self.r = r / max(1.0, ratio_scale)           # 描画の比。ratio_scale > 1 は、Tracker に大きい比を渡すかわりに描画の比を小さくする
        self.r_tracker = self.r * ratio_scale
        self.vc = sc["center"][1]
        self.w = rs.omega_of(sc, self.D, self.dir) if self.kind == "pan" else np.zeros(3)
        self.Ki = np.linalg.inv(sc["K"])

    def RT(self, s):
        """時刻 s の姿勢 (n,3,3), (n,3) と、背景の回転 (n,3,3)。"""
        u = phase(self.p, np.atleast_1d(s), self.psi) / self.r
        R, t = self.sc["R"], self.sc["t"]
        n = len(u)
        if self.kind == "pan":
            A = rs.rots(self.w, u)
            return A @ R, A @ t, A
        eye = np.tile(np.eye(3), (n, 1, 1))
        Rs, ts = np.tile(R, (n, 1, 1)), np.tile(t, (n, 1))
        if self.kind == "move":
            ts = ts + u[:, None] * np.r_[self.D * np.array(rs.DIRS[self.dir]) * t[2] / self.sc["K"][0, 0], 0]
        if self.kind == "spin":
            Rs = R @ rs.rots(np.r_[0, 0, np.radians(self.D)], u)
        if self.kind == "yaw":
            Rs = rs.rots(np.r_[0, np.radians(self.D), 0], u) @ R
        if self.kind == "near":
            ts = ts * (1 - u * self.D / 100)[:, None]
        return Rs, ts, eye

    def truth(self, f):
        """フレーム f で、タグ中心の行が読まれた時刻の姿勢。f が 0 でないと、その行は動いた分だけ vc からずれる。"""
        R, t, _ = self.RT(self.srow(self.apparent(CENTER, f)[0, 1], f))
        return R[0], t[0]

    def srow(self, row, f):
        return f + self.r * (np.asarray(row, float) - self.vc) / H

    def apparent(self, mod, f):
        """フレーム f の画像に、タグ上の点 mod（モジュール座標）が写っている画素（行ごとの時刻の不動点、40 回反復）。"""
        X = np.c_[(np.asarray(mod, float) - st.M / 2) * SIZE / st.M, np.zeros(len(mod))]
        y = np.full(len(X), self.vc)
        q = None
        for _ in range(40):
            R, t, _a = self.RT(self.srow(y, f))
            P = np.einsum("nij,nj->ni", R, X) + t
            q = P @ self.sc["K"].T
            q = q[:, :2] / q[:, 2:]
            y = q[:, 1]
        return q

    def render(self, modules, f):
        K, bg = self.sc["K"], self.sc["bg"]
        xs, ys = np.arange(W, dtype=float), np.arange(H, dtype=float)

        def bgmap(xs, ys, rows):
            A = self.RT(self.srow(rows, f))[2]
            G = np.linalg.inv(K @ A @ self.Ki)
            X = G[:, None, :, 0] * xs[None, :, None] + (G[:, :, 1] * ys[:, None] + G[:, :, 2])[:, None, :]
            return cv2.remap(bg, (X[..., 0] / X[..., 2]).astype(np.float32), (X[..., 1] / X[..., 2]).astype(np.float32),
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)

        full = bgmap(xs, ys, ys)
        k, q = modules.shape[0], rs.QUIET
        tex = rs.texture(modules)
        c = self.apparent(np.float64([[-q, -q], [k + q, -q], [k + q, k + q], [-q, k + q]]), f)
        box = rs._box_of(c, W, H, 11)
        if box[2] - box[0] < 8 or box[3] - box[1] < 8:
            return cv2.GaussianBlur(full, (0, 0), ed.BASE_SIGMA)
        gx, gy = rs._ss_grid(box)
        rows = np.clip(np.rint(gy), 0, H - 1)
        h = bgmap(gx, gy, rows)
        R, t, _ = self.RT(self.srow(rows, f))
        PPM = rs.PPM
        T = np.array([[1 / PPM, 0, 0.5 / PPM - q], [0, 1 / PPM, 0.5 / PPM - q], [0, 0, 1]])
        Mm = np.array([[SIZE / k, 0, -SIZE / 2], [0, SIZE / k, -SIZE / 2], [0, 0, 1]])
        Hi = np.linalg.inv(K @ np.stack([R[:, :, 0], R[:, :, 1], t], 2) @ Mm @ T)
        X = Hi[:, None, :, 0] * gx[None, :, None] + (Hi[:, :, 1] * gy[:, None] + Hi[:, :, 2])[:, None, :]
        tx, ty = (X[..., 0] / X[..., 2]).astype(np.float32), (X[..., 1] / X[..., 2]).astype(np.float32)
        z = cv2.remap(tex, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ins = (tx >= 0) & (tx <= tex.shape[1] - 1) & (ty >= 0) & (ty <= tex.shape[0] - 1)
        hi = cv2.GaussianBlur(np.where(ins, z, h), (0, 0), ed.BASE_SIGMA * rs.SS)
        img = cv2.GaussianBlur(full, (0, 0), ed.BASE_SIGMA)
        x0, y0, x1, y1 = box
        img[y0:y1, x0:x1] = cv2.resize(hi, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
        return img


def hp(Hm, mod):
    return cv2.perspectiveTransform(np.float64(mod).reshape(-1, 1, 2), Hm).reshape(-1, 2)


def to_pose(rt):
    rv, tv = rt
    return cv2.Rodrigues(np.asarray(rv, float))[0], np.asarray(tv, float).ravel()


def rot_between(a, b):
    """2 つの姿勢の回転の差（度）。"""
    return rs.pose_diff(a, (b[0], b[1]))[0]


def same_detections(a, b):
    """2 つの `update()` の結果が、四隅・サドル点・H・ID まで完全に同じか。"""
    return len(a) == len(b) and all(
        x.id == y.id and np.array_equal(x.corners, y.corners) and np.array_equal(x.saddles, y.saddles) and np.array_equal(x.H, y.H)
        for x, y in zip(a, b))


def run_scene(size, tilt, mo, seed, i, frames=3, ratio_scale=1.0):
    """1 場面の記録。"""
    sc, ids = rs.make_scene(seed, size, tilt, i)
    K = sc["K"]
    tid = ids["SaddleTag"]
    mod = ed.modules_of("SaddleTag", tid)
    rng = np.random.default_rng([seed, size, tilt, i])
    S = Scene(sc, mo, rng.uniform(0, 2 * np.pi), ratio_scale)
    fs = FRAMES[frames]
    plain = st.Tracker(K=K, size=SIZE)
    fixed = st.Tracker(K=K, size=SIZE, rolling_shutter=S.r_tracker)
    extra = []
    if frames == 8 and i < 2 and S.r == 1:           # 既定オフの 3 通り（渡さない・None・0）が、同じ姿勢を出すか
        extra = [st.Tracker(K=K, size=SIZE, rolling_shutter=None), st.Tracker(K=K, size=SIZE, rolling_shutter=0)]
    rec = dict(size=size, tilt=tilt, mo=mo, i=i, seed=seed, frames=frames, g=ratio_scale, ev=[], same=True, off=None)
    seen = []                # フレームごとに、補正あり側がそのタグを見つけたか（見つけた列が 2 つ続いたあとだけ補正が働く）
    for k, f in enumerate(fs):
        img = rs.noisy(S.render(mod, f), SIGMA, int(rng.integers(1, 2 ** 31 - 1)))
        c = S.apparent(CENTER, f)[0]
        a, b = plain.update(img), fixed.update(img)
        rec["same"] = bool(rec["same"] and same_detections(a, b))
        ex = [t.update(img) for t in extra]

        def pick(ds):
            g = [d for d in ds if d.id == tid and np.linalg.norm(hp(d.H, CENTER)[0] - c) < 0.3 * size]
            return g[0] if g else None
        da, db = pick(a), pick(b)
        eds = [pick(x) for x in ex]
        seen.append(db is not None)
        if extra and all(e is not None for e in eds) and da is not None:
            pa = plain.pose(da)
            ok = all(np.array_equal(t.pose(e)[0], pa[0]) and np.array_equal(t.pose(e)[1], pa[1]) for t, e in zip(extra, eds))
            rec["off"] = bool(rec["off"] is not False and ok)
        if k < 2:
            continue
        if da is None or db is None:
            rec["ev"].append(None)
            continue
        truth = S.truth(f)
        pa, pb = to_pose(plain.pose(da)), to_pose(fixed.pose(db))
        ra, rb = rs.pose_diff(pa, truth), rs.pose_diff(pb, truth)
        rec["ev"].append([round(ra[0], 4), round(rb[0], 4), round(ra[1], 4), round(rb[1], 4), round(rot_between(pa, pb), 4), int(seen[k - 1] and seen[k - 2])])
    return rec


def task(a):
    size, tilt, mo, seed, i0, n, frames, g = a
    return [run_scene(size, tilt, mo, seed, i, frames, g) for i in range(i0, i0 + n)]


def tasks_of(mos, seed, n, frames, g, sizes=SIZES, tilts=TILTS):
    return [(s, t, m, seed, i, min(CHUNK, n - i), frames, g) for m in mos for s in sizes for t in tilts for i in range(0, n, CHUNK)]


def plan(seed=777):
    """全部を、1 コマンド約 1 分（4 並列）に分けた一覧（motion 数の目安。測って直す）。"""
    cmds = []
    a3 = list(CORE3)
    for k in range(0, len(a3), 3):
        cmds.append(f"--seed {seed} --mo {' '.join(repr(m) if ' ' in m else m for m in a3[k:k + 3])} --out OUT/c3_{k // 3}.jsonl")
    cmds.append(f"--seed {seed} --mo h72 --frames 8 --out OUT/f8_h72.jsonl")
    cmds.append(f"--seed {seed} --mo static --frames 8 --out OUT/f8_static.jsonl")
    cmds.append(f"--seed {seed} --mo h72 --ratio-scale 0.8 --out OUT/g08.jsonl")
    cmds.append(f"--seed {seed} --mo h72 --ratio-scale 1.2 --out OUT/g12.jsonl")
    cmds.append(f"--seed {seed} --mo 'tag spin' 'tag yaw' approach --out OUT/extra.jsonl")
    return cmds


# ---------------------------------------------------------------- 集計と判定
def _pool(rows, mo, frames, g=1.0, tilt=None):
    """ev の配列（列は run_scene の ev）と、見つからなかった数、履歴がなくて数えなかった数（3 フレームのとき）。"""
    ev, miss = [], 0
    for r in rows:
        if r["mo"] != mo or r["frames"] != frames or abs(r["g"] - g) > 1e-9 or (tilt is not None and r["tilt"] != tilt):
            continue
        for e in r["ev"]:
            if e is None:
                miss += 1
            else:
                ev.append(e)
    a = np.array(ev, float).reshape(-1, 6)
    if frames == 3:
        nohist = int((a[:, 5] == 0).sum())
        return a[a[:, 5] == 1], miss, nohist
    return a, miss, 0


def _med(x):
    return float(np.median(x)) if len(x) else float("nan")


def _p90(x):
    return float(np.percentile(x, 90)) if len(x) else float("nan")


def _frac(x, t):
    return float(np.mean(np.asarray(x) > t)) if len(x) else float("nan")


def _uncut(rows, mo, tilt=None):
    """3 フレームの評価で、履歴のない場面も除かずに数えた値（報告だけ）。"""
    ev = [e for r in rows if r["mo"] == mo and r["frames"] == 3 and abs(r["g"] - 1) < 1e-9 and (tilt is None or r["tilt"] == tilt)
          for e in r["ev"] if e is not None]
    a = np.array(ev, float).reshape(-1, 6)
    return dict(n=len(a), excluded=int((a[:, 5] == 0).sum()), median=_med(a[:, 1]), p90=_p90(a[:, 1]), frac20=_frac(a[:, 1], 20),
                worse_frac=_frac(a[:, 1] - a[:, 0], 0.5), max_diff=float(a[:, 4].max()) if len(a) else float("nan"))


def judge(rows):
    """1 つの乱数の記録 rows から A1〜A8・A10 の判定: [(番号, 説明, 値の文字列, 合否 True / False / None（測っていない）)] と数字の dict。"""
    out, num = [], {}

    def add(code, desc, val, ok):
        out.append((code, desc, val, ok))

    # A1
    for mo in A1_MO:
        a, _, _ = _pool(rows, mo, 3, tilt=0)
        if not len(a):
            add("A1", mo, "-", None)
            continue
        m, f20 = _med(a[:, 1]), _frac(a[:, 1], 20)
        num[f"A1 {mo}"] = dict(n=len(a), none_median=_med(a[:, 0]), median=m, frac20=f20)
        add("A1", f"正面 {mo}", f"中央値 {m:.3f} 度 (補正なし {_med(a[:, 0]):.2f})、20 度超 {100 * f20:.2f}% (n={len(a)})", m <= 0.5 and f20 <= 0.01)
    # A2
    for mo in A2_MO:
        a, _, _ = _pool(rows, mo, 3)
        if not len(a):
            add("A2", mo, "-", None)
            continue
        m, p = _med(a[:, 1]), _p90(a[:, 1])
        num[f"A2 {mo}"] = dict(n=len(a), none_median=_med(a[:, 0]), median=m, p90=p)
        add("A2", mo, f"中央値 {m:.3f} 度、90% 点 {p:.3f} 度 (補正なし {_med(a[:, 0]):.2f} / {_p90(a[:, 0]):.2f}、n={len(a)})", m <= 0.15 and p <= 0.5)
    # A3
    a, _, _ = _pool(rows, "static", 3)
    if len(a):
        mx, md = float(a[:, 4].max()), _med(a[:, 4])
        num["A3"] = dict(n=len(a), max_diff=mx, median_diff=md)
        add("A3", "静止（補正あり・なしの姿勢の回転の差）", f"最大 {mx:.4f} 度、中央値 {md:.4f} 度 (n={len(a)})", mx <= 0.05 and md <= 0.01)
    else:
        add("A3", "静止", "-", None)
    # A4〜A7
    base, _, _ = _pool(rows, "h72", 3)
    for code, mo, lim, worse in A47:
        a, _, _ = _pool(rows, mo, 3)
        if not len(a) or not len(base):
            add(code, mo, "-", None)
            continue
        ratio = _med(a[:, 1]) / _med(base[:, 0])
        w = _frac(a[:, 1] - a[:, 0], 0.5)
        num[f"{code} {mo}"] = dict(n=len(a), median=_med(a[:, 1]), none_median=_med(a[:, 0]), h72_none_median=_med(base[:, 0]), ratio=ratio, worse_frac=w)
        ok = ratio <= lim and (worse is None or w <= worse)
        add(code, mo, f"中央値 {_med(a[:, 1]):.3f} 度 = h72 の補正なし ({_med(base[:, 0]):.2f}) の {ratio:.3f} 倍 (上限 {lim})"
                      + (f"、0.5 度超の悪化 {100 * w:.2f}% (上限 {100 * worse:g}%)" if worse is not None else "") + f" (n={len(a)})", ok)
    # A8
    same = [r["same"] for r in rows]
    offs = [r["off"] for r in rows if r["off"] is not None]
    if same:
        ok = all(same) and (not offs or all(offs))
        num["A8"] = dict(scenes=len(same), same_detections=int(sum(same)), off_checked=len(offs), off_equal=int(sum(offs)))
        add("A8", "既定オフ", f"update() の検出が完全一致 {sum(same)}/{len(same)} 場面、pose() が 渡さない・None・0 で完全一致 {sum(offs)}/{len(offs)} 場面"
            + ("" if offs else "（8 フレームの列を走らせていない）"), ok if offs else None)
    else:
        add("A8", "既定オフ", "-", None)
    # A10
    for mo in A10_MO:
        a, miss, _ = _pool(rows, mo, 8)
        if not len(a):
            add("A10", mo, "-", None)
            continue
        f_rs, f_no = _frac(a[:, 1], 20), _frac(a[:, 0], 20)
        m, p = _med(a[:, 1]), _p90(a[:, 1])
        num[f"A10 {mo}"] = dict(n=len(a), miss=miss, frac20_rs=f_rs, frac20_none=f_no, median=m, p90=p, none_median=_med(a[:, 0]))
        ok = f_rs <= f_no + 0.005 and (mo != "h72" or (m <= 0.15 and p <= 0.5))
        add("A10", mo, f"20 度超 {100 * f_rs:.2f}% (補正なし {100 * f_no:.2f}%)、中央値 {m:.3f} 度、90% 点 {p:.3f} 度 (補正なし 中央値 {_med(a[:, 0]):.2f} 度)、n={len(a)} 見つからず {miss}", ok)
    return out, num


def report_only(rows):
    """合否のない報告: 比の間違い、並進、見つからなかった数、面内回転・接近・縦軸まわり。"""
    lines, num = [], {}
    for mo, tilt in [(m, 0) for m in A1_MO] + [(m, None) for m in CORE3]:
        u = _uncut(rows, mo, tilt)
        if u["n"]:
            name = ("正面 " if tilt == 0 else "") + mo
            num[f"uncut {name}"] = u
            lines.append(f"除かない場合 {name}: 除いていた {u['excluded']} / {u['n']}、中央値 {u['median']:.3f} 度、90% 点 {u['p90']:.3f} 度、"
                         f"20 度超 {100 * u['frac20']:.2f}%、0.5 度超の悪化 {100 * u['worse_frac']:.2f}%")
    for g in (0.8, 1.2):
        a, _, _ = _pool(rows, "h72", 3, g=g)
        if len(a):
            b = _med(a[:, 0])
            num[f"h72 ratio x{g}"] = dict(n=len(a), none_median=b, median=_med(a[:, 1]), p90=_p90(a[:, 1]))
            lines.append(f"比を {g} 倍に間違えた h72: 中央値 {_med(a[:, 1]):.3f} 度 = 補正なし ({b:.2f}) の {_med(a[:, 1]) / b:.3f} 倍、90% 点 {_p90(a[:, 1]):.3f} (n={len(a)})")
    for mo in M:
        a, miss, nh = _pool(rows, mo, 3)
        if len(a):
            num[f"3f {mo}"] = dict(n=len(a), miss=miss, rot_none=_med(a[:, 0]), rot=_med(a[:, 1]), rot_p90=_p90(a[:, 1]), trans_none=_med(a[:, 2]), trans=_med(a[:, 3]), nohist=nh)
            lines.append(f"{mo}: 回転の中央値 {_med(a[:, 0]):.3f} -> {_med(a[:, 1]):.3f} 度、90% 点 {_p90(a[:, 0]):.2f} -> {_p90(a[:, 1]):.2f}、"
                         f"並進 {_med(a[:, 2]):.3f} -> {_med(a[:, 3]):.3f} %、見つからず {miss}、履歴なしで除外 {nh} (n={len(a)})")
    return lines, num


def merge(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            rows += [json.loads(line) for line in f if line.strip()]
    res = {}
    for seed in sorted({r["seed"] for r in rows}):
        sr = [r for r in rows if r["seed"] == seed]
        j, num = judge(sr)
        lines, rnum = report_only(sr)
        res[str(seed)] = dict(judge=[dict(code=c, desc=d, value=v, ok=o) for c, d, v, o in j], numbers=num, report=rnum, report_lines=lines)
    return res


def render_table(res):
    out = []
    for seed, v in res.items():
        out.append(f"## 乱数 {seed}")
        out.append("")
        out.append("| 番号 | 条件 | 値 | 合否 |")
        out.append("|---|---|---|---|")
        for j in v["judge"]:
            out.append(f"| {j['code']} | {j['desc']} | {j['value']} | {'合格' if j['ok'] else ('未測定' if j['ok'] is None else '不合格')} |")
        out.append("")
        out += ["報告だけ:"] + [f"- {x}" for x in v["report_lines"]]
        out.append("")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--mo", nargs="*", default=None, help="動きの名前（--list）")
    ap.add_argument("--n", type=int, default=20, help="1 セル（大きさ × 傾き）あたりの場面数")
    ap.add_argument("--frames", type=int, choices=sorted(FRAMES), default=3)
    ap.add_argument("--ratio-scale", type=float, default=1.0, help="Tracker に渡す比を真の値の何倍にするか（報告だけ）")
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--merge", nargs="*", help="部分の jsonl（glob 可）を集めて合否の表を出す")
    ap.add_argument("--json", default=str(RESULTS / "rs_correct.json"), help="--merge の出力")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--plan", action="store_true")
    a = ap.parse_args()
    if a.list:
        print("\n".join(M))
        return
    if a.plan:
        print("\n".join(f"python benchmarks/eval_rs_correct.py {c}" for c in plan(a.seed)))
        return
    if a.merge is not None:
        paths = [q for p in a.merge for q in sorted(glob.glob(p))]
        res = merge(paths)
        Path(a.json).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
        print(render_table(res))
        return
    if not a.mo or not a.out:
        ap.error("--mo と --out が要る")
    bad = [m for m in a.mo if m not in M]
    if bad:
        ap.error(f"動きの名前が違う: {bad}")
    T = tasks_of(a.mo, a.seed, a.n, a.frames, a.ratio_scale)
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as p, open(a.out, "w") as f:
        for x in p.imap_unordered(task, T):
            for y in x:
                f.write(json.dumps(y) + "\n")
            f.flush()
    print(len(T), "tasks", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
