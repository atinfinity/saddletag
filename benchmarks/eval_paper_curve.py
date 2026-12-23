"""紙の曲がり・しわ（一方向にだけ曲がる面）の上のタグを、静止画で評価する (#185)。

紙は伸びないので、形は一方向にだけ曲がる面にする。紙の上の向き φ に沿った弧長 s に対し、接線の角 θ(s) を与え、
X(s) = ∫cos θ、Z(s) = ∫sin θ（表、4001 点、台形則）。紙の点 (s, w) → タグ座標 X(s)·e_s + w·e_w + Z(s)·ẑ（ẑ はカメラから遠ざかる向き）。
長さを保つので、モジュールの大きさは変わらない。
  cyl : θ = c·s/S（c = S/r。c > 0 は中央がカメラに近い凸、c < 0 は凹）
  wave: θ = (2πa/λ)·cos(2πs/λ + φ0)（しわ・波打ち。高さの振幅 ≈ a、φ0 は場面ごとの乱数）
  lift: s < 0.2S は平ら、その先は一定の曲率でカメラ側へ。タグの辺（s = S/2）の浮きが h になる（曲率 h / (0.045·S²)）
  |s| > 0.8S は接線をまっすぐ延ばす（巻き込みを防ぐ）。
描画は、画素の視線と面の交点をニュートン法で解く（1 px 格子で 5 回 → s を SS 格子へ双線形で拡大 → SS 格子で 2 回。
SS 格子で 12 回と同じ画像）。標本化は基準も処理後も同じ（テクスチャ → SS=4 の格子へ双線形 1 回 → 基本ぼけ 0.7 px → INTER_AREA）。
陰影（任意）: 拡散反射。明るさの係数 = max(0, n·l) / (n_平面·l)（最大 1/cos 30° = 1.155）。光は s–ẑ 面内で法線から 30°、左右は場面ごとの乱数。
基準: 同じ関数で θ ≡ 0（陰影の係数も 1）。ノイズ σ = 2 は基準と処理後で同じ配列。
一方向の曲がりだけ。折り目、2 方向のしわ、落ちる影、光沢は範囲外。値の範囲は推測（実物は測っていない）。

正解（四隅）: 曲がった面の上の四隅を投影した位置 = 画像に実際に写っている位置。
正解（姿勢）: タグの正方形の上の 11×11 点に、平らなタグを 3 次元で最小二乗の剛体合わせ（Kabsch）したもの = いちばん近い平らなタグ。
`grazing`: 紙の上（余白を含む）で法線と視線のなす角が 85° を超える点があれば立て、集計から外して枚数を出す（描画が信用できない）。
`corner_phys`: 内側の格子点 (1..M−1)² の正しい位置へ cv2.findHomography（最小二乗）を当て、そこから出した四隅と写っている四隅の差の最大 [px]
（内部の点に平面を当てる方式の帰結。判定はしない）。

判定の規則（本測定の前に固定。#180 の L1〜L3、W1〜W4 に姿勢の規則を足したもの。W5 は使わない。W4 は対象外: 背景は変わらない）:
  セル = 大きさ × 傾き × 条件。基準の検出率が 80% 未満のセルは判定しない。対象は「現実の範囲」だけ。「参考値」（ref:）は数字だけ。
  弱点は追試（seed 4321、当たったセルだけ）でも当たったものに限る。共通集合 = 基準でも処理後でも正解だった画像（grazing は除く）。
  L1: 検出率が基準より 10 ポイント以上低い。 L2: 共通集合 50 枚以上で四隅のずれの中央値が基準より max(0.5 px, 一辺の 1%) 以上大きい。
  L3: 共通集合のうち、基準で 5 px（かつ一辺の 5%）以下だったものが処理後に超える割合が 2% 以上。
  W1: L1 かつ検出率が ArUco と AprilTag の良いほうより 10 ポイント以上低い。W2: L2 か L3 に当たり、共通集合 50 枚以上の
  ArUco / AprilTag の良いほうより SaddleTag のずれの中央値（L3 なら超える割合）が大きい。W3: 基準になかった別 ID の検出が 1 枚でもある。
  姿勢: 1 枚・1 手法ごとに 3 つの姿勢を作る。検出の姿勢 = SaddleTag は saddles と obj_modules、ほかは 4 隅（巡回順は正解に合わせる）を
  IPPE + LM（synth_common.pose_from_points）。理想（oracle）= 同じ点の写っている正しい位置に同じ手順。正解の姿勢 = 上の Kabsch。
  total = 検出 対 正解、phys = 理想 対 正解（物理的に避けられない分。判定しない）、det = 検出 対 理想（検出器の分）。回転は度、並進は距離に対する %。
  L4: 共通集合 50 枚以上で total の中央値が基準より 1.0° 以上、または 1.0% 以上大きい。
  L5: 共通集合のうち det の回転が 20° を超える割合が、基準（total が 20° 超）より 5 ポイント以上多い。
  W6: det の中央値が基準の total の中央値より 1.0° / 1.0% 以上大きく（そのとき触れた量で）、かつ SaddleTag の total の中央値が
  ArUco と AprilTag の良いほう（共通集合 50 枚以上）より悪い（同じ量で）。
  W7: L5 に当たり、かつ det の回転が 20° を超える割合が ArUco と AprilTag の良いほうより 5 ポイント以上多い。
  1.0° / 1.0% / 20° / 5 ポイントは設計者の判断で決めた値（実機の要求からではない）。
  四隅（L2・L3・W2）は「写っている四隅」に対して測る。物理的な分との切り分けは W2 の「ほかの手法より悪いか」で行う。

条件の表（本測定: N = 100 枚/セル、1280×720、ノイズ σ = 2、seed 1234。追試は seed 4321）: 大きさ 48 / 96 px × 傾き 0 / 45° の 4 セル × 条件。
  現実の範囲 21（形だけ）+ 陰影あり 5 + 参考値 3（傾き 0° だけ）。
  N = 100 は本測定の前に決めた（試し n=4 の CPU 時間は 1 枚あたり 4〜14 秒。12 分を超えて 60 まで下げてよいところだが、共通集合 50 枚以上の規則が
  検出率の低い 45° のセルで効かなくなるので 100 のまま）。

  uv run --group bench python benchmarks/eval_paper_curve.py run   --out OUT.jsonl [--n 100] [--workers 3] [--budget 5400] [--root DIR]
  uv run --group bench python benchmarks/eval_paper_curve.py table OUT.jsonl [--rep REP.jsonl] [--write]
  uv run --group bench python benchmarks/eval_paper_curve.py figure OUT.jsonl --out DIR      （matplotlib が要る）
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import saddletag as st
from saddletag import render as rd

cv2.setNumThreads(1)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_camera_still as ec  # noqa: E402
import eval_defocus as ed  # noqa: E402
import synth_common as sy  # noqa: E402

RESULTS = HERE / "results"
METHODS = ed.METHODS
SS, PPM, QUIET, SIZE = rd.SS, rd.PPM, rd.QUIET, ed.SIZE
W0, H0 = 1280, 720
ISSUE = 185
N_DEFAULT, CHUNK = 100, 10
SEED_BASE = 1234
NOISE_SEED = 5678
SIGMA = 2.0
SIZES = (48, 96)
TILTS = (0, 45)
NT = 4001
NEWTON_COARSE, NEWTON_FINE = 5, 2
LIGHT_DEG = 30.0
GRAZING_DEG = 85.0
N_FIT = 11
ROT_BIG = 20.0

# ---- 条件の表（数字は推測）。id は "kind:param:φ°[:sh]"
def _cond(kind, p, phi=0, shade=False, ref=False):
    name = f"cyl{p:+g}" if kind == "cyl" else f"wave{p[0]:g}/{p[1]:g}" if kind == "wave" else f"lift{p:g}"
    cid = name + f"@{phi}" + (":sh" if shade else "")
    return dict(id=("ref:" if ref else "") + cid, kind=kind, p=p, phi=phi, shade=shade, ref=ref)


CONDS = (
    [_cond("cyl", c, phi) for c in (-0.8, -0.4, -0.2, 0.2, 0.4, 0.8) for phi in (0, 45)]
    + [_cond("cyl", c, 0) for c in (-0.1, 0.1)]
    + [_cond("wave", p, 0) for p in ((0.005, 0.5), (0.01, 0.5), (0.02, 0.5), (0.01, 1.0), (0.02, 1.0))]
    + [_cond("lift", h, 0) for h in (0.02, 0.05)]
    + [_cond("cyl", c, 0, shade=True) for c in (-0.4, 0.4, 0.8)]
    + [_cond("wave", (0.02, 0.5), 0, shade=True), _cond("lift", 0.05, 0, shade=True)]
    + [_cond("cyl", 1.6, 0, ref=True), _cond("wave", (0.04, 0.5), 0, ref=True), _cond("lift", 0.10, 0, ref=True)]
)
COND = {c["id"]: c for c in CONDS}
assert len(COND) == len(CONDS) == 29
JUDGED = [c["id"] for c in CONDS if not c["ref"]]
REFS = [c["id"] for c in CONDS if c["ref"]]
EPS = 1e-9
METRIC = ("rot", "t")


# ---------------------------------------------------------------- 形
def profile(kind, p, S=SIZE, phi0=0.0):
    """接線の角 θ(s) の表 s ∈ [−1.5S, 1.5S]。戻り値 (s, X, Z, θ)、X(0) = Z(0) = 0。Z > 0 はタグの奥（カメラから遠ざかる）。"""
    s = np.linspace(-1.5 * S, 1.5 * S, NT)
    if kind == "flat":
        th = np.zeros(NT)
    elif kind == "cyl":
        th = p / S * s
    elif kind == "wave":
        th = 2 * np.pi * p[0] / p[1] * np.cos(2 * np.pi * s / (p[1] * S) + phi0)
    elif kind == "lift":
        th = -(p / 0.045 / S) * np.clip(s - 0.2 * S, 0, None)
    else:
        raise ValueError(kind)
    th = np.interp(np.clip(s, -0.8 * S, 0.8 * S), s, th)
    ds = s[1] - s[0]

    def cum(f):
        return np.r_[0, np.cumsum((f[1:] + f[:-1]) / 2) * ds]
    X, Z = cum(np.cos(th)), cum(np.sin(th))
    i0 = NT // 2
    return s, X - X[i0], Z - Z[i0], th


def strength_deg(cond):
    """効果の強さ: 紙の上の |s| ≤ 0.5S での接線の角の最大 [度]（形だけの強さ。陰影は同じ）。"""
    prof = profile(cond["kind"], cond["p"], phi0=0.0)
    m = np.abs(prof[0]) <= 0.5 * SIZE
    return float(np.degrees(np.abs(prof[3][m]).max()))


def to3d(prof, phi, xy):
    """紙の座標 (N, 2) [m] → タグ座標の 3 次元。"""
    s_, X, Z, _ = prof
    es, ew = np.array([np.cos(phi), np.sin(phi)]), np.array([-np.sin(phi), np.cos(phi)])
    s, w = xy @ es, xy @ ew
    return np.c_[np.interp(s, s_, X)[:, None] * es + w[:, None] * ew, np.interp(s, s_, Z)]


def project(sc, prof, phi, mod, k):
    """モジュール座標 (N, 2)（辺 k モジュール）の点の画素座標。"""
    Q = (sc["K"] @ (sc["R"] @ to3d(prof, phi, (np.asarray(mod, float) - k / 2) * SIZE / k).T + sc["t"][:, None])).T
    return Q[:, :2] / Q[:, 2:]


def inverse(sc, prof, phi, u, v, iters=8, s_init=None):
    """画素の格子（u: 列, v: 行）→ 紙の座標 (x, y) [m] と s。視線と面の交点をニュートン法で解く。"""
    s_, X, Z, TH = prof
    R, t = sc["R"], sc["t"]
    Ki = np.linalg.inv(sc["K"])
    es, ew = np.r_[np.cos(phi), np.sin(phi), 0], np.r_[-np.sin(phi), np.cos(phi), 0]
    B = np.stack([es, ew, [0, 0, 1.0]]) @ R.T
    o = B @ (-t)
    A = B @ Ki
    ds, dw, dz = (A[i, 0] * u[None, :] + A[i, 1] * v[:, None] + A[i, 2] for i in range(3))
    s = o[0] - ds * o[2] / dz if s_init is None else s_init
    for _ in range(iters):
        s = np.clip(s, s_[0], s_[-1])
        x, z, th = np.interp(s, s_, X), np.interp(s, s_, Z), np.interp(s, s_, TH)
        g = ds * (z - o[2]) - dz * (x - o[0])
        s = s - g / (ds * np.sin(th) - dz * np.cos(th))
    s = np.clip(s, s_[0], s_[-1])
    x, z = np.interp(s, s_, X), np.interp(s, s_, Z)
    lam = ((x - o[0]) * ds + (z - o[2]) * dz) / (ds ** 2 + dz ** 2)
    w = o[1] + lam * dw
    return s * es[0] + w * ew[0], s * es[1] + w * ew[1], s


# ---------------------------------------------------------------- 描画
def texture(modules):
    src = np.kron(np.pad(modules, QUIET, constant_values=1), np.ones((PPM, PPM), np.uint8))
    return (src * (215 - 30) + 30).astype(np.float32)


def _box_of(pts, W, H, pad=11):
    return (int(max(0, np.floor(pts[:, 0].min()) - pad)), int(max(0, np.floor(pts[:, 1].min()) - pad)),
            int(min(W, np.ceil(pts[:, 0].max()) + pad)), int(min(H, np.ceil(pts[:, 1].max()) + pad)))


def _ss_grid(box):
    x0, y0, x1, y1 = box
    xs = (np.arange((x1 - x0) * SS) - (SS - 1) / 2) / SS + x0
    ys = (np.arange((y1 - y0) * SS) - (SS - 1) / 2) / SS + y0
    return xs, ys


def light_vec(sign):
    """(e_s, e_w, ẑ) 座標で光の向き（光源へ）。平らな紙の法線（カメラ側）は (0, 0, −1)。"""
    return np.array([sign * np.sin(np.radians(LIGHT_DEG)), 0.0, -np.cos(np.radians(LIGHT_DEG))])


def shading(theta, light):
    """拡散反射の係数 max(0, n·l) / (n_平面·l)。n = (sin θ, 0, −cos θ)。"""
    return np.clip((np.sin(theta) * light[0] - np.cos(theta) * light[2]) / (-light[2]), 0, None)


def render_curved(modules, sc, prof, phi, light=None, fast=True):
    """ノイズなしの float32 画像。fast=False は SS 格子で 12 回（確認用）。"""
    H, W = sc["bg"].shape
    k = modules.shape[0]
    tex = texture(modules)
    e = np.linspace(-QUIET, k + QUIET, 25)
    edge = np.r_[np.c_[e, e * 0 - QUIET], np.c_[e, e * 0 + k + QUIET], np.c_[e * 0 - QUIET, e], np.c_[e * 0 + k + QUIET, e]]
    box = _box_of(project(sc, prof, phi, edge, k), W, H)
    x0, y0, x1, y1 = box
    xs, ys = _ss_grid(box)
    if fast:
        sz = ((x1 - x0) * SS, (y1 - y0) * SS)
        s0 = inverse(sc, prof, phi, np.arange(x0, x1, dtype=float), np.arange(y0, y1, dtype=float), iters=NEWTON_COARSE)[2]
        s0 = cv2.resize(s0, sz, interpolation=cv2.INTER_LINEAR)
        x, y, s = inverse(sc, prof, phi, xs, ys, iters=NEWTON_FINE, s_init=s0)
    else:
        x, y, s = inverse(sc, prof, phi, xs, ys, iters=12)
    tx = ((x / (SIZE / k) + k / 2 + QUIET) * PPM - .5).astype(np.float32)
    ty = ((y / (SIZE / k) + k / 2 + QUIET) * PPM - .5).astype(np.float32)
    hi = cv2.resize(sc["bg"][y0:y1, x0:x1], ((x1 - x0) * SS, (y1 - y0) * SS), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    t = cv2.remap(tex, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if light is not None:
        t = t * shading(np.interp(s, prof[0], prof[3]), light)
    inside = (tx >= 0) & (tx <= tex.shape[1] - 1) & (ty >= 0) & (ty <= tex.shape[0] - 1)
    hi = cv2.GaussianBlur(np.where(inside, t, hi), (0, 0), ed.BASE_SIGMA * SS)
    img = sc["bg"].astype(np.float32).copy()
    img[y0:y1, x0:x1] = cv2.resize(hi, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    return img


# ---------------------------------------------------------------- 正解
def kabsch(P, Q):
    """Q ≈ R P + t の最小二乗の剛体合わせ。"""
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((Q - qc).T @ (P - pc))
    D = np.diag([1, 1, np.linalg.det(U @ Vt)])
    R = U @ D @ Vt
    return R, qc - R @ pc


def truth_pose(sc, prof, phi):
    """いちばん近い平らなタグの姿勢（カメラ座標）と、貼ってある面（場面の R, t）。"""
    g = np.linspace(-SIZE / 2, SIZE / 2, N_FIT)
    xy = np.array([[a, b] for a in g for b in g])
    Rk, tk = kabsch(np.c_[xy, np.zeros(len(xy))], to3d(prof, phi, xy))
    return sc["R"] @ Rk, sc["R"] @ tk + sc["t"]


def grazing_max_deg(sc, prof, phi, k):
    """紙（余白を含む）の上で、法線と視線のなす角（0〜90°）の最大。"""
    e = np.linspace(-(k / 2 + QUIET), k / 2 + QUIET, 41) * SIZE / k
    xy = np.array([[a, b] for a in e for b in e])
    P3 = to3d(prof, phi, xy)
    es = np.array([np.cos(phi), np.sin(phi)])
    th = np.interp(xy @ es, prof[0], prof[3])
    n = np.c_[-np.sin(th)[:, None] * es, np.cos(th)]
    Pc = (sc["R"] @ P3.T).T + sc["t"]
    nc = (sc["R"] @ n.T).T
    cosv = np.abs(np.sum(nc * Pc, 1)) / np.linalg.norm(Pc, axis=1)
    return float(np.degrees(np.arccos(np.clip(cosv.min(), 0, 1))))


def corner_phys(sc, prof, phi, k):
    """内側の格子点 (1..k−1)² に最小二乗のホモグラフィを当てて出した四隅と、写っている四隅の差の最大 [px]。"""
    g = np.arange(1, k)
    mod = np.array([[a, b] for a in g for b in g], float)
    Hm, _ = cv2.findHomography(mod, project(sc, prof, phi, mod, k), 0)
    c = np.float64([[0, 0], [k, 0], [k, k], [0, k]])
    pred = cv2.perspectiveTransform(c.reshape(-1, 1, 2), Hm).reshape(-1, 2)
    return float(np.linalg.norm(pred - project(sc, prof, phi, c, k), axis=1).max())


def pose_diff(a, b):
    """(R, t) a の b に対するずれ: 回転 [度]、並進は ‖t_b‖ に対する %。"""
    Ra, ta = a
    Rb, tb = b
    ang = np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))
    return float(ang), float(np.linalg.norm(np.ravel(ta) - np.ravel(tb)) / np.linalg.norm(tb) * 100)


def solve_pose(obj, pts, K):
    r, t = sy.pose_from_points(obj, pts, K, None)
    return cv2.Rodrigues(r)[0], np.ravel(t)


# ---------------------------------------------------------------- 場面
def scene_of(seed, size, tilt, i, W=W0, H=H0):
    """位置・姿勢・背景・ID は ed.scene と同じ。続けて wave の位相と光の左右。"""
    r = np.random.default_rng(np.random.SeedSequence([seed, ISSUE, size, tilt, i]))
    sc = ec.scene(r, W, H, size, tilt)
    ids = {m: int(r.integers(0, ed.n_ids(m))) for m in METHODS}
    phi0 = float(r.uniform(0, 2 * np.pi))
    sign = float(r.choice([-1.0, 1.0]))
    return sc, ids, phi0, sign


def geometry(sc, cond, phi0, sign, k):
    """1 場面 1 条件の幾何（手法に依らない）。cond が None なら平ら。"""
    if cond is None:
        prof, phi, light = profile("flat", 0), 0.0, None
    else:
        prof, phi = profile(cond["kind"], cond["p"], phi0=phi0), np.radians(cond["phi"])
        light = light_vec(sign) if cond["shade"] else None
    unit = np.float64([[0, 0], [1, 0], [1, 1], [0, 1]])
    gt = project(sc, prof, phi, unit, 1)
    return dict(prof=prof, phi=phi, light=light, gt=gt, center=gt.mean(0), truth=truth_pose(sc, prof, phi),
                graz=grazing_max_deg(sc, prof, phi, k), cphys=corner_phys(sc, prof, phi, k))


def noise_for(shape, size, tilt, i, mi, sigma=SIGMA):
    n = np.empty(shape, np.float32)
    seed = int(np.random.SeedSequence([NOISE_SEED, ISSUE, size, tilt, i, mi]).generate_state(1)[0] % (2 ** 31 - 2)) + 1
    cv2.setRNGSeed(seed)
    cv2.randn(n, 0, sigma)
    return n


# ---------------------------------------------------------------- 検出と採点
def _align(c, gt):
    """巡回順（と逆回り）を正解に合わせて並べ替えた c（平均距離が最小になるもの）。"""
    best = None
    for x in (c, c[::-1]):
        for k in range(4):
            y = np.roll(x, k, 0)
            d = np.linalg.norm(y - gt, axis=1).mean()
            if best is None or d < best[0]:
                best = (d, y)
    return best[1]


def detect_full(method, img, april_off):
    """[(id, 四隅 4x2, モジュール座標 (N, 2)（SaddleTag の saddles の元、ほかは四隅の 0/1）, 画素の点 (N, 2))]"""
    unit = np.float64([[0, 0], [1, 0], [1, 1], [0, 1]])
    if method == "SaddleTag":
        return [(int(d.id), np.asarray(d.corners, float), np.asarray(d.obj_modules, float), np.asarray(d.saddles, float))
                for d in st.detect(img)]
    return [(i, c, unit, c) for i, c in ec.detect_corners(method, img, april_off)]


def judge_image(method, img, tid, geo, sc, size, april_off, k):
    """[ok, wrong, far, 四隅の最大のずれ, total 回転, total 並進%, det 回転, det 並進%, phys 回転, phys 並進%]（姿勢は ok のときだけ）"""
    gt, center, S = geo["gt"], geo["center"], size
    ok = wrong = False
    far = 0
    best = None
    for did, c, mod, pts in detect_full(method, img, april_off):
        dist = float(np.linalg.norm(c.mean(0) - center))
        if dist < 0.3 * S and did == tid:
            ok = True
            e = ec.corner_max_err(c, gt)
            if best is None or e < best[0]:
                best = (e, c, mod, pts)
        elif dist < 0.5 * S:
            wrong = True
        else:
            far += 1
    out = [int(ok), int(wrong), far, None if best is None else round(best[0], 3)] + [None] * 6
    if best is None:
        return out
    _, c, mod, pts = best
    if method != "SaddleTag":
        pts = _align(c, gt)
    kk = st.M if method == "SaddleTag" else 1
    obj = np.c_[(mod - kk / 2.0) * (SIZE / kk), np.zeros(len(mod))]
    K = sc["K"]
    det = solve_pose(obj, pts, K)
    ora = solve_pose(obj, project(sc, geo["prof"], geo["phi"], mod, kk), K)
    for j, (a, b) in enumerate(((det, geo["truth"]), (det, ora), (ora, geo["truth"]))):
        d = pose_diff(a, b)
        out[4 + 2 * j], out[5 + 2 * j] = round(d[0], 4), round(d[1], 4)
    return out


# ---------------------------------------------------------------- 1 塊
def run_task(a):
    """a: dict(size, tilt, chunk, n, seed, conds, april_off, W, H)。n は 1 塊の枚数。"""
    size, tilt, chunk, n, seed, W, H = a["size"], a["tilt"], a["chunk"], a["n"], a["seed"], a["W"], a["H"]
    conds = [COND[c] for c in a["conds"]]
    ed.detectors()
    k = st.module_matrix(0).shape[0]
    assert k == st.M
    t0 = time.time()
    imgs = []
    for i in range(chunk * n, (chunk + 1) * n):
        sc, ids, phi0, sign = scene_of(seed, size, tilt, i, W, H)
        geos = {"none": geometry(sc, None, phi0, sign, k)}
        for c in conds:
            geos[c["id"]] = geometry(sc, c, phi0, sign, k)
        rec = {cid: {} for cid in geos}
        for mi, m in enumerate(METHODS):
            mods = ed.modules_of(m, ids[m])
            noise = noise_for((H, W), size, tilt, i, mi)
            for cid, g in geos.items():
                if cid != "none" and g["graz"] > GRAZING_DEG:
                    continue
                img = ec.to_u8(render_curved(mods, sc, g["prof"], g["phi"], g["light"]) + noise)
                rec[cid][m] = judge_image(m, img, ids[m], g, sc, size, a["april_off"], k)
        imgs.append(dict(i=i, graz={c: round(g["graz"], 1) for c, g in geos.items()}, cphys={c: round(g["cphys"], 3) for c, g in geos.items()},
                         r=rec))
    return dict(size=size, tilt=tilt, chunk=chunk, n=n, seed=seed, conds=a["conds"], april_off=a["april_off"], imgs=imgs,
                sec=round(time.time() - t0, 1))


# ---------------------------------------------------------------- 走らせる
def key_of(j):
    return (j["size"], j["tilt"], j["chunk"], j["n"], j["seed"], tuple(j["conds"]))


def tasks_of(n, chunk=CHUNK, seed=SEED_BASE, cells=None, april_off=(0.0, 0.0), W=W0, H=H0):
    """cells が None なら表の全部。cells は (size, tilt, 条件 id) の列（追試）。傾き 0 でだけ参考値を入れる。"""
    by = {}
    if cells is None:
        for s in SIZES:
            for tl in TILTS:
                by[(s, tl)] = [c["id"] for c in CONDS if not (c["ref"] and tl != 0)]
    else:
        for s, tl, cid in cells:
            by.setdefault((s, tl), []).append(cid)
    t = []
    for (s, tl), cs in sorted(by.items()):
        k = min(chunk, n)
        t += [dict(size=s, tilt=tl, chunk=c, n=k, seed=seed, conds=cs, april_off=april_off, W=W, H=H) for c in range(-(-n // k))]
    return t


def cmd_run(a):
    import os
    out = Path(a.out)
    root = Path(a.root) if a.root else Path("/nonexistent")
    lock, heavy = root / "SPEED_LOCK", root / "HEAVY" / a.tag
    done = {key_of(json.loads(line)) for line in open(out)} if out.exists() else set()
    cells = None
    if a.cells:
        cells = [(int(c.split(",")[0]), int(c.split(",")[1]), c.split(",", 2)[2]) for c in a.cells]
    tasks = [t for t in tasks_of(a.n, a.chunk, a.seed_base, cells) if key_of(t) not in done]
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
                    print(r["size"], r["tilt"], r["chunk"], f"{r['sec']:.0f}s", flush=True)
                feed()
    finally:
        heavy.unlink(missing_ok=True)
    print(f"stopped after {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- 集計と判定
def load(path):
    return [json.loads(line) for line in open(path)]


def med(v):
    return float(np.median(v)) if len(v) else None


def group_cells(rows):
    """行（塊）を (size, tilt) ごとの画像の列（番号順）へ。"""
    g = {}
    for r in sorted(rows, key=lambda r: (r["size"], r["tilt"], r["chunk"])):
        g.setdefault((r["size"], r["tilt"]), []).extend(r["imgs"])
    return g


def cell_stats(imgs, size, cond, method):
    """1 セル 1 条件 1 手法。grazing の画像は除く。共通集合 = 基準でも条件でも正解だった画像。"""
    use = [im for im in imgs if im["graz"][cond] <= GRAZING_DEG and method in im["r"][cond]]
    pr = [(im["r"][cond][method], im["r"]["none"][method]) for im in use]
    ok = [x for x, _ in pr if x[0]]
    both = [(x, b) for x, b in pr if x[0] and b[0]]
    l3 = sum((ec.is_big(x[3], size, "px") and not ec.is_big(b[3], size, "px")) or (ec.is_big(x[3], size, "rel") and not ec.is_big(b[3], size, "rel"))
             for x, b in both)
    det_big = sum(x[6] > ROT_BIG for x, _ in both)
    base_big = sum(b[4] > ROT_BIG for _, b in both)
    cn = len(both)
    f = lambda j, src=0: [p[src][j] for p in both]       # noqa: E731
    return dict(n=len(pr), n_graz=len(imgs) - len(use), ok=len(ok), base_ok=sum(b[0] for _, b in pr), wrong=sum(x[1] for x, _ in pr),
                new_wrong=sum(1 for x, b in pr if x[1] and not b[1]), far=sum(x[2] for x, _ in pr),
                err_med=med([x[3] for x in ok]), common_n=cn, common_err_med=med(f(3)), common_base_err_med=med(f(3, 1)),
                common_l3=l3, common_l3_frac=l3 / cn if cn else None,
                total_rot=med(f(4)), total_t=med(f(5)), det_rot=med(f(6)), det_t=med(f(7)), phys_rot=med(f(8)), phys_t=med(f(9)),
                base_total_rot=med(f(4, 1)), base_total_t=med(f(5, 1)),
                det_big=det_big / cn if cn else None, base_big=base_big / cn if cn else None,
                cphys_med=med([im["cphys"][cond] for im in use]))


def judge_cells(rows):
    """判定（モジュールの docstring の規則）。戻り値 dict(cells=[…], w3=[…])。参考値のセルも数字は残し、rules は空。"""
    out = dict(cells=[], w3=[])
    for (size, tilt), imgs in group_cells(rows).items():
        for cond in [c for c in imgs[0]["r"] if c != "none"]:
            ref = COND[cond]["ref"]
            s = cell_stats(imgs, size, cond, "SaddleTag")
            others = {m: cell_stats(imgs, size, cond, m) for m in METHODS[1:]}
            n = s["n"]
            base_rate, rate = (s["base_ok"] / n, s["ok"] / n) if n else (0.0, 0.0)
            e = dict(size=size, tilt=tilt, cond=cond, ref=ref, n=n, n_graz=s["n_graz"], base_rate=base_rate, rate=rate, st=s, others=others,
                     rules=[], skipped=base_rate < 0.8 - EPS)
            if s["new_wrong"]:
                out["w3"].append(dict(size=size, tilt=tilt, cond=cond, ref=ref, new_wrong=s["new_wrong"], n=n))
            if not e["skipped"] and not ref and n:
                R = e["rules"]
                cn = s["common_n"]
                better = [o for o in others.values() if o["common_n"] >= 50]
                best_rate = max(o["ok"] / o["n"] for o in others.values() if o["n"])
                l1 = base_rate - rate >= 0.10 - EPS
                l2 = cn >= 50 and s["common_err_med"] - s["common_base_err_med"] >= max(0.5, 0.01 * size) - EPS
                l3 = cn > 0 and s["common_l3_frac"] >= 0.02 - EPS
                l4 = cn >= 50 and (s["total_rot"] - s["base_total_rot"] >= 1.0 - EPS or s["total_t"] - s["base_total_t"] >= 1.0 - EPS)
                l5 = cn > 0 and s["det_big"] - s["base_big"] >= 0.05 - EPS
                if l1:
                    R.append("L1")
                if l2:
                    R.append("L2")
                if l3:
                    R.append("L3")
                if l4:
                    R.append("L4")
                if l5:
                    R.append("L5")
                if l1 and rate <= best_rate - 0.10 + EPS:
                    R.append("W1")
                if (l2 and better and s["common_err_med"] > min(o["common_err_med"] for o in better)) or \
                        (l3 and better and s["common_l3_frac"] > min(o["common_l3_frac"] for o in better)):
                    R.append("W2")
                if s["new_wrong"]:
                    R.append("W3")
                if cn >= 50 and better:
                    for lab, (dk, bk, tk) in (("rot", ("det_rot", "base_total_rot", "total_rot")), ("t", ("det_t", "base_total_t", "total_t"))):
                        if s[dk] - s[bk] >= 1.0 - EPS and s[tk] > min(o[tk] for o in better):
                            R.append("W6")
                            break
                if l5 and better and s["det_big"] - min(o["det_big"] for o in better) >= 0.05 - EPS:
                    R.append("W7")
            out["cells"].append(e)
    return out


def hit_keys(j):
    return {(e["size"], e["tilt"], e["cond"], r) for e in j["cells"] for r in set(e["rules"])}


def _f(v, d=2):
    return "-" if v is None else f"{v:.{d}f}"


def cmd_table(a):
    rows = load(a.cur)
    offs = {tuple(r["april_off"]) for r in rows}
    assert len(offs) == 1, offs
    j = judge_cells(rows)
    hits = hit_keys(j)
    rep = hit_keys(judge_cells(load(a.rep))) if a.rep else None
    print(f"塊 {len(rows)}、AprilTag の画素中心のずれ {list(offs)[0]}")
    print("\nセル | 条件 | n (grazing) | 基準 % | 検出 % ST/AR/AP | 四隅中央 px ST/AR/AP | total 回転° ST/AR/AP | phys 回転° | det 回転° | "
          "total 並進% ST/AR/AP | phys 並進% | cphys px | det>20° % ST (基準) | 規則")
    for e in sorted(j["cells"], key=lambda e: (e["size"], e["tilt"], COND[e["cond"]]["ref"], CONDS.index(COND[e["cond"]]))):
        s, o = e["st"], e["others"]
        tri = lambda k: " / ".join(_f(x[k]) for x in (s, o["ArUco"], o["AprilTag"]))     # noqa: E731
        rate = " / ".join(_f(100 * x["ok"] / x["n"], 1) if x["n"] else "-" for x in (s, o["ArUco"], o["AprilTag"]))
        print(f"{e['size']}/{e['tilt']} | {e['cond']} | {e['n']} ({e['n_graz']}) | {100 * e['base_rate']:.0f} | {rate} | {tri('err_med')} | {tri('total_rot')} | "
              f"{_f(s['phys_rot'])} | {_f(s['det_rot'])} | {tri('total_t')} | {_f(s['phys_t'])} | {_f(s['cphys_med'])} | "
              f"{_f(None if s['det_big'] is None else 100 * s['det_big'], 1)} ({_f(None if s['base_big'] is None else 100 * s['base_big'], 1)}) | "
              f"{','.join(e['rules']) or ('見送り' if e['skipped'] else ('参考' if e['ref'] else '-'))}")
    print("\nW3（新しい別 ID）", [(w["size"], w["tilt"], w["cond"], w["new_wrong"]) for w in j["w3"]])
    print(f"\n判定: セル×条件 {len(j['cells'])}、基準 80% 未満で見送り {sum(e['skipped'] for e in j['cells'])}")
    for k in sorted(hits, key=str):
        print("当たり", k, "" if rep is None else ("追試でも当たり" if k in rep else "追試では当たらず"))
    if not hits:
        print("当たったセルなし")
    if a.write:
        from env_info import env_info
        RESULTS.mkdir(exist_ok=True)
        jp = RESULTS / "paper_curve.json"
        both = None if rep is None else sorted(map(list, hits & rep), key=str)
        json.dump(dict(env=env_info(), model=model_dict(offs), judgement=j, hits=sorted(map(list, hits), key=str), replication=both),
                  open(jp, "w"), indent=1, ensure_ascii=False)
        print("wrote", jp)


def model_dict(offs=None):
    return dict(sizes=list(SIZES), tilts=list(TILTS), sigma=SIGMA, conds=[dict(c, strength_deg=round(strength_deg(c), 2)) for c in CONDS],
                seed_base=SEED_BASE, noise_seed=NOISE_SEED, res=[W0, H0], base_sigma=ed.BASE_SIGMA, chunk=CHUNK, light_deg=LIGHT_DEG,
                grazing_deg=GRAZING_DEG, n_fit=N_FIT, april_off=list(offs)[0] if offs else None, judged=JUDGED, refs=REFS)


# ---------------------------------------------------------------- 図
EXAMPLE_CELLS = ((48, 45), (96, 0), (96, 45))        # 成功例の列（大きさは 2 つだけなので小・小・大の傾きで分ける。先に固定）
KIND_MARK = dict(cyl="o", wave="s", lift="^")
METHOD_COLOR = dict(SaddleTag="tab:red", ArUco="tab:blue", AprilTag="tab:green")
REF_BORDER_DEG = 25.0                                 # 現実の範囲（最大 22.9°）と参考値（最小 28.8°）の境


def _setup_matplotlib():
    """matplotlib は図のときだけ。環境になければ PYTHONPATH に入れておく（環境は変えない）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Hiragino Sans", "Arial Unicode MS", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def _is_failure(x, size):
    """失敗 = 未検出、四隅の大外れ（5 px または 一辺の 5% 超）、姿勢の取り違え（det の回転 20° 超）。"""
    return (not x[0]) or ec.is_big(x[3], size, "px") or ec.is_big(x[3], size, "rel") or (x[6] is not None and x[6] > ROT_BIG)


def pick_examples(rows):
    """図 1 の画像の選び方（結果を見る前に決めた規則）。戻り値 (成功例 3 つ, 失敗例 最大 3 つ, 失敗例の注記)。
    各要素は (size, tilt, 条件 id, 画像番号)。"""
    j = judge_cells(rows)
    g = group_cells(rows)
    cells = {(e["size"], e["tilt"], e["cond"]): e for e in j["cells"]}
    ok_ex = []
    for size, tilt in EXAMPLE_CELLS:
        cs = [c for c in JUDGED if not COND[c]["shade"] and (size, tilt, c) in cells and cells[(size, tilt, c)]["rate"] >= 0.8 - EPS]
        if not cs:
            continue
        cond = max(cs, key=lambda c: (strength_deg(COND[c]), -CONDS.index(COND[c])))
        imgs = g[(size, tilt)]
        ok = [(im["r"][cond]["SaddleTag"][3], im["i"]) for im in imgs
              if im["graz"][cond] <= GRAZING_DEG and im["r"][cond]["SaddleTag"][0]]
        m = np.median([e for e, _ in ok])
        ok_ex.append((size, tilt, cond, min(ok, key=lambda x: (abs(x[0] - m), x[1]))[1]))
    hit = sorted({(e["size"], e["tilt"], e["cond"]) for e in j["cells"] if any(r in ("L1", "L2", "L3", "L4", "L5") for r in e["rules"])},
                 key=lambda k: (strength_deg(COND[k[2]]), k[0], k[1]))
    note = "判定に当たったセルから"
    if not hit:
        hit = sorted({(e["size"], e["tilt"], e["cond"]) for e in j["cells"] if e["ref"] and not e["skipped"]},
                     key=lambda k: (strength_deg(COND[k[2]]), k[0], k[1]))
        note = "参考（当たりなし。参考値の条件から）"
    fail = []
    for size, tilt, cond in hit:
        for im in g[(size, tilt)]:
            x = im["r"][cond]["SaddleTag"] if "SaddleTag" in im["r"][cond] else None
            if x is not None and im["graz"][cond] <= GRAZING_DEG and _is_failure(x, size):
                fail.append((size, tilt, cond, im["i"]))
            if len(fail) == 3:
                break
        if len(fail) == 3:
            break
    if not fail:
        note = "失敗例なし"
    return ok_ex, fail, note


def render_example(size, tilt, cond, i, seed, april_off=(0.0, 0.0)):
    """SaddleTag の 1 枚（基準, 処理後）と、検出した四隅、正解の四隅。"""
    sc, ids, phi0, sign = scene_of(seed, size, tilt, i)
    k = st.module_matrix(0).shape[0]
    mods = ed.modules_of("SaddleTag", ids["SaddleTag"])
    noise = noise_for(sc["bg"].shape, size, tilt, i, 0)
    out = []
    for c in (None, COND[cond]):
        geo = geometry(sc, c, phi0, sign, k)
        img = ec.to_u8(render_curved(mods, sc, geo["prof"], geo["phi"], geo["light"]) + noise)
        det = [d for d in st.detect(img) if d.id == ids["SaddleTag"]]
        out.append((img, geo["gt"], np.asarray(det[0].corners, float) if det else None))
    return out


def _frame(ax, pair, size, title):
    (img0, gt0, d0), (img1, gt1, d1) = pair
    cx, cy = gt1.mean(0)
    h = size
    x0, y0 = int(round(cx - h)), int(round(cy - h))
    side = 2 * h
    pad = np.zeros((img0.shape[0] + 2 * side, img0.shape[1] + 2 * side), np.uint8)
    tiles = []
    for img, gt, d in pair:
        pad[:] = 128
        pad[side:side + img.shape[0], side:side + img.shape[1]] = img
        tiles.append((pad[y0 + side:y0 + side + side, x0 + side:x0 + side + side].copy(), gt, d))
    ax.imshow(np.hstack([t[0] for t in tiles]), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    for n, (_, gt, d) in enumerate(tiles):
        o = np.array([n * side - x0, -y0])
        q = np.vstack([gt, gt[:1]]) + o
        ax.plot(q[:, 0], q[:, 1], "-", color="lime", lw=0.8)
        if d is not None:
            q = np.vstack([d, d[:1]]) + o
            ax.plot(q[:, 0], q[:, 1], "-", color="red", lw=0.8)
    ax.set_xlim(0, 2 * side)
    ax.set_ylim(side, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=7)


def make_examples(rows, out, seed):
    plt = _setup_matplotlib()
    ok_ex, fail, note = pick_examples(rows)
    fig, axes = plt.subplots(2, 3, figsize=(15, 6.2))
    for ax in axes.ravel():
        ax.axis("off")
    for row, items, label in ((0, ok_ex, "成功例"), (1, fail, "失敗例（" + note + "）")):
        for col, (size, tilt, cond, i) in enumerate(items):
            ax = axes[row, col]
            ax.axis("on")
            pair = render_example(size, tilt, cond, i, seed)
            e = "未検出" if pair[1][2] is None else f"四隅のずれ {ec.corner_max_err(pair[1][2], pair[1][1]):.1f} px"
            x = next(im for im in group_cells(rows)[(size, tilt)] if im["i"] == i)["r"][cond]["SaddleTag"]
            if x[6] is not None:
                e += f"、姿勢 det {x[6]:.1f}°"
            _frame(ax, pair, size, f"{label}\n{size}px 傾き{tilt}° {cond} 画像#{i}\n左 基準 | 右 処理後（{e}）")
    fig.text(0.5, 0.01, "緑 = 正解の四隅（写っている位置）、赤 = SaddleTag の検出。合成画像（実機の録画ではない）。", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97), h_pad=3.5)
    fig.savefig(Path(out) / "paper_curve_examples.png", dpi=110)
    plt.close(fig)
    return ok_ex, fail, note


def make_curves(rows, out):
    plt = _setup_matplotlib()
    j = judge_cells(rows)
    cells = {(e["size"], e["tilt"], e["cond"]): e for e in j["cells"]}
    cond_ids = [c["id"] for c in CONDS if not c["shade"]]
    fig, axes = plt.subplots(5, 4, figsize=(16, 15), sharex=True)
    for col, (size, tilt) in enumerate((s, t) for s in SIZES for t in TILTS):
        for c in cond_ids:
            e = cells.get((size, tilt, c))
            if e is None:
                continue
            x = strength_deg(COND[c])
            mk = KIND_MARK[COND[c]["kind"]]
            for m, v in (("SaddleTag", e["st"]), ("ArUco", e["others"]["ArUco"]), ("AprilTag", e["others"]["AprilTag"])):
                col_ = METHOD_COLOR[m]
                if v["n"]:
                    axes[0, col].plot(x, 100 * v["ok"] / v["n"], mk, color=col_, ms=5, mfc=col_ if COND[c]["phi"] == 0 else "none", alpha=.8)
                if v["err_med"] is not None:
                    axes[1, col].plot(x, v["err_med"], mk, color=col_, ms=5, mfc=col_ if COND[c]["phi"] == 0 else "none", alpha=.8)
                if v["total_rot"] is not None:
                    axes[2, col].plot(x, v["total_rot"], mk, color=col_, ms=5, mfc=col_ if COND[c]["phi"] == 0 else "none", alpha=.8)
                    axes[3, col].plot(x, v["total_t"], mk, color=col_, ms=5, mfc=col_ if COND[c]["phi"] == 0 else "none", alpha=.8)
                if v["phys_rot"] is not None and m == "SaddleTag":
                    axes[2, col].plot(x, v["phys_rot"], "x", color="k", ms=5, alpha=.7)
                    axes[3, col].plot(x, v["phys_t"], "x", color="k", ms=5, alpha=.7)
            if e["st"]["cphys_med"] is not None:
                axes[4, col].plot(x, e["st"]["cphys_med"], mk, color="gray", ms=5)
        axes[0, col].set_title(f"一辺 {size} px、傾き {tilt}°")
        for r_ in range(5):
            axes[r_, col].axvline(REF_BORDER_DEG, color="k", ls=":", lw=0.8)
            axes[r_, col].grid(alpha=.3)
        axes[4, col].set_xlabel("効果の強さ: 紙の接線の角の最大 [度]（点線の右は参考値）")
    for r_, lab in enumerate(["検出率 [%]", "四隅のずれの中央値 [px]", "姿勢 回転の中央値 [度]（x = phys）", "姿勢 並進の中央値 [%]（x = phys）",
                              "corner_phys [px]（平面を当てた四隅の物理的な分）"]):
        axes[r_, 0].set_ylabel(lab, fontsize=8)
    for r_ in (1, 2, 3, 4):
        for c_ in range(4):
            axes[r_, c_].set_yscale("log")
    for c_ in range(4):
        axes[0, c_].set_ylim(-3, 103)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, marker="o", ls="", label=m) for m, c in METHOD_COLOR.items()]
    h += [Line2D([], [], color="gray", marker=mk, ls="", label=k) for k, mk in KIND_MARK.items()]
    h += [Line2D([], [], color="k", marker="o", mfc="none", ls="", label="φ=45°（中空）")]
    axes[0, 0].legend(handles=h, fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(Path(out) / "paper_curve_curves.png", dpi=100)
    plt.close(fig)


def make_figures(a):
    Path(a.out).mkdir(parents=True, exist_ok=True)
    rows = load(a.cur)
    seed = rows[0]["seed"]
    ex = make_examples(rows, a.out, seed)
    make_curves(rows, a.out)
    print("examples", ex)


def cmd_figure(a):
    make_figures(a)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--n", type=int, default=N_DEFAULT, help="1 セルの枚数")
    r.add_argument("--chunk", type=int, default=CHUNK, help="再開の単位（枚）")
    r.add_argument("--workers", type=int, default=3)
    r.add_argument("--budget", type=float, default=5400)
    r.add_argument("--seed-base", type=int, default=SEED_BASE, help="場面の seed（追試は 4321）")
    r.add_argument("--cells", nargs="*", default=None, help="size,tilt,条件 id の列（追試で同じセルだけ測る）")
    r.add_argument("--root", default="", help="SPEED_LOCK と HEAVY/ のある所")
    r.add_argument("--tag", default=str(ISSUE))
    t = sub.add_parser("table")
    t.add_argument("cur")
    t.add_argument("--rep", default="")
    t.add_argument("--write", action="store_true", help="benchmarks/results/paper_curve.json に書く")
    f = sub.add_parser("figure")
    f.add_argument("cur")
    f.add_argument("--rep", default="")
    f.add_argument("--out", required=True)
    a = ap.parse_args()
    {"run": cmd_run, "table": cmd_table, "figure": cmd_figure}[a.cmd](a)


if __name__ == "__main__":
    main()
