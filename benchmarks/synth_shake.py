"""曲線・不均一な手ブレの合成。位置によらない PSF(点広がり関数)を作って畳み込む。numpy と cv2 だけで動く。

PSF の作り方: 軌跡を時間で等間隔に NPTS 点サンプルする(滞在が長い所には点が集まる = 重み = 滞在時間)。
重心を原点に移し、双線形で 1 px 格子に配って和を 1 にする。
真値は「露光中の平均位置」(PSF の重心)という規約になる。
"""
import numpy as np
import cv2

NPTS = 2000
KINDS = ("line", "ramp", "dwell", "arc90", "arc180", "walk")


def _unit(a):
    return np.array([np.cos(a), np.sin(a)])


def trajectory(kind, length, rng, angle=None):
    """(NPTS, 2) の点列と情報の辞書。経路長は length px。向きは angle[rad] か一様乱数。"""
    t = (np.arange(NPTS) + 0.5) / NPTS
    a = rng.uniform(0, 2 * np.pi) if angle is None else angle
    info = {}
    if kind in ("line", "ramp", "dwell"):
        if kind == "line":
            s = t
        elif kind == "ramp":                 # 滞在密度が端から端へ 1:4 に線形変化
            s = (-1 + np.sqrt(1 + 15 * t)) / 3
        else:                                 # 露光の 50% を片端で静止、残りを等速
            s = np.clip((t - 0.5) / 0.5, 0, None)
        pts = (s * length)[:, None] * _unit(a)[None]
    elif kind in ("arc90", "arc180"):
        phi = np.deg2rad(90 if kind == "arc90" else 180)
        r = length / phi
        th = t * phi
        p = np.c_[r * np.sin(th), r * (1 - np.cos(th))]          # 原点から +x 向きに出る円弧
        c, s_ = np.cos(a), np.sin(a)
        pts = p @ np.array([[c, s_], [-s_, c]])
    elif kind == "walk":
        pts, info = _walk(length, rng, a)
    else:
        raise ValueError(kind)
    return pts, info


def _walk(length, rng, a):
    """Boracchi-Foi (2012) のランダム軌跡。歩幅 length/NPTS の等速。"""
    step = length / NPTS
    anxiety = float(rng.choice([0.001, 0.005, 0.02]))
    g = 10 * rng.random()
    c = 0.7 * rng.random()
    p_big = 0.2 * rng.random() * anxiety
    v = step * np.exp(1j * a)
    x = np.zeros(NPTS, complex)
    for i in range(NPTS - 1):
        big = 0.0
        if rng.random() < p_big:
            big = 2 * v * np.exp(1j * (np.pi + (rng.random() - 0.5)))
        dv = big + anxiety * (g * (rng.standard_normal() + 1j * rng.standard_normal()) - c * x[i]) * step
        v = v + dv
        v = v / abs(v) * step
        x[i + 1] = x[i] + v
    return np.c_[x.real, x.imag], {"anxiety": anxiety}


def psf_from_points(pts):
    """点列 → PSF(float64、奇数サイズの正方形、和 1、重心が中央)。"""
    pts = np.asarray(pts, float)
    pts = pts - pts.mean(0)
    half = int(np.ceil(np.abs(pts).max())) + 1
    n = 2 * half + 1
    psf = np.zeros((n, n))
    x, y = pts[:, 0] + half, pts[:, 1] + half
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    for ox, oy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        np.add.at(psf, (y0 + oy, x0 + ox), w)
    return psf / psf.sum()


def centroid(psf):
    """PSF の重心(中央からのずれ、px)。"""
    h = psf.shape[0] // 2
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    return float((psf * xx).sum()), float((psf * yy).sum())


def make_psf(kind, length, rng, angle=None):
    """(psf, info)。info は外接矩形の対角長 diag、直線度 straight(端点間距離 / 長さ)など。"""
    pts, info = trajectory(kind, length, rng, angle)
    psf = psf_from_points(pts)
    info = dict(info, kind=kind, L=float(length),
                diag=float(np.hypot(*(pts.max(0) - pts.min(0)))),
                straight=float(np.linalg.norm(pts[-1] - pts[0]) / length))
    return psf, info


def apply_psf(img, psf, noise=0.0):
    """画像に PSF を畳み込み(端は複製)、必要ならノイズを足す(cv2 の乱数)。"""
    out = cv2.filter2D(img, -1, psf.astype(np.float32), borderType=cv2.BORDER_REPLICATE)
    if noise > 0:
        n = np.empty(out.shape, np.int16)
        cv2.randn(n, 0, noise)
        out = cv2.add(out, n, dtype=cv2.CV_8U)
    return out
