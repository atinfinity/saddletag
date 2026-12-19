"""レンズ歪みつきの合成画像レンダラ(光線追跡)。numpy と cv2 だけで動く。

出力画素(SS 倍の副画素)を歪みモデルの逆で正規化座標へ、平面との交点を求めてタグ画像を
`cv2.remap` で引く。その後の処理(ガウスぼけ、ゲイン、`INTER_AREA` 縮小、貼り付け、ノイズ)は
`saddletag.render.render` と同じ順。背景は曲げない。

画素座標の規約は `render.py` と同じ(整数座標が画素の中心)。
モデル: `Brown`(OpenCV の歪み係数)、`Fisheye`(等距離射影 r_d = f·θ)。
"""
import numpy as np
import cv2
from saddletag import render as rd

SS, PPM, QUIET = rd.SS, rd.PPM, rd.QUIET
MAX_THETA = np.deg2rad(85.0)      # 魚眼でこの入射角以上は描かない(背景)
_CRIT = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 60, 1e-14)


class Brown:
    """OpenCV の Brown モデル。dist が 0 なら歪みなし。"""
    kind = "brown"

    def __init__(self, K, dist=None):
        self.K = np.asarray(K, float)
        self.dist = np.zeros(5) if dist is None else np.asarray(dist, float).ravel()

    def project(self, P):
        P = np.asarray(P, float).reshape(-1, 3)
        uv = cv2.projectPoints(P.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.K, self.dist)[0].reshape(-1, 2)
        uv[P[:, 2] <= 1e-6] = np.nan
        return uv

    def unproject(self, uv):
        uv = np.ascontiguousarray(uv, np.float64).reshape(-1, 1, 2)
        return cv2.undistortPoints(uv, self.K, self.dist, None, None, None, _CRIT).reshape(-1, 2)

    def pose_inputs(self, uv):
        """姿勢推定に渡す (点, dist)。"""
        return np.asarray(uv, float), self.dist


class Fisheye:
    """等距離射影の魚眼(r_d = f·θ)。K は f と主点だけを使う。"""
    kind = "fisheye"

    def __init__(self, K):
        self.K = np.asarray(K, float)
        self.f = float(self.K[0, 0])
        self.c = self.K[:2, 2].copy()

    def project(self, P):
        P = np.asarray(P, float).reshape(-1, 3)
        r = np.hypot(P[:, 0], P[:, 1])
        th = np.arctan2(r, P[:, 2])
        s = np.where(r > 1e-12, self.f * th / np.maximum(r, 1e-12), self.f / np.maximum(P[:, 2], 1e-12))
        uv = np.c_[P[:, 0] * s, P[:, 1] * s] + self.c
        uv[th >= MAX_THETA] = np.nan
        return uv

    def unproject(self, uv):
        d = np.asarray(uv, float).reshape(-1, 2) - self.c
        rd_ = np.hypot(d[:, 0], d[:, 1])
        th = rd_ / self.f
        bad = th >= MAX_THETA
        r = np.tan(np.where(bad, 0.0, th))
        k = np.where(rd_ > 1e-12, r / np.maximum(rd_, 1e-12), 1.0 / self.f)
        xy = d * k[:, None]
        xy[bad] = np.nan
        return xy

    def pose_inputs(self, uv):
        """歪みを取った点 (P=K の画素座標) と dist=None。"""
        pts = cv2.fisheye.undistortPoints(np.ascontiguousarray(uv, np.float64).reshape(-1, 1, 2),
                                          self.K, np.zeros((4, 1)), P=self.K)
        return pts.reshape(-1, 2), None


def roundtrip_error(model, uv):
    """画素 → 正規化座標 → 画素 の往復誤差(px、最大)。"""
    xy = model.unproject(uv)
    ok = np.isfinite(xy).all(1)
    back = model.project(np.c_[xy[ok], np.ones(ok.sum())])
    return float(np.abs(back - np.asarray(uv, float).reshape(-1, 2)[ok]).max())


# ---------------------------------------------------------------- 幾何
def tag_points(mod_pts, size, k, R, t):
    """モジュール座標 → カメラ座標(平面 z=0 のタグ)。"""
    xy = np.asarray(mod_pts, float).reshape(-1, 2) * (size / k) - size / 2
    return xy @ R[:, :2].T + np.asarray(t, float)


def project_modules(model, mod_pts, size, k, R, t):
    """モジュール座標の点を、歪みを含めて画素へ。"""
    return model.project(tag_points(mod_pts, size, k, R, t))


def apparent_side(model, size, k, R, t):
    """外周の黒枠の一辺の見かけの長さ(px、4 辺の平均)。"""
    c = project_modules(model, [[0, 0], [k, 0], [k, k], [0, k]], size, k, R, t)
    return float(np.mean(np.linalg.norm(c - np.roll(c, -1, 0), axis=1)))


def outline(k, n=40):
    """白い余白まで含めた外周のモジュール座標。"""
    a, b = -QUIET, k + QUIET
    s = np.linspace(a, b, n, endpoint=False)
    return np.r_[np.c_[s, np.full(n, a)], np.c_[np.full(n, b), s], np.c_[b - (s - a), np.full(n, b)],
                 np.c_[np.full(n, a), b - (s - a)]]


def place_tag(model, size, k, center_uv, R, side_px, iters=3):
    """タグ中心が画素 center_uv に来るように置き、見かけの一辺を side_px に合わせた t を返す。"""
    xy = model.unproject(np.asarray(center_uv, float).reshape(1, 2))[0]
    if not np.isfinite(xy).all():
        return None
    dist = 0.75
    for _ in range(iters):
        t = dist * np.array([xy[0], xy[1], 1.0])
        s = apparent_side(model, size, k, R, t)
        if not np.isfinite(s) or s <= 0:
            return None
        dist *= s / side_px
    return dist * np.array([xy[0], xy[1], 1.0])


def in_view(model, size, k, R, t, w, h):
    """タグと白い余白がすべて画面内に見えているか。"""
    uv = project_modules(model, outline(k), size, k, R, t)
    return bool(np.isfinite(uv).all() and uv.min() >= 0 and uv[:, 0].max() <= w - 1 and uv[:, 1].max() <= h - 1)


# ---------------------------------------------------------------- 描画
def render_distorted(modules, size, model, R, tvec, bg, blur=0.7, noise=2.0, gain=1.0, white=215, black=30):
    """`rd.render` の歪み版。戻り値は (画像, project)。project(モジュール座標) は歪みつきの真値の画素座標。"""
    k = modules.shape[0]
    src = np.kron(np.pad(modules, QUIET, constant_values=1), np.ones((PPM, PPM), np.uint8))
    src = (src * (white - black) + black).astype(np.uint8)
    M3 = np.c_[R[:, 0], R[:, 1], np.asarray(tvec, float)]
    S = np.array([[1.0 / PPM, 0, 0.5 / PPM - QUIET], [0, 1.0 / PPM, 0.5 / PPM - QUIET], [0, 0, 1]])
    Mm = np.array([[size / k, 0, -size / 2], [0, size / k, -size / 2], [0, 0, 1]])
    Hinv = np.linalg.inv(M3 @ Mm @ S)                       # 正規化座標(同次) → 元画像の画素
    hh, ww = bg.shape
    uv = project_modules(model, outline(k), size, k, R, tvec)
    if not np.isfinite(uv).all():
        raise ValueError("tag outline is not fully visible in this model")
    pad = int(6 + 4 * blur)
    x0 = int(max(0, np.floor(uv[:, 0].min()) - pad)); y0 = int(max(0, np.floor(uv[:, 1].min()) - pad))
    x1 = int(min(ww, np.ceil(uv[:, 0].max()) + pad)); y1 = int(min(hh, np.ceil(uv[:, 1].max()) + pad))
    cw, ch = x1 - x0, y1 - y0
    crop = None
    if cw > 0 and ch > 0:
        hi = cv2.resize(bg[y0:y1, x0:x1], (cw * SS, ch * SS), interpolation=cv2.INTER_LINEAR)
        # 歪みの逆は 1 px 間隔の粗い格子で求め、副画素の位置へ線形補間する(逆写像はなめらかなので誤差は 1e-4 px 程度)
        cu = x0 - 1 + np.arange(cw + 3); cv_ = y0 - 1 + np.arange(ch + 3)
        gu, gv = np.meshgrid(cu, cv_)
        uvc = np.c_[gu.ravel(), gv.ravel()].astype(np.float64)
        err = roundtrip_error(model, uvc[::37])
        assert err < 1e-3, f"distortion inverse is off by {err} px"
        xyc = model.unproject(uvc).reshape(ch + 3, cw + 3, 2).astype(np.float32)
        fi = (np.arange(cw * SS) - (SS - 1) / 2.0) / SS + 1.0        # 粗い格子の中での位置(列)
        fj = (np.arange(ch * SS) - (SS - 1) / 2.0) / SS + 1.0
        mx, my = np.meshgrid(fi.astype(np.float32), fj.astype(np.float32))
        xy = cv2.remap(xyc, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 2).astype(np.float64)
        h3 = np.c_[xy, np.ones(len(xy))] @ Hinv.T
        w = h3[:, 2]
        with np.errstate(invalid="ignore"):
            good = np.isfinite(w) & (w > 1e-9)
        sp = np.full((len(xy), 2), -1e4)
        sp[good] = h3[good, :2] / w[good, None]
        sp = np.nan_to_num(sp, nan=-1e4).astype(np.float32).reshape(ch * SS, cw * SS, 2)
        cv2.remap(src, np.ascontiguousarray(sp[..., 0]), np.ascontiguousarray(sp[..., 1]), cv2.INTER_LINEAR,
                  dst=hi, borderMode=cv2.BORDER_TRANSPARENT)
        if blur > 0:
            hi = cv2.GaussianBlur(hi, (0, 0), blur * SS)
        if gain != 1.0:
            hi = cv2.convertScaleAbs(hi, alpha=gain, beta=0)
        crop = cv2.resize(hi, (cw, ch), interpolation=cv2.INTER_AREA)
    img = bg.copy()
    if gain != 1.0:
        img = cv2.convertScaleAbs(img, alpha=gain, beta=0)
    if crop is not None:
        img[y0:y1, x0:x1] = crop
    if noise > 0:
        n = np.empty(img.shape, np.int16)
        cv2.randn(n, 0, noise)
        img = cv2.add(img, n, dtype=cv2.CV_8U)
    return img, (lambda mod_pts: project_modules(model, mod_pts, size, k, R, tvec))
