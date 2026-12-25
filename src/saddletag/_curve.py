"""Prototype: read and refine a tag on a curved sheet. All fits live in module space: image = H(m + u(m)), u cubic/quartic."""
import os
import numpy as np
import cv2

M = 10
S = 12                                    # rectified px per module
B = 1.5                                   # margin around the frame, modules
N_ = int((M + 2 * B) * S)
_ax = (np.arange(N_) + .5) / S - B
_GX, _GY = np.meshgrid(_ax, _ax)
_T = np.arange(.25, M, .5)
_nt = len(_T)
_EDGE = np.concatenate([np.c_[_T, _T * 0], np.c_[_T * 0 + M, _T], np.c_[_T, _T * 0 + M], np.c_[_T * 0, _T]])
_C = np.float64([[0, 0], [M, 0], [M, M], [0, M]])
_BC = np.array([(x, y) for y in (2, 4, 6, 8) for x in (2, 4, 6, 8)], float)


def mono(m, deg):
    x, y = (m[..., 0] - 5) / 5, (m[..., 1] - 5) / 5
    c = [x * 0 + 1, x, y, x * x, x * y, y * y, x ** 3, x * x * y, x * y * y, y ** 3]
    if deg == 4:
        c += [x ** 4, x ** 3 * y, x * x * y * y, x * y ** 3, y ** 4]
    return np.stack(c, -1)


_GRID = np.stack([_GX, _GY], -1)
_CI = np.arange(0, N_ + 1, 6)             # coarse grid for the map (a cubic is smooth): node i sits at pixel edge i
_cx = _CI / S - B
_CG = np.stack(np.meshgrid(_cx, _cx), -1)
_MG, _ME, _MC, _MB = ({d: mono(p, d) for d in (3, 4)} for p in (_CG, _EDGE, _C, _BC))
_LAM = {3: np.r_[[1e-4] * 6, [1e-3] * 4], 4: np.r_[[1e-4] * 6, [1e-3] * 9]}
_up = (np.arange(N_) + .5) / 6
_i0 = np.minimum(_up.astype(int), len(_CI) - 2)
_w = _up - _i0


def hom(H, m):
    q = m[..., 0:1] * H[:, 0] + m[..., 1:2] * H[:, 1] + H[:, 2]
    return q[..., :2] / q[..., 2:]


def rectify(gray, H, X, deg):
    p = hom(H, _CG if X is None else _CG + _MG[deg] @ X).astype(np.float32)
    # bilinear upsampling of the coarse map
    p = p[_i0] * (1 - _w)[:, None, None].astype(np.float32) + p[_i0 + 1] * _w[:, None, None].astype(np.float32)
    p = p[:, _i0] * (1 - _w)[None, :, None].astype(np.float32) + p[:, _i0 + 1] * _w[None, :, None].astype(np.float32)
    return cv2.remap(gray, p, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def edge_offsets(R):
    """outward offset (modules) of the paper/frame edge at _EDGE, by the half-level crossing nearest to the prediction"""
    F = R.astype(np.float32)
    h = int(1.0 * S)
    i = ((_T + B) * S).astype(int)
    a, b = int(B * S), int((B + M) * S)
    st = np.stack([F[a - h:a + h][:, i - 1:][:, :0].T if False else (F[a - h:a + h, :][:, i] + F[a - h:a + h, :][:, i - 1]).T[:, ::-1],
                   (F[i, b - h:b + h] + F[i - 1, b - h:b + h]),
                   (F[b - h:b + h, :][:, i] + F[b - h:b + h, :][:, i - 1]).T,
                   (F[i, a - h:a + h] + F[i - 1, a - h:a + h])[:, ::-1]]).reshape(4 * _nt, 2 * h) / 2
    lo, hi = st[:, :h].min(1), st[:, h:].max(1)
    mid = ((lo + hi) / 2)[:, None]
    c = (st[:, :-1] <= mid) & (st[:, 1:] > mid)
    k = np.where(c, np.abs(np.arange(2 * h - 1) - h + 1), 99).argmin(1)
    r = np.arange(len(st))
    v0, v1 = st[r, k], st[r, k + 1]
    pos = (k + .5 + (mid[:, 0] - v0) / np.where(v1 > v0, v1 - v0, 1) - h) / S
    return pos, c.any(1) & (hi - lo > 12)


def _nrows(A):
    """rows of the normal displacement at _EDGE for unknowns (ux coeffs, uy coeffs), outward positive"""
    Z = np.zeros_like(A[:_nt])
    return np.concatenate([np.c_[Z, -A[:_nt]], np.c_[A[_nt:2 * _nt], Z], np.c_[Z, A[2 * _nt:3 * _nt]], np.c_[-A[3 * _nt:], Z]])


_NE = {d: _nrows(_ME[d]) for d in (3, 4)}


def fit(deg, eo, eok, sp=None, su=None, ws=2.):
    """eo: wanted outward displacement at _EDGE; sp, su: module points and wanted displacement. -> X (k,2), edge rms, saddle rms"""
    k = _ME[deg].shape[1]
    G = np.diag(np.tile(_LAM[deg], 2))
    g = np.zeros(2 * k)
    if sp is not None:
        A = mono(sp, deg)
        Q = ws * (A.T @ A)
        G[:k, :k] += Q
        G[k:, k:] += Q
        g[:k] += ws * (A.T @ su[:, 0])
        g[k:] += ws * (A.T @ su[:, 1])
    N = _NE[deg][eok]
    e = eo[eok]
    w = np.ones(len(e))
    for _ in range(3):
        x = np.linalg.solve(G + (N.T * w) @ N, g + (N.T * w) @ e)
        r = np.abs(e - N @ x)
        w = 1 / (1 + (r / max(.02, 2 * np.median(r))) ** 2)
    X = np.c_[x[:k], x[k:]]
    # rms over all edge points that were seen (not only the ones kept): an occluded side must not look like a good fit
    return X, float(np.sqrt(np.mean(r ** 2))), 0. if sp is None else float(np.sqrt(((A @ X - su) ** 2).sum(1).mean()))


def from_contour(cnt, idx, Hi):
    """outward offsets at _EDGE from the outline (full-resolution px) between corner indices"""
    eo = np.zeros(4 * _nt)
    for s in range(4):
        i0, i1 = idx[s], idx[(s + 1) % 4]
        ln = (i1 - i0) % len(cnt)
        if ln < 8:
            return None
        q = hom(Hi, cnt[(i0 + np.arange(ln + 1)) % len(cnt)].astype(float))
        t, o = (q[:, 0], -q[:, 1]) if s == 0 else (q[:, 1], q[:, 0] - M) if s == 1 else (q[:, 0], q[:, 1] - M) if s == 2 else (q[:, 1], -q[:, 0])
        if s > 1:
            t, o = t[::-1], o[::-1]
        eo[s * _nt:(s + 1) * _nt] = np.interp(_T, np.maximum.accumulate(t), o)
    return eo


def centres(R, win=6):
    """the 16 block centres are saddles whatever the ID: their measured displacement (modules)"""
    p0 = ((_BC + B) * S - .5).astype(np.float32).reshape(-1, 1, 2)
    p1 = cv2.cornerSubPix(R, p0.copy(), (win, win), (-1, -1), (3, 15, .01))
    u = (p1 - p0).reshape(-1, 2) / S
    return u, np.abs(u).max(1) < .45


def modules(R):
    """(M+2)^2 module means, centre halves only"""
    o = int((B - 1) * S)
    A = R[o:o + (M + 2) * S, o:o + (M + 2) * S].reshape(M + 2, S, M + 2, S)[:, S // 4:S - S // 4, :, S // 4:S - S // 4]
    return A.astype(np.float32).mean((1, 3))


_IN = slice(int((B + 1) * S), int((B + M - 1) * S), 5)
_g = np.array([-1.2, -.8, -.4, 0, .4, .8, 1.2])
_h = np.array([-.5, 0, .5])
_WP = np.stack(np.meshgrid(_g, _h, _g, _h, indexing='ij'), -1).reshape(-1, 4)


def _warp(m, p):
    x, y = m[..., 0], m[..., 1]
    return np.stack([x * (10 - x) / 25 * (p[..., 0] + p[..., 1] * (y - 5) / 5), y * (10 - y) / 25 * (p[..., 2] + p[..., 3] * (x - 5) / 5)], -1)


_MOD = _BC[:, None] + np.array([[-.5, -.5], [.5, -.5], [-.5, .5], [.5, .5]])
_WI = np.rint((_MOD + _warp(_MOD, _WP[:, None, None]) + B) * S - .5).astype(int)
_WU = _warp(_BC, _WP[:, None])


def read(gray, cnt, idx, H, st):
    """second reading of an outline whose plane reading failed -> (id, k, H, X, score) or None"""
    eo = from_contour(cnt, idx, np.linalg.inv(H))
    if eo is None or np.abs(eo).max() > 2.5 or np.sqrt((eo ** 2).mean()) < .06:
        return None
    LOG.append('bow')
    if not frame_ok(gray, H, eo, OPT.get('need', 12)):
        return None
    LOG.append('frame')
    X, er, _ = fit(3, eo, np.ones(len(eo), bool))
    if er > .12:
        return None
    R = rectify(gray, H, X, 3)
    # shifts along the sides are not seen in the outline: coarse search for the ones that make the 16 blocks read best
    F = cv2.blur(R, (5, 5))
    f = F[_WI[..., 1], _WI[..., 0]].astype(np.float32)                    # (candidates, 16, 4): 00 01 10 11
    v = np.abs(f[..., 0] + f[..., 3] - f[..., 1] - f[..., 2])
    con = float(np.percentile(F[_IN, _IN], 90)) - float(np.percentile(F[_IN, _IN], 10))
    sc = v.sum(1)
    j = int(sc.argmax())
    q = float(sc[j]) / (32 * max(con, 1.))
    LOG.append(('q', q))
    if con < 12 or q < OPT.get('q', .5):
        return None
    w = _WU[j]
    X, er, _ = fit(3, eo, np.ones(len(eo), bool), _BC, w + mono(_BC + w, 3) @ X, ws=.3)
    for it in range(3):
        R = rectify(gray, H, X, 3)
        u, ok = centres(R, 4 if it == 0 else 6)
        if ok.sum() < 11:
            return None
        o, eok = edge_offsets(R)
        if eok.sum() < 64:
            return None
        X, er, sr = fit(3, _NE[3] @ np.r_[X[:, 0], X[:, 1]] + o, eok, _BC[ok], _MB[3][ok] @ X + u[ok])
    if er > .08 or sr > .12:
        return None
    R = rectify(gray, H, X, 3)
    mq = modules(R)
    return mq, X, er, sr


from itertools import combinations
OPT = dict(cross=int(os.environ.get('CR', 16)), read=True, corner=True, ham=0, score=.90)
LOG = []


_COMB = {n: np.array(list(combinations(range(n), 4))) for n in (5, 6, 7, 8)}


def quad4(ap):
    """largest-area 4 vertices (in order) of a 5..8-gon"""
    q = ap[_COMB[len(ap)]].astype(np.int64)
    a, b = q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]
    return q[np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).argmax()].astype(np.int32)


_IP = np.array([(x, y) for x, y in _EDGE[2:-2:5]])      # 16 points spread over the outline
_NO = np.repeat(np.float64([[0, -1], [1, 0], [0, 1], [-1, 0]]), _nt, 0)
_PRE = np.r_[2:18:3]
_PRE = np.concatenate([_PRE + _nt * j for j in range(4)])


def frame_ok(gray, H, eo, need):
    """24 pairs of pixels half a module inside / outside the outline: dark frame, bright paper"""
    m = _EDGE[_PRE] + _NO[_PRE] * eo[_PRE, None]
    p = np.rint(hom(H, np.concatenate([m - .5 * _NO[_PRE], m + .5 * _NO[_PRE]]))).astype(int)
    v = gray[np.clip(p[:, 1], 0, gray.shape[0] - 1), np.clip(p[:, 0], 0, gray.shape[1] - 1)].astype(int)
    n = len(_PRE)
    return np.sort(v[n:] - v[:n])[3] > need


def second_read(gray, cands, out, fx, fy, min_contrast, st, binary):
    new = []
    for cnt, ap in cands:
        n = len(cnt)
        if n < 56:
            continue
        ca = -cv2.contourArea(cnt, True)
        if ca < .45 * (n / 4) ** 2:      # only the outer outline (not a hole) of a dark blob, not thin
            continue
        LOG.append('outer')
        if st._crossings(binary, *cv2.boundingRect(cnt)) < OPT.get('cross', 4):
            continue
        if ca < .65 * cv2.contourArea(cv2.convexHull(cnt)):
            continue
        LOG.append('cross')
        c = cnt.reshape(-1, 2)
        if len(ap) > 4:
            ap = quad4(ap)
        if len(ap) != 4:
            continue
        a = cv2.contourArea(ap.reshape(-1, 1, 2), True)
        if abs(a) < .5 * (M * st.MIN_MODULE_PX) ** 2 or not .7 < abs(a) / max(ca, 1) < 1.4 or not cv2.isContourConvex(ap.reshape(-1, 1, 2)):
            continue
        if a < 0:
            ap, c = ap[::-1], c[::-1]
        idx = [int(np.abs(c - v).sum(1).argmin()) for v in ap]
        sc = np.array([fx, fy])
        full = (c + .5) * sc - .5
        q = ((ap + .5) * sc - .5).astype(np.float32)
        if any(np.linalg.norm(q.mean(0) - d.corners.mean(0)) < .25 * np.sqrt(abs(a) * fx * fy) for d in out + new):
            continue
        H = cv2.getPerspectiveTransform(st._SRC_SQ, q)
        LOG.append('try')
        r = read(gray, full, idx, H, st)
        if r is None:
            continue
        LOG.append('fit')
        mq, X, er, sr = r
        mod = mq[1:-1, 1:-1]
        inner = mod[1:-1, 1:-1].reshape(st.N, 2, st.N, 2)
        diag, anti = inner[:, 0, :, 0] + inner[:, 1, :, 1], inner[:, 0, :, 1] + inner[:, 1, :, 0]
        v = (diag - anti) * .5
        white, black = np.maximum(diag, anti).mean() * .5, np.minimum(diag, anti).mean() * .5
        if white - black < min_contrast:
            continue
        mid = .5 * (white + black)
        br, bq = 36 - int((mod[st._RING] < mid).sum()), 44 - int((mq[st._QRING] > mid).sum())
        er_ = np.abs(v) < st.ERASED_BELOW * (white - black)
        word = st._to_word(v > 0)
        tid, k = st._decode(word, er_)
        if tid < 0 or br > 4 or bq > 4:
            LOG.append('word')
            continue
        ham = int(st._POP[word ^ st._ROTS[tid][k]])
        if ham > OPT['ham'] or st._is_mirror(word, tid, k, er_):
            continue
        tm = np.ones((M + 2, M + 2), np.float32)
        tm[1:-1, 1:-1] = np.rot90(st.module_matrix(tid), 0)
        s = max((float(np.corrcoef(np.rot90(tm, j).ravel(), mq.ravel())[0, 1]), j) for j in range(4))[0]
        LOG.append(('score', s, tid))
        if s < OPT['score']:
            continue
        Rk = np.linalg.matrix_power(st._ROTM, k)
        obj = st._SADDLES[tid].astype(float)
        base = hom(Rk, obj)                       # module coordinates of the unrotated outline
        img = hom(H, base + mono(base, 3) @ X)
        d = st.Detection()
        d.id, d._weak, d.hamming, d.blur, d.iso, d.fit, d.score = tid, False, ham, None, None, None, s
        d.obj_modules, d.saddles = st._SADDLES[tid], img
        d.H = st._homography(obj, img)
        d._meas = (d.obj_modules, img.copy())
        d.corners = hom(H, (hom(Rk, _C) + mono(hom(Rk, _C), 3) @ X))
        LOG.append(('okcross', st._crossings(binary, *cv2.boundingRect(cnt)), len(cnt)))
        new.append(d)
    return new


def corners(gray, d, info=None):
    """corners measured on the curved sheet, or None to keep the plane ones"""
    m = getattr(d, '_meas', None)
    if m is None or len(m[0]) < 12:
        return None
    mod, pts = np.asarray(m[0], float), m[1]
    su = hom(np.linalg.inv(d.H), pts) - mod
    if (su ** 2).sum(1).mean() < OPT.get('su', .008) ** 2:     # the measured saddles already lie on a plane
        return None
    o, ok = edge_offsets(rectify(gray, d.H, None, 3))
    if ok.sum() < 76:
        return None
    ev = float(np.sqrt(np.mean(o ** 2)))
    if ev < OPT.get('ev', .012):
        return None
    res = {}
    for deg in (3, 4):
        X, er, sr = fit(deg, o, ok, mod, su)
        for _ in range(2):
            o2, ok2 = edge_offsets(rectify(gray, d.H, X, deg))
            if ok2.sum() < 76:
                return None
            X, er, sr = fit(deg, _NE[deg] @ np.r_[X[:, 0], X[:, 1]] + o2, ok2, mod, su)
        res[deg] = (hom(d.H, _C + _MC[deg] @ X), er, sr)
        if deg == 3 and er < .003:
            break
    c, er, sr = res[4] if 4 in res and res[3][1] > 1.3 * res[4][1] else res[3]
    if info is not None:
        info.update(ev=ev, er=er, sr=sr)
    if er > .01 or sr > .02 or ev < 4 * er:
        return None
    return c
