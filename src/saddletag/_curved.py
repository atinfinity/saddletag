"""Tags on a sheet of paper that is not flat (#214): geometry only, numpy and cv2.

A curved sheet is modelled in module space (a tag is M x M modules, the unit is one module) as
    image = H(m + u(m)),
where H is the homography of the outline's four corners and u is a smooth displacement of the sheet, a cubic (or a
quartic) polynomial in m with two coefficient columns (x and y). `rectify` resamples the image through this map.
Three things are measured on the rectified image: the paper/frame edge (`edge_offsets`), the 16 block centres, which are
saddle points whatever the ID (`_centres`), and, on an outline that the plane reading failed on, the module values.
The decoding itself (which ID, which gate) is in `__init__.py`.

Public: `read_sheet` (second reading of an outline), `corners` (corners from the edge), `quad4`, `project`.
"""
from itertools import combinations

import numpy as np
import cv2

M = 10                       # modules per side of a tag (equals the package's M, checked by a test)
S = 12                       # rectified px per module
B = 1.5                      # margin around the frame, modules
N_ = int((M + 2 * B) * S)

CROSS = 16                   # black/white changes along 4 lines of the outline's box that a tag pattern has at least
FRAME_DIFF = 12              # gray-level step from the dark frame to the paper that 4 of 24 outline spots must show
BLOCK_Q = 0.5                # share of the 16 blocks' contrast that the best shift along the sides must reach
MIN_SCORE = 0.90             # correlation of the 12 x 12 module means with the tag's pattern (hamming 0 only)
MAX_HAMMING = 0              # a second reading is accepted with an exact dictionary word only
MAX = 6                      # outlines per detect call that go on to the full rectified image (the largest first)
MIN_BEND = 0.008             # corners: rms (modules) by which the measured saddles leave a plane to look for a bend
MIN_EDGE = 0.012             # corners: rms (modules) of the edge offsets from the plane to look for a bend
EDGE_RMS = 0.01              # corners: largest rms (modules) of the edge residual of an accepted fit
GIVE_UP = 0.55               # corners: given up when no quartic explains more than this share of the edge offsets' rms
SADDLE_RMS = 0.02            # corners: largest rms (modules) of the saddle residual of an accepted fit

_T = np.arange(.25, M, .5)
_nt = len(_T)
_EDGE = np.concatenate([np.c_[_T, _T * 0], np.c_[_T * 0 + M, _T], np.c_[_T, _T * 0 + M], np.c_[_T * 0, _T]])
_C = np.float64([[0, 0], [M, 0], [M, M], [0, M]])
_BC = np.array([(x, y) for y in (2, 4, 6, 8) for x in (2, 4, 6, 8)], float)


def _mono(m, deg):
    x, y = (m[..., 0] - 5) / 5, (m[..., 1] - 5) / 5
    c = [x * 0 + 1, x, y, x * x, x * y, y * y, x ** 3, x * x * y, x * y * y, y ** 3]
    if deg == 4:
        c += [x ** 4, x ** 3 * y, x * x * y * y, x * y ** 3, y ** 4]
    return np.stack(c, -1)


_CI = np.arange(0, N_ + 1, 6)             # coarse grid for the map (a cubic is smooth): node i sits at pixel edge i
_cx = _CI / S - B
_CG = np.stack(np.meshgrid(_cx, _cx), -1)
_MG, _ME, _MC, _MB = ({d: _mono(p, d) for d in (3, 4)} for p in (_CG, _EDGE, _C, _BC))
_LAM = {3: np.r_[[1e-4] * 6, [1e-3] * 4], 4: np.r_[[1e-4] * 6, [1e-3] * 9]}
_up = (np.arange(N_) + .5) / 6
_i0 = np.minimum(_up.astype(int), len(_CI) - 2)
_w = _up - _i0


_W = np.zeros((N_, len(_CI)), np.float32)      # bilinear upsampling of the coarse map as a matrix: fine = _W @ coarse @ _W.T
_W[np.arange(N_), _i0] = (1 - _w).astype(np.float32)
_W[np.arange(N_), _i0 + 1] += _w.astype(np.float32)
_WT = np.ascontiguousarray(_W.T)


def _hom(H, m):
    q = m[..., 0:1] * H[:, 0] + m[..., 1:2] * H[:, 1] + H[:, 2]
    return q[..., :2] / q[..., 2:]


def project(H, X, m):
    """Image position of module-space points `m` on the sheet with displacement coefficients `X` (cubic)."""
    return _hom(H, m + _mono(m, 3) @ X)


def _coarse_map(H, X, deg):
    """image position of the coarse grid nodes (27 x 27 x 2, float32) for the sheet with displacement X (None: plane)"""
    return _hom(H, _CG if X is None else _CG + _MG[deg] @ X).astype(np.float32)


def _rectify(gray, H, X, deg):
    p = _coarse_map(H, X, deg)
    # one matrix product per side and coordinate; two one-channel maps are also the faster form for remap
    return cv2.remap(gray, _W @ p[..., 0] @ _WT, _W @ p[..., 1] @ _WT, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


_H2 = int(1.0 * S)                         # half width (rectified px) of the band across an edge
_A, _Z = int(B * S), int((B + M) * S)      # rectified px of the near and far sides of the frame
_PL = np.stack([(_T + B) * S, (_T + B) * S - 1], 1).astype(int)[:, :, None]      # (place, pixel and the one before it, 1)
_NEAR = np.broadcast_to(_A + _H2 - 1 - np.arange(2 * _H2), (_nt, 2, 2 * _H2))   # across the edge, outside to inside
_FAR = np.broadcast_to(_Z - _H2 + np.arange(2 * _H2), (_nt, 2, 2 * _H2))
_PLB = np.broadcast_to(_PL, (_nt, 2, 2 * _H2))
# pixels of the four edge bands in the rectified image (side, place, pixel and the one before it, across): top, right,
# bottom, left (the top and left bands run from outside to inside, so they are read backwards)
_ROWS = np.stack([_NEAR, _PLB, _FAR, _PLB])
_COLS = np.stack([_PLB, _FAR, _PLB, _NEAR])


_SR, _SC = (a.reshape(-1, 2 * _H2) for a in (_ROWS, _COLS))      # (4 * 20 * 2, 24)
_NC = len(_CI)
_f0 = (_i0[_SR] * _NC + _i0[_SC]).ravel()          # flat index of the coarse node at the top left of each pixel
_wr, _wc = (_w[a].astype(np.float32)[..., None] for a in (_SR, _SC))
_ar, _ac = ((1 - _w[a]).astype(np.float32)[..., None] for a in (_SR, _SC))


def _edge_offsets(R):
    """outward offset (modules) of the paper/frame edge at _EDGE, by the half-level crossing nearest to the prediction"""
    return _offsets(R[_ROWS, _COLS].astype(np.float32))


def _strip_offsets(gray, H, X, deg):
    """`_edge_offsets` of the rectified image, sampled on the edge strips only (the rest of the image is not needed)"""
    p = _coarse_map(H, X, deg)
    # the same arithmetic, in the same order, as the upsampling in `_rectify`
    p = p.reshape(-1, 2)
    sh = _SR.shape + (2,)
    q0 = p.take(_f0, 0).reshape(sh) * _ar + p.take(_f0 + _NC, 0).reshape(sh) * _wr
    q1 = p.take(_f0 + 1, 0).reshape(sh) * _ar + p.take(_f0 + _NC + 1, 0).reshape(sh) * _wr
    m = q0 * _ac + q1 * _wc
    h, w = gray.shape
    if m[..., 0].min() < 0 or m[..., 1].min() < 0 or m[..., 0].max() > w - 1 or m[..., 1].max() > h - 1:
        # the edge strips leave the image (a tag cut by the border): the replicated border would look like an edge
        return np.zeros(4 * _nt), np.zeros(4 * _nt, bool)
    v = cv2.remap(gray, m, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return _offsets(v.reshape(_ROWS.shape).astype(np.float32))


def _offsets(v):
    """`_edge_offsets` from the gray values `v` (4, places, 2, 24) at `_ROWS`, `_COLS`"""
    st = ((v[:, :, 0] + v[:, :, 1]) / 2).reshape(4 * _nt, 2 * _H2)
    h = _H2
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
_NQ = np.linalg.svd(_NE[3], full_matrices=False)
_NQ = _NQ[0][:, _NQ[1] > 1e-9 * _NQ[1][0]]       # orthonormal basis of the edge offsets that a cubic displacement can give
_NQ4 = np.linalg.svd(_NE[4], full_matrices=False)
_NQ4 = _NQ4[0][:, _NQ4[1] > 1e-9 * _NQ4[1][0]]     # the same for a quartic displacement
_NN = {d: (_NE[d].T * np.ones(4 * _nt)) @ _NE[d] for d in (3, 4)}        # the first pass of `_fit` when every place was seen


def _saddle_terms(deg, sp, su, ws=2.):
    """the part of the normal equations of `_fit` that the saddles give (the same for every pass over one tag and degree)"""
    k = _ME[deg].shape[1]
    G = np.diag(np.tile(_LAM[deg], 2))
    g = np.zeros(2 * k)
    A = _mono(sp, deg)
    Q = ws * (A.T @ A)
    G[:k, :k] += Q
    G[k:, k:] += Q
    g[:k] += ws * (A.T @ su[:, 0])
    g[k:] += ws * (A.T @ su[:, 1])
    return G, g, A, su


def _fit(deg, eo, eok, sad=None):
    """eo: wanted outward displacement at _EDGE; sad: `_saddle_terms` (None: edge only). -> X (k,2), edge rms, saddle rms"""
    k = _ME[deg].shape[1]
    if sad is None:
        G, g = np.diag(np.tile(_LAM[deg], 2)), np.zeros(2 * k)
    else:
        G, g, A, su = sad
    every = eok.all()
    N = _NE[deg] if every else _NE[deg][eok]
    e = np.ascontiguousarray(eo) if every else eo[eok]
    w = None
    for _ in range(3):
        Nw = N.T if w is None else N.T * w
        x = np.linalg.solve(G + (_NN[deg] if every and w is None else Nw @ N), g + Nw @ e)
        r = np.abs(e - N @ x)
        w = 1 / (1 + (r / max(.02, 2 * np.median(r))) ** 2)
    X = np.c_[x[:k], x[k:]]
    # rms over all edge points that were seen (not only the ones kept): an occluded side must not look like a good fit
    return X, float(np.sqrt(np.mean(r ** 2))), 0. if sad is None else float(np.sqrt(((A @ X - su) ** 2).sum(1).mean()))


def _from_contour(cnt, idx, Hi):
    """outward offsets at _EDGE from the outline (full-resolution px) between corner indices"""
    n = len(cnt)
    lns = [(idx[(s + 1) % 4] - idx[s]) % n for s in range(4)]
    if min(lns) < 8:
        return None
    eo = np.zeros(4 * _nt)
    qa = _hom(Hi, cnt)
    qa = np.concatenate([qa, qa])           # a side that runs over the end of the contour is one slice
    for s in range(4):
        q = qa[idx[s]:idx[s] + lns[s] + 1]
        t, o = (q[:, 0], -q[:, 1]) if s == 0 else (q[:, 1], q[:, 0] - M) if s == 1 else (q[:, 0], q[:, 1] - M) if s == 2 else (q[:, 1], -q[:, 0])
        if s > 1:
            t, o = t[::-1], o[::-1]
        eo[s * _nt:(s + 1) * _nt] = np.interp(_T, np.maximum.accumulate(t), o)
    return eo


def _centres(R, win=6):
    """the 16 block centres are saddles whatever the ID: their measured displacement (modules)"""
    p0 = ((_BC + B) * S - .5).astype(np.float32).reshape(-1, 1, 2)
    p1 = cv2.cornerSubPix(R, p0.copy(), (win, win), (-1, -1), (3, 15, .01))
    u = (p1 - p0).reshape(-1, 2) / S
    return u, np.abs(u).max(1) < .45


def _modules(R):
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

_COMB = {n: np.array(list(combinations(range(n), 4))) for n in (5, 6, 7, 8)}
_NO = np.repeat(np.float64([[0, -1], [1, 0], [0, 1], [-1, 0]]), _nt, 0)
_PRE = np.r_[2:18:3]
_PRE = np.concatenate([_PRE + _nt * j for j in range(4)])


def quad4(ap):
    """largest-area 4 vertices (in order) of a 5..8-gon"""
    q = ap[_COMB[len(ap)]].astype(np.int64)
    a, b = q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]
    return q[np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).argmax()].astype(np.int32)


def _frame_ok(gray, H, eo):
    """24 pairs of pixels half a module inside / outside the outline: dark frame, bright paper"""
    m = _EDGE[_PRE] + _NO[_PRE] * eo[_PRE, None]
    p = np.rint(_hom(H, np.concatenate([m - .5 * _NO[_PRE], m + .5 * _NO[_PRE]]))).astype(int)
    v = gray[np.clip(p[:, 1], 0, gray.shape[0] - 1), np.clip(p[:, 0], 0, gray.shape[1] - 1)].astype(int)
    n = len(_PRE)
    return np.sort(v[n:] - v[:n])[3] > FRAME_DIFF


def read_sheet(gray, outline, idx, H, budget=None):
    """Second reading of an outline whose plane reading failed. `outline`: the contour (full-resolution px) and `idx`:
    the indices of its four corners, clockwise; `H`: homography of those corners. Fits the bend of the sheet to the
    outline, finds the shifts along the sides that make the 16 blocks read best, and refines both on the image.
    `budget`: a one-element list, the number of full rectifications left to this detect call (one is taken here).
    -> (module means (M+2) x (M+2) as `_modules`, displacement coefficients X (10, 2)) or None."""
    eo = _from_contour(outline, idx, np.linalg.inv(H))
    if eo is None or np.abs(eo).max() > 2.5 or np.sqrt((eo ** 2).mean()) < .06:
        return None
    # what no cubic displacement can explain of the outline is a lower bound of the rms of the fit below
    if np.mean((eo - _NQ @ (_NQ.T @ eo)) ** 2) > (1.001 * .12) ** 2:
        return None
    if not _frame_ok(gray, H, eo):
        return None
    X, er, _ = _fit(3, eo, np.ones(len(eo), bool))
    if er > .12:
        return None
    if budget is not None:
        if budget[0] <= 0:
            return None
        budget[0] -= 1
    R = _rectify(gray, H, X, 3)
    # shifts along the sides are not seen in the outline: coarse search for the ones that make the 16 blocks read best
    F = cv2.blur(R, (5, 5))
    lo, hi = np.percentile(F[_IN, _IN], (10, 90))
    con = float(hi) - float(lo)
    if con < 12:
        return None
    f = F[_WI[..., 1], _WI[..., 0]].astype(np.float32)                    # (candidates, 16, 4): 00 01 10 11
    v = np.abs(f[..., 0] + f[..., 3] - f[..., 1] - f[..., 2])
    sc = v.sum(1)
    j = int(sc.argmax())
    q = float(sc[j]) / (32 * max(con, 1.))
    if q < BLOCK_Q:
        return None
    w = _WU[j]
    X, er, _ = _fit(3, eo, np.ones(len(eo), bool), _saddle_terms(3, _BC, w + _mono(_BC + w, 3) @ X, .3))
    for it in range(3):
        R = _rectify(gray, H, X, 3)
        u, ok = _centres(R, 4 if it == 0 else 6)
        if ok.sum() < 11:
            return None
        o, eok = _edge_offsets(R)
        if eok.sum() < 64:
            return None
        X, er, sr = _fit(3, _NE[3] @ np.r_[X[:, 0], X[:, 1]] + o, eok, _saddle_terms(3, _BC[ok], _MB[3][ok] @ X + u[ok]))
    if er > .08 or sr > .12:
        return None
    return _modules(_rectify(gray, H, X, 3)), X


WAVE_BEND = 0.02             # corners of a waving sheet: rms (modules) of the measured saddles from a plane, at least
WAVE_EDGE = 0.02             # ... rms (modules) of the edge offsets from the plane, at least
WAVE_RMS = 0.03              # ... largest rms (modules) of the quadratic along the last 3 modules of a side's end
WAVE_MAX = 0.6               # ... largest edge offset (modules)
WAVE_MID = 0.02              # ... rms (modules) of the edge offsets in the middle of the sides, at least (blur rounds only the corners)
WAVE_BLUR = 0.2              # ... largest blur (share of a module)
WAVE_SIG = 4.0               # ... a corner is moved only when it is moved by this many times the scatter that the measurement gives it
_ENDS = np.stack([(_T < 3).nonzero()[0], (_T > M - 3).nonzero()[0]])
_LA = np.vander((_T[_ENDS[0]]), 3)                       # quadratic in the distance from the corner
_LP = np.linalg.pinv(_LA)
_LG = float(np.sqrt(2) * np.linalg.norm(_LP[2]))         # scatter of the quadratic's value at the corner (two edges), per unit of the scatter of one offset


def _blurred(H, blur):
    """The tag is too blurred for `_wave`: against its width across (area / longest side), not its shortest side, since a tag
    seen as a thin rhombus has long sides and sharp corners, which blur rounds. With a single very short side this is
    looser than a test against that side."""
    x, y = c = _hom(H, _C).T
    area = .5 * abs(x @ np.roll(y, -1) - y @ np.roll(x, -1))
    return blur * np.linalg.norm(np.roll(c, -1, 1) - c, axis=0).max() > WAVE_BLUR * area / M


def _wave(H, o, ok, bend, ev, blur):
    """Corners of a sheet that waves (no low-order displacement fits it): where the two edge curves that meet at a corner,
    each continued over its last 3 modules only, cross. The rest of the sheet has no part in it. A corner that this
    moves by less than `WAVE_SIG` times the scatter the measurement gives it stays on the plane (a flat tag in noise
    moves by that scatter only); with all four staying, the result is None."""
    if bend < WAVE_BEND or ev < WAVE_EDGE or not ok.all() or np.abs(o).max() > WAVE_MAX:
        return None
    if _blurred(H, blur):
        return None
    o = o.reshape(4, _nt)
    # blur rounds the corners of a flat tag, but leaves the middle of its sides straight and on the plane
    if np.sqrt(np.mean(o[:, 4:-4] ** 2)) < WAVE_MID:
        return None
    # (side, end, places from the corner on): the far end is read backwards, so that both run from their corner
    y = np.stack([o[:, _ENDS[0]], o[:, _ENDS[1][::-1]]], 1)
    p = y @ _LP.T
    r = np.sqrt(((p @ _LA.T - y) ** 2).sum(-1) / (len(_LA) - 3))
    if r.max() > WAVE_RMS:
        return None
    lim = WAVE_SIG * _LG * float(np.sqrt(np.mean(r ** 2)))
    out = np.zeros((4, 2))
    for k, ((hs, he), (vs, ve), (sx, sy)) in enumerate((((0, 0), (3, 0), (-1, -1)), ((0, 1), (1, 0), (1, -1)), ((2, 1), (1, 1), (1, 1)), ((2, 0), (3, 1), (-1, 1)))):
        dx = dy = 0.                 # outward displacement of the corner
        for _ in range(4):
            dy, dx = np.polyval(p[hs, he], -dx), np.polyval(p[vs, ve], -dy)
        if np.hypot(dx, dy) >= lim:
            out[k] = sx * dx, sy * dy
    if not out.any():
        return None
    return _hom(H, _C + out)


class WaveCorners(np.ndarray):
    """The corners that `corners` gives when they are `_wave`'s (and not a smooth displacement's); `_curved_corners` marks `_plane` with it."""


def corners(gray, H, mod, pts, blur=0.):
    """Corners (4 x 2, image px) of a found tag measured on its edge, or None to keep the plane ones. `H`: the tag's
    homography; `mod`, `pts`: the module-space points of the measured saddles and where they were measured; `blur`: the
    tag's blur (image px). Only a sheet that is seen to be bent (the saddles or the edge leave the plane) and fitted
    well is changed; one that no low-order displacement fits gets `_wave` if it waves. The corners of `_wave` are a `WaveCorners`."""
    mod, pts = np.asarray(mod, float), np.asarray(pts, float)
    if len(mod) < 12:
        return None
    su = _hom(np.linalg.inv(H), pts) - mod
    if (su ** 2).sum(1).mean() < MIN_BEND ** 2:      # the measured saddles already lie on a plane
        return None
    # What no quartic (nor cubic) displacement can explain of the saddles is a lower bound of the saddle rms of the fits
    # below: a blurred tag, whose saddles scatter, is given up here, with the result that the whole measurement would give
    Q = np.linalg.qr(_mono(mod, 4))[0]
    rough = ((su - Q @ (Q.T @ su)) ** 2).sum(1).mean() > (1.001 * SADDLE_RMS) ** 2
    bend = float(np.sqrt((su ** 2).sum(1).mean()))
    if rough and (bend < WAVE_BEND or _blurred(H, blur)):       # `_wave` would refuse it too: the edge need not be measured
        return None
    o, ok = _strip_offsets(gray, H, None, 3)
    if ok.sum() < 76:
        return None
    ev = float(np.sqrt(np.mean(o ** 2)))
    if ev < MIN_EDGE:
        return None
    c = None if rough else _smooth(gray, H, mod, su, o, ok, ev)
    if c is not None:
        return c
    c = _wave(H, o, ok, bend, ev, blur)
    return None if c is None else np.asarray(c).view(WaveCorners)


def _smooth(gray, H, mod, su, o, ok, ev):
    """The corners of a sheet that a cubic or quartic displacement fits (the edge `o`, `ok` measured on the plane; `ev`: its rms), or None."""
    # What no quartic displacement can explain of the first edge measurement is a lower bound of the residual of the first
    # fits below. The test at the end (`ev < 4 * er`) is on an edge measured again, so GIVE_UP leaves room for the change:
    # a blurred tag, whose edge scatters, is given up here, before the fits are done
    e = o[ok]
    Nq = _NQ4 if ok.all() else np.linalg.qr(_NQ4[ok])[0]
    if ((e - Nq @ (Nq.T @ e)) ** 2).mean() > max(GIVE_UP * ev, EDGE_RMS) ** 2:
        return None
    res = {}
    for deg in (3, 4):
        sad = _saddle_terms(deg, mod, su)
        X, er, sr = _fit(deg, o, ok, sad)
        for _ in range(2):
            o2, ok2 = _strip_offsets(gray, H, X, deg)
            if ok2.sum() < 76:
                return None
            X, er, sr = _fit(deg, _NE[deg] @ np.r_[X[:, 0], X[:, 1]] + o2, ok2, sad)
        res[deg] = (_hom(H, _C + _MC[deg] @ X), er, sr)
        if deg == 3 and er < .003:
            break
    c, er, sr = res[4] if 4 in res and res[3][1] > 1.3 * res[4][1] else res[3]
    if er > EDGE_RMS or sr > SADDLE_RMS or ev < 4 * er:
        return None
    return c
