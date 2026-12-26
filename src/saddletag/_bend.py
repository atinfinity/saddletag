"""The pose of a sheet that is bent about one axis (a cylinder), numpy only.

The measured saddles of a tag on a bent sheet are fitted with a pose and a cylinder of constant curvature `k`, bent along
the direction `phi`: 8 unknowns (a small rotation from the left, the position of the tag centre, `phi`, `k`). The surface in
the tag frame (`x`, `y` in units of the side, `s` along `phi`, `v` across it) is

    X = sin(k s) / k,  Z = (1 - cos(k s)) / k  (a series when |k s| < 0.01),  point = (X e + v w, Z) * size.

Four runs (two plane solutions x two directions) are solved at once, with a damped Gauss-Newton step on an analytic
Jacobian. The result is the rotation of the plane that is best fitted to the fitted surface (Kabsch) and the position of the
tag centre on the surface. Used by `Detection._poses_ev` when the sheet was seen to be bent (see `_BEND_*` in `__init__.py`).
"""
import numpy as np
import cv2

ITERS = 8                  # damped steps (a start from the plane solution reaches the minimum in this many)
K_MIN = 0.3                # the curvature of a start is at least this (per tag side)
_G = np.stack(np.meshgrid(np.arange(11.0), np.arange(11.0)), -1).reshape(-1, 2)     # the 11 x 11 grid of module corners


def surf_d(x, phi, k, size, grad=True):
    """Points of the surface (B, N, 3) for `x` = (B, N, 2) = (m - 5) / 10; and, with `grad`, their derivatives with
    respect to `phi` and `k`. `phi`, `k`: (B,)."""
    c, s_ = np.cos(phi), np.sin(phi)
    ex, ey = c[:, None], s_[:, None]
    s = x[..., 0] * ex + x[..., 1] * ey
    v = -x[..., 0] * ey + x[..., 1] * ex
    kb = k[:, None]
    ks = kb * s
    sm = np.abs(ks) < 1e-2
    ksafe = np.where(np.abs(kb) < 1e-12, 1e-12, kb)
    cs, sn = np.cos(ks), np.sin(ks)
    X = np.where(sm, s * (1 - ks ** 2 / 6 + ks ** 4 / 120), sn / ksafe)
    Z = np.where(sm, kb * s ** 2 / 2 * (1 - ks ** 2 / 12 + ks ** 4 / 360), (1 - cs) / ksafe)
    P = np.stack([X * ex - v * ey, X * ey + v * ex, Z], -1) * size
    if not grad:
        return P
    dX = np.where(sm, -kb * s ** 3 / 3 * (1 - ks ** 2 / 10), (s * cs) / ksafe - sn / ksafe ** 2)
    dZ = np.where(sm, s ** 2 / 2 * (1 - ks ** 2 / 4 + ks ** 4 / 72), (s * sn) / ksafe - (1 - cs) / ksafe ** 2)
    dk = np.stack([dX * ex, dX * ey, dZ], -1) * size
    a = (cs - 1) * v
    b = X - s
    dp = np.stack([a * ex - b * ey, a * ey + b * ex, sn * v], -1) * size
    return P, dp, dk


def rodrigues(w):
    """(B, 3) rotation vectors -> (B, 3, 3) matrices."""
    th = np.linalg.norm(w, axis=1)
    small = th < 1e-8
    th_ = np.where(small, 1.0, th)
    a = np.where(small, 1 - th ** 2 / 6, np.sin(th_) / th_)
    b = np.where(small, .5 - th ** 2 / 24, (1 - np.cos(th_)) / th_ ** 2)
    Kx = np.zeros((len(w), 3, 3))
    Kx[:, 0, 1], Kx[:, 0, 2], Kx[:, 1, 0] = -w[:, 2], w[:, 1], w[:, 2]
    Kx[:, 1, 2], Kx[:, 2, 0], Kx[:, 2, 1] = -w[:, 0], -w[:, 1], w[:, 0]
    return np.eye(3) + a[:, None, None] * Kx + b[:, None, None] * (Kx @ Kx)


def resjac(R, T, phi, k, x, p, K, size, need_J=True):
    """Residuals (B, 2N) in px and, with `need_J`, their derivatives (B, 2N, 8) with respect to
    [left rotation (3), T (3), phi, k]. `p`: (B, 2, N) image points in px."""
    B, N = x.shape[:2]
    if need_J:
        P, dp, dk = surf_d(x, phi, k, size)
    else:
        P = surf_d(x, phi, k, size, False)
    RP = P @ R.transpose(0, 2, 1)
    q = RP + T[:, None, :]
    iz = 1.0 / q[..., 2]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    u = fx * q[..., 0] * iz + cx
    w = fy * q[..., 1] * iz + cy
    r = np.stack([u - p[:, 0], w - p[:, 1]], -1).reshape(B, 2 * N)
    if not need_J:
        return r, None
    ux = fx * iz
    uz = -fx * q[..., 0] * iz ** 2
    wy = fy * iz
    wz = -fy * q[..., 1] * iz ** 2
    J = np.empty((B, N, 2, 8))
    a0, a1, a2 = RP[..., 0], RP[..., 1], RP[..., 2]
    J[:, :, 0, 0], J[:, :, 0, 1], J[:, :, 0, 2] = uz * a1, ux * a2 - uz * a0, -ux * a1
    J[:, :, 1, 0], J[:, :, 1, 1], J[:, :, 1, 2] = -wy * a2 + wz * a1, -wz * a0, wy * a0
    J[:, :, 0, 3], J[:, :, 0, 4], J[:, :, 0, 5] = ux, 0, uz
    J[:, :, 1, 3], J[:, :, 1, 4], J[:, :, 1, 5] = 0, wy, wz
    for col, dP in ((6, dp), (7, dk)):
        dq = dP @ R.transpose(0, 2, 1)
        J[:, :, 0, col] = ux * dq[..., 0] + uz * dq[..., 2]
        J[:, :, 1, col] = wy * dq[..., 1] + wz * dq[..., 2]
    return r, J.reshape(B, 2 * N, 8)


def solve(m, p, K, R0, T0, phi0, k0, size, iters=ITERS, lam0=1e-3):
    """B runs at once. `m`, `p`: (N, 2) module coordinates and image points (px); `R0` (B, 3, 3), `T0` (B, 3), `phi0`,
    `k0` (B,). Marquardt damping (lambda times the diagonal), a step is kept for a run only when its cost falls.
    Returns R, T, phi, k and the RMS residual (px) of each run."""
    B = len(phi0)
    x = np.broadcast_to((m - 5) / 10, (B,) + m.shape)
    pp = np.broadcast_to(p.T[None], (B, 2, len(p)))
    R, T, phi, k = R0.copy(), T0.copy(), phi0.copy(), k0.copy()
    r, J = resjac(R, T, phi, k, x, pp, K, size)
    cost = (r ** 2).sum(1)
    lam = np.full(B, lam0)
    for _ in range(iters):
        JT = J.transpose(0, 2, 1)
        A = JT @ J
        g = JT @ r[..., None]
        d = np.einsum("bii->bi", A)
        Ad = A + (lam[:, None] * np.maximum(d, 1e-12))[:, :, None] * np.eye(8)
        dx = -np.linalg.solve(Ad, g)[..., 0]
        Rn = rodrigues(dx[:, :3]) @ R
        Tn, phin, kn = T + dx[:, 3:6], phi + dx[:, 6], k + dx[:, 7]
        rn, Jn = resjac(Rn, Tn, phin, kn, x, pp, K, size)
        cn = (rn ** 2).sum(1)
        ok = (cn < cost) & np.isfinite(cn)
        R = np.where(ok[:, None, None], Rn, R)
        T = np.where(ok[:, None], Tn, T)
        phi, k = np.where(ok, phin, phi), np.where(ok, kn, k)
        J = np.where(ok[:, None, None], Jn, J)
        r = np.where(ok[:, None], rn, r)
        cost = np.where(ok, cn, cost)
        lam = np.where(ok, np.maximum(lam * .2, 1e-7), np.minimum(lam * 10, 1e6))
    return R, T, phi, k, np.sqrt(cost / len(m))


_GL_T, _GL_W = ((g := np.polynomial.legendre.leggauss(6))[0] + 1) / 2, g[1] / 2


def shape_jac(R, T, phi, k, m, p, K, size):
    """The residuals (B, 2N) of B fitted cylinders and their derivatives (B, 2N, 10): the 8 columns of `resjac` and two
    more, for a surface whose curvature changes along the bend, k + k1 s + k2 s^2, with its length along `s` kept (the angle
    of the surface is k s + k1 s^2 / 2 + k2 s^3 / 3; its integral is taken with a 6-point Gauss rule). At `k1` = `k2` = 0."""
    B = len(phi)
    x = np.broadcast_to((m - 5) / 10, (B,) + m.shape)
    r, J = resjac(R, T, phi, k, x, np.broadcast_to(p.T[None], (B, 2, len(p))), K, size)
    ex, ey = np.cos(phi)[:, None], np.sin(phi)[:, None]
    s = x[..., 0] * ex + x[..., 1] * ey
    u = s[..., None] * _GL_T                                         # (B, N, 6) points of the integral from 0 to s
    ku = k[:, None, None] * u
    sn, cs = np.sin(ku) * _GL_W, np.cos(ku) * _GL_W
    q = surf_d(x, phi, k, size, False) @ R.transpose(0, 2, 1) + T[:, None, :]
    iz = 1.0 / q[..., 2]
    fx, fy = K[0, 0], K[1, 1]
    cols = []
    for n in (2, 3):                                                  # theta gets k1 s^2 / 2 and k2 s^3 / 3
        dth = u ** n / n
        dX, dZ = -(sn * dth).sum(-1) * s, (cs * dth).sum(-1) * s
        dq = (np.stack([dX * ex, dX * ey, dZ], -1) * size) @ R.transpose(0, 2, 1)
        cols.append(np.stack([fx * iz * (dq[..., 0] - q[..., 0] * iz * dq[..., 2]),
                              fy * iz * (dq[..., 1] - q[..., 1] * iz * dq[..., 2])], -1).reshape(B, -1))
    return r, np.concatenate([J, np.stack(cols, -1)], -1)


def shape(R, T, phi, k, m, p, K, size):
    """How much better a sheet whose curvature changes along the bend (`shape_jac`) would fit than the cylinder: the RMS of
    the cylinder fit over the RMS that one linear step with the two more unknowns `k1`, `k2` predicts (>= 1; near 1 for a
    cylinder, where the two only fit noise). `R`, `T`, `phi`, `k`: B fitted cylinders; the result is (B,)."""
    r, J = shape_jac(R, T, phi, k, m, p, K, size)
    J = J / np.maximum(np.linalg.norm(J, axis=1, keepdims=True), 1e-300)
    g = J.transpose(0, 2, 1) @ r[..., None]
    A = J.transpose(0, 2, 1) @ J + 1e-12 * np.eye(10)
    c = (r ** 2).sum(1)
    red = (g * np.linalg.solve(A, g)).sum((1, 2))
    f = 1e-10 * r.shape[1]                                           # a floor of 1e-5 px RMS: a fit with no residual has q = 1
    return np.sqrt((c + f) / np.maximum(c - red + f, 1e-300))


def kabsch_batch(P, Q):
    """`P` (N, 3), `Q` (B, N, 3): the rotations (B, 3, 3) with Q ~ R P + t."""
    pc = P.mean(0)
    qc = Q.mean(1, keepdims=True)
    U, _, Vt = np.linalg.svd(np.einsum("bni,nj->bij", Q - qc, P - pc))
    D = np.ones((len(Q), 3))
    D[:, 2] = np.sign(np.linalg.det(U @ Vt))
    return (U * D[:, None, :]) @ Vt


def fit(m, pix, K, size, sols, qfit, M, pq=None):
    """Fit the cylinder from each of the two plane solutions.
    `m`: (n, 2) module coordinates of the measured saddles, `pix`: (n, 2) their image points (px, distortion removed),
    `K`, `size`, `sols`: [(rvec, tvec, rms), ...] of the two plane solutions, `qfit`: `_curved_fit` (a start from its
    quadratic surface), `M`: modules per side, `pq`: the coefficients (2, 1, 3) of that fit when it is already made.
    Returns (rms px (2,), R (2, 3, 3), T (2, 3), k (2,), q): per plane solution the better of its two starts; `R` is the
    rotation of the plane best fitted to the surface and `T` the camera-frame point of the tag centre on the surface.
    `q` (#245) is the shape test of the solution with the smaller rms (the one `_bend_pose` takes): the RMS of the cylinder
    divided by the RMS after adding a linear and a quadratic change of the curvature along the bend (`shape`); about 1 for a cylinder."""
    f = float(K[0, 0])
    xy = (m - M / 2.0) * (size / M)
    pn = (pix - (K[0, 2], K[1, 2])) / (K[0, 0], K[1, 1])
    Rs = [cv2.Rodrigues(np.asarray(r, np.float64))[0] for r, _, _ in sols]
    Ts = [np.ravel(t).astype(np.float64) for _, t, _ in sols]
    if pq is None:
        pq = qfit(xy, pn, f, size, Rs, Ts, coef=True)[2]
    H = np.empty((2, 2, 2))
    a, b, c = pq[:, 0, 0], pq[:, 0, 1], pq[:, 0, 2]
    H[:, 0, 0], H[:, 0, 1], H[:, 1, 0], H[:, 1, 1] = a, b / 2, b / 2, c
    lam, V = np.linalg.eigh(H)
    i0 = np.argmax(np.abs(lam), 1)
    e0 = V[np.arange(2), :, i0]
    phi0 = np.arctan2(e0[:, 1], e0[:, 0])
    phis = np.stack([phi0, phi0 + np.pi / 2], 1)                      # (2 solutions, 2 starts)
    ee = np.stack([np.cos(phis), np.sin(phis)], -1)
    kk = 2 * np.einsum("sai,sij,saj->sa", ee, H, ee)
    kk = np.where(kk == 0, 1.0, np.sign(kk)) * np.maximum(np.abs(kk), K_MIN)
    R0, T0 = np.repeat(np.stack(Rs), 2, 0), np.repeat(np.stack(Ts), 2, 0)
    R, T, phi, k, rms = solve(m, pix, K, R0, T0, phis.ravel(), kk.ravel(), size)
    rms = rms.reshape(2, 2)
    bi = np.argmin(rms, 1)
    idx = np.arange(2) * 2 + bi
    P0 = np.c_[(_G - 5) * size / 10, np.zeros(len(_G))]
    Q = surf_d(np.broadcast_to((_G - 5) / 10, (2,) + _G.shape), phi[idx], k[idx], size, False)
    Rf = R[idx] @ kabsch_batch(P0, Q)
    b = int(rms[np.arange(2), bi][1] < rms[np.arange(2), bi][0])      # the solution `Detection._bend_pose` goes on with
    j = idx[b:b + 1]
    return rms[np.arange(2), bi], Rf, T[idx], k[idx], float(shape(R[j], T[j], phi[j], k[j], m, pix, K, size)[0])
