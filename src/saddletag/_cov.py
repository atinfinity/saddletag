"""Error estimate of a pose: a 6x6 covariance and whether the other plane solution can be ruled out (#229).

The covariance is of the small change (dtheta, dt) in `R = exp([dtheta]x) R_hat`, `t = t_hat + dt`: a rotation applied from
the left (about the camera axes) and a shift in the camera frame. The order is `[rotation x, y, z (rad), position x, y, z
(the unit of `size`)]`.

The error of the image points is not taken from the residual alone. A residual is small when the points are wrong in the
same way (all shifted, all shrunk toward the middle), because the pose absorbs that. So the points get three terms:
an independent error (`si`, per coordinate), a shift common to all points (`sc`, x and y) and a stretch common to all
points (`ss`, about the centre). For saddle points that were measured one by one the residual says how large these are.
For points made from the dense fit (`H`) the residual is much smaller than the true error, so the size comes from the blur
and from the size of a module in px (constants below, fitted on synthetic images, seeds 777, 778 and 246801).
"""
import cv2
import numpy as np

from . import M, _geom

# points measured one by one (`_meas`): floor of the independent error, common shift, common stretch (px)
MEAS_FLOOR, MEAS_SHIFT, MEAS_STRETCH = 0.01, 0.005, 0.005
# points from the dense fit: `coef * s**a / m**b` with `s` the blur (modules, 0.3 at least) and `m` the module in px
IND_COEF, IND_S, IND_M = 0.20, 1.0, 1.0
SHIFT_COEF, SHIFT_S, SHIFT_M = 0.05, 1.0, 1.25
STRETCH_COEF, STRETCH_S, STRETCH_M = 0.34, 1.7, 1.1
WEAK_IND, WEAK_COMMON = 6.5, 2.5     # times the independent / the common errors above for a dense fit whose frame check failed (a hidden side)
BLUR_MIN, BLUR_NONE = 0.3, 0.6      # lowest blur used; blur taken when the detection has none
STEP_LO, STEP_Q0, STEP_Q1 = 0.25, 0.25, 0.45   # stretch term of a dense fit: factor at small q = s / m (blur in px per module px), q where it starts to rise, q where it is 1 (smoothstep between)
STEP_LINE = 1.0   # straight-blur length (image px) from which the step is not applied: in practice every detection read as a straight blur
AMB_T = 3.5                          # ambiguous when the other solution is within this many sigma (per coordinate) in residual ... (#229: 2.5 * sqrt(2), the value for the old sigma)
CHI2_95 = 12.59                      # ... and outside the 95% range (6 dof) of the covariance
AMB_ROT_DEG = 3.0                    # ... or (single tag) more than this many degrees away in rotation, even inside the range: a wide covariance
                                     # (small or blurred tag, hidden side) contains the other solution and still cannot tell which one is right (#257)


def _rot(r):
    return cv2.Rodrigues(np.asarray(r, np.float64).reshape(3, 1))[0]


def _is_measured(d):
    m = getattr(d, "_meas", None)
    if m is None or len(m[0]) != len(d.saddles):
        return False
    if d.blur is None and getattr(d, "iso", None) is None and getattr(d, "_plane", None) is not None:
        return False        # a curved-sheet read (no blur, no iso, has `_plane`): fitted sheet points, not measured one by one
    return bool(np.abs(m[1] - d.saddles).max() <= 1e-6)


def stretch_step(q):
    """Factor on the stretch term: `STEP_LO` for a small `q`, 1 for a large one, a smoothstep in between."""
    x = min(max((q - STEP_Q0) / (STEP_Q1 - STEP_Q0), 0.0), 1.0)
    return STEP_LO + (1.0 - STEP_LO) * x * x * (3.0 - 2.0 * x)


def _sigmas(d, rms, n, step=True):
    """(independent, common shift, common stretch) of the image points of `d`, px. `rms`: reprojection RMS of the fit.
    `step=False` leaves the stretch term without the small-q factor."""
    sres = rms * np.sqrt(n / max(2 * n - 6, 1))     # `rms` is the RMS of the 2-D point error, so one coordinate is 1/sqrt(2) of it
    if _is_measured(d):
        return max(sres, MEAS_FLOOR), MEAS_SHIFT, MEAS_STRETCH
    s = BLUR_NONE if d.blur is None else max(float(np.hypot(d.blur[0], d.blur[1] / np.sqrt(12.0))), BLUR_MIN)
    m = float(_geom(d.H)[1])
    wi, wc = (WEAK_IND, WEAK_COMMON) if getattr(d, "_weak", False) else (1.0, 1.0)
    st = 1.0 if not step or d.blur is None or d.blur[1] >= STEP_LINE or getattr(d, "_weak", False) else stretch_step(s / m)
    return (float(np.hypot(sres, wi * IND_COEF * s ** IND_S / m ** IND_M)), wc * SHIFT_COEF * s ** SHIFT_S / m ** SHIFT_M,
            st * wc * STRETCH_COEF * s ** STRETCH_S / m ** STRETCH_M)


def _bvecs(p):
    """The three error patterns on the 2n image coordinates: shift x, shift y, stretch about the centre (RMS 1 px)."""
    n = len(p)
    dq = p - p.mean(0)
    ext = max(float(np.sqrt((dq ** 2).sum(1).mean())), 1e-9)
    return np.tile([1.0, 0.0], n), np.tile([0.0, 1.0], n), (dq / ext).ravel()


def _inv(A):
    try:
        return np.linalg.inv(A)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(A)


def _jac(X, r, t, K, dist):
    """d(pixel)/d(dtheta, dt) of the points `X` (2n x 6, rows x0 y0 x1 y1 ...) and the projected points (n x 2)."""
    p, J = cv2.projectPoints(X, r, t, K, dist)
    Jt = J[:, 3:6].reshape(-1, 2, 3)
    Xc = X @ _rot(r).T
    S = np.zeros((len(X), 3, 3))       # dXc/dtheta = -[Xc]x
    S[:, 0, 1], S[:, 0, 2], S[:, 1, 0] = Xc[:, 2], -Xc[:, 1], -Xc[:, 2]
    S[:, 1, 2], S[:, 2, 0], S[:, 2, 1] = Xc[:, 0], Xc[:, 1], -Xc[:, 0]
    Jth = np.einsum("nij,njk->nik", Jt, S)
    return np.concatenate([Jth, Jt], 2).reshape(-1, 6), p.reshape(-1, 2)


def _err6(r, t, R0, t0):
    """(rotation vector of R R0^T, t - t0): the error in the convention of the covariance."""
    return np.r_[cv2.Rodrigues(_rot(r) @ R0.T)[0].ravel(), np.ravel(t) - np.ravel(t0)]


def apart(sols):
    """Whether the two solutions of `sols` differ in rotation by more than `AMB_ROT_DEG`: when they do not, which of them is chosen
    says nothing about the tilt (a near-frontal tag has two almost equal ones, and noise alone puts either first)."""
    return bool(len(sols) == 2 and np.degrees(np.linalg.norm(cv2.Rodrigues(_rot(sols[0][0]) @ _rot(sols[1][0]).T)[0])) > AMB_ROT_DEG)


def pose_cov(d, K, dist, size, sols, k=0):
    """(cov, ambiguous) of the solution `sols[k]` (of `[(rvec, tvec, rms), ...]`, as `Detection.poses()` returns)."""
    if len(sols) == 0:
        return np.full((6, 6), np.nan), False
    r, t, rms = sols[k]
    n = len(d.saddles)
    X = np.c_[(d.obj_modules - M / 2.0) * (size / M), np.zeros(len(d.obj_modules))]
    J, p = _jac(X, r, t, K, dist)
    Ai = _inv(J.T @ J)
    si, sc, ss = _sigmas(d, rms, n)
    bx, by, bs = _bvecs(p)
    gx, gy, gs = (Ai @ (J.T @ b) for b in (bx, by, bs))
    C = si ** 2 * Ai + sc ** 2 * (np.outer(gx, gx) + np.outer(gy, gy)) + ss ** 2 * np.outer(gs, gs)
    C = (C + C.T) / 2
    amb = False
    if len(sols) == 2:
        r2, t2, rms2 = sols[1 - k]
        T = (rms2 - rms) * np.sqrt(n) / si
        if T < AMB_T:
            e = _err6(r2, t2, _rot(r), t)
            amb = bool(e @ np.linalg.solve(C, e) > CHI2_95 or np.degrees(np.linalg.norm(e[:3])) > AMB_ROT_DEG)
        if not amb and getattr(d, "_resc", None) is not None and apart(sols):
            # a dense reading taken because it agrees with the saddle pose (#256): if the saddle reading's first solution is
            # the other one here, the two readings disagree on the tilt (when the two solutions are not apart in rotation, there is no tilt to disagree on)
            r0 = d._resc_first(K, dist, size)
            if r0 is not None:
                R0 = _rot(r0)
                ang = lambda r: float(np.linalg.norm(cv2.Rodrigues(R0 @ _rot(r).T)[0]))
                amb = ang(sols[1 - k][0]) < ang(r)
    if not amb and getattr(d, "_resc", None) is not None and not apart(sols):
        # A dense reading taken by `near` (#256) whose two solutions are not apart in rotation (or that has one solution only) has no
        # order to compare, so the check above cannot run. If the saddle reading it was taken from has two solutions that are apart,
        # and the saddle reading is itself ambiguous by the same test, the tilt is not known and the flag is taken from the saddle
        # reading. Only this case: the saddle reading is judged with its own solutions, and where it is not ambiguous nothing is added.
        # `not apart(sols)` is looked at first, so that the saddle reading is not built when it would not be used.
        # Known cost: when the two solutions are apart in both readings the comparison above decides alone, and a reading with a wrong
        # tilt can stay unflagged there. In the rehearsal on 5 seeds, shade scenes with a changed detection (222): 6 readings of a wrong
        # tilt unflagged in main, 14 before this rule and 11 with it (the rule is the narrower of two that were tried; the other left 5).
        t = d._resc_det()
        if t is not None:
            s0 = t._poses_ev(K, dist, size)[0]
            if apart(s0):
                amb = pose_cov(t, K, dist, size, s0, 0)[1]
    return C, amb


def to_layout_frame(C, Rc, tb):
    """Covariance of the layout pose from the one of a tag: `t_layout = t_tag - Rc tb` (`Rc`: layout rotation, `tb`: the
    tag position in the layout), so `dt_layout = dt + [Rc tb]x dtheta`."""
    v = Rc @ np.asarray(tb, np.float64)
    T = np.eye(6)
    T[3:, :3] = [[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]
    C = T @ C @ T.T
    return (C + C.T) / 2


def layout_cov(R, t, s, C, D, f, ti, used, sig):
    """6x6 covariance of the layout pose fitted to several tags (with the common scale `s` free), and the rows of the fit.

    `C`, `D`: layout position of the tag centre and of the point relative to it (N x 3, before the scale), `f`: (fx, fy),
    `ti`: tag of each point, `used`: bool per tag, `sig`: (tags x 3) of `_sigmas`. The error of each tag is as for one tag;
    the tags are independent of each other."""
    pts = used[ti]
    Cu, Du, tu = C[pts], D[pts], ti[pts]
    a = (Cu + s * Du) @ R.T
    G = Du @ R.T
    Xc = a + t
    iz = 1.0 / Xc[:, 2]
    u0, u1 = Xc[:, 0] * iz, Xc[:, 1] * iz
    a0, a1, a2 = a[:, 0], a[:, 1], a[:, 2]
    J = np.empty((len(a), 2, 7))
    J[:, 0, 0], J[:, 0, 1], J[:, 0, 2] = -u0 * a1, a2 + u0 * a0, -a1
    J[:, 1, 0], J[:, 1, 1], J[:, 1, 2] = -a2 - u1 * a1, u1 * a0, a0
    J[:, 0, 3], J[:, 0, 4], J[:, 0, 5] = 1.0, 0.0, -u0
    J[:, 1, 3], J[:, 1, 4], J[:, 1, 5] = 0.0, 1.0, -u1
    J[:, 0, 6] = G[:, 0] - u0 * G[:, 2]
    J[:, 1, 6] = G[:, 1] - u1 * G[:, 2]
    J[:, 0] *= (f[0] * iz)[:, None]
    J[:, 1] *= (f[1] * iz)[:, None]
    q = np.c_[u0 * f[0], u1 * f[1]]
    Jm = J.reshape(-1, 7)
    Ai = _inv(Jm.T @ Jm)
    S = np.zeros((7, 7))
    for k in np.flatnonzero(used):
        m = tu == k
        Jk = J[m]
        si, sc, ss = sig[k]
        dq = q[m] - q[m].mean(0)
        ext = max(float(np.sqrt((dq ** 2).sum(1).mean())), 1e-9)
        ux, uy = Jk[:, 0].sum(0), Jk[:, 1].sum(0)
        us = np.einsum("ni,nij->j", dq / ext, Jk)
        Jk2 = Jk.reshape(-1, 7)
        S += si ** 2 * (Jk2.T @ Jk2) + sc ** 2 * (np.outer(ux, ux) + np.outer(uy, uy)) + ss ** 2 * np.outer(us, us)
    cov = (Ai @ S @ Ai)[:6, :6]
    return (cov + cov.T) / 2
