"""Tag layouts: one pose from several tags whose placement on a board or a box is known (#228).

`Layout` holds where each tag ID sits (position, orientation, size) in a common frame, e.g. the frame of a board.
`Layout.pose(dets, K, dist)` takes the detections of one frame and returns one pose of that frame in the camera.

How it solves, in short. Every visible tag gives two plane solutions (the near-mirror pair of a small tag); each
becomes a candidate pose of the layout (at most 6 from the 3 biggest tags). *All* candidates are fitted to the saddle
points of all tags (pose, 6 unknowns, plus one scale of the tag sizes, Gauss-Newton); then the one with the lowest
clipped residual is taken. Tags that do not fit (a wrong ID, a tag moved on the board, a gross misreading) are left out and
the fit is repeated. Every point has the same weight. One visible tag gives the pose of `Detection.pose()`, moved to the
layout frame.

Pixel convention and `dist` are those of `Detection.pose()`: the saddle points are in the original image pixels.
"""
import numbers

import cv2
import numpy as np

from . import M, _geom, CODES
from ._cov import AMB_T as AMBIGUOUS_T, CHI2_95, _err6, _sigmas, layout_cov, pose_cov, to_layout_frame

CAND_TAGS = 3          # candidates come from this many tags (the largest in the image)
CAND_ROT_DEG = 3.0     # two candidates closer than this in rotation ...
CAND_POS = 0.01        # ... and than this fraction of the distance in position are one
START_MODULES = 5.0    # first inliers: tags whose RMS is below this many modules (px per module of the tag)
OUTLIER_PX = 1.5       # a tag is an outlier when its RMS exceeds max(OUTLIER_PX, 1 module) ...
OUTLIER_MODULES = 1.0  # ... (this many modules)
ROUNDS = 3             # refits after dropping tags
ITERS = 8              # Gauss-Newton steps per fit
STEP_EPS = 1e-7        # a fit ends when no update (rad, m, scale) is larger than this
_DEG = np.pi / 180.0


def _rot(r):
    """Rotation matrix of the rotation vector `r` (any shape that holds 3 numbers)."""
    return cv2.Rodrigues(np.asarray(r, np.float64).reshape(3, 1))[0]


def _rot_batch(w):
    """Rotation matrices (B, 3, 3) of rotation vectors `w` (B, 3)."""
    th = np.sqrt((w * w).sum(1))
    small = th < 1e-12
    th1 = np.where(small, 1.0, th)
    k = np.where(small[:, None], 0.0, w / th1[:, None])
    s, c = np.sin(th), np.cos(th)
    kx = np.zeros((len(w), 3, 3))
    kx[:, 0, 1], kx[:, 0, 2], kx[:, 1, 0] = -k[:, 2], k[:, 1], k[:, 2]
    kx[:, 1, 2], kx[:, 2, 0], kx[:, 2, 1] = -k[:, 0], -k[:, 1], k[:, 0]
    return np.eye(3) + s[:, None, None] * kx + (1 - c)[:, None, None] * (kx @ kx)


class LayoutPose:
    """Result of `Layout.pose`.

    Attributes:
        rvec: (3, 1) float array, rotation vector (Rodrigues) of the layout frame in the camera frame.
        tvec: (3, 1) float array, position of the layout origin in the camera frame, in the unit of the layout.
        ids: tuple of the tag IDs that were used, ascending.
        rejected: tuple of IDs of the layout seen in the image but not used (ascending): an ID found twice in
            `dets`, or a tag that did not fit the others.
        rms: reprojection RMS of the used saddle points, in px. With `dist`, the fitted residuals are measured on the
            undistorted normalised points times the focal length, so a strong distortion makes them differ a little
            from the pixel residuals.
        scale: the fitted factor on the tag sizes (1.0 for a single tag). A value more than about 2% from 1
            suggests that the sizes or the spacing of the layout differ from the printed board.
        cov: (6, 6) float64 covariance of the error of the pose, as for `Detection.pose_cov` (a small rotation from the
            left in camera axes, then a shift in the camera frame, in the unit of the layout). For several tags it is
            the covariance of the fit with the scale free, the error of each tag being as for one tag; for one tag it is
            the `Detection.pose_cov` of that tag moved to the layout frame.
        ambiguous: for several tags, True when another candidate pose of the layout (at least 3 degrees away in rotation,
            from the other plane solution of a tag) is outside the 95% range of `cov` and its residual does not rule it
            out. When the layout falls back to one tag, it is the `Detection.pose_cov` flag of that tag: the reprojection error cannot rule out the other plane
            solution, and that solution is outside the 95% range or more than 3 degrees away in rotation even inside it.
    """
    __slots__ = ("rvec", "tvec", "ids", "rejected", "rms", "scale", "cov", "ambiguous")

    def __init__(self, rvec, tvec, ids, rejected, rms, scale, cov=None, ambiguous=False):
        self.rvec, self.tvec, self.ids, self.rejected, self.rms, self.scale = rvec, tvec, ids, rejected, rms, scale
        self.cov, self.ambiguous = cov, ambiguous

    def __repr__(self):
        return (f"LayoutPose(ids={self.ids}, rejected={self.rejected}, rms={self.rms:.3f}, scale={self.scale:.4f}, "
                f"tvec={np.ravel(self.tvec).round(5).tolist()})")


class Layout:
    """Where tags sit in a common frame (a board, a box).

    Args:
        tags: dict `{id: (rvec, tvec, size)}`. `rvec` (3 numbers, Rodrigues vector; `None` = no rotation) and `tvec`
            (3 numbers) are the transform from the tag frame (origin at the tag centre, x right, y down, z into the
            tag) to the layout frame. `size` is the outer edge of the black frame, in the unit of `tvec` (> 0).
            The IDs are integers from 0 to 31.

    Raises:
        ValueError: empty `tags`, an ID that is not an integer in 0..31, a `size` that is not finite and positive,
            or an `rvec` / `tvec` of the wrong shape or not finite.
    """

    def __init__(self, tags):
        if not hasattr(tags, "items") or len(tags) == 0:
            raise ValueError("tags must be a non-empty dict {id: (rvec, tvec, size)}")
        out = {}
        for tid, v in tags.items():
            if isinstance(tid, (bool, np.bool_)) or not isinstance(tid, numbers.Integral) or not 0 <= tid < len(CODES):
                raise ValueError(f"tag ID must be an integer in 0..{len(CODES) - 1}, got {tid!r}")
            try:
                rvec, tvec, size = v
            except (TypeError, ValueError):
                raise ValueError(f"tag {tid}: expected (rvec, tvec, size)") from None
            R = np.eye(3) if rvec is None else self._vec(rvec, tid, "rvec")
            t = self._vec(tvec, tid, "tvec")
            if rvec is not None:
                R = _rot(R)
            if not isinstance(size, numbers.Real) or isinstance(size, bool) or not np.isfinite(size) or size <= 0:
                raise ValueError(f"tag {tid}: size must be a finite positive number, got {size!r}")
            out[int(tid)] = (R, t, float(size))
        self._tags = out

    @staticmethod
    def _vec(v, tid, name):
        try:
            a = np.asarray(v, np.float64)
        except (TypeError, ValueError):
            raise ValueError(f"tag {tid}: {name} must be 3 numbers") from None
        if a.size != 3 or a.ndim > 2 or not np.isfinite(a).all():
            raise ValueError(f"tag {tid}: {name} must be 3 finite numbers")
        return a.reshape(3).copy()

    @classmethod
    def grid(cls, ids, size, gap):
        """A flat grid of equal tags, all facing the same way.

        Args:
            ids: list of rows, each a list of tag IDs; `None` leaves a cell empty. Rows may differ in length.
            size: outer edge of the black frame of every tag (> 0).
            gap: free space between the edges of neighbouring tags (>= 0), in the unit of `size`.

        The origin is the centre of the grid (centre of the cell block), the axes point as the tags' own (x right, y
        down, z into the board). The distance between tag centres is `size + gap`.

        Raises:
            ValueError: an ID twice, bad `size` or `gap`, or any error of `Layout`.
        """
        if not isinstance(size, numbers.Real) or isinstance(size, bool) or not np.isfinite(size) or size <= 0:
            raise ValueError(f"size must be a finite positive number, got {size!r}")
        if not isinstance(gap, numbers.Real) or isinstance(gap, bool) or not np.isfinite(gap) or gap < 0:
            raise ValueError(f"gap must be a finite number >= 0, got {gap!r}")
        rows = [list(r) for r in ids]
        ncol = max((len(r) for r in rows), default=0)
        pitch = size + gap
        tags = {}
        for i, row in enumerate(rows):
            for j, tid in enumerate(row):
                if tid is None:
                    continue
                if isinstance(tid, (bool, np.bool_)):
                    raise ValueError(f"tag ID must be an integer, got {tid!r}")
                if tid in tags:
                    raise ValueError(f"tag ID {tid} appears twice in the grid")
                tags[tid] = (None, ((j - (ncol - 1) / 2) * pitch, (i - (len(rows) - 1) / 2) * pitch, 0.0), size)
        return cls(tags)

    @property
    def ids(self):
        """Tuple of the tag IDs of the layout, ascending."""
        return tuple(sorted(self._tags))

    def pose(self, dets, K, dist=None):
        """Pose of the layout in the camera from the tags of one frame.

        Args:
            dets: detections of one frame (the list returned by `detect()` or `Tracker.update()`). A detection whose
                ID is not in the layout is ignored. An ID that appears twice is not used (it is listed in `rejected`).
            K: (3, 3) camera matrix.
            dist: distortion coefficients as for `Detection.pose()` (`None` = none). The saddle points are original
                image pixels, as there.

        Returns:
            `LayoutPose`, or `None` when no usable tag is in `dets`. `rvec` and `tvec` (both (3, 1), the same
            convention as `Detection.pose()`) map layout coordinates to camera coordinates; the unit of `tvec` is the
            unit of the layout.

        One usable tag gives its `Detection.pose()` moved to the layout frame (not refitted; the pair of
        near-mirror solutions of a small tag is not resolved). With two or more tags the saddle points of all of them are
        fitted at once together with one common scale of the tag sizes (so a wrong `size` of the whole layout does not
        tilt the board; a wrong spacing still moves the position), and a tag that does not fit is left out of the
        fit and listed in `rejected`. If no two tags agree, the one with the largest modules is returned as for a
        single tag. `dets` and the detections are not changed.

        Raises:
            ValueError: `K` is not a finite 3x3 matrix.
        """
        K = np.asarray(K, np.float64)
        if K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
            raise ValueError(f"K must be a finite 3x3 camera matrix with positive fx and fy, got shape {K.shape}")
        dets = list(dets)
        cnt = {}
        for d in dets:
            if d.id in self._tags:
                cnt[d.id] = cnt.get(d.id, 0) + 1
        use = sorted((d for d in dets if cnt.get(d.id) == 1), key=lambda d: d.id)
        dup = tuple(sorted(i for i, c in cnt.items() if c > 1))
        if not use:
            return None
        if len(use) == 1:
            return self._single(use[0], K, dist, dup)
        return self._multi(use, K, dist, dup)

    def _single(self, d, K, dist, rejected, extra=()):
        """The pose of one tag, moved to the layout frame (`Detection.pose()`, not refitted)."""
        Rb, tb, size = self._tags[d.id]
        (r, t), sols, bent = d._pose_sols(K, dist, size)
        r, t = np.asarray(r, np.float64).reshape(3, 1), np.asarray(t, np.float64).reshape(3, 1)
        obj = np.c_[(d.obj_modules - M / 2.0) * (size / M), np.zeros(len(d.obj_modules))]
        # `rms` and `cov` are those of the plane solution nearer to `pose()` (`sols[0]`): the pose of a fitted surface (`bent`) is not a pose
        # of the flat tag. For a tag whose order differs from main they differ from main's values.
        rp, tp = (np.asarray(sols[0][0], np.float64).reshape(3, 1), np.asarray(sols[0][1], np.float64).reshape(3, 1)) if bent else (r, t)
        p = cv2.projectPoints(obj, rp, tp, K, dist)[0].reshape(-1, 2)
        rms = float(np.sqrt(((p - d.saddles) ** 2).sum(1).mean()))
        Rc = cv2.Rodrigues(r)[0] @ Rb.T
        cov, amb = pose_cov(d, K, dist, size, sols)
        Rcp = cv2.Rodrigues(rp)[0] @ Rb.T       # `cov` is that of the plane solution
        return LayoutPose(cv2.Rodrigues(Rc)[0].reshape(3, 1), (t.ravel() - Rc @ tb).reshape(3, 1), (d.id,),
                          tuple(sorted(set(rejected) | set(extra))), rms, 1.0, to_layout_frame(cov, Rcp, tb), amb)

    def _multi(self, use, K, dist, dup):
        T = len(use)
        fx, fy = K[0, 0], K[1, 1]
        f = np.array([fx, fy])
        tbs = np.array([self._tags[d.id][1] for d in use])
        ns = np.array([len(d.saddles) for d in use])
        X = np.concatenate([(d.obj_modules - M / 2.0) * (self._tags[d.id][2] / M) @ self._tags[d.id][0][:, :2].T
                            for d in use]) + np.repeat(tbs, ns, 0)
        C = np.repeat(tbs, ns, 0)
        D = X - C
        P = np.concatenate([d.saddles for d in use])
        if dist is None:
            Pn = (P - K[:2, 2]) / f
        else:
            Pn = cv2.undistortPoints(P.reshape(-1, 1, 2), K, np.asarray(dist, np.float64)).reshape(-1, 2)
        mpx = np.array([_geom(d.H)[1] for d in use])
        tau = START_MODULES * mpx
        tau2 = np.maximum(OUTLIER_PX, OUTLIER_MODULES * mpx)
        start = np.r_[0, np.cumsum(ns)[:-1]]
        ti = np.repeat(np.arange(T), ns)

        # candidates: both plane solutions of the biggest tags, as poses of the layout
        R0, t0 = [], []
        for i in np.argsort(-mpx)[:CAND_TAGS]:
            d = use[i]
            Rb, tb, size = self._tags[d.id]
            obj = np.c_[(d.obj_modules - M / 2.0) * (size / M), np.zeros(len(d.obj_modules))]
            _, rv, tv, _ = cv2.solvePnPGeneric(obj, d.saddles.reshape(-1, 1, 2), K, dist, flags=cv2.SOLVEPNP_IPPE)
            for r, t in zip(rv, tv):
                Rc = cv2.Rodrigues(r)[0] @ Rb.T
                tc = t.ravel() - Rc @ tb
                if not any(np.degrees(np.arccos(np.clip((np.trace(Rc.T @ Ra) - 1) / 2, -1, 1))) < CAND_ROT_DEG
                           and np.linalg.norm(tc - ta) < CAND_POS * np.linalg.norm(ta) for Ra, ta in zip(R0, t0)):
                    R0.append(Rc)
                    t0.append(tc)
        R, t = np.array(R0), np.array(t0)
        B = len(R)
        s = np.ones(B)

        def tag_ss(R, t, s):
            """Squared residuals (px^2) per point (B, n)."""
            Xc = (C + s[:, None, None] * D) @ R.transpose(0, 2, 1) + t[:, None, :]
            front = Xc[..., 2] > 1e-9                 # a point behind the camera counts as an infinite residual
            e = (Xc[..., :2] / np.where(front, Xc[..., 2], 1.0)[..., None] - Pn) * f
            return np.where(front, (e * e).sum(2), np.inf), Xc[..., 2]

        def tag_rms(R, t, s):
            """RMS (px) per tag (B, T); inf for a tag with a point behind the camera or a non-finite residual."""
            r = np.sqrt(np.add.reduceat(tag_ss(R, t, s)[0], start, axis=1) / ns)
            return np.where(np.isfinite(r), r, np.inf)

        # start from the tags that already agree; the loose limit is only for a candidate with no second one, because it
        # is wide enough to let a big wrong tag in, which pulls a right candidate away
        rms = tag_rms(R, t, s)
        keep = rms < tau2
        keep = np.where((keep.sum(1) >= 2)[:, None], keep, rms < tau)
        keep[~keep.any(1)] = True
        todo = np.arange(B)                           # candidates whose tags changed: only these are fitted again
        for rd in range(ROUNDS + 1):
            w_all = keep[:, ti].astype(np.float64)
            free_all = keep.sum(1) >= 2
            act = todo                                # of these, the ones still moving
            for _ in range(ITERS):
                w, free = w_all[act], free_all[act]
                Rt = R[act].transpose(0, 2, 1)
                a = (C + s[act, None, None] * D) @ Rt
                G = D @ Rt
                Xc = a + t[act, None, :]
                front = Xc[..., 2] > 1e-9
                iz = np.where(front, 1.0 / np.where(front, Xc[..., 2], 1.0), 0.0)
                wf = w * front
                u0, u1 = Xc[..., 0] * iz, Xc[..., 1] * iz
                a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]
                J = np.empty((len(act), len(X), 2, 7))
                wx, wy = wf * (fx * iz), wf * (fy * iz)
                J[..., 0, 0], J[..., 0, 1], J[..., 0, 2] = -u0 * a1, a2 + u0 * a0, -a1
                J[..., 1, 0], J[..., 1, 1], J[..., 1, 2] = -a2 - u1 * a1, u1 * a0, a0
                J[..., 0, 3], J[..., 0, 4], J[..., 0, 5] = 1.0, 0.0, -u0
                J[..., 1, 3], J[..., 1, 4], J[..., 1, 5] = 0.0, 1.0, -u1
                J[..., 0, 6] = G[..., 0] - u0 * G[..., 2]
                J[..., 1, 6] = G[..., 1] - u1 * G[..., 2]
                J[:, :, 0] *= wx[..., None]
                J[:, :, 1] *= wy[..., None]
                e = np.stack([(u0 - Pn[:, 0]) * (fx * wf), (u1 - Pn[:, 1]) * (fy * wf)], 2)
                Jm = J.reshape(len(act), -1, 7)
                A = Jm.transpose(0, 2, 1) @ Jm
                g = Jm.transpose(0, 2, 1) @ e.reshape(len(act), -1, 1)
                dg = A.diagonal(axis1=1, axis2=2)
                A[:, range(7), range(7)] += 1e-10 * dg.max(1)[:, None] + 1e-30
                fz = ~free
                if fz.any():          # a single tag cannot tell its own size from its distance
                    A[fz, 6, :] = 0.0
                    A[fz, :, 6] = 0.0
                    A[fz, 6, 6] = 1.0
                    g[fz, 6] = 0.0
                dx = np.linalg.solve(A, -g)[..., 0]
                R[act] = _rot_batch(dx[:, :3]) @ R[act]
                t[act] += dx[:, 3:6]
                s[act] += dx[:, 6]
                done = ((np.abs(dx[:, :3]).max(1) < STEP_EPS) & (np.abs(dx[:, 6]) < STEP_EPS)
                        & (np.abs(dx[:, 3:6]).max(1) < STEP_EPS * np.linalg.norm(t[act], axis=1)))
                act = act[~done]
                if not len(act):
                    break
            rms = tag_rms(R, t, s)
            k2 = rms < tau2
            k2[~k2.any(1)] = keep[~k2.any(1)]
            todo = np.flatnonzero((k2 != keep).any(1))
            if not len(todo) or rd == ROUNDS:
                break
            keep = k2
        # in units of the tag's own limit: one big wrong tag must not outweigh several small right ones
        cost = (ns * np.minimum(rms / tau2, 1.0) ** 2).sum(1)
        cost = np.where(np.isfinite(cost) & np.isfinite(s) & (s > 0) & ~(keep & ~np.isfinite(rms)).any(1), cost, np.inf)
        b = int(np.argmin(cost))
        order = np.argsort(-mpx)
        if not np.isfinite(cost[b]) or keep[b].sum() < 2:
            d = use[int(order[0])]
            return self._single(d, K, dist, dup, [u.id for u in use if u is not d])
        kb = keep[b]
        ssb, _ = tag_ss(R[b:b + 1], t[b:b + 1], s[b:b + 1])
        used = kb[ti]
        rms_all = float(np.sqrt(ssb[0][used].sum() / used.sum()))
        ids = tuple(u.id for u, k in zip(use, kb) if k)
        rej = tuple(sorted(set(dup) | {u.id for u, k in zip(use, kb) if not k}))
        sig = np.zeros((T, 3))
        for i in np.flatnonzero(kb):
            # no small-q step here: the sigmas of several tags already fit (the step would make them too small)
            sig[i] = _sigmas(use[i], float(rms[b][i]), int(ns[i]), step=False)
        cov = layout_cov(R[b], t[b], s[b], C, D, f, ti, kb, sig)
        amb = False
        si = float(np.sqrt((ns[kb] * sig[kb, 0] ** 2).sum() / ns[kb].sum()))
        for j in np.argsort(cost):                    # the best other candidate that is a different tilt
            if j == b or not np.isfinite(cost[j]):
                continue
            if np.degrees(np.arccos(np.clip((np.trace(R[j].T @ R[b]) - 1) / 2, -1, 1))) < CAND_ROT_DEG:
                continue
            ssj = tag_ss(R[j:j + 1], t[j:j + 1], s[j:j + 1])[0][0][used]
            rj = float(np.sqrt(ssj.sum() / used.sum()))
            if (rj - rms_all) * np.sqrt(used.sum()) / si < AMBIGUOUS_T:
                e = _err6(cv2.Rodrigues(R[j])[0], t[j], R[b], t[b])
                amb = bool(e @ np.linalg.solve(cov, e) > CHI2_95)
            break
        return LayoutPose(cv2.Rodrigues(R[b])[0].reshape(3, 1), t[b].reshape(3, 1).copy(), ids, rej, rms_all, float(s[b]),
                          cov, amb)
