"""SaddleTag: a square fiducial marker whose data bits ARE saddle points.

Layout (n = 4 blocks per side, 10x10 modules):
  * 1-module black border  -> cheap ArUco-style quad detection on a downscaled image
  * n x n blocks of 2x2 modules, each block is a tiny checkerboard.
      bit = 1 : TL/BR white, TR/BL black        bit = 0 : the opposite polarity
    -> every bit carries a saddle point (X-corner) at its centre: 16 guaranteed
       sub-pixel features, plus extra saddles wherever neighbouring blocks agree.
  * decoding is differential ((TL+BR) - (TR+BL)), so it needs no threshold.

Detection pipeline
  1. quad detection on a work image (down-scaled to `work_size`; default: chosen from the image size,
     see `auto_work_size`). Small quad-like blobs that do
     not decode there get a second look in a crop at 2x finer scale (up to 2x up-sampling), so
     small tags are found without processing the whole image at high resolution
  2. differential decoding + border / quiet-zone check (a candidate that fails it but decodes with 0
     corrected bits is kept only if the dense fit below adopts a motion-blur line: strong linear blur.
     One whose word is not in the dictionary is decoded instead by correlation with the 128 words
     under straight blur (_blurdec; 12 directions x 3 lengths) and kept only if the dense fit
     correlates at least _BLURDEC_MIN_FIT)
  3. sub-pixel saddle refinement at full resolution
  4. whole-pattern correlation check on a small copy (rejects false decodes; 16 bits alone are
     weak) which doubles as a blur gate
  5. only when the tag is blurred or tiny relative to its modules: dense alignment of the whole
     known pattern. Blur is estimated from the image as Gaussian(sigma), plus a line(length,
     direction) for motion blur; clipping is modelled. Call set_gamma('srgb') if the camera
     delivers gamma-encoded images.

Video: Tracker().update(frame) searches only around the last position of each tag.
Small tags: detect(gray, small_tags="off" | "auto" | "thorough"), see detect().
Tuning: DENSE_FROM = 0.09 makes the dense step run on almost every tag (slower, more accurate).

Only numpy + OpenCV are required. Print with a white quiet zone of at least 1 module.
"""

# release-please rewrites this line together with pyproject.toml and uv.lock (python strategy + release-please-config.json)
__version__ = "0.8.3"  # x-release-please-version

import copy
import functools
import importlib
import itertools
import math
import os
import threading
from typing import NamedTuple

import numpy as np
import cv2

from . import _bend, _curved

N = 4                 # blocks per side
M = 2 * N + 2         # modules per side (incl. border)
NBITS = N * N
MIN_DIST = 5          # minimum Hamming distance of the dictionary (incl. rotations)
MAX_CORR = 2          # bits corrected while decoding
ERASED_BELOW = 0.1    # a block whose diagonal difference is below this fraction of (white - black) is unreadable
MIN_SCORE = (0.77, 0.83)   # min. pattern/image correlation for an exact decode / a decode with corrected bits
DESPECKLE = True
ADAPT_C = 7           # adaptive-threshold offset (gray levels)
MIN_CONTRAST = 12     # smallest white-black difference of a decoded tag (gray levels)
CONTRAST_REF = 32     # luminance range (p98 - p2) from which the three values above apply in full; 0 = off
DIM_BELOW = 25        # the shrinking applies only when the 99.5th percentile of the luminance is below this
ADAPT_C_MIN = 2.0     # floors of the shrunk values for very low-contrast images
MIN_CONTRAST_MIN = 4.0
MIN_MODULE_PX = 1.5   # smallest module size (px in the work image) that is searched

_POP = np.array([bin(i).count("1") for i in range(1 << NBITS)], dtype=np.uint8)


# ----------------------------------------------------------------- dictionary
def _to_word(bits):
    w = 0
    for k, b in enumerate(np.asarray(bits).reshape(-1)):
        w |= int(b) << k
    return w


def _to_bits(word):
    return np.array([(word >> k) & 1 for k in range(NBITS)], dtype=np.uint8).reshape(N, N)


def _rot(bits):
    """Bit matrix seen when the tag image is turned 90 deg clockwise.
    A 2x2 checker flips polarity when turned by 90 deg, hence the inversion."""
    return 1 - np.rot90(bits, -1)


def _rotations(word):
    b = _to_bits(word)
    out = []
    for _ in range(4):
        out.append(_to_word(b))
        b = _rot(b)
    return out


def build_dictionary(min_dist=MIN_DIST, seed=7):
    """Greedy lexicode: every code is >= min_dist away from every rotation of
    every other code and from its own rotations."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(1 << NBITS)
    allw = np.arange(1 << NBITS, dtype=np.uint32)
    forbidden = np.zeros(1 << NBITS, dtype=bool)
    codes = []
    for w in order:
        w = int(w)
        if forbidden[w]:
            continue
        rots = _rotations(w)
        if any(_POP[rots[0] ^ r] < min_dist for r in rots[1:]):
            continue
        # avoid near-uniform checkerboards (few polarity changes look like a plain chessboard)
        codes.append(w)
        for r in rots:
            forbidden |= _POP[allw ^ r] < min_dist
    return codes


def _build_lut(codes, max_corr=MAX_CORR):
    """observed word -> (id, rotation k) or (-1, 0)."""
    lut_id = np.full(1 << NBITS, -1, dtype=np.int32)
    lut_rot = np.zeros(1 << NBITS, dtype=np.int8)
    best = np.full(1 << NBITS, 255, dtype=np.uint8)
    allw = np.arange(1 << NBITS, dtype=np.uint32)
    for i, c in enumerate(codes):
        for k, r in enumerate(_rotations(c)):
            d = _POP[allw ^ r]
            m = (d <= max_corr) & (d < best)
            lut_id[m] = i
            lut_rot[m] = k
            best[m] = d[m]
    return lut_id, lut_rot


CODES = build_dictionary()
_LUT_ID, _LUT_ROT = _build_lut(CODES)
_ALLROT = np.array([r for c in CODES for r in _rotations(c)], dtype=np.uint32)   # 4 * id + rotation
# the same words as read from the back of the tag / in a mirror: left and right swapped, which also inverts every bit
_MIRRORED = np.array([_to_word(1 - _to_bits(int(w))[:, ::-1]) for w in _ALLROT], dtype=np.uint32)


def _decode(word, erased):
    """Errors-and-erasures decoding. `erased` marks unreadable (covered) blocks; with e of them and t wrong
    readable ones a code is accepted only if 2 t + e < MIN_DIST, and more than MAX_CORR differing bits only if
    every readable block agrees (t = 0). Returns (id, rotation) or (-1, 0)."""
    if not erased.any():
        return int(_LUT_ID[word]), int(_LUT_ROT[word])
    m = _to_word(erased)
    e = int(_POP[m])
    if e >= MIN_DIST:
        return -1, 0
    t = _POP[(_ALLROT ^ word) & (~m & 0xFFFF)]
    j = int(np.argmin(t))
    if 2 * int(t[j]) + e >= MIN_DIST:
        return -1, 0
    if t[j] > 0 and int(_POP[int(_ALLROT[j]) ^ word]) > MAX_CORR:
        return -1, 0
    return j // 4, j % 4


def _is_mirror(word, tid, k, erased):
    """True if a word read as (tid, k) with 2 or more differing bits is a mirrored tag: over the readable blocks a
    mirrored code differs in at most one bit and in fewer than the decoded code (8 of the 32 codes are, mirrored,
    2 bits away from another ID). Readings with 0 or 1 differing bits are never questioned."""
    if int(_POP[word ^ _ROTS[tid][k]]) < 2:
        return False
    seen = ~_to_word(erased) & 0xFFFF
    mirrored = int(_POP[(_MIRRORED ^ word) & seen].min())
    return mirrored <= 1 and mirrored < int(_POP[(word ^ _ROTS[tid][k]) & seen])


# ------------------------------------------------------------------ rendering
def module_matrix(tag_id):
    """M x M array, 1 = white, 0 = black (border included). `tag_id` is 0 .. len(CODES) - 1."""
    bits = _to_bits(CODES[tag_id])
    m = np.zeros((M, M), dtype=np.uint8)
    for i in range(N):
        for j in range(N):
            p = bits[i, j]
            r, c = 1 + 2 * i, 1 + 2 * j
            m[r, c] = m[r + 1, c + 1] = p
            m[r, c + 1] = m[r + 1, c] = 1 - p
    return m


def draw(tag_id, px_per_module=40, quiet=1):
    """Marker image (uint8, white 255, black 0), square, side (M + 2 * quiet) * px_per_module px.
    `px_per_module`: pixels per module; `quiet`: white quiet zone around the black border, in modules."""
    m = module_matrix(tag_id)
    m = np.pad(m, quiet, constant_values=1)
    return np.kron(m, np.ones((px_per_module, px_per_module), dtype=np.uint8)) * 255


def svg(tag_id, size_mm=100.0, quiet=1):
    """Marker as an SVG string (black rectangles on a white square, in mm).
    `size_mm`: outer edge of the black border; the quiet zone (`quiet` modules) comes on top of it,
    so the whole image is size_mm * (M + 2 * quiet) / M mm wide."""
    m = np.pad(module_matrix(tag_id), quiet, constant_values=1)
    k = m.shape[0]
    total = size_mm * k / M
    u = total / k
    rects = [f'<rect x="{c*u:.4f}" y="{r*u:.4f}" width="{u:.4f}" height="{u:.4f}"/>'
             for r in range(k) for c in range(k) if m[r, c] == 0]
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{total}mm" height="{total}mm" '
            f'viewBox="0 0 {total} {total}" shape-rendering="crispEdges">'
            f'<rect width="{total}" height="{total}" fill="#fff"/><g fill="#000">'
            + "".join(rects) + "</g></svg>")


def saddle_points(tag_id):
    """Saddle locations, array (n, 2), in module coordinates (x right, y down, origin = outer TL corner).
    `tag_id` is 0 .. len(CODES) - 1."""
    bits = _to_bits(CODES[tag_id]).astype(int)
    pts = [(2 + 2 * j, 2 + 2 * i) for i in range(N) for j in range(N)]            # block centres
    for i in range(N):
        for j in range(N - 1):
            if bits[i, j] == bits[i, j + 1]:
                pts.append((3 + 2 * j, 2 + 2 * i))
    for i in range(N - 1):
        for j in range(N):
            if bits[i, j] == bits[i + 1, j]:
                pts.append((2 + 2 * j, 3 + 2 * i))
    for i in range(N - 1):
        for j in range(N - 1):
            if bits[i, j] == bits[i, j + 1] == bits[i + 1, j] == bits[i + 1, j + 1]:
                pts.append((3 + 2 * j, 3 + 2 * i))
    return np.array(pts, dtype=np.float64)


_SADDLES = [saddle_points(i) for i in range(len(CODES))]
_ROTS = [_rotations(c) for c in CODES]


def object_points(tag_id, size):
    """3-D saddle positions, array (n, 3) with z = 0, for a tag whose outer edge is `size` long. x right, y down,
    origin at the tag centre; the unit is that of `size`. `tag_id` is 0 .. len(CODES) - 1."""
    p = (_SADDLES[tag_id] - M / 2.0) * (size / M)
    return np.c_[p, np.zeros(len(p))]


# ------------------------------------------------------------------ detection
_Q = 4  # canonical samples per module
# canonical px -> modules; the canonical patch covers the tag plus a 1-module quiet zone
_CAN = np.array([[1.0 / _Q, 0, 0.5 / _Q - 1], [0, 1.0 / _Q, 0.5 / _Q - 1], [0, 0, 1]])
_MQ = M + 2
_SRC_SQ = np.array([[0, 0], [M, 0], [M, M], [0, M]], dtype=np.float32)
_ROTM = np.array([[0, -1, M], [1, 0, 0], [0, 0, 1]], dtype=np.float64)          # (x,y)->(M-y,x)
_RING = np.ones((M, M), bool)
_RING[1:-1, 1:-1] = False
_QRING = np.ones((M + 2, M + 2), bool)
_QRING[1:-1, 1:-1] = False
_CRIT = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.01)


class Detection:
    """`hamming` = bits of the 16 that differ from the dictionary word: <= MAX_CORR, or 3-4 when erased (covered) blocks were filled in.
    A detection read by the straight-blur templates (strong blur, frame check failed, no dictionary word) is also reported
    as `hamming` 0, and so gets the looser `MIN_SCORE[0]`; its ID was chosen by correlation, not by bit distance.
    The same holds for one read by the disc/Gaussian templates (`_diskdec`; frame check passed, strong disc defocus, #145),
    which must also reach `_DISKDEC_MIN_SCORE`."""
    __slots__ = ("id", "corners", "saddles", "obj_modules", "H", "hamming", "blur", "score", "iso", "fit", "_weak", "_meas", "_remeas", "_plane", "_pre", "_gate_line", "_resc")

    def __init__(self):
        self._pre = None         # (where the last round of `_dense` started, its result, its mpx and sd) when that round was `align_dark`'s (#246)
        self._gate_line = False  # the blur gate of `_dense` took a straight blur at the first pose (before the re-judging of #248)
        self._remeas = None      # set by `_refine` only; an old pickle or a hand-built Detection may lack it (`getattr` everywhere)
        self._resc = None        # (modules, points, H, measured) of the saddle reading, when the dense reading was taken only by `near` (#256); `getattr` as above

    def pose(self, K, dist, size):
        """Returns rvec, tvec (tag frame: origin at centre, x right, y down, z into the tag).
        `K`: 3x3 camera matrix; `dist`: distortion coefficients as for cv2.solvePnP (None or zeros for an undistorted
        image); `size`: outer edge of the black border, in the unit you want `tvec` in.
        For a sharp tag the choice between the two IPPE solutions also looks at the saddles as they were measured
        (see `poses`). When the sheet was seen to be bent (`corners` differ from the plane's) and a cylinder fitted to the
        measured saddles is clearly better than the plane, the value returned is the pose of that surface: its rotation is
        the plane that fits the surface best and its origin is the tag centre on the sheet; it is then neither of the two
        solutions of `poses()`. A cylinder is not used when a sheet whose curvature changes along the bend fits clearly
        better than it (a gently waving sheet can look like a cylinder in the measured saddles, #245); the plane's answer
        is returned then. In every other case it is `poses()[0]`, unchanged."""
        meas = getattr(self, "_meas", None)      # absent on a hand-built or old pickled Detection
        rem = getattr(self, "_remeas", None)
        if (meas is not None and len(meas[0]) >= _PICK_MIN_PTS) or (rem is not None and len(rem[0]) >= _PICK_MIN_PTS):
            bent = []
            sols = self._poses_ev(K, dist, size, bent)[0]
            return bent[0] if bent else (sols[0][0], sols[0][1])
        obj = np.c_[(self.obj_modules - M / 2.0) * (size / M), np.zeros(len(self.obj_modules))]
        img = self.saddles.reshape(-1, 1, 2)
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE)
        rvec, tvec = cv2.solvePnPRefineLM(obj, img, K, dist, rvec, tvec)
        return rvec, tvec

    def poses(self, K, dist, size):
        """Both IPPE solutions, each LM-refined, in IPPE's order: [(rvec, tvec, rms_px), ...] (rms = reprojection RMS in px).
        `K`, `dist`, `size` are as for `pose()`.
        The first one equals `pose()`, except that on a bent sheet whose cylinder fit `pose()` has used (see there) it is the
        plane solution nearer in rotation to the fitted surface. A plane seen from a small tag has two near-mirror solutions;
        when the two rms values are close, the direction of the tilt is not determined by this image (#45).
        On a curved sheet the saddles rebuilt from the plane fit carry no trace of the bend, and the wrong one of the two can
        fit as well as the right one (#190). When a sharp tag's measured saddles (`_meas`) are fitted clearly better by
        a pose plus a quadratic surface from the second solution, the two are swapped.
        When `_meas` gives no answer, a small tag's saddles measured again at the final `H` (`_remeas`) are asked the same
        way (#217). The values returned are always the two plane solutions, and `saddles`, `H`, `corners` are untouched."""
        return self._poses_ev(K, dist, size)[0]

    def pose_cov(self, K, dist, size):
        """`(cov, ambiguous)`: the error of `pose()`. `cov` is a 6x6 float64 covariance of `(dtheta, dt)` with the true pose
        `R = exp([dtheta]x) R_hat`, `t = t_hat + dt`: a small rotation (rad) applied from the left, in camera axes, and a
        shift in the camera frame (the unit of `size`); not the components of `rvec`. `ambiguous` is True when the residual
        does not rule out the other plane solution (`poses()[1]`, the opposite tilt) and that solution is either outside
        the 95% range of `cov` or, even inside it, more than 3 degrees away in rotation; `cov` is then only the spread
        around the returned solution. `K`, `dist`, `size` are as for `pose()`.
        When `poses()` finds no solution (`pose()` returns NaN), `cov` is a 6x6 array of NaN and `ambiguous` is False.
        Estimated on synthetic images only (see the user guide). `cov` is the one of the first plane solution of `poses()`
        (a flat-sheet estimate). Where `pose()` is the pose of a fitted cylinder, that solution is the one nearer to it,
        and `cov` is centred on that plane solution, not on `pose()`; it is not calibrated for the error of the bent sheet's
        pose.
        For a detection whose dense reading was taken although its fit is below 0.85 (it agrees with the saddle pose, #256),
        `ambiguous` is also True when the two solutions are more than `AMB_ROT_DEG` apart in rotation and the first solution of the saddle reading is nearer in rotation to `poses()[1]` than
        to the one returned: the two readings do not agree on which way the tag is tilted. When the two solutions are not
        apart (or there is one only), `ambiguous` is instead the flag of the saddle reading itself, if its two solutions are apart. `cov` is not changed."""
        from ._cov import pose_cov
        return pose_cov(self, K, dist, size, self.poses(K, dist, size))

    def _resc_det(self):
        """A `Detection` of the saddle reading (the points, `H` and measured flag of `_resc`, in the original pixels) for a detection whose dense
        reading was taken by `near` (#256); None otherwise. It has no `_resc` itself, so it is never read again."""
        s = getattr(self, "_resc", None)
        if not isinstance(s, tuple):
            return None
        mod, pts, H, measured = s
        t = Detection()
        t.id, t.corners, t.hamming, t.H, t.blur, t.score, t.iso, t.fit, t._weak, t._plane = \
            self.id, self.corners, self.hamming, H, None, self.score, self.iso, None, False, None
        t.obj_modules, t.saddles = mod, pts
        t._meas = (mod, pts) if measured else None
        return t

    def _resc_first(self, K, dist, size):
        """The rvec of the first solution of the saddle reading, for a detection whose dense reading was taken by `near` (#256); None otherwise."""
        t = self._resc_det()
        if t is None:
            return None
        sols = t._poses_ev(K, dist, size)[0]
        return sols[0][0] if sols else None

    def _pose_sols(self, K, dist, size):
        """`((rvec, tvec), poses(), bent)` with `pose()`'s own value for the first, one `poses()` call when it serves both
        (`Layout` uses it, so that the surface fit is not run twice). `bent`: `pose()` is a fitted cylinder's pose."""
        meas = getattr(self, "_meas", None)
        rem = getattr(self, "_remeas", None)
        if (meas is not None and len(meas[0]) >= _PICK_MIN_PTS) or (rem is not None and len(rem[0]) >= _PICK_MIN_PTS):
            bent = []
            sols = self._poses_ev(K, dist, size, bent)[0]
            return (bent[0] if bent else (sols[0][0], sols[0][1])), sols, bool(bent)
        return self.pose(K, dist, size), self.poses(K, dist, size), False

    def _poses_ev(self, K, dist, size, bent=None, qs=None):
        """`poses()` and whether the surface fit voted for the first solution of the result (`ev`). Private: `Tracker`
        uses it so that one surface fit per tag and frame serves both the order and the vote (#193). When `ev` is true,
        the solution the surface fit supports is `out[0]`. When the cylinder fit is used (`_bend_pose`) the solution nearer
        to the fitted surface is put first (over what `_pick` said; `ev` is still `_pick`'s) and, if `bent` is a list,
        the pose of the fitted surface `(rvec, tvec)` is appended to it. When `ev` is true and the cylinder is used, the
        vote goes to the solution the cylinder chose (`out[0]`); if its direction disagrees with `_pick`'s, it is not the solution
        `_pick` chose. `qs`: a list (`Tracker`'s memory of this ID) that gets this frame's bend-shape value when the cylinder
        passed the other tests, and whose last `_BEND_SHAPE_N` values decide by their median (see `_bend_pose`); None: this
        frame's value alone."""
        obj = np.c_[(self.obj_modules - M / 2.0) * (size / M), np.zeros(len(self.obj_modules))]
        img = self.saddles.reshape(-1, 1, 2)
        _, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, img, K, dist, flags=cv2.SOLVEPNP_IPPE)
        out = []
        for r, t in zip(rvecs, tvecs):
            r, t = cv2.solvePnPRefineLM(obj, img, K, dist, r.copy(), t.copy())
            p = cv2.projectPoints(obj, r, t, K, dist)[0].reshape(-1, 2)
            out.append((r, t, float(np.sqrt(((p - img.reshape(-1, 2)) ** 2).sum(1).mean()))))
        meas = getattr(self, "_meas", None)
        v = None
        pq = []       # the surface coefficients of `_pick`'s fit on `_meas`, the start of `_bend_pose` (one fit serves both)
        if len(out) == 2 and meas is not None and len(meas[0]) >= _PICK_MIN_PTS:
            v = self._pick(K, dist, size, out, meas, _PICK_RMS, _PICK_RATIO, _PICK_BLUR, pq)
        rem = getattr(self, "_remeas", None)
        if v is None and len(out) == 2 and rem is not None and len(rem[0]) >= _PICK_MIN_PTS:
            # second ask (#217): the saddles measured again at the final `H`, only when `_meas` gave no answer.
            # No `_meas` = the first group (looser ratio and blur); a stale `_meas` = the second (stricter)
            first = meas is None
            v = self._pick(K, dist, size, out, rem, _PICK_RMS2, _PICK_RATIO2 if first else _PICK_RATIO3,
                           _PICK_BLUR2 if first else _PICK_BLUR)
        ev = v is not None
        if len(out) == 2 and meas is not None:
            b = self._bend_pose(K, dist, size, out, meas, pq[0] if pq else None, qs)
            if b is not None:
                if bent is not None:
                    bent.append(b[1:])
                v = b[0]
        if v == 1:
            out = out[::-1]
        return out, ev

    def _pick(self, K, dist, size, sols, meas=None, rms_max=None, ratio_min=None, blur_max=None, coef=None):
        """None when the surface fit gives no clear answer (#190); else 0 / 1: the plane solution (index in `sols`) the
        better surface fit supports, and which should come first. Fits pose + z = (a x^2 + b x y + c y^2) / size
        to the measured saddles from each solution; it supports the solution nearer in rotation to the better fit, when
        that fit is under `_PICK_RMS` of a module and `_PICK_RATIO` times better than the other fit; no answer when the
        dense fit found the tag blurred by `blur_max` modules or more. `meas` = (modules, points) to fit (default `_meas`);
        the limits default to `_PICK_RMS`, `_PICK_RATIO`, `_PICK_BLUR`. `coef`: a list that gets the surface coefficients of the fit
        (not when the tag is blurred: no fit is made)."""
        mod, pts = self._meas if meas is None else meas
        rms_max = _PICK_RMS if rms_max is None else rms_max
        ratio_min = _PICK_RATIO if ratio_min is None else ratio_min
        blur_max = _PICK_BLUR if blur_max is None else blur_max
        mpx = _geom(self.H)[1]
        if self.blur is not None and self.blur[0] ** 2 + self.blur[1] ** 2 / 12.0 >= (blur_max * mpx) ** 2:
            return None         # a blurred tag: its saddles are pulled toward the middle by the blur, and a surface soaks that up
        xy = (mod - M / 2.0) * (size / M)
        pn = cv2.undistortPoints(pts.reshape(-1, 1, 2), K, dist).reshape(-1, 2) if dist is not None else \
            (pts - (K[0, 2], K[1, 2])) / (K[0, 0], K[1, 1])
        f = float(K[0, 0])
        Rs = [cv2.Rodrigues(np.asarray(r, np.float64))[0] for r, _, _ in sols]
        Rf, rms, *q = _curved_fit(xy, pn, f, size, Rs, [np.ravel(t) for _, t, _ in sols], coef=coef is not None)
        if coef is not None:
            coef.append(q[0])
        b = int(rms[1] < rms[0])
        if not rms[1 - b] >= ratio_min * rms[b] or not rms[b] < rms_max * mpx:
            return None
        near = [float(np.trace(Rs[j].T @ Rf[b])) for j in (0, 1)]       # larger trace = nearer rotation
        return int(near[1] > near[0])

    def _bend_pose(self, K, dist, size, sols, meas, pq=None, qs=None):
        """None, or `(first, rvec, tvec)`: the pose of a cylinder fitted to the measured saddles `meas`, for a sheet seen to
        be bent. `first` (0 / 1): the plane solution of `sols` nearer in rotation to it. The rotation is that of the plane
        fitted best to the surface, `tvec` is the tag centre on the surface (camera frame, unit of `size`). Used only when
        `corners` differ from the plane's (`_plane`) by a smooth displacement (not the waving-sheet read), 12 or more saddles were measured, and the cylinder fits under
        `_BEND_RMS` of a module and `_BEND_RATIO` times better than the best plane through the same points. `dist` is
        removed from the points first (None: the points are used as they are). `pq`: the surface coefficients of `_pick`'s fit on
        the same points, when it made one (else they are fitted here). None also for a result that is not finite.
        The cylinder is also dropped when a sheet whose curvature changes along the bend (k + k1 s + k2 s^2) would fit more than
        `_BEND_SHAPE` times better than it (`_bend.shape`): a gently waving sheet can look like a cylinder inside the measured
        saddles, and the plane from the cylinder's extension is then worse than the plane solutions (#245). `qs`: as in `_poses_ev`."""
        plane = getattr(self, "_plane", None)
        if plane is None or isinstance(plane, _WavePlane) or len(meas[0]) < _PICK_MIN_PTS or np.allclose(self.corners, plane):
            return None
        mod_px = float(np.linalg.norm(np.roll(plane, -1, 0) - plane, axis=1).mean()) / M
        m = np.asarray(meas[0], np.float64)
        pts = np.asarray(meas[1], np.float64)
        K = np.asarray(K, np.float64)
        if not mod_px > 0:
            return None
        try:
            with np.errstate(all="ignore"):
                pix = pts if dist is None else cv2.undistortPoints(pts.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
                Hm = cv2.findHomography(m, pix, 0)[0]
                if Hm is None:
                    return None
                plane_rms = float(np.sqrt(((cv2.perspectiveTransform(m.reshape(-1, 1, 2), Hm).reshape(-1, 2) - pix) ** 2)
                                          .sum(1).mean())) / mod_px
                rms, Rf, T, _, q = _bend.fit(m, pix, K, size, sols, _curved_fit, M, pq)
        except np.linalg.LinAlgError:
            return None
        rms = rms / mod_px
        b = int(rms[1] < rms[0])
        if not (np.isfinite(rms[b]) and np.isfinite(Rf[b]).all() and np.isfinite(T[b]).all() and np.isfinite(plane_rms)):
            return None
        if not (rms[b] < _BEND_RMS and plane_rms > _BEND_RATIO * rms[b]):
            return None
        if qs is not None:                    # `Tracker`: the median over the last frames of this ID that showed a bend
            qs.append(q)
            del qs[:-_BEND_SHAPE_N]
            q = float(np.median(qs))
        if not q <= _BEND_SHAPE:
            return None
        Rs = [cv2.Rodrigues(np.asarray(r, np.float64))[0] for r, _, _ in sols]
        near = [float(np.trace(Rs[j].T @ Rf[b])) for j in (0, 1)]
        return int(near[1] > near[0]), cv2.Rodrigues(Rf[b])[0], T[b].reshape(3, 1).copy()


_PICK_MIN_PTS = 12      # measured saddles needed for the surface fit (#190)
_PICK_RMS = 0.03        # the surface fit must be this good (RMS, in module sizes)
_PICK_RATIO = 1.1       # ... and this much better than the fit from the other plane solution
_PICK_BLUR = 0.35       # no pick when the blur (std, in module sizes) is at least this (sharp curved tags measure up to 0.24)
# second ask, on the saddles measured again at the final `H` (`_remeas`, #217); only when `_meas` gave no answer
_PICK_RMS2 = 0.07       # the fit must be this good (RMS, module sizes); the looser limit is for a tag measured once only at the end
_PICK_RATIO2 = 1.1      # ... and this much better, when there is no `_meas`
_PICK_RATIO3 = 1.3      # ... and this much better, when `_meas` is there but stale (G2)
_PICK_BLUR2 = 0.5       # blur limit when there is no `_meas` (G1)
_BEND_RMS = 0.025       # the cylinder fit of `Detection.pose` must be this good (RMS, in module sizes) ...
_BEND_RATIO = 2.0       # ... and the plane through the same points this many times worse (a sheet seen to be bent only)
_BEND_SHAPE = 1.10      # ... and a sheet whose curvature changes along the bend must not fit this many times better (#245)
_BEND_SHAPE_N = 5       # `Tracker`: the median of this many frames' values for one ID decides (a single frame's value is noisy)
_PICK_STALE = 0.15      # measure again when `_meas` is this far (RMS, module sizes) from the final `H` (G2)


def _curved_fit(xy, pn, f, size, Rs, ts, iters=3, coef=False):
    """Levenberg-Marquardt for pose + a quadratic surface z = (a x^2 + b x y + c y^2) / size (mean removed) on the tag
    plane, to the normalised image points `pn`, from each of several starts at once (`Rs`, `ts`: lists of rotation
    matrices and translations). Analytic Jacobian; the rotation is updated on the left, R <- exp(dw) R.
    Returns (rotation matrices, RMS in px) of the fits; with `coef`, also the coefficients `p` (B, 1, 3) of the surface
    (`_bend` starts from them)."""
    B, n = len(Rs), len(xy)
    q = np.c_[xy[:, 0] ** 2, xy[:, 0] * xy[:, 1], xy[:, 1] ** 2] / size
    q = q - q.mean(0)
    R = np.array(Rs, np.float64)                               # (B, 3, 3)
    t = np.array(ts, np.float64).reshape(B, 1, 3)
    p = np.zeros((B, 1, 3))
    lam = np.full((B, 1, 1), 1e-3)
    eye = np.eye(9)

    def res(R, t, p):
        z = p @ q.T                                            # (B, 1, n)
        z = z.reshape(B, n, 1)
        X = xy[None, :, 0:1] * R[:, None, :, 0] + xy[None, :, 1:2] * R[:, None, :, 1] + z * R[:, None, :, 2] + t
        u = X[:, :, :2] / X[:, :, 2:3]
        return X, u, (u - pn) * f

    X, u, e = res(R, t, p)
    c0 = (e * e).sum((1, 2))
    J = np.empty((B, n, 2, 9))
    for _ in range(iters):
        iz = (f / X[:, :, 2])
        a, b, c = (X - t)[:, :, 0], (X - t)[:, :, 1], (X - t)[:, :, 2]
        u0, u1 = u[:, :, 0], u[:, :, 1]
        J[:, :, 0, 0], J[:, :, 0, 1], J[:, :, 0, 2] = -u0 * b, c + u0 * a, -b
        J[:, :, 1, 0], J[:, :, 1, 1], J[:, :, 1, 2] = -c - u1 * b, u1 * a, a
        J[:, :, 0, 3], J[:, :, 0, 4], J[:, :, 0, 5] = 1.0, 0.0, -u0
        J[:, :, 1, 3], J[:, :, 1, 4], J[:, :, 1, 5] = 0.0, 1.0, -u1
        J[:, :, 0, 6:] = (R[:, None, 0, 2] - u0 * R[:, None, 2, 2])[:, :, None] * q[None]
        J[:, :, 1, 6:] = (R[:, None, 1, 2] - u1 * R[:, None, 2, 2])[:, :, None] * q[None]
        Jm = (J * iz[:, :, None, None]).reshape(B, 2 * n, 9)
        A = Jm.transpose(0, 2, 1) @ Jm
        g = Jm.transpose(0, 2, 1) @ e.reshape(B, 2 * n, 1)
        step = np.linalg.solve(A + lam * (A * eye + 1e-9 * eye), -g).reshape(B, 9)
        R2 = np.array([cv2.Rodrigues(step[k, :3])[0] @ R[k] for k in range(B)])
        t2, p2 = t + step[:, None, 3:6], p + step[:, None, 6:]
        X2, u2, e2 = res(R2, t2, p2)
        c2 = (e2 * e2).sum((1, 2))
        ok = c2 < c0
        small = ok & (c0 - c2 < 1e-6 * c0)
        if ok.all():
            R, t, p, X, u, e, c0, lam = R2, t2, p2, X2, u2, e2, c2, lam / 3
        else:
            m = ok[:, None, None]
            R, t, p = np.where(m, R2, R), np.where(m, t2, t), np.where(m, p2, p)
            X, u, e = np.where(m, X2, X), np.where(m, u2, u), np.where(m, e2, e)
            lam = np.where(m, lam / 3, lam * 5)
            c0 = np.where(ok, c2, c0)
        if (small | (lam[:, 0, 0] > 1e4)).all():
            break
    return (R, np.sqrt(c0 / n), p) if coef else (R, np.sqrt(c0 / n))


def _vertex_index(cnt, approx):
    """Index in the contour `cnt` (n, 2) of each vertex of a polygon made of contour points (approxPolyDP): the first
    one where the contour passes a point more than once."""
    x, y = cnt[:, 0], cnt[:, 1]
    return [int(((x == a) & (y == b)).argmax()) for a, b in approx.tolist()]


def _fit_quad(cnt, approx):
    """Refine a quad by fitting a line to the contour points of each side."""
    n = len(cnt)
    idx = _vertex_index(cnt, approx)
    twice = np.concatenate([cnt, cnt]).astype(np.float32)      # a side that runs over the end of the contour is one slice
    lines = []
    for a in range(4):
        i0, i1 = idx[a], idx[(a + 1) % 4]
        ln = (i1 - i0) % n
        if ln < 6:
            return None
        t = max(1, int(ln * 0.15))
        vx, vy, x0, y0 = cv2.fitLine(twice[i0 + t:i0 + ln - t + 1], cv2.DIST_L2, 0, 0.01, 0.01).ravel()
        lines.append((vx, vy, x0, y0))
    out = np.empty((4, 2), np.float32)
    for a in range(4):
        vx1, vy1, x1, y1 = lines[a - 1]
        vx2, vy2, x2, y2 = lines[a]
        det = vx1 * vy2 - vy1 * vx2
        if abs(det) < 1e-6:
            return None
        s = ((x2 - x1) * vy2 - (y2 - y1) * vx2) / det
        out[a] = (x1 + s * vx1, y1 + s * vy1)
    return out


SMALL_TAGS = "auto"    # default for detect(small_tags=...): "off", "auto" or "thorough"
CURVED = True         # default for detect(curved=...) and Tracker(curved=...), #214
CURVED_CROPS = 2       # of the crops one look makes for small blobs, only the first this many are read for a bent sheet (#214)
SMALL_COMPACT = 0.45
SMALL_MAX = 4          # "auto": at most this many regions get a second look per frame
SMALL_BELOW = 3.5      # a blob counts as small when a tag of that size would have modules below this (work px)
SMALL_CROSS = 10       # "auto": a small blob needs at least this many black/white changes along 2 rows + 2 columns of its box

SMALL_CROSS_HOLE = 18  # ... a hole (the outline runs the other way round) needs this many: its box edge is always dark
SMALL_MIN_SCORE2 = 0.92   # a second-look read with 2 corrected bits needs at least this pattern/image correlation (#132)


def _crossings(binary, bx, by, bw, bh):
    """Black/white changes of the binary image along the rows and columns at 1/3 and 2/3 of a bounding box."""
    t = 0
    for r in (binary[by + bh // 3, bx:bx + bw], binary[by + 2 * bh // 3, bx:bx + bw],
              binary[by:by + bh, bx + bw // 3], binary[by:by + bh, bx + 2 * bw // 3]):
        t += int(np.count_nonzero(r[1:] != r[:-1]))
    return t


def _block_values(modq):
    """Block values of the (M + 2) x (M + 2) module means `modq` (the tag with its quiet zone): the M x M modules, the
    differential value of each of the N x N blocks, white and black levels, their middle, and the numbers of frame
    modules that are dark and of quiet-zone modules that are bright."""
    mod = modq[1:-1, 1:-1]
    inner = mod[1:-1, 1:-1].reshape(N, 2, N, 2)
    diag = inner[:, 0, :, 0] + inner[:, 1, :, 1]
    anti = inner[:, 0, :, 1] + inner[:, 1, :, 0]
    v = (diag - anti) * 0.5
    white = np.maximum(diag, anti).mean() * 0.5
    black = np.minimum(diag, anti).mean() * 0.5
    mid = 0.5 * (white + black)
    # black border and white quiet zone must both be there (allow ~10 % bad modules)
    return mod, v, white, black, mid, int((mod[_RING] < mid).sum()), int((modq[_QRING] > mid).sum())


_PATTERNS = {}
_CORNERS_SQ = np.float64([[0, 0], [M, 0], [M, M], [0, M]])


def _pattern(tid, k):
    """The (M + 2) x (M + 2) pattern of tag `tid` (quiet zone white) as seen when the decoded rotation is `k`, flattened."""
    p = _PATTERNS.get((tid, k))
    if p is None:
        tm = np.ones((M + 2, M + 2), np.float32)
        tm[1:-1, 1:-1] = module_matrix(tid)
        p = _PATTERNS[tid, k] = np.rot90(tm, -k).ravel()
    return p


def _around(cnt, x, y):
    bx, by, bw, bh = cv2.boundingRect(cnt)
    return bx <= x < bx + bw and by <= y < by + bh


def _curved_read(gray, cands, out, fx, fy, min_contrast, binary, centred=False):
    """Second reading (#214) of outlines whose plane reading failed because the sheet is bent: `cands` are the
    (contour, polygon) pairs of the main loop, `out` the detections so far. Returns the new detections. `saddles`, `_meas`
    and `H` come from the fitted sheet (not from points measured one by one), `score` is the correlation of the 12 x 12
    module means with the tag's pattern, `blur`, `iso` and `fit` are None and `hamming` is 0."""
    new = []
    budget = [_curved.MAX]
    # the largest outlines first, so that the cap leaves out the small ones; the detections come in the order of `cands`
    todo = [i for i in range(len(cands)) if len(cands[i][0]) >= 56]
    if centred:       # in a crop made for a small blob only the outline around its centre is of interest
        mx, my = binary.shape[1] / 2, binary.shape[0] / 2
        todo = [i for i in todo if _around(cands[i][0], mx, my)]
    area = {i: cv2.contourArea(cands[i][0], True) for i in todo}        # signed, once
    order = sorted(todo, key=lambda i: -abs(area[i]))
    got = {}
    for i in order:
        cnt, ap = cands[i]
        n = len(cnt)
        ca = -area[i]
        if ca < .45 * (n / 4) ** 2:      # only the outer outline (not a hole) of a dark blob, not thin
            continue
        if _crossings(binary, *cv2.boundingRect(cnt)) < _curved.CROSS:
            continue
        if ca < .65 * cv2.contourArea(cv2.convexHull(cnt)):
            continue
        c = cnt.reshape(-1, 2)
        if len(ap) > 4:
            ap = _curved.quad4(ap)
        if len(ap) != 4:
            continue
        a = cv2.contourArea(ap.reshape(-1, 1, 2), True)
        if abs(a) < .5 * (M * MIN_MODULE_PX) ** 2 or not .7 < abs(a) / max(ca, 1) < 1.4 or not cv2.isContourConvex(ap.reshape(-1, 1, 2)):
            continue
        if a < 0:
            ap, c = ap[::-1], c[::-1]
        idx = _vertex_index(c, ap)
        sc = np.array([fx, fy])
        full = (c + .5) * sc - .5
        q = ((ap + .5) * sc - .5).astype(np.float32)
        if any(np.linalg.norm(q.mean(0) - d.corners.mean(0)) < .25 * np.sqrt(abs(a) * fx * fy) for d in out + new):
            continue
        H = cv2.getPerspectiveTransform(_SRC_SQ, q)
        r = _curved.read_sheet(gray, full, idx, H, budget)
        if r is None:
            continue
        modq, X = r
        mod, v, white, black, mid, n_ring, n_quiet = _block_values(modq)
        if white - black < min_contrast:
            continue
        er = np.abs(v) < ERASED_BELOW * (white - black)
        word = _to_word(v > 0)
        tid, k = _decode(word, er)
        if tid < 0 or 36 - n_ring > 4 or 44 - n_quiet > 4:
            continue
        ham = int(_POP[word ^ _ROTS[tid][k]])
        if ham > _curved.MAX_HAMMING or _is_mirror(word, tid, k, er):
            continue
        s = float(np.corrcoef(_pattern(tid, k), modq.ravel())[0, 1])
        if s < _curved.MIN_SCORE:
            continue
        Rk = np.linalg.matrix_power(_ROTM, k)
        obj = _SADDLES[tid].astype(float)
        img = _curved.project(H, X, obj @ Rk[:2, :2].T + Rk[:2, 2])
        d = Detection()
        d.id, d._weak, d.hamming, d.blur, d.iso, d.fit, d.score = tid, False, ham, None, None, None, s
        d.obj_modules, d.saddles = _SADDLES[tid], img
        d.H = _homography(obj, img)
        d._meas = (d.obj_modules, img.copy())
        d.corners = _curved.project(H, X, _CORNERS_SQ @ Rk[:2, :2].T + Rk[:2, 2])
        d._plane = cv2.perspectiveTransform(_SRC_SQ.reshape(-1, 1, 2).astype(np.float64), d.H).reshape(4, 2)
        new.append(d)
        got[id(d)] = i
    return sorted(new, key=lambda d: got[id(d)])


def _plane_corners(d):
    """The corners of `d` as the plane `H` gives them. `corners` is the measured edge when the sheet was seen to be bent
    (#214); everything that follows a tag from frame to frame or compares places keeps to the plane (`Detection._plane`;
    absent on a detection that has not been looked at, a hand-built or an old pickled one: then `corners`)."""
    p = getattr(d, "_plane", None)
    return d.corners if p is None else p


def _aside(dets, late):
    """The second readings among `dets` (they have `_plane`) go to the list `late`; the others are returned."""
    late += [d for d in dets if getattr(d, "_plane", None) is not None]
    return [d for d in dets if getattr(d, "_plane", None) is None]


def _join_late(out, late):
    """`out` and those of the second readings `late` that have no plane reading near them (the centre within a quarter
    of the side of the plane corners). A reading that the plane reading also has is never replaced."""
    add = []
    for d in late:
        p = _plane_corners(d)
        c, r = p.mean(0), 0.25 * np.sqrt(abs(cv2.contourArea(p.astype(np.float32))))
        if not any(np.linalg.norm(c - _plane_corners(o).mean(0)) < r for o in out):
            add.append(d)
    return out + _dedupe(add)


class _WavePlane(np.ndarray):
    """`_plane` of a tag whose `corners` come from the waving-sheet read (`_curved._wave`). The cylinder fit of `pose()` is
    not used on it: a waving sheet is not a cylinder, and its corners say nothing of a bend. Kept in `_shift` and `lens`."""


def _plain_H(gray, d):
    """The plain `align` of the last round of `_dense` (what it did before #246), or None. It starts where that round
    did (same `H`, module size and decimation), when `H` is still the one that round made; otherwise from `H`."""
    pre = getattr(d, "_pre", None)
    if pre is not None and pre[1] is d.H:
        H0, mpx, sd = pre[0], pre[2], pre[3]
    else:
        H0 = d.H
        mpx = _geom(H0)[1]
        sd = min(1.0, DEC_SIGMA / d.blur[0])
    m = _Model(gray, d.id, H0, mpx, sd)
    if not m.ok:
        return None
    m.L, m.theta = d.blur[1] * m.scale, d.blur[2]            # a straight blur is aligned with its line
    return m.align(d.blur[0] * m.scale)


def _curved_corners(gray, dets):
    """Measure the corners of the detections on the edge of the sheet (#214). Only a sheet seen to be bent changes
    `corners`; `H`, `saddles` and `_meas` stay, and `_plane` keeps the corners of `H`. A detection that has `_plane`
    (a second reading, or one looked at in a crop) is not measured again."""
    for d in dets:
        if getattr(d, "_plane", None) is not None:
            continue
        d._plane = d.corners
        meas = getattr(d, "_meas", None)
        if meas is not None:
            blur = max(map(abs, d.blur[:2])) if d.blur else 0.
            c = _curved.corners(gray, d.H, *meas, blur)
            if c is not None and getattr(d, "_pre", None) is not None:
                # `align_dark` put `H` where the edge, blurred into a dark surround, reads a little outside it, and a flat tag
                # then looks bent. A bend is taken only when the plain alignment's `H` sees it as well (as before #246).
                H0 = _plain_H(gray, d)
                if H0 is None or _curved.corners(gray, H0, *meas, blur) is None:
                    c = None
            if c is not None:
                if isinstance(c, _curved.WaveCorners):
                    d._plane = d._plane.view(_WavePlane)
                    c = np.asarray(c)         # `corners` stay a plain array
                d.corners = c


def _shift(d, x0, y0):
    d.H = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1.0]]) @ d.H
    d.saddles = d.saddles + (x0, y0)
    meas = getattr(d, "_meas", None)
    if meas is not None:
        d._meas = (meas[0], meas[1] + (x0, y0))
    rem = getattr(d, "_remeas", None)
    if rem is not None:
        d._remeas = (rem[0], rem[1] + (x0, y0))
    rs = getattr(d, "_resc", None)
    if isinstance(rs, tuple):       # the saddle reading of a rescued dense reading (#256): in the same pixels as `saddles`
        d._resc = (rs[0], rs[1] + (x0, y0), np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1.0]]) @ rs[2], rs[3])
    d.corners = d.corners + (x0, y0)
    plane = getattr(d, "_plane", None)
    if plane is not None:
        d._plane = plane + (x0, y0)
    pre = getattr(d, "_pre", None)
    if pre is not None:
        d._pre = (np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1.0]]) @ pre[0], d.H, pre[2], pre[3])
    return d


SAT_LEVEL = 245       # gray level from which a pixel counts as saturated (a window, a lamp, the sky)
SAT_FRAC = 0.02       # share of saturated pixels from which the second look at the unlit threshold is taken
MASK_LEVELS = (245, 160)   # the second look is taken once per level: pixels at or above it stay out of the local mean
DIM_LEVELS = (64,)         # dim look (#216): once per level, pixels at or above it stay out of the local mean
DIM_BRIGHT = 100           # ... taken when at least DIM_BRIGHT_FRAC of the sample is at this level or more
DIM_BRIGHT_FRAC = 0.02
DIM_DARK = (50, 0.5)       # ... and at least DIM_DARK[1] of it is below DIM_DARK[0]
DIM_C = 2.0                # offset of the local threshold (ADAPT_C_MIN): the tag is dim, its contrast small
DIM_K = 0.3                # contrast scale of the nested decoding (floors of the thresholds)
DIM_BLOCK_DIV = 4          # window of the local mean: a quarter of the short side of the work image
DIM_MIN_SCORE = 0.85       # a read of the dim look needs at least this pattern/image correlation (when refined) ...
DIM_MIN_CONTRAST = 10.0    # ... and this white - black difference (grey levels): a dimmer read has corners that are off


def _has_glare(img):
    """True when at least SAT_FRAC of a coarse sample of the work image is saturated."""
    sub = img[::4, ::4]
    return cv2.countNonZero(cv2.threshold(sub, SAT_LEVEL - 1, 255, cv2.THRESH_BINARY)[1]) >= SAT_FRAC * sub.size


def _adaptive_unlit(src, blk, c, level):
    """`cv2.adaptiveThreshold(MEAN_C, BINARY_INV)` whose local mean leaves the bright pixels out. A bright window
    right behind a dim tag lifts the plain mean above the whole tag, so paper and frame merge into one dark blob."""
    k = (blk, blk)
    m = cv2.compare(src, level, cv2.CMP_LT)                  # 255 where the pixel is not bright
    num = cv2.boxFilter(cv2.bitwise_and(src, m), cv2.CV_32F, k, borderType=cv2.BORDER_REPLICATE)
    den = cv2.boxFilter(m, cv2.CV_32F, k, borderType=cv2.BORDER_REPLICATE)         # 255 x the share of not-bright pixels
    # (src + c) < num / (den / 255)  <=>  (src + c) * den < 255 * num; a bright pixel is never foreground (also not in a
    # window that is bright all over, where den is 0)
    lhs = cv2.multiply(src.astype(np.float32) + np.float32(c), den)
    fg = (lhs < np.float32(255) * num) & (m > 0)
    return fg.astype(np.uint8) * 255


def _unlit_pass(gray, src, blk, adapt_c, small_img, work_size, kc, fx, fy, occluded, refine, small_tags, tilted):
    """A bright area (window, lamp) covers part of the image: look again at a binary image whose local mean leaves the
    bright pixels out (a tag in front of a window is dark next to it, but the plain mean lies above all of the tag).
    The outlines go through the normal decoding; a tag the plain look found comes out twice and `_dedupe` merges it."""
    out = []
    for level in MASK_LEVELS:
        binary = _adaptive_unlit(src, blk, adapt_c, level)
        if DESPECKLE:
            binary = cv2.bitwise_and(binary, cv2.threshold(cv2.blur(binary, (3, 3)), 255 * 2.5 / 9, 255, cv2.THRESH_BINARY)[1])
        contours = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
        out += detect(gray, work_size=work_size, small_tags="off", tilted=tilted, occluded=occluded, refine=refine,
                      _k=kc, _quads=(contours, small_img, fx, fy, binary), curved=False, _top=False)
    return out


def _dim_gate(small_img):
    """True when a coarse sample of the work image has both a large bright part (a window, DIM_BRIGHT_FRAC at DIM_BRIGHT
    or more) and a large dark part (DIM_DARK[1] below DIM_DARK[0]): a dim tag against a strong backlight."""
    sub = small_img[::4, ::4]
    if cv2.countNonZero(cv2.threshold(sub, DIM_BRIGHT - 1, 255, cv2.THRESH_BINARY)[1]) < DIM_BRIGHT_FRAC * sub.size:
        return False
    return cv2.countNonZero(cv2.threshold(sub, DIM_DARK[0] - 1, 255, cv2.THRESH_BINARY_INV)[1]) >= DIM_DARK[1] * sub.size


def _dim_contrast(gray, d):
    """White - black of a read, sampled through its homography as in `detect`."""
    patch = cv2.warpPerspective(gray, d.H @ _CAN, (_MQ * _Q, _MQ * _Q),
                                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    mod = patch.reshape(_MQ, _Q, _MQ, _Q)[:, 1:3, :, 1:3].astype(np.float32).mean((1, 3))[1:-1, 1:-1]
    inner = mod[1:-1, 1:-1].reshape(N, 2, N, 2)
    diag = inner[:, 0, :, 0] + inner[:, 1, :, 1]
    anti = inner[:, 0, :, 1] + inner[:, 1, :, 0]
    return float((np.maximum(diag, anti).mean() - np.minimum(diag, anti).mean()) * 0.5)


def _dim_pass(gray, small_img, work_size, fx, fy, occluded, refine, tilted):
    """A dim tag in front of a bright window: the look at the unlit threshold (`_unlit_pass`) with the levels and the
    offset of DIM_*, on the work image as it is (no smoothing), with a window of a quarter of its short side. Only the
    binary image is made again: reading, refining and the score use the original image."""
    blk = (min(small_img.shape) // DIM_BLOCK_DIV) | 1
    out = []
    for level in DIM_LEVELS:
        binary = _adaptive_unlit(small_img, blk, DIM_C, level)
        if DESPECKLE:
            binary = cv2.bitwise_and(binary, cv2.threshold(cv2.blur(binary, (3, 3)), 255 * 2.5 / 9, 255, cv2.THRESH_BINARY)[1])
        contours = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
        out += detect(gray, work_size=work_size, small_tags="auto", tilted=tilted, occluded=occluded, refine=refine,
                      _k=DIM_K, _quads=(contours, small_img, fx, fy, binary), curved=False, _top=False)
    # a dim read whose pattern fits the image badly or whose white and black are close has corners that are off by a pixel or more
    return [d for d in out if (d.score is None or d.score >= DIM_MIN_SCORE) and _dim_contrast(gray, d) >= DIM_MIN_CONTRAST]


def _contrast_scale(img):
    """1 unless the image is dim (p99.5 < DIM_BELOW); then min(1, (p98 - p2) / CONTRAST_REF)."""
    if CONTRAST_REF <= 0:
        return 1.0
    sub = img if min(img.shape[:2]) < 4 else cv2.resize(img, None, fx=0.25, fy=0.25,
                                                        interpolation=cv2.INTER_NEAREST)
    c = np.cumsum(cv2.calcHist([sub], [0], None, [256], [0, 256]).ravel())
    n = c[-1]
    if int(np.searchsorted(c, 0.995 * n)) >= DIM_BELOW:
        return 1.0
    rng = int(np.searchsorted(c, 0.98 * n)) - int(np.searchsorted(c, 0.02 * n))
    return min(1.0, rng / float(CONTRAST_REF))


# --- blur-aware decoding of a candidate whose frame check failed (strong straight blur). Constants fixed before measuring (#51).
_BLURDEC_MARGIN = 0.12     # best ID must beat the best other ID by this much (normalised correlation)
_BLURDEC_MIN_FIT = 0.95    # ... and the dense fit after it must correlate at least this well (d.fit)
_BLURDEC_ANGLES = 12       # blur directions, 15 degrees apart
_BLURDEC_LENGTHS = (1.5, 2.0, 2.5)    # blur lengths in modules
_BLURDEC_Q = 8             # sub-pixels per module while building the templates
_BLURDEC = {}


def _template_inputs():
    """The 128 words (32 IDs x 4 rotations) as module images with a white quiet zone around (0 = white, 1 = black, flattened
    14 x 14): returns (ids, ks, x). ks[j] = index of word j in _ROTS[ids[j]]."""
    ids, ks, x = [], [], []
    for tid in range(len(CODES)):
        m0 = module_matrix(tid)
        for r in range(4):
            m = np.rot90(m0, r)
            blk = m[1:-1, 1:-1].reshape(N, 2, N, 2).astype(np.float32)
            v = (blk[:, 0, :, 0] + blk[:, 1, :, 1]) - (blk[:, 0, :, 1] + blk[:, 1, :, 0])
            ids.append(tid)
            ks.append(list(int(w) for w in _ROTS[tid]).index(int(_to_word(v > 0))))
            x.append((np.pad(m, 1, constant_values=1).astype(np.float32) - 1.0).ravel())     # white quiet zone around: zero
    return ids, ks, np.array(x, np.float32)


def _kernel_templates(x, ker):
    """Templates of the words `x` (from _template_inputs) as they look through the blur kernel `ker` (a float32 kernel
    sampled at _BLURDEC_Q sub-pixels per module): the response of one module is computed once and applied to all words
    as a matrix product; sampled at the 12 x 12 module centres of `modq`, inner 8 x 8 only, zero mean, unit norm."""
    Q, R = _BLURDEC_Q, 4
    K = M + 2
    ii, jj = np.divmod(np.arange(K * K), K)
    di, dj = ii[:, None] - ii[None, :], jj[:, None] - jj[None, :]
    near = (np.abs(di) <= R) & (np.abs(dj) <= R)
    sz = (2 * R + 1) * Q
    imp = np.zeros((sz, sz), np.float32)
    imp[R * Q:(R + 1) * Q, R * Q:(R + 1) * Q] = 1.0
    g = cv2.filter2D(imp, -1, ker, borderType=cv2.BORDER_REPLICATE)
    resp = g.reshape(2 * R + 1, Q, 2 * R + 1, Q)[:, Q // 4:Q - Q // 4, :, Q // 4:Q - Q // 4].mean((1, 3))
    A = np.where(near, resp[np.clip(di + R, 0, 2 * R), np.clip(dj + R, 0, 2 * R)], 0.0).astype(np.float32)
    t = (x @ A.T).reshape(-1, K, K)[:, 2:-2, 2:-2].reshape(len(x), -1)
    t = t - t.mean(1, keepdims=True)
    return t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-9)


def _blurdec_tables():
    """Templates of the 128 words (32 IDs x 4 rotations) as they look under straight blur (12 directions x 3 lengths),
    sampled at the 12 x 12 module centres of `modq`, inner 8 x 8 only, zero mean, unit norm. Built on first use (not at
    import)."""
    global _BLURDEC
    if _BLURDEC:
        return _BLURDEC
    Q = _BLURDEC_Q
    ids, ks, x = _template_inputs()
    T = []
    for a in range(_BLURDEC_ANGLES):
        th = math.pi * a / _BLURDEC_ANGLES
        for L in _BLURDEC_LENGTHS:
            n = int(math.ceil(L * Q)) | 1
            ker = np.zeros((n + 2, n + 2), np.float32)
            c = (n + 1) / 2.0
            dd = np.array([math.cos(th), math.sin(th)]) * L * Q / 2
            cv2.line(ker, tuple(np.round((c - dd) * 16).astype(int)), tuple(np.round((c + dd) * 16).astype(int)), 1.0, 1, cv2.LINE_AA, 4)
            ker /= ker.sum()
            T.append(_kernel_templates(x, ker))
    # Assemble in a local dict and publish it with one assignment, so another thread never sees half-built tables.
    tb = {"T": np.array(T, np.float32), "ids": np.array(ids), "ks": ks}      # T: (36, 128, 64)
    _BLURDEC = tb
    return tb


def _blurdec(modq):
    """Decode a candidate from its sampled modules (`modq`, 12 x 12) by correlation with blurred templates.
    Returns (id, rotation) when the best ID beats the best other ID by _BLURDEC_MARGIN, else (-1, 0)."""
    tb = _blurdec_tables()
    o = modq[2:-2, 2:-2].ravel().astype(np.float32)
    o = o - o.mean()
    o /= (np.linalg.norm(o) + 1e-9)
    c = (tb["T"] @ o).max(0)                       # per word: best over blur direction and length
    j = int(c.argmax())
    tid = int(tb["ids"][j])
    if float(c[j]) - float(c[tb["ids"] != tid].max()) < _BLURDEC_MARGIN:
        return -1, 0
    return tid, tb["ks"][j]


# --- ID check against disc-shaped (aperture) defocus (#113). A disc blur has transfer-function zeros, so the checkerboard
# of equal neighbouring bits changes sign and a clean frame can decode to another ID (hamming 1-2 from the true word).
# The decoded ID must be the best of all IDs when the words are blurred by Gaussian and disc kernels (radii in modules).
_KCHECK_GAUSS = (0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.75)
_KCHECK_DISK = (0.5, 0.65, 0.8, 0.9, 1.0, 1.1, 1.25)
_KCHECK_MARGIN = 0.0       # own best correlation minus the best of any other ID
_KCHECK = {}


def _disk_kernel(r):
    """Normalised disc (pillbox) kernel of radius `r` modules at _BLURDEC_Q sub-pixels per module; the edge is averaged
    over 8x finer samples."""
    rp = r * _BLURDEC_Q
    n = int(math.ceil(rp)) + 1
    o = 8
    ax = np.arange(-n * o, n * o + 1) / o
    yy, xx = np.meshgrid(ax, ax, indexing="ij")
    k = cv2.resize((xx ** 2 + yy ** 2 <= rp * rp).astype(np.float32), (2 * n + 1, 2 * n + 1), interpolation=cv2.INTER_AREA)
    return k / k.sum()


def _kcheck_tables():
    """Templates of the 128 words under the Gaussian and disc kernels above: (14, 128, 64) and the IDs. Built on first use."""
    global _KCHECK
    if _KCHECK:
        return _KCHECK
    ids, ks, x = _template_inputs()
    kers = []
    for s in _KCHECK_GAUSS:
        if s <= 0:
            kers.append(np.ones((1, 1), np.float32))
        else:
            rad = int(math.ceil(4 * s * _BLURDEC_Q))
            g = cv2.getGaussianKernel(2 * rad + 1, s * _BLURDEC_Q, cv2.CV_32F)
            kers.append((g @ g.T).astype(np.float32))
    kers += [_disk_kernel(r) for r in _KCHECK_DISK]
    tb = {"T": np.array([_kernel_templates(x, k) for k in kers], np.float32), "ids": np.array(ids), "ks": ks}
    _KCHECK = tb
    return tb


def _kcheck_corr(modq):
    """Per word (128), the best correlation of the sampled modules (`modq`, 12 x 12) over all blur kernels above."""
    tb = _kcheck_tables()
    o = modq[2:-2, 2:-2].ravel().astype(np.float32)
    o = o - o.mean()
    o /= (np.linalg.norm(o) + 1e-9)
    return (tb["T"] @ o).max(0)


def _kernel_check(modq, tid, c=None):
    """True when ID `tid` correlates with the sampled modules (`modq`, 12 x 12) at least _KCHECK_MARGIN better than every
    other ID, over all blur kernels and rotations. `c` = _kcheck_corr(modq) when already computed."""
    if c is None:
        c = _kcheck_corr(modq)
    own = _kcheck_tables()["ids"] == tid
    return float(c[own].max()) - float(c[~own].max()) >= _KCHECK_MARGIN


# --- decoding by the same disc/Gaussian templates (#145): strong disc defocus (radius about 1 module) flips bits, so the exact
# word is wrong or fails the check above although the frame is fine. Constants fixed before measuring.
_DISKDEC_MIN_CORR = 0.75   # best word's normalised correlation at least this
_DISKDEC_MARGIN = 0.08     # ... and it beats the best other ID by this much
_DISKDEC_MIN_SCORE = 0.95  # the dense fit afterwards (d.score) must correlate at least this well


def _diskdec(modq, c=None):
    """Decode a candidate from its sampled modules (`modq`, 12 x 12) as the best of the _kcheck_tables templates.
    Returns (id, rotation), or (-1, 0) when the best correlation or its margin over the other IDs is too small.
    `c` = _kcheck_corr(modq) when already computed."""
    tb = _kcheck_tables()
    if c is None:
        c = _kcheck_corr(modq)
    j = int(c.argmax())
    tid = int(tb["ids"][j])
    if float(c[j]) < _DISKDEC_MIN_CORR or float(c[j]) - float(c[tb["ids"] != tid].max()) < _DISKDEC_MARGIN:
        return -1, 0
    return tid, tb["ks"][j]


# --- occluded frame rescue (detect(..., occluded=True)); constants were fixed before measuring
_RESCUE_MIN_N = 100       # contours shorter than this are not tried
_RESCUE_BB_MIN, _RESCUE_BB_ASP = 20, 3.0
_RESCUE_EPS, _RESCUE_EPS_MIN = 0.004, 1.5
_RESCUE_SEG_MIN = 12.0    # shortest straight run (work px) that counts as a frame edge
_RESCUE_NLINES = 6
_RESCUE_COL_ANG, _RESCUE_COL_OFF = 4.0, 2.0
_RESCUE_SUP, _RESCUE_COVER, _RESCUE_TOL = 0.35, 0.6, 1.5
_RESCUE_BAD = (9, 11)     # max bad ring modules (of 36) / quiet-zone modules (of 44)
_RESCUE_MAX_ERASED = 1
# three-sided ("U") rescue: the 4th line is guessed from three consecutive straight runs of the outline
_RESCUE_U_EPS = 1.5       # polygon tolerance (work px), fixed so that a long merged outline does not round the corners
_RESCUE_U_SIDE = (0.35, 2.5)   # side run length / base run length
_RESCUE_U_ANG = (40.0, 140.0)  # turn at both visible corners
_RESCUE_U_DMIN = 6.0      # shortest run (work px) that gives the direction of the 4th line
_RESCUE_GATE_CROSS = 16   # fewest black/white changes along the 4 lines through the outline's box (#148; 0.8 x the lowest of 440 rescued outlines)
# occluded=None (_occl_cands): which outlines without four corners are tried. All fixed from the 69 hits of the tuning
# set (seed 777) and 7870 outlines of 192 indoor photos, before the check set was looked at; not tuned afterwards.
OCCL_AUTO_SIDE = 24      # shortest side of the outline's box (work px)
OCCL_AUTO_ASP = 1.8      # longest / shortest side of the box
OCCL_AUTO_HULL = 0.45    # convex hull area / box area
OCCL_AUTO_SOLID = 0.25   # outline area / convex hull area
OCCL_AUTO_BOX = 0.2      # outline area / box area (cheaper than the hull, same idea as the two above)
OCCL_AUTO_CROSS = (21, 130)   # black/white changes along the 4 lines through the box
OCCL_AUTO_MAX = 8        # outlines tried per frame, largest box first (+2.3 ms at the 95th percentile of photos)
_RESCUE_U_MAX = 4         # base runs tried per outline (longest first); at most 3 candidates each


def _isect(l1, l2):
    vx1, vy1, x1, y1 = l1
    vx2, vy2, x2, y2 = l2
    det = vx1 * vy2 - vy1 * vx2
    if abs(det) < 1e-6:
        return None
    s = ((x2 - x1) * vy2 - (y2 - y1) * vx2) / det
    return (x1 + s * vx1, y1 + s * vy1)

_RESCUE_ORDERS = {n: np.array([[c[o] for o in od] for c in itertools.combinations(range(n), 4)
                               for od in ((0, 1, 2, 3), (0, 1, 3, 2), (0, 2, 1, 3))], np.intp) for n in range(4, _RESCUE_NLINES + 1)}


_R1, _R3 = [3, 0, 1, 2], [1, 2, 3, 0]          # roll by +1 / -1 along the 4 corners


def _rescue_orders(lines):
    """The (combination, order) line indices of _rescue_quad that can still pass its shape tests, in the original order.
    A numpy pre-test with margins wider than float error; the exact tests then run on the survivors only."""
    n = len(lines)
    IX = _RESCUE_ORDERS[n]
    A = np.array([ln[:4] for ln in lines], np.float64)                  # vx, vy, x, y
    vx, vy, px, py = A[:, 0], A[:, 1], A[:, 2], A[:, 3]
    det = vx[:, None] * vy[None] - vy[:, None] * vx[None]               # [i, j] = isect(line i, line j)
    ok = np.abs(det) >= 1e-6 * (1 - 1e-6)
    sv = np.where(ok, ((px[None] - px[:, None]) * vy[None] - (py[None] - py[:, None]) * vx[None]) / np.where(ok, det, 1.0), 0.0)
    X = px[:, None] + sv * vx[:, None]; Y = py[:, None] + sv * vy[:, None]
    P = IX; Q = IX[:, _R1]                                       # corner a = isect(line[a - 1], line[a])
    cx, cy, cok = X[Q, P], Y[Q, P], ok[Q, P]
    dx = cx[:, _R3] - cx; dy = cy[:, _R3] - cy
    sd = np.hypot(dx, dy)
    mn = sd.min(1)
    keep = cok.all(1) & (mn >= _RESCUE_SEG_MIN * (1 - 1e-6)) & (sd.max(1) <= 3.0 * mn * (1 + 1e-6))
    with np.errstate(all="ignore"):
        keep &= (np.maximum(sd[:, 0] / sd[:, 2], sd[:, 2] / sd[:, 0]) <= 2.0 * (1 + 1e-6)) & \
                (np.maximum(sd[:, 1] / sd[:, 3], sd[:, 3] / sd[:, 1]) <= 2.0 * (1 + 1e-6))
    cr = dx * dy[:, _R3] - dy * dx[:, _R3]
    keep &= (cr > -1e-6).all(1) | (cr < 1e-6).all(1)
    return IX[keep].tolist()


def _rescue_quad(cnt):
    """Rebuild a quad from the long straight runs left on a contour whose 4-corner approximation
    failed (a finger or object cut into or merged with the frame). Returns 4 points or None."""
    n = len(cnt)
    x, y, w, h = cv2.boundingRect(cnt)
    if min(w, h) < _RESCUE_BB_MIN or max(w, h) > _RESCUE_BB_ASP * min(w, h): return None
    poly = cv2.approxPolyDP(cnt, max(_RESCUE_EPS_MIN, _RESCUE_EPS * n), True).reshape(-1, 2)
    m = len(poly)
    if m < 4: return None
    pl = poly.tolist()
    segs = []
    for i in range(m):
        (x0, y0), (x1, y1) = pl[i], pl[(i + 1) % m]
        L = math.hypot(x1 - x0, y1 - y0)
        if L >= _RESCUE_SEG_MIN: segs.append((L, x0, y0, x1, y1))
    if len(segs) < 4: return None
    segs.sort(reverse=True); segs = segs[:2 * _RESCUE_NLINES]
    sa = math.sin(math.radians(_RESCUE_COL_ANG))
    groups = []                                   # [ux, uy, px, py, [(L, x0, y0, x1, y1)...]]
    for sg in segs:
        L, x0, y0, x1, y1 = sg
        ux, uy = (x1 - x0) / L, (y1 - y0) / L
        for g in groups:
            mx, my = 0.5 * (x0 + x1) - g[2], 0.5 * (y0 + y1) - g[3]
            if abs(g[0] * uy - g[1] * ux) < sa and abs(mx * g[1] - my * g[0]) < _RESCUE_COL_OFF:
                g[4].append(sg); break
        else:
            groups.append([ux, uy, x0, y0, [sg]])
    groups = groups[:_RESCUE_NLINES]
    if len(groups) < 4: return None
    lines = []
    for g in groups:                              # 直線: まとめた辺の端点のうち、いちばん離れた 2 点を通る
        ux, uy, px, py = g[:4]
        ends = [(q[1], q[2]) for q in g[4]] + [(q[3], q[4]) for q in g[4]]
        pr = [((ex - px) * ux + (ey - py) * uy, ex, ey) for ex, ey in ends]
        a, b = min(pr), max(pr)
        Lg = math.hypot(b[1] - a[1], b[2] - a[2])
        lines.append(((b[1] - a[1]) / Lg, (b[2] - a[2]) / Lg, a[1], a[2], g[4]))
    best = None
    xs = {}                                       # 直線の組 (i, j) の交点は、組み合わせをまたいで同じなので 1 度だけ求める
    for ix in _rescue_orders(lines):
        ls = [lines[o] for o in ix]
        pts = []
        for a in range(4):
            k = (ix[a - 1], ix[a])
            if k not in xs: xs[k] = _isect(ls[a - 1][:4], ls[a][:4])
            pts.append(xs[k])
        if any(q is None for q in pts): continue
        sd = [math.hypot(pts[(a + 1) % 4][0] - pts[a][0], pts[(a + 1) % 4][1] - pts[a][1]) for a in range(4)]
        if min(sd) < _RESCUE_SEG_MIN or max(sd) > 3.0 * min(sd): continue
        if max(sd[0] / sd[2], sd[2] / sd[0], sd[1] / sd[3], sd[3] / sd[1]) > 2.0: continue
        cr = [(pts[(a + 1) % 4][0] - pts[a][0]) * (pts[(a + 2) % 4][1] - pts[(a + 1) % 4][1]) -
              (pts[(a + 1) % 4][1] - pts[a][1]) * (pts[(a + 2) % 4][0] - pts[(a + 1) % 4][0]) for a in range(4)]
        if not (all(c > 0 for c in cr) or all(c < 0 for c in cr)): continue
        tot = 0.0; ok = True
        for a in range(4):                    # 辺 a の上にある支え = まとめた辺の区間と [0, sd] の重なり
            ux, uy = (pts[(a + 1) % 4][0] - pts[a][0]) / sd[a], (pts[(a + 1) % 4][1] - pts[a][1]) / sd[a]
            sp = 0.0
            for (L, x0, y0, x1, y1) in ls[a][4]:
                s0 = (x0 - pts[a][0]) * ux + (y0 - pts[a][1]) * uy; s1 = (x1 - pts[a][0]) * ux + (y1 - pts[a][1]) * uy
                sp += max(0.0, min(max(s0, s1), sd[a]) - max(min(s0, s1), 0.0))
            if sp < _RESCUE_SUP * sd[a]: ok = False; break
            tot += sp
        if not ok or tot < _RESCUE_COVER * sum(sd): continue
        if best is None or tot > best[0]: best = (tot, pts, sd)
    if best is None: return None
    _, pts, sd = best
    c = cnt.reshape(-1, 2).astype(np.float32)
    fl = []
    for a in range(4):                            # 選んだ 4 辺を、辺の近く(TOL 以内、両端 10% を除く)の輪郭点で当て直す
        p0 = np.float32(pts[a]); u = (np.float32(pts[(a + 1) % 4]) - p0) / sd[a]
        r = c - p0
        s = r @ u; dist = np.abs(r[:, 0] * u[1] - r[:, 1] * u[0])
        sel = (dist < _RESCUE_TOL) & (s > 0.1 * sd[a]) & (s < 0.9 * sd[a])
        if sel.sum() < 6: return None
        fl.append(cv2.fitLine(c[sel], cv2.DIST_L2, 0, 0.01, 0.01).ravel())
    q = [_isect(fl[a - 1], fl[a]) for a in range(4)]
    if any(v is None for v in q): return None
    q = np.array(q, np.float32)
    if not cv2.isContourConvex(q.reshape(-1, 1, 2)): return None   # refitted edges may cross
    return q


def _rescue_line(p, q):
    L = math.hypot(q[0] - p[0], q[1] - p[1])
    return ((q[0] - p[0]) / L, (q[1] - p[1]) / L, p[0], p[1]) if L > 1e-6 else None


def _rescue_quad_ok(pts):
    if any(p is None for p in pts): return False
    sd = [math.hypot(pts[(a + 1) % 4][0] - pts[a][0], pts[(a + 1) % 4][1] - pts[a][1]) for a in range(4)]
    if min(sd) < _RESCUE_SEG_MIN or max(sd) > 3.0 * min(sd): return False
    if max(sd[0] / sd[2], sd[2] / sd[0], sd[1] / sd[3], sd[3] / sd[1]) > 2.0: return False
    return bool(cv2.isContourConvex(np.float32(pts).reshape(-1, 1, 2)))


def _rescue_refit(c, pts):
    """Refit each side to the outline points near it (a side with too few points is kept)."""
    P = np.float32(pts); D = np.roll(P, -1, 0) - P; Ls = np.hypot(D[:, 0], D[:, 1]); U = D / Ls[:, None]
    r0 = c[:, 0][None] - P[:, 0:1]; r1 = c[:, 1][None] - P[:, 1:2]    # (4, n) offsets from each side's start
    s_ = r0 * U[:, 0:1] + r1 * U[:, 1:2]
    dist = np.abs(r0 * U[:, 1:2] - r1 * U[:, 0:1])
    sel_all = (dist < _RESCUE_TOL) & (s_ > 0.1 * Ls[:, None]) & (s_ < 0.9 * Ls[:, None])
    cnts = sel_all.sum(1)
    fl = []
    for a in range(4):
        if cnts[a] >= max(6, 0.25 * Ls[a]): fl.append(tuple(cv2.fitLine(c[sel_all[a]], cv2.DIST_L2, 0, 0.01, 0.01).ravel()))
        else: fl.append((U[a, 0], U[a, 1], P[a, 0], P[a, 1]))
    q = [_isect(fl[a - 1], fl[a]) for a in range(4)]
    return q if _rescue_quad_ok(q) else None


def _rescue_u_quads(cnt, pre=None):
    """Candidate quads from three consecutive straight runs (A, B, C) of the outline: two corners stay visible,
    the 4th line is the line through the far ends of A and C, the run after C, or the run before A.
    pre(pts), when given, is a cheap test of the corners before the sides are refitted (False drops the candidate)."""
    if min(cv2.boundingRect(cnt)[2:]) < _RESCUE_BB_MIN: return []
    poly = cv2.approxPolyDP(cnt, _RESCUE_U_EPS, True).reshape(-1, 2).astype(np.float64)
    m = len(poly)
    if m < 4: return []
    nx = np.arange(1, m + 1); nx[-1] = 0; pv = np.arange(-1, m - 1)                          # next / previous index (cheaper than np.roll)
    v = poly[nx] - poly; L = np.hypot(v[:, 0], v[:, 1])
    vp = v[pv]; Lp = L[pv]                                                                   # run before vertex i
    turn = vp[:, 0] * v[:, 1] - vp[:, 1] * v[:, 0]                                           # at vertex i
    cosa = -(vp * v).sum(1) / np.maximum(Lp * L, 1e-9)         # cos of the interior angle at vertex i
    lo, hi = _RESCUE_U_SIDE; a0, a1 = _RESCUE_U_ANG
    c1, c0 = math.cos(math.radians(a1)), math.cos(math.radians(a0))
    ang = (cosa > c1) & (cosa < c0)                            # turn between a0 and a1 degrees
    Lm, Ln = Lp, L[nx]                                        # runs A (before) and C (after) of each run B
    turn_n, ang_n = turn[nx], ang[nx]                         # turn / angle ok at the far end of B
    ok = ((L >= _RESCUE_SEG_MIN) & (Lm >= lo * L) & (Lm <= hi * L) & (Ln >= lo * L) & (Ln <= hi * L)
          & (turn * turn_n > 0) & ang & ang_n)
    js = np.flatnonzero(ok)
    if len(js) == 0: return []
    c = cnt.reshape(-1, 2).astype(np.float32)
    out = []
    for j in js[np.argsort(-L[js])][:_RESCUE_U_MAX].tolist():
        a, b = (j - 1) % m, (j + 1) % m                       # runs A = a, B = j, C = b
        sg = 1 if turn[j] > 0 else -1
        pa, p1, p2, pc = poly[a], poly[j], poly[b], poly[(b + 1) % m]
        lA, lB, lC = _rescue_line(pa, p1), _rescue_line(p1, p2), _rescue_line(p2, pc)
        if lA is None or lB is None or lC is None: continue
        ds = [_rescue_line(pc, pa)]
        e = (b + 1) % m                                       # run after C
        if L[e] >= _RESCUE_U_DMIN and turn[e] * sg > 0 and ang[e]: ds.append(_rescue_line(poly[e], poly[(e + 1) % m]))
        e = (a - 1) % m                                       # run before A
        if L[e] >= _RESCUE_U_DMIN and turn[a] * sg > 0 and ang[a]: ds.append(_rescue_line(poly[e], poly[a]))
        seen = []
        for lD in ds:
            if lD is None or any(abs(lD[0] * k[1] - lD[1] * k[0]) < 1e-6 and abs((lD[2] - k[2]) * k[1] - (lD[3] - k[3]) * k[0]) < 1e-6 for k in seen): continue
            seen.append(lD)
            pts = [_isect(lD, lA), _isect(lA, lB), _isect(lB, lC), _isect(lC, lD)]
            if not _rescue_quad_ok(pts) or cv2.contourArea(np.float32(pts)) < 0.5 * (M * MIN_MODULE_PX) ** 2: continue   # too small: detect() drops it anyway
            if pre is not None and not pre(pts): continue
            q = _rescue_refit(c, pts)
            if q is not None: out.append(np.float32(q))
    return out


def _rescue_gate(binary, cnt):
    """Cheap test before _rescue_pick: a frame with a tag inside has a busy pattern along the lines through its
    box; smooth blobs (hands, edges, shadows) do not. Never true for something the rescue would have accepted
    in the golden set (lowest rescued outline: 21 changes, limit 16)."""
    return _crossings(binary, *cv2.boundingRect(cnt)) >= _RESCUE_GATE_CROSS


def _occl_cands(cnts, binary):
    """occluded=None: the outlines (of those with no four corners) that may be the frame of a tag with a part hidden."""
    keep = []
    for cnt in cnts:
        w, h = cv2.boundingRect(cnt)[2:]
        if min(w, h) < OCCL_AUTO_SIDE or max(w, h) > OCCL_AUTO_ASP * min(w, h): continue
        area = -cv2.contourArea(cnt, True)            # > 0: the outer outline of a dark blob
        if area < OCCL_AUTO_BOX * w * h: continue               # (solid * hull fill of the box: cheaper than the hull)
        hull = cv2.contourArea(cv2.convexHull(cnt))
        if hull < OCCL_AUTO_HULL * w * h or area < OCCL_AUTO_SOLID * hull: continue
        if OCCL_AUTO_CROSS[0] <= _crossings(binary, *cv2.boundingRect(cnt)) <= OCCL_AUTO_CROSS[1]: keep.append((w * h, len(keep), cnt))
    return [c for _, _, c in sorted(keep, reverse=True)[:OCCL_AUTO_MAX]]


def _rescue_modules(q, gray, fx, fy):
    """Sample the 8x8 module grid (and its quiet-zone ring) under the quad q (work px)."""
    quad = q[::-1].copy() if cv2.contourArea(q.reshape(4, 1, 2), True) < 0 else q.copy()   # clockwise
    quad[:, 0] = (quad[:, 0] + 0.5) * fx - 0.5; quad[:, 1] = (quad[:, 1] + 0.5) * fy - 0.5
    H = cv2.getPerspectiveTransform(_SRC_SQ, quad)
    patch = cv2.warpPerspective(gray, H @ _CAN, (_MQ * _Q, _MQ * _Q),
                                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    modq = patch.reshape(_MQ, _Q, _MQ, _Q)[:, 1:3, :, 1:3].astype(np.float32).mean((1, 3))
    mod = modq[1:-1, 1:-1]; inner = mod[1:-1, 1:-1].reshape(N, 2, N, 2)
    diag = inner[:, 0, :, 0] + inner[:, 1, :, 1]; anti = inner[:, 0, :, 1] + inner[:, 1, :, 0]
    white = np.maximum(diag, anti).mean() * 0.5; black = np.minimum(diag, anti).mean() * 0.5
    return modq, mod, diag, anti, white, black


def _rescue_pick(cnt, gray, fx, fy, min_contrast):
    """occluded=True: the first candidate quad (the classic one, then the three-sided ones) whose sampled bits pass
    the rescue rule. Falls back to the classic quad (or None) when none does, so the caller rejects it as before.
    A three-sided candidate first gets the contrast test on its unrefitted corners (the frame tests need the refitted sides,
    and at 2-3 px per module a 1.5 px corner error flips too many ring modules)."""
    def pre(pts):
        white, black = _rescue_modules(np.float32(pts), gray, fx, fy)[4:]
        return white - black >= min_contrast
    q0 = _rescue_quad(cnt)
    cands = ([q0] if q0 is not None else []) + _rescue_u_quads(cnt, pre)
    for q in cands:
        modq, mod, diag, anti, white, black = _rescue_modules(q, gray, fx, fy)
        mid = 0.5 * (white + black)
        v = (diag - anti) * 0.5
        if white - black < min_contrast: continue
        er_m = np.abs(v) < ERASED_BELOW * (white - black)
        word = _to_word(v > 0); tid, k = _decode(word, er_m)
        if tid < 0: continue
        er = _to_word(er_m)
        if int(_POP[(word ^ _ROTS[tid][k]) & (~er & 0xFFFF)]) > 0 or int(_POP[er]) > _RESCUE_MAX_ERASED: continue
        if (36 - int((mod[_RING] < mid).sum()) <= _RESCUE_BAD[0]
                and 44 - int((modq[_QRING] > mid).sum()) <= _RESCUE_BAD[1]):
            return q
    return q0


WORK_MIN, WORK_MAX = 640, 960   # auto work size: never below WORK_MIN, divide the long side by an integer to get <= WORK_MAX


def auto_work_size(h, w):
    """Long side (px) of the work image that `detect()` uses when `work_size` is None.
    `h`, `w`: height and width of the image in px.

    The long side L is divided by the smallest integer k that brings it to WORK_MAX (960) or less, but the
    result is never below WORK_MIN (640): max(640, L / ceil(L / 960)). 1280x720 -> 640, 1920x1080 -> 960,
    3840x2160 -> 960, 2560x1440 -> 853.3. A long side of 641 to 960 stays as it is (not reduced), one of 961 to 1280
    and one below 640 give 640 (up-sampled; `detect()` stops at 2x, so a long side under 320 is only doubled).
    A whole-number factor keeps the fast area-averaging path of cv2.resize."""
    L = float(max(h, w))
    return max(float(WORK_MIN), L / math.ceil(L / WORK_MAX))


def detect(gray, work_size=None, refine=True, small_tags=None, _k=None, occluded=None, lens=None, tilted=None, strong_blur=None, backlight=None, _quads=None, far_tags=None, _fine=True, curved=None, _top=True, _exact=False):
    """Detect tags in an 8-bit grayscale image. Returns a list of Detection.

    gray: 2-D uint8 array (height, width); pixel centres are at integer coordinates.

    small_tags controls the second look at small quad-like blobs that did not decode in the
    work image (they are re-examined in a crop at 2x finer scale):
      "off"      - never; fastest, for tags that always appear large (roughly > 40 px wide
                   in the work image)
      "auto"     - at most SMALL_MAX regions per frame (default); only outer outlines of dark
                   blobs whose pattern changes black/white at least SMALL_CROSS times along
                   four lines through the box (holes: SMALL_CROSS_HOLE; plain letters are skipped)
      "thorough" - every such region; for scenes with many small tags, slower in clutter

    occluded: the frame of a tag that a finger or object cuts into is rebuilt from its long straight edges (needs
    refine=True). Such a tag is accepted only if every readable bit matches, at most one bit is unreadable, and the
    frame and score checks pass. Default None (automatic): only a frame in which nothing at all was found gets this
    look, for at most OCCL_AUTO_MAX outlines of dark blobs that have no four corners and look like a frame (_occl_cands).
    It comes after the other automatic looks, those of strong_blur, backlight, small quadrilaterals and the fine texture
    and the look through `lens` (what it reads is then looked at through `lens` too); only the look for a dim tag of
    `backlight` comes later (#216). As with
    `tilted`, nothing is automatic with tilted=True or False, with small_tags="off" or refine=False, nor in nested
    calls. A tag in a backlit frame is not looked for this way.
    What this look finds with None, True finds too (same ID, same corners; checked on synthetic images, fakes and photos;
    with `lens` the corners can differ by some hundredths of a pixel). The corners of
    a tag rebuilt from three sides are less exact than the others. A frame in which nothing is found takes about 1 ms longer
    with None (720p: 4.4 to 5.4-5.7 ms); a frame with a tag read is not slower. True: the same look in every frame, for
    every outline (about +1.9 ms per frame at 720p: 4.2 ms with a tag and 6.1 ms without one, vs 2.2 and 4.3 ms at
    False). False: never; the results and the speed are those before #215.

    With refine=True, a candidate that fails the frame check and has no exact dictionary word is also
    tried against templates of the 128 words under straight blur (strong motion blur, about 2 modules
    long or more, smears the frame but keeps the bits). It is accepted only if the best ID beats the
    best other ID by _BLURDEC_MARGIN and the dense fit correlates at least _BLURDEC_MIN_FIT. Such a
    detection can be off by more than 10 degrees in rotation more often than other detections
    (4 of 65 added detections in the synthetic test, see docs/user/limitations.md). The templates are
    built on first use.

    strong_blur, backlight, far_tags: extra looks. Default None (automatic, #212): only a frame in which nothing at all was
    found, the automatic fine-texture look of `tilted` and the look through `lens` included, gets them, one after the
    other until one finds a tag: strong blur (with refine=True), backlight, and the small quadrilaterals of the full-resolution image (the last look of
    far_tags=True below; the other two looks of far_tags are not made). A frame with a detection is unchanged. As with `tilted`,
    nothing is automatic with tilted=True or False or with small_tags="off", nor in nested calls. True: the look as described
    below, in every frame it applies to. False: never; with all three and `occluded` False the results and the speed are
    those of the plain call before #212. `backlight` also governs the look for a dim tag against a strong backlight
    (below), the very last of the looks. Cost: a frame without any tag takes about twice as long (see
    docs/user/limitations.md).

    strong_blur=True (needs refine=True): a frame in which nothing at all was found gets one more look for strong
    straight blur (about 2 modules long or more): the dark side of the binary image is thickened once (3x3), which closes the
    cuts that the blur makes in the thin side of the black frame, and each new outline with a convex hull of four
    corners and straight sides becomes a quad for the normal decoding. Such a read must correlate at least
    _BLURDEC_MIN_FIT in the dense fit and fit a straight blur (d.blur[1] > 0.5, or the first blur gate took a straight blur: d._gate_line, #248).
    Frames without any tag pay for
    it (thickening, outlines, a few candidates; about +30 to 44 % per frame, see docs/user/limitations.md);
    frames with a detection do not.

    A candidate that fails the frame check is still kept (with refine=True) when its word is exact (no
    corrected bit), at most PART_BAD[0] of the 36 black-ring modules and PART_BAD[1] of the 44 quiet-zone
    modules are bad, and the pattern/image correlation is at least PART_MIN_SCORE: part of the frame is then
    hidden by an object or too thin to see (a tag seen at a flat angle), not missing.

    lens: a `saddletag.lens.Brown(K, dist)` or `saddletag.lens.Fisheye(K)` for a strongly distorting lens
    (wide angle, fisheye). Each detection and up to lens.MAX_CANDIDATES convex, textured blobs then get a
    second look in a crop that a virtual pinhole camera, looking along the candidate's ray, sees through the
    lens; the points found there are mapped back to the original pixels (see `saddletag.lens.relook`).
    Default None: no second look, results unchanged.

    tilted="steep": everything that True does, and, after every other look, one more: a tag seen at a very flat angle (about 80 degrees from the camera axis; a square module is then
    less than about 1.6 px wide in its thin direction) is a sliver whose outline is cut by the texture around it or whose
    black frame is lost. Up to STEEP_MAX thin blobs of dense fine texture (not on a tag already read) of the
    full-resolution image each get a crop in which the thin direction is stretched to the length of the long one; it is
    read as a normal tag (without the decodings for blurred and defocused frames, which read wrong words under the
    crop's one-way blur) and, when that finds nothing, at STEEP_LEVELS of a threshold between its dark and its bright
    grey level. What it reads must be thin in the image (the long axis of the quadrilateral at least STEEP_MIN_ASPECT
    times the short axis: a small tag seen from the front is not added, far_tags=False is not broken) and correlate at
    least STEEP_MIN_SCORE0 with the pattern (STEEP_MIN_SCORE2 with corrected bits). It only adds: what True reads
    stays as it is. Not made with refine=False, small_tags="off" or in nested calls (and `Tracker` does not
    take it). With `lens` it is made in the looks through `lens` (see `saddletag.lens.relook`): the thin places of fine texture that no
    detection covers (at most `saddletag.lens.STEEP_CROPS`) get a view of their own, except where a crop of the look through `lens`
    read something, and what is read there has the same conditions and `lens.MAX_HAMMING`. What it reads is added after every other look
    and the second readings of `curved`, at the end, only where no tag is read and with no ID twice at one place; what `lens`
    reads stays as it is, in the same order. It can read a grid that is not a tag (1 of 1000 random grids, on top of the 2 that True
    reads). Cost without `lens`: a frame takes longer by a median of 5.2 ms (95%: 7.4 ms) at a 1280 px long side and 7.7 ms (11.3 ms) at
    1920 px, with or without a tag; with `lens` it is a median of 10 to 13 ms over `lens` alone with a tag in the frame and 6 ms without (95%: 12 to 18 ms,
    in the synthetic 1280x720 fisheye frames of benchmarks/eval_steep_lens.py). Any other string raises ValueError. The results and the speed of None, False and True do
    not change. Detection rates: docs/user/limitations.md.

    tilted=True: a tag seen at a very flat angle (about 70 degrees or more from the camera axis) is a thin
    sliver whose outline the first pass cannot turn into a quad. Up to TILT_MAX of the outlines that did not
    reach decoding (too short, not a convex quad, too small, quad fit failed) and that are thin (long side at
    least TILT_ASPECT times the short side), have a quad as convex hull and a textured middle get a second
    look in a crop, like the small blobs. Besides that, up to TILT_TEX_MAX places where the fine texture
    (|image - blur|) is dense get a look in a crop up-sampled 2x: this finds a tag whose black frame broke
    into pieces and so has no outline of its own (the crop fits the blob's bounding rectangle).
    Default None (automatic): only a frame in which nothing at all was found gets the fine-texture look, for
    at most TILT_AUTO_MAX places whose long side is at most TILT_AUTO_LONG work px; a frame with a detection
    is unchanged (unless far_tags=True, below); a read with 2 corrected bits needs SMALL_MIN_SCORE2 as in the small-
    tag look. False: never (the result before this automatic look); True: the full look above. Cost: a
    frame without any tag takes longer (see docs/user/limitations.md).

    far_tags=True (#195): a frame in which a tag was found also gets the automatic fine-texture look above, so a small
    tag far away is not dropped just because a big one is in view. The places where a tag was already read (its four
    corners, scaled FAR_ERASE times about its centre) are taken out of the texture map first, so that a small tag
    next to a big one does not merge into the big one's blob. It acts only with tilted=None and small_tags other than
    "off" (tilted=False never looks at texture, tilted=True already does it in every frame), and not in the nested
    calls of `lens=` and `Tracker` crops. Cost: a frame with one tag takes about 27 to 33 % longer on
    synthetic 1080p / 720p frames, with the look at small outlines below (measured in #199). Without it
    the texture is looked at only when nothing else was found.
    far_tags=True also gives the outlines of FAR_SMALL_MIN to 4 * M points (too short for the small-blob look above, which
    starts at 4 * M) a second look, up-sampled 2x, for at most FAR_SMALL_MAX places per frame of their own (they do not use
    up SMALL_MAX): the same kind of blobs (outer outline of a dark blob, compact, convex, textured middle) that
    change black/white at least FAR_SMALL_CROSS times along four lines through the box, the most changes first. It runs
    in a frame with a detection or without, after every other look (whose reads stay as they are), when tilted=None,
    small_tags is not "off", the call is not nested and the work image is less than twice the frame's size. A read with 2
    corrected bits needs SMALL_MIN_SCORE2.
    far_tags=True finally looks for small quadrilaterals in the full-resolution image (#201), when the work image is a
    reduced copy (the frame's long side is more than 1x and at most 2x the work size: the default of 720p and 1080p
    frames; a frame of more than 2x gets no such look, the cost grows with the pixel count). The frame is smoothed a little
    (FAR_FINE_SIGMA) and thresholded with a small window (FAR_FINE_WIN, offset FAR_FINE_C), dots of noise are dropped
    (FAR_FINE_DOTS), and the outer outline of each dark blob of FAR_FINE_PTS points whose polygon (tolerance FAR_FINE_EPS of
    its length) has four corners and is convex gets a score from a 12 x 12 module sampling: the quiet zone brighter than the
    black frame by at least FAR_FINE_MIN[0] grey levels, a pattern inside with a standard deviation of at least
    FAR_FINE_MIN[1], and at least FAR_FINE_MIN[2] of the quiet zone brighter than the frame. The best FAR_FINE_MAX places
    (outside every tag read so far) get a look up-sampled 2x, like the look at small outlines; a read with 1 or 2 corrected
    bits needs SMALL_MIN_SCORE2. It is added last, after every other look and after the look through `lens=`: what was read
    before stays as it is, in the same order, with the same corners; a read of the same ID within 4 px of one that is
    already there is dropped. With `lens=` the reads of this look are only added at the end: they do not get the look
    through the lens. Same conditions as the look at small outlines (tilted=None, small_tags not "off", not nested). Its
    outlines are traced in a second thread (with up to FAR_FINE_STRIPS - 1 more for the binary image) while the rest
    of `detect` runs (#204; FAR_FINE_THREAD = False: no thread,
    the same result). Time of a frame with one tag (synthetic, Apple M3): 3.6 ms (720p) and 5.7 ms (1080p), without the
    thread 5.7 and 9.5 ms; on indoor photographs (long side 1280) the look added a median of 4.2 ms,
    at most 25 ms (a frame with a lot of texture), without the thread 8.0 and 37 ms, all before the binary image was made
    in strips (#212). `Tracker` runs it in only one full-frame detection
    out of 4 while nothing is tracked.

    backlight=True: a bright window or lamp behind a dim tag (a paper tag against a window) lifts the local mean of
    the binarisation above the whole tag, so paper and frame merge into one blob and no quad comes out. A frame in
    which at least SAT_FRAC of the (sampled) work image is saturated (SAT_LEVEL or more) then gets a second look: the
    binary image is made again with the bright pixels left out of the local mean (once for each of MASK_LEVELS), and
    its outlines go through the normal decoding; a tag found twice is merged. Frames without that much saturation get
    only the dim look below. Cost: a frame with a bright area takes longer (median 4.4 to 11.2 ms on indoor photographs; about
    18 % of them, see docs/user/limitations.md). `lens=` re-looks and `Tracker` crops do not use it.

    A frame that is mostly dark with a large bright part (a dim tag against a strong backlight: at least DIM_BRIGHT_FRAC of
    the sample at DIM_BRIGHT or more and at least DIM_DARK[1] of it below DIM_DARK[0], #216) gets one more look, the last
    one: the same second look, once at the level DIM_LEVELS, with the offset DIM_C and a window of a quarter of the short side
    of the work image, on the work image without smoothing. Only the binary image is made again; reading, refining and the
    score use the original image. A read of this look is kept only with a score of at least DIM_MIN_SCORE and a white - black
    difference of at least DIM_MIN_CONTRAST: a tag that dim (about EV-8 behind a window) is not read, because its corners are
    off by more than a pixel. With the default (automatic) the look is made only when nothing at all was found, after the
    other looks (a second reading of a bent sheet, see `curved`, does not count: a read of the look at its
    place replaces it); True: in every frame it applies to, also one with a detection. False: never. This look always uses
    `small_tags="auto"`, whatever is passed. Its reads are only added: with `lens=` they are not looked at again through the
    lens. `Tracker` crops do not use it.

    curved (#214): a tag on a sheet of paper that is not flat. Default None: `CURVED` (True). With refine=True,
    (1) an outline that the plane reading could not decode (4 to 8 corners, the pattern of a tag along its box) is read
    again on a sheet whose bend is fitted to its outline and to the 16 block centres; an exact dictionary word (hamming 0)
    and a correlation of at least `_curved.MIN_SCORE` with the tag's pattern are needed. Such a detection has `saddles` and
    `_meas` from the fitted sheet (not from points measured one by one), `H` the least-squares plane through them,
    `score` the correlation of its 12 x 12 module means with the pattern, `blur`, `iso` and `fit` None, `hamming` 0.
    (2) The corners of every detection are measured on the edge of the sheet when the sheet is seen to be bent (the
    measured saddles or the edge leave the plane): `corners` is then the measured edge position and no longer equals
    `cv2.perspectiveTransform` of the square by `H` (that is kept in `_plane`); `H`, `saddles`, `_meas` and `pose()` are
    not changed by it. The `corners` of a flat sheet stay as before, except for a small tag whose sides run along the
    pixel rows: they can move by some tenths of a pixel, toward the true ones (0.36 px at most on synthetic images).
    False: neither (the output of before #214, bit for bit). Nothing is done with refine=False (the saddles are not measured then). Cost: see docs/user/limitations.md.

    work_size: long side (px) of the work image. Default None: `auto_work_size(h, w)`.
    """
    steep = isinstance(tilted, str)          # "steep": True, and the stretched look last (#231)
    if steep and tilted != "steep":
        raise ValueError('tilted must be None, False, True or "steep"')
    if steep:
        tilted = True
    curved = (CURVED if curved is None else bool(curved)) and refine     # nothing is measured with refine=False (#214)
    small_tags = SMALL_TAGS if small_tags is None else small_tags
    if small_tags not in ("off", "auto", "thorough"):
        raise ValueError('small_tags must be "off", "auto" or "thorough"')
    if lens is not None:
        from .lens import check
        check(lens)
    h, w = gray.shape
    if work_size is None:
        work_size = auto_work_size(h, w)
    f = max(0.5, max(h, w) / float(work_size))     # work_size > image size up-samples (up to 2x): tiny tags
    # the look at small quadrilaterals of the full-resolution frame (#201): its outlines are traced while the rest runs (#204)
    fine = (far_tags and _fine and small_tags != "off" and _k is None and tilted is None and _quads is None
            and 1.0 + 1e-3 < f <= 2.0 + 1e-3)
    outlines = _fine_start(gray) if fine else None
    # strong_blur, backlight, far_tags = None: looks for a frame in which nothing was found (#212)
    auto = _fine and small_tags != "off" and _k is None and tilted is None and _quads is None
    if _quads is not None:
        small, fx, fy = _quads[1:4]       # strong-motion second look: the work image of the first look
    elif abs(f - 1.0) > 1e-3:
        k = round(f)
        if f > 1 and abs(f - k) < 1e-6:
            # whole-number factor: pass the scale, not the size, so cv2.resize keeps its fast integer
            # area path even when a side does not divide (2560x1440 / 3 -> 853x480: 1.2 ms, not 18 ms)
            # and averages exact k x k boxes (a leftover column or row is dropped): map back by k itself
            small = cv2.resize(gray, None, fx=1.0 / k, fy=1.0 / k, interpolation=cv2.INTER_AREA)
            fx = fy = float(k)
        else:
            small = cv2.resize(gray, (int(round(w / f)), int(round(h / f))),
                               interpolation=cv2.INTER_AREA if f > 1 else cv2.INTER_CUBIC)
            fx, fy = w / small.shape[1], h / small.shape[0]
    else:
        small, fx, fy = gray, 1.0, 1.0
    blk = max(15, (min(small.shape) // 12) | 1)
    kc = _contrast_scale(small) if _k is None else _k
    if kc < 1.0:      # low-contrast image: smaller offset and floors, on a lightly smoothed copy
        adapt_c, min_contrast, min_std = max(ADAPT_C * kc, ADAPT_C_MIN), max(MIN_CONTRAST * kc, MIN_CONTRAST_MIN), 14 * kc
        src = cv2.blur(small, (3, 3))
    else:
        adapt_c, min_contrast, min_std, src = ADAPT_C, MIN_CONTRAST, 14, small
    binary = _quads[4] if _quads is not None else cv2.adaptiveThreshold(src, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, blk, adapt_c)
    if DESPECKLE and _quads is None:
        if DESPECKLE == 'median':
            binary = cv2.medianBlur(binary, 3)
        else:   # drop pixels with fewer than 2 set neighbours (noise specks): cheaper contour tracing
            binary = cv2.bitwise_and(binary, cv2.threshold(cv2.blur(binary, (3, 3)), 255 * 2.5 / 9, 255, cv2.THRESH_BINARY)[1])
    contours = _quads[0] if _quads is not None else cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
    small_img = small

    out = []
    small = []                                   # (compactness, bounding box) of undecoded small blobs
    tilt = []                                    # (hull area, bounding box) of thin blobs (tilted=True)
    second = small_tags != "off" and f > 0.5
    hidden = [] if auto and occluded is None and refine else None      # outlines with no four corners (occluded=None)
    strict = small_tags == "auto"                # "auto": a busy pattern is required (holes need more changes)
    lo, hi = 4 * M, 4 * M * SMALL_BELOW
    curve = []
    for cnt in contours:
        n = len(cnt)
        is_small = False
        if second and lo <= n < hi:
            # small blob with a compact, convex outline and a textured interior (a solid patch is not a tag)
            area = cv2.contourArea(cnt, True)    # signed: negative for the outer outline of a dark blob, positive for a hole
            need = SMALL_CROSS if area < 0 else SMALL_CROSS_HOLE
            area = abs(area)
            comp = area / (n / 4.0) ** 2
            if comp > SMALL_COMPACT:
                bx, by, bw, bh = cv2.boundingRect(cnt)
                if area > 0.85 * cv2.contourArea(cv2.convexHull(cnt)):
                    inner = small_img[by + bh // 4:by + bh - bh // 4, bx + bw // 4:bx + bw - bw // 4]
                    if (inner.size and cv2.meanStdDev(inner)[1][0, 0] > min_std
                            and (not strict or _crossings(binary, bx, by, bw, bh) >= need)):
                        small.append((comp, (bx, by, bw, bh)))
                        is_small = True
        if n < 4 * M * MIN_MODULE_PX:
            if tilted and n >= 4 * M and not is_small:
                _tilt_candidate(cnt, small_img, min_std, tilt)
            continue
        approx = cv2.approxPolyDP(cnt, 0.03 * len(cnt), True)
        if refine and curved and 4 <= len(approx) <= 8:
            curve.append((cnt, approx.reshape(-1, 2)))
        resc = None
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            resc = (_rescue_pick(cnt, gray, fx, fy, min_contrast)
                    if (occluded and refine and n >= _RESCUE_MIN_N and _rescue_gate(binary, cnt)) else None)
            if resc is None:
                if hidden is not None and n >= _RESCUE_MIN_N:
                    hidden.append(cnt)
                if tilted and n >= 4 * M and not is_small:
                    _tilt_candidate(cnt, small_img, min_std, tilt)
                continue
        area = cv2.contourArea(approx if resc is None else resc.reshape(4, 1, 2), True)
        if abs(area) < 0.5 * (M * MIN_MODULE_PX) ** 2:
            if tilted and n >= 4 * M and not is_small:
                _tilt_candidate(cnt, small_img, min_std, tilt)
            continue
        if resc is None:
            approx = approx.reshape(4, 2)
            cnt = cnt.reshape(-1, 2)
            if area < 0:                       # make the order clockwise on screen (y down)
                approx = approx[::-1]
                cnt = cnt[::-1]
            quad = _fit_quad(cnt, approx)
            if quad is not None and not cv2.isContourConvex(quad.reshape(-1, 1, 2)):
                quad = None                    # refitted edges crossed (a thin line next to the tag)
        else:
            quad = resc[::-1].copy() if area < 0 else resc
        if quad is None:
            if tilted and n >= 4 * M and not is_small:
                _tilt_candidate(cnt, small_img, min_std, tilt)
            continue
        # work-image -> full-resolution pixel coordinates
        quad[:, 0] = (quad[:, 0] + 0.5) * fx - 0.5
        quad[:, 1] = (quad[:, 1] + 0.5) * fy - 0.5
        H = cv2.getPerspectiveTransform(_SRC_SQ, quad)          # modules -> image
        # --- sample M x M modules and decode differentially
        patch = cv2.warpPerspective(gray, H @ _CAN, (_MQ * _Q, _MQ * _Q),
                                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        modq = patch.reshape(_MQ, _Q, _MQ, _Q)[:, 1:3, :, 1:3].astype(np.float32).mean((1, 3))
        mod, v, white, black, mid, n_ring, n_quiet = _block_values(modq)
        if white - black < min_contrast:
            continue
        weak = n_ring < 32 or n_quiet < 40
        if weak and not refine:
            continue
        word = _to_word(v > 0)
        tid, k = _decode(word, np.abs(v) < ERASED_BELOW * (white - black))
        blurdec = False
        if weak and resc is None and not _exact and (tid < 0 or int(_POP[word ^ _ROTS[tid][k]]) > 0):
            # frame check failed and no exact word: under strong straight blur the bits are still there, so try
            # templates of the blurred words; the dense fit below must then agree (d.fit)
            t2, k2 = _blurdec(modq)
            if t2 >= 0:
                tid, k, blurdec = t2, k2, True
        diskdec = False
        kok = None
        if resc is None and not blurdec and not weak and refine:
            kcorr = _kcheck_corr(modq)
            kok = tid >= 0 and _kernel_check(modq, tid, kcorr)
            if not kok and not _exact:
                t2, k2 = _diskdec(modq, kcorr)
                if t2 >= 0:
                    tid, k, diskdec = t2, k2, True
        if tid < 0:
            continue
        if resc is not None:
            # rescued outline: every readable bit must match, at most one unreadable, frame checked below
            er = _to_word(np.abs(v) < ERASED_BELOW * (white - black))
            if int(_POP[(word ^ _ROTS[tid][k]) & (~er & 0xFFFF)]) > 0 or int(_POP[er]) > _RESCUE_MAX_ERASED:
                continue
            bad_ring = 36 - int((mod[_RING] < mid).sum())
            bad_quiet = 44 - int((modq[_QRING] > mid).sum())
        elif weak and not blurdec and int(_POP[word ^ _ROTS[tid][k]]) > 0:
            continue        # a failed frame check never gets corrected bits
        if kok is None and not blurdec:
            kok = _kernel_check(modq, tid)
        if not blurdec and not diskdec and not kok:
            continue        # the sampled modules fit another ID better under some blur (disc defocus flips bits)
        if not blurdec and not diskdec and _is_mirror(word, tid, k, np.abs(v) < ERASED_BELOW * (white - black)):
            continue        # a tag seen in a mirror or through its back, not this ID
        for _ in range(k):
            H = H @ _ROTM
        d = Detection()
        d.id = tid
        d._weak = bool(weak) and resc is None    # frame check failed (kept for a strong straight blur or by the PART_* rule)
        d.hamming = 0 if blurdec or diskdec else int(_POP[word ^ _ROTS[tid][k]])
        d.obj_modules = _SADDLES[tid]
        d.H = H
        d.blur = None
        d.score = None
        d.iso = None
        d.fit = None
        d._meas = None
        d._plane = None
        if refine:
            _refine(gray, d)
            # 16 bits alone are a weak check: also require the whole pattern to correlate with the image
            if d.score is not None and d.score < MIN_SCORE[min(d.hamming, 1)]:
                continue
            if diskdec and (d.score is None or d.score < _DISKDEC_MIN_SCORE):
                continue
            if resc is not None:
                if bad_ring > _RESCUE_BAD[0] or bad_quiet > _RESCUE_BAD[1] or d.score is None or d.score < MIN_SCORE[1]:
                    continue
            elif (weak and not blurdec and n_ring >= 36 - PART_BAD[0] and n_quiet >= 44 - PART_BAD[1]
                  and d.score is not None and d.score >= PART_MIN_SCORE):
                pass        # part of the frame is hidden or too thin to see: an exact word that fits the image very well
            elif weak and d.fit is not None and getattr(d, "_gate_line", False) and (not blurdec or d.fit >= _BLURDEC_MIN_FIT):
                pass        # frame check failed, and a straight blur explained it at the first pose (re-judged isotropic since, #248)
            elif weak and (d.fit is None or d.blur is None or d.blur[1] <= 0.5):
                continue    # frame check failed: only a strong linear blur (dense fit with a line) explains it
            elif blurdec and d.fit < _BLURDEC_MIN_FIT:
                continue
        else:
            d.saddles = cv2.perspectiveTransform(d.obj_modules.reshape(-1, 1, 2), H).reshape(-1, 2)
        d.corners = cv2.perspectiveTransform(_SRC_SQ.reshape(-1, 1, 2).astype(np.float64), d.H).reshape(4, 2)
        out.append(d)
    # The second readings only add to what the plane reading finds: they are kept apart (`late`) and joined at the end,
    # so that everything the plane reading does goes on with the same input and in the same order as with curved=False.
    late = _curved_read(gray, curve, out, fx, fy, min_contrast, binary, centred=_top is False and _quads is None) if curve else []
    if small:
        out += _aside(_second_pass(gray, small, out, fx, fy, f, SMALL_MAX if small_tags == "auto" else 10 ** 9, kc,
                                   min2=SMALL_MIN_SCORE2, curved=curved, read=late), late)
    if tilt:
        out += _second_pass(gray, tilt, out, fx, fy, f, TILT_MAX, kc)
    if auto and far_tags is None and not out and 1.0 + 1e-3 < f <= 2.0 + 1e-3:
        outlines = _fine_start(gray)       # used only when the two looks below find nothing either
    if tilted and _quads is None:       # (the second look at the unlit threshold has the same texture)
        out += _second_pass(gray, _tilt_texture(small_img), out, fx, fy, f, TILT_TEX_MAX, kc, grow=1.1, up=TILT_TEX_UP,
                             rect=True)
    elif tilted is None and (far_tags or not out) and _k is None and small_tags != "off":
        tex = (_tilt_texture(small_img, TILT_AUTO_LONG, out, fx, fy) if far_tags
               else _tilt_texture(small_img, TILT_AUTO_LONG))
        out += _second_pass(gray, tex, out, fx, fy, f, TILT_AUTO_MAX, kc,
                             grow=1.1, up=2.0, rect=True, min2=SMALL_MIN_SCORE2)

    def auto_looks(out, blur, glare):
        if blur and refine and not out:
            out = _strong_motion(gray, binary, small_img, work_size, kc, min_std, fx, fy)
        if glare and (backlight or not out) and _has_glare(small_img):
            out += _unlit_pass(gray, src, blk, adapt_c, small_img, work_size, kc, fx, fy, occluded, refine,
                               small_tags, tilted)
        return out

    if _quads is None and _k is None:
        now = auto and lens is None       # with a lens the automatic looks wait: a tag may be read through it
        out = auto_looks(out, strong_blur or now and strong_blur is None, backlight or now and backlight is None)
    if far_tags and second and _k is None and tilted is None and _quads is None:
        far_small = _far_small(contours, binary, small_img, min_std)
        if far_small:
            out += _second_pass(gray, far_small, out, fx, fy, f, FAR_SMALL_MAX, kc, up=2.0, min2=SMALL_MIN_SCORE2)
    steep_found = None
    if lens is not None:
        # The plane readings alone decide what is looked at through the lens and what is looked at again; the second
        # readings `late` are looked at as candidates of their own after those, and what comes out of the crops is added
        # to `late` (`relook` does it): nothing here depends on them, as with curved=False.
        from .lens import relook
        kw = dict(work_size=work_size, refine=refine, small_tags=small_tags, occluded=bool(occluded), strong_blur=bool(strong_blur), curved=curved)
        steep_found = [] if steep and _top is True and _k is None and _quads is None and refine and small_tags != "off" else None
        out = relook(gray, _dedupe(out), lens, late=late, steep=steep_found, **kw)
        if auto and not out:
            out = auto_looks(out, strong_blur is None, backlight is None)
            if out:
                late2 = []          # the second readings already looked at stay as they are; what this look adds is joined
                out = relook(gray, _dedupe(out), lens, late=late2, **kw)
                late += late2
    if outlines is not None:
        need = fine or not out
        found = outlines(need)       # waits also when they are not needed: no thread goes on after the return
        if need:
            out += _aside(_fine_look(gray, out, found, curved, late), late)       # after the look through `lens`: its reads are not re-looked, only added
    if hidden and not out:                  # occluded=None: the look when every other one found nothing (#215); `late` does not count (#214)
        c = _occl_cands(hidden, binary)
        if c:
            out = detect(gray, work_size=work_size, small_tags="off", tilted=False, occluded=True, _k=kc,
                         _quads=(c, small_img, fx, fy, binary), curved=False, _top=False)
            if out and lens is not None:
                late2 = []
                out = relook(gray, _dedupe(out), lens, late=late2, **kw)
                late += late2
    if (_quads is None and _k is None and (backlight or auto and backlight is None and not out)
            and _dim_gate(small_img)):
        # dim tag against a strong backlight (#216): the last look, after every other one; `late` does not count (#214)
        out += _dim_pass(gray, small_img, work_size, fx, fy, bool(occluded), refine, tilted)
    out = _join_late(_dedupe(out), late)
    if steep_found:
        # tilted="steep" through a lens (#231): what the stretched look read in the views is only added, after every other look and
        # the second readings, so that what `lens=` with True reads is the same list in the same order
        from .lens import _add_steep
        out += _add_steep(out, steep_found)
    if steep and _top is True and _k is None and _quads is None and refine and small_tags != "off" and lens is None:
        # tilted="steep" (#231): the last look, after the second readings `late` are in; every read above stays as it is
        from . import _stretch
        quads = [_plane_corners(d) for d in out]
        new = _stretch.look(gray, detect, kc, quads, STEEP_MAX, STEEP_LEVELS, STEEP_MIN_SCORE0,
                            STEEP_MIN_SCORE2, STEEP_MIN_ASPECT)
        out += [d for d in _dedupe(new) if not _stretch.on_tag(d.corners.mean(0), quads, 4)]
    if _top and refine and curved and lens is None:
        _curved_corners(gray, out)     # (_top=False in a crop around one blob, None in a Tracker crop) a call inside another one (crop, look) leaves it to the call that made it
    return out


BLUR_MIN_LEN, BLUR_MAX_LEN = 100, 2000   # strong motion blur: outline length (work px) range of a candidate
BLUR_ASPECT = 3.0      # ... bounding box long side at most this many times the short side
BLUR_FILL = 0.35       # ... outline area / bounding box area at least this
BLUR_SOLID = 0.75      # ... outline area / convex hull area at least this
BLUR_TOL = 1.5         # ... a point is on an edge line when within this many px of it


def _blur_quad(cnt, img, min_std):
    """Quad (work-image coordinates, float32 (4, 2)) from a thickened outline whose frame was cut by strong
    straight blur: convex hull with four corners and a straight line along each side, or None.
    Cheap necessary conditions first; the thickening is taken back (1 px per side) at the end."""
    n = len(cnt)
    if n < BLUR_MIN_LEN or n > BLUR_MAX_LEN:
        return None
    bx, by, bw, bh = cv2.boundingRect(cnt)
    if max(bw, bh) > BLUR_ASPECT * min(bw, bh):
        return None
    ca = abs(cv2.contourArea(cnt))
    if ca < BLUR_FILL * bw * bh:
        return None
    inner = img[by + bh // 4:by + bh - bh // 4, bx + bw // 4:bx + bw - bw // 4]
    if not inner.size or cv2.meanStdDev(inner)[1][0, 0] <= min_std:
        return None
    hull = cv2.convexHull(cnt)
    ha = cv2.contourArea(hull)
    if ha < 1e-6 or ca < BLUR_SOLID * ha:
        return None
    ap = cv2.approxPolyDP(hull, 0.03 * cv2.arcLength(hull, True), True)
    if len(ap) != 4:
        return None
    ap = ap.reshape(4, 2).astype(np.float32)
    pts = cnt.reshape(-1, 2).astype(np.float32)
    lines = []
    for a in range(4):
        p0, p1 = ap[a], ap[(a + 1) % 4]
        dv = p1 - p0
        ln = float(np.hypot(dv[0], dv[1]))
        if ln < 6:
            return None
        u = dv / ln
        rel = pts - p0
        s = rel @ u
        dist = np.abs(rel[:, 0] * u[1] - rel[:, 1] * u[0])
        sel = (s > 0.15 * ln) & (s < 0.85 * ln) & (dist < BLUR_TOL)
        if sel.sum() < 6:
            return None
        lines.append(cv2.fitLine(pts[sel], cv2.DIST_L2, 0, 0.01, 0.01).ravel())
    q = np.empty((4, 2), np.float32)
    for a in range(4):
        p = _isect(lines[a - 1], lines[a])
        if p is None:
            return None
        q[a] = p
    if not cv2.isContourConvex(q.reshape(-1, 1, 2)):
        return None
    ctr = q.mean(0)
    lines = []
    for a in range(4):
        p0, p1 = q[a], q[(a + 1) % 4]
        dv = p1 - p0
        u = dv / np.hypot(dv[0], dv[1])
        nrm = np.array([u[1], -u[0]], np.float32)
        if (p0 - ctr) @ nrm < 0:
            nrm = -nrm
        lines.append((u[0], u[1], p0[0] - nrm[0], p0[1] - nrm[1]))
    out = np.empty((4, 2), np.float32)
    for a in range(4):
        p = _isect(lines[a - 1], lines[a])
        if p is None:
            return None
        out[a] = p
    return out


def _quad_outline(q):
    """Outline of quad q (4, 2), traced in 1 px steps, as findContours returns it ((n, 1, 2) int32)."""
    p1 = np.roll(q, -1, axis=0)
    m = np.maximum(2, np.hypot(*(p1 - q).T).astype(np.int32))
    t = np.concatenate([np.arange(k) / k for k in m])
    a = np.repeat(np.arange(4), m)
    pts = q[a] + (p1 - q)[a] * t[:, None]
    return np.round(pts).astype(np.int32).reshape(-1, 1, 2)


def _strong_motion(gray, binary, small_img, work_size, kc, min_std, fx, fy):
    """Nothing was found: a strong straight blur cuts the thin side of the black frame, so the outline is no
    quad. Thicken the dark side of the binary image once (3x3), take the outlines again and turn each into a
    quad by its convex hull (_blur_quad); those go through the normal decoding. Such a read must also fit a
    straight blur densely (d.fit >= _BLURDEC_MIN_FIT, and d.blur[1] > 0.5 or the first blur gate took a straight blur,
    d._gate_line), by whichever way it was decoded."""
    cs = cv2.findContours(cv2.dilate(binary, np.ones((3, 3), np.uint8)), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
    quads = [_quad_outline(q) for q in (_blur_quad(c, small_img, min_std) for c in cs if BLUR_MIN_LEN <= len(c) <= BLUR_MAX_LEN) if q is not None]
    if not quads:
        return []
    return [d for d in detect(gray, work_size=work_size, small_tags="off", tilted=False, _k=kc, _quads=(quads, small_img, fx, fy, binary),
                      curved=False, _top=False)
            if d.fit is not None and d.fit >= _BLURDEC_MIN_FIT and d.blur is not None and (d.blur[1] > 0.5 or getattr(d, "_gate_line", False))]


PART_BAD = (10, 11)    # frame check failed: still accepted with at most this many bad ring (of 36) / quiet-zone (of 44) modules
PART_MIN_SCORE = 0.90  # ... an exact word and at least this pattern/image correlation
STEEP_MAX = 4          # tilted="steep": at most this many thin blobs of fine texture get a stretched look per frame (#231)
STEEP_LEVELS = (0.65,)  # ... and, when the crop reads nothing, this many thresholds (fractions between its dark and bright level)
STEEP_MIN_SCORE0 = 0.84  # ... an exact read needs at least this pattern/image correlation (a random grid that hits a word reads below it)
STEEP_MIN_SCORE2 = 0.92  # ... a read with corrected bits needs at least this pattern/image correlation
STEEP_MIN_ASPECT = 2.0   # ... and a read must be thin in the image: long / short axis of its quadrilateral at least this (a tilt of about 60 degrees)
TILT_MAX = 4           # tilted=True: at most this many thin blobs get a second look per frame
TILT_ASPECT = 1.8      # ... whose long side is at least this many times the short side
TILT_SHORT = (4, M * SMALL_BELOW)   # ... and whose short side (work px) lies in this range
TILT_TEX_MAX = 4       # tilted=True: at most this many fine-texture blobs get a 2x look per frame
TILT_TEX_T = 9         # ... where the smoothed fine-texture strength (grey levels) exceeds this
TILT_TEX_UP = 1.75     # ... and are re-read with this much up-sampling (#146)
TILT_TEX_DIM = (6, 140)  # ... and whose bounding box short side is at least / long side at most this (work px)
TILT_AUTO_MAX = 2      # tilted=None: a frame with no detection gets the texture look for at most this many places
TILT_AUTO_LONG = 80    # ... whose bounding box long side is at most this (work px)
FAR_ERASE = 1.3        # far_tags=True: a tag that was read is erased from the texture map, corners scaled this much (#195)
FAR_SMALL_MIN = 20     # far_tags=True: the second look at small outlines also takes outlines of at least this many points (#199)
FAR_SMALL_MAX = 2      # ... for at most this many places per frame (a quota of its own: SMALL_MAX is not used up)
FAR_SMALL_CROSS = 6    # ... whose pattern changes black/white at least this many times (SMALL_CROSS counts the 40-point outlines)


FAR_FINE_WIN = 7       # far_tags=True: the small quadrilaterals of the full-resolution frame (#201): window of the local threshold
FAR_FINE_C = 5         # ... its offset (grey levels)
FAR_FINE_SIGMA = 0.528 # ... the 3 x 3 Gaussian before it (weights 1, 6, 1): a frame 1 px wide must stay dark
FAR_FINE_DOTS = 13     # ... a dark pixel with fewer dark pixels than this in the 7 x 7 around it (itself included) is noise
FAR_FINE_PTS = (36, 200)   # ... outlines of at least / fewer than this many points
FAR_FINE_EPS = 0.05    # ... the polygon tolerance, times the outline's point count
FAR_FINE_MIN = (12, 8, 0.8)   # ... a place needs this much quiet-zone / frame difference, inner deviation, bright share
FAR_FINE_MAX = 4       # ... and at most this many places per frame get a look (a quota of its own)
FAR_FINE_THREAD = True   # ... the outlines are traced in a second thread while the rest of `detect` runs (#204); False: no thread
FAR_FINE_STRIPS = 4      # ... after the binary image was made in at most this many strips, a thread each (#212)
FAR_FINE_PAD = 8         # ... rows a strip needs of its neighbours (more than the 1 + 3 + 3 of the three filters)
FAR_FINE_BUSY = 1e-3     # ... a frame with more blobs per pixel than this loses those that cannot be a tag before the tracing


def _fine_score(gray, q):
    """(g, s, frac) of the quadrilateral q (4 x 2, float32): sampled as 12 x 12 modules, g = quiet zone mean - black frame
    mean, s = standard deviation of the inner modules, frac = share of the quiet zone brighter than the frame mean."""
    H = cv2.getPerspectiveTransform(_SRC_SQ, q)
    p = cv2.warpPerspective(gray, H @ _CAN, (_MQ * 4,) * 2, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_REPLICATE)
    m = p.reshape(_MQ, 4, _MQ, 4)[:, 1:3, :, 1:3].astype(np.float32).mean((1, 3))
    ring = m[1:-1, 1:-1][_RING]
    quiet = m[_QRING]
    return float(quiet.mean() - ring.mean()), float(m[2:-2, 2:-2].std()), float((quiet > ring.mean()).mean())


def _cpus():
    """The number of CPUs this process may use (its affinity; a CPU quota of a container is not seen)."""
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):      # not on macOS and Windows
        return os.cpu_count() or 1


def _fine_binary(gray, y0, y1):
    """Rows y0 to y1 of the binary image whose outlines `_fine_outlines` traces."""
    a, e = max(0, y0 - FAR_FINE_PAD), min(gray.shape[0], y1 + FAR_FINE_PAD)
    b = cv2.adaptiveThreshold(cv2.GaussianBlur(gray[a:e], (3, 3), FAR_FINE_SIGMA), 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                              cv2.THRESH_BINARY_INV, FAR_FINE_WIN, FAR_FINE_C)
    b = cv2.bitwise_and(b, cv2.compare(cv2.blur(b, (7, 7)), int(255 * (FAR_FINE_DOTS - 0.5) / 49), cv2.CMP_GT))
    return b[y0 - a:y1 - a]


def _fine_strip(gray, y0, y1):
    """(binary image, labels, big, small) of rows y0 to y1: which blobs have an outline that `_fine_quads` drops for its
    length (big) or for its area (small; never a blob that touches a cut, it goes on in the next strip).

    L = the longer side of a blob's bounding box, from pixel centre to pixel centre: its outline has at least 2 L points and
    encloses at most w * h. The pixel count of a blob says nothing here: the black frame of a tag has a hole."""
    b = _fine_binary(gray, y0, y1)
    # no two blobs share a 2 x 2 block, so 16 bits, which are faster, hold the labels of a small strip
    few = (b.shape[0] + 1) * (b.shape[1] + 1) // 4 < 65535
    lab, s = cv2.connectedComponentsWithStats(b, connectivity=8, ltype=cv2.CV_16U if few else cv2.CV_32S)[1:3]
    w, h = s[:, 2] - 1, s[:, 3] - 1
    L = np.maximum(w, h)
    big = 2 * L >= FAR_FINE_PTS[1]
    small = 4 * w * h <= SMALL_COMPACT * np.maximum(L, FAR_FINE_PTS[0] / 2.0) ** 2
    if y0 > 0:
        small &= s[:, 1] > 0
    if y1 < gray.shape[0]:
        small &= s[:, 1] + s[:, 3] < y1 - y0
    big[0], small[0] = False, True        # the background
    return b, lab, big, small


def _fine_keep(lab, big, small):
    """The binary image of the blobs that are neither big nor small (an index: about half the time of np.take)."""
    return (~(big | small)).astype(np.uint8)[lab]


def _fine_join(strips):
    """Mark every piece of a blob as big when one of its pieces is: a piece left alone would have an outline of its own."""
    links = []
    for i in range(len(strips) - 1):
        u, v = strips[i][1][-1], strips[i + 1][1][0]      # the labels on both sides of the cut
        for a, b in ((u, v), (u[1:], v[:-1]), (u[:-1], v[1:])):      # 8-connected
            k = np.flatnonzero((a > 0) & (b > 0))
            links.append((strips[i][2], strips[i + 1][2], a[k], b[k]))
    go = True
    while go:
        go = False
        for p, q, a, b in links:
            x, y = p[a], q[b]
            if not np.array_equal(x, y):
                p[a[y]] = True
                q[b[x]] = True
                go = True


def _fine_outlines(gray, parts=1):
    """The outlines of the full-resolution frame `_fine_quads` looks through.

    The frame is smoothed only a little (FAR_FINE_SIGMA): the black frame of a strongly tilted tag is only 1 to 2 px wide
    on two of its sides, and a 3x3 mean with the bright pixels next to it lifted it above the threshold (#210). The dots of
    noise are taken out of the binary image instead: a dark pixel stays when at least FAR_FINE_DOTS of the 7 x 7 pixels
    around it are dark. Both leave fewer outlines to trace, which is where the time goes.

    parts > 1: the binary image is made in that many strips, each in a thread of its own, and blobs that cannot be a tag
    are taken out before the tracing (#212). `_fine_quads` finds the same, in the same order, in the outlines that are left."""
    H = gray.shape[0]
    parts = max(1, min(parts, H // 64))
    if parts == 1:
        b = _fine_binary(gray, 0, H)
    else:
        ys = [H * i // parts for i in range(parts + 1)]
        strips = _in_threads(_fine_strip, [(gray, ys[i], ys[i + 1]) for i in range(parts)])
        if sum(len(s[2]) for s in strips) <= FAR_FINE_BUSY * gray.size:      # few blobs: tracing them all is cheaper
            b = np.concatenate([s[0] for s in strips])
        else:
            _fine_join(strips)
            b = np.concatenate(_in_threads(_fine_keep, [s[1:] for s in strips]))
    return cv2.findContours(b, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]


def _in_thread(f, *args):
    """Start f(*args) in a thread; returns a function that waits for it and gives its result. When the thread cannot be
    started, or f fails in it, that function does the work itself (and raises there). Called with False it only waits.
    A thread per call, not a pool: nothing is left behind that a forked child process or a parallel call could wait for."""
    res = []

    def work():
        try:
            res.append(f(*args))
        except Exception:
            pass

    t = threading.Thread(target=work, name="saddletag-fine", daemon=True)
    try:
        t.start()
    except RuntimeError:
        return lambda need=True: f(*args) if need else None

    def wait(need=True):
        t.join()
        return res[0] if res else f(*args) if need else None
    return wait


def _in_threads(f, calls):
    """[f(*c) for c in calls], each in a thread of its own (the first one in this thread)."""
    waits = [_in_thread(f, *c) for c in calls[1:]]
    return [f(*calls[0])] + [wait() for wait in waits]


def _fine_start(gray):
    """Start `_fine_outlines(gray)` in a second thread (OpenCV releases the GIL); returns a function that waits for the
    result. Without FAR_FINE_THREAD or with a single CPU that function does the work itself."""
    n = _cpus()
    if not FAR_FINE_THREAD or n < 2:
        return lambda need=True: _fine_outlines(gray) if need else None
    return _in_thread(_fine_outlines, gray, min(FAR_FINE_STRIPS, n))


def _fine_quads(gray, found, outlines=None):
    """[((s, g), (x, y, w, h))] of the small quadrilaterals of the full-resolution frame (see FAR_FINE_*), outside the
    tags in `found`, in the form `_second_pass` takes. outlines: those of `_fine_outlines(gray)` when already there."""
    lo, hi = FAR_FINE_PTS
    done = [(d.corners.mean(0), 0.5 * np.linalg.norm(d.corners[0] - d.corners[2])) for d in found]
    cands = []
    for c in _fine_outlines(gray) if outlines is None else outlines:
        n = len(c)
        if not lo <= n < hi:
            continue
        a = cv2.contourArea(c, True)
        if a >= 0 or -a <= SMALL_COMPACT * (n / 4.0) ** 2:      # the outer outline of a dark blob, compact
            continue
        ap = cv2.approxPolyDP(c, FAR_FINE_EPS * n, True)
        if len(ap) != 4 or not cv2.isContourConvex(ap):
            continue
        q = ap.reshape(4, 2).astype(np.float32)[::-1]
        m = q.mean(0)
        if any(np.hypot(m[0] - p[0], m[1] - p[1]) < r for p, r in done):
            continue
        g, s, frac = _fine_score(gray, q)
        if g < FAR_FINE_MIN[0] or s < FAR_FINE_MIN[1] or frac < FAR_FINE_MIN[2]:
            continue
        cands.append(((s, g), cv2.boundingRect(q)))
    return cands


def _fine_look(gray, out, outlines=None, curved=False, read=()):
    """The reads of the small quadrilaterals of the full-resolution frame (#201), without those of an ID that `out`
    already has within 4 px (so the merging of `_dedupe` never replaces what is there). A read with 1 corrected bit needs
    SMALL_MIN_SCORE2 here too: this look visits other square patterns of a tag's size, which can fit an ID 1 bit off."""
    new = _second_pass(gray, _fine_quads(gray, out, outlines), out, 1.0, 1.0, 1.0, FAR_FINE_MAX, None, grow=1.6, up=2.0,
                       min2=SMALL_MIN_SCORE2, curved=curved, read=read)
    return [d for d in new if (d.hamming < 1 or d.score is None or d.score >= SMALL_MIN_SCORE2)
            and not any(o.id == d.id and np.linalg.norm(_plane_corners(d).mean(0) - _plane_corners(o).mean(0)) <= 4
                        for o in out)]


def _tilt_texture(img, long_max=TILT_TEX_DIM[1], found=(), fx=1.0, fy=1.0):
    """Where is fine texture dense? (strength, bounding box) of blobs of |img - blur(img)|, found on a
    half-size map, in work-image px. Needs no outline, so it also works when the tag's black frame is broken.
    `found` (detections, original pixels; fx, fy = original px per work px) are erased from the map first
    (their corners scaled FAR_ERASE times about the centre)."""
    if min(img.shape[:2]) < 4:
        return []
    d = cv2.absdiff(img, cv2.blur(img, (5, 5)))
    q = cv2.blur(cv2.resize(d, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), (3, 3))
    for t in found or ():
        c = t.corners.mean(0)
        p = (c + (t.corners - c) * FAR_ERASE + 0.5) / (2.0 * fx, 2.0 * fy) - 0.5
        cv2.fillConvexPoly(q, np.rint(p).astype(np.int32), 0)
    m = cv2.threshold(q, TILT_TEX_T, 255, cv2.THRESH_BINARY)[1]
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    s = stats[1:]
    lo, hi = np.minimum(s[:, 2], s[:, 3]) * 2, np.maximum(s[:, 2], s[:, 3]) * 2
    keep = np.nonzero((lo >= TILT_TEX_DIM[0]) & (hi <= long_max) & (s[:, 4] * 4 >= 40))[0]
    res = []
    for i in keep:
        x, y, bw, bh = (int(v) for v in s[i, :4])
        v = cv2.mean(q[y:y + bh, x:x + bw], (lab[y:y + bh, x:x + bw] == i + 1).astype(np.uint8))[0]
        res.append((v, (x * 2, y * 2, bw * 2, bh * 2)))
    return res


def _far_small(contours, binary, img, min_std):
    """far_tags=True (#199): (changes, compactness) and bounding box of the small outlines of FAR_SMALL_MIN to 4 * M points
    that the small-blob look does not take (it starts at 4 * M): the outer outline of a dark blob (no holes), compact,
    convex, with a textured middle and at least FAR_SMALL_CROSS black/white changes along four lines through the box."""
    res = []
    for cnt in contours:
        n = len(cnt)
        if not FAR_SMALL_MIN <= n < 4 * M:
            continue
        area = cv2.contourArea(cnt, True)
        if area >= 0:
            continue
        area = -area
        comp = area / (n / 4.0) ** 2
        if comp <= SMALL_COMPACT or area <= 0.85 * cv2.contourArea(cv2.convexHull(cnt)):
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        inner = img[by + bh // 4:by + bh - bh // 4, bx + bw // 4:bx + bw - bw // 4]
        if not inner.size or cv2.meanStdDev(inner)[1][0, 0] <= min_std:
            continue
        c = _crossings(binary, bx, by, bw, bh)
        if c >= FAR_SMALL_CROSS:
            res.append(((c, comp), (bx, by, bw, bh)))
    return res


def _tilt_candidate(cnt, img, min_std, cands):
    """Collect (hull area, bounding box) of an outline that did not reach decoding when it looks like a
    tag seen at a flat angle: thin, a convex hull with four corners, a textured middle."""
    if len(cnt) < 4 * M:
        return
    # Cheap necessary conditions first, so the convex hull (the costly part of minAreaRect) is only built for
    # outlines that can still pass. All of them are conditions the checks further down require anyway.
    bx, by, bw, bh = cv2.boundingRect(cnt)
    inner = img[by + bh // 4:by + bh - bh // 4, bx + bw // 4:bx + bw - bw // 4]
    if not inner.size or cv2.meanStdDev(inner)[1][0, 0] <= min_std:
        return                                   # textured middle is required below
    # The short side s of the min-area rectangle is at least the minimum width w of the outline. For the convex
    # hull (area H >= the outline's area A, diameter D <= the bounding box diagonal) w >= H / D >= A / D, so
    # A / D >= TILT_SHORT[1] cannot give s < TILT_SHORT[1]. (The pixel-centre outline spans bw - 1 by bh - 1.)
    if abs(cv2.contourArea(cnt)) >= TILT_SHORT[1] * math.hypot(bw - 1, bh - 1):
        return
    hull = cv2.convexHull(cnt)
    (_, (rw, rh), _) = cv2.minAreaRect(hull)    # same rectangle as for cnt (minAreaRect takes the hull first)
    s, l = min(rw, rh), max(rw, rh)
    if not (TILT_SHORT[0] <= s < TILT_SHORT[1] and l >= TILT_ASPECT * s):
        return
    if len(cv2.approxPolyDP(hull, 0.03 * cv2.arcLength(hull, True), True)) != 4:
        return
    cands.append((cv2.contourArea(hull), (bx, by, bw, bh)))


def _second_look_ok(d, min2):
    """A read from a second look keeps 2 corrected bits only with a high score: the crop is small, so a wrong
    ID that fits 2 bits off can pass the normal limit (#132). 0 / 1 corrected bits are not checked further."""
    return d.hamming < 2 or d.score is None or d.score >= min2


def _second_pass(gray, small, found, fx, fy, f, limit, kc=None, grow=1.6, up=None, rect=False, min2=0.0, curved=False, read=()):
    """Small quad-like blobs get a second look in a crop of the full-resolution image whose work
    scale is 2x finer (up to 2x up-sampling). Costs little because the crops are tiny.
    rect=True cuts the crop to the blob's bounding rectangle instead of a square around its longer side
    (thin blobs: far fewer pixels). The duplicate test still uses the square.
    `read`: the detections of the second reading (#214) the caller has already; a crop around one of them is not read
    again that way."""
    done = [d.corners.mean(0) for d in found]
    done_r = [0.5 * np.linalg.norm(d.corners[0] - d.corners[2]) for d in found]
    seen = [(d.corners.mean(0), 0.5 * np.linalg.norm(d.corners[0] - d.corners[2])) for d in read] if curved else []
    out, boxes = [], []
    h, w = gray.shape
    for comp, (bx, by, bw, bh) in sorted(small, reverse=True):
        cx, cy = (bx + bw / 2.0) * fx, (by + bh / 2.0) * fy
        if any(np.hypot(cx - c[0], cy - c[1]) < r for c, r in zip(done, done_r)):
            continue                                  # inside a tag that was already decoded
        if any(abs(cx - b[0]) < b[2] and abs(cy - b[1]) < b[2] for b in boxes):
            continue                                  # same blob (e.g. an inner contour)
        half = (0.5 * max(bw, bh) * grow + 4) * max(fx, fy)
        boxes.append((cx, cy, half))
        # at least 8.5 px each side, so that a thin blob in a small image is not dropped by the 16 px test below
        hx = max((0.5 * bw * grow + 4) * fx, 8.5) if rect else half
        hy = max((0.5 * bh * grow + 4) * fy, 8.5) if rect else half
        x0, y0 = max(int(cx - hx), 0), max(int(cy - hy), 0)
        x1, y1 = min(int(cx + hx) + 1, w), min(int(cy + hy) + 1, h)
        if x1 - x0 < 16 or y1 - y0 < 16:
            continue
        ws = max(x1 - x0, y1 - y0) * (min(2.0, 2.0 / f) if up is None else up)
        out += [_shift(d, x0, y0) for d in detect(gray[y0:y1, x0:x1], work_size=ws, small_tags="off", _k=kc,
                                                         curved=curved and len(boxes) <= CURVED_CROPS and not any(np.hypot(cx - c[0], cy - c[1]) < r for c, r in seen),
                                                         _top=False)
                if _second_look_ok(d, min2)]
        if len(boxes) >= limit:
            break
    return out


WIN_FRAC = 0.55      # half window of the saddle refiner, in modules
RECT_BELOW = 8.0     # rectify the tag before refining when a module is smaller than this (px)


def _subpix(img, pred, win):
    hh, ww = img.shape
    inside = ((pred[:, 0, 0] > win + 1) & (pred[:, 0, 0] < ww - win - 2) &
              (pred[:, 0, 1] > win + 1) & (pred[:, 0, 1] < hh - win - 2))
    pts = pred.copy()
    if inside.any():
        pts[inside] = cv2.cornerSubPix(img, pred[inside].copy(), (win, win), (-1, -1), _CRIT)
    return pts, inside


DENSE_FROM = 0.13       # use dense alignment when the blur sigma exceeds this many modules (0 = never)
_TPPM, _TQ = 16, 2      # template resolution (px per module) and quiet zone used for the synthetic model
_TEMPLATES = {}
DEC_SIGMA = 2.0         # decimate so that the blur becomes about this many px before ECC
ROUNDS = 2
IC_EPS = 4e-3           # stop the aligner when an update moves the corners by less than about this (px)
ALIGNER = 'ic'          # 'ic' (own inverse-compositional Gauss-Newton) or 'ecc' (OpenCV)
QUIET_USED = 1.0        # modules of quiet zone included in the dense fit
EDGE_GATE = 0.15        # the last alignment solves for the outside brightness when it is darker than the paper by this
                        # fraction of the black-white range (a flatter or brighter surround is left to the plain alignment)
EDGE_WIDTH = 1.08       # the outside edge is a little wider than the blur estimate, which reads low there
EDGE_FLOOR = 0.4        # px: the mask outline is rounded to whole pixels
EDGE_SCAN = (0.9, 1.8, 4)   # the blur is measured again over these multiples of sigma (log-spaced points)
EDGE_SCAN_WIDTH = 1.25  # during that scan the outside edge keeps this multiple of the old sigma
CLIP_MIN_STD = 2.0       # the clipping model needs this much spread (grey levels) in the unsaturated pixels
SMALL_MPX = 4.0         # below this module size the saddle fit is not trusted blindly
LINEARIZE = None         # optional 256-entry float32 LUT: encoded pixel value -> linear light (see set_gamma)


def set_gamma(kind=None):
    """Tell the dense step how the camera encodes intensity: None (linear), 'srgb', 'rec709' or a number.
    A number g means linear light = (value / 255) ** g. The setting is global (`LINEARIZE`) and applies to later calls."""
    global LINEARIZE
    v = np.arange(256, dtype=np.float64) / 255.0
    if kind is None:
        LINEARIZE = None
        return
    if kind == 'srgb':
        lin = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    elif kind == 'rec709':
        lin = np.where(v < 0.081, v / 4.5, ((v + 0.099) / 1.099) ** (1 / 0.45))
    else:
        lin = v ** float(kind)
    LINEARIZE = (lin * 255.0).astype(np.float32)
_ECC_CRIT = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1e-5)


def _geom(H):
    c = cv2.perspectiveTransform(_SRC_SQ.reshape(-1, 1, 2).astype(np.float64), H).reshape(4, 2)
    sides = np.linalg.norm(c - np.roll(c, -1, 0), axis=1)
    area = abs(cv2.contourArea(c.astype(np.float32)))
    dmax = max(np.linalg.norm(c[0] - c[2]), np.linalg.norm(c[1] - c[3]))
    # smallest extent of the quad in any direction ~ 2*area / longest diagonal
    mpx_min = min(sides.min(), np.sqrt(2) * area / max(dmax, 1e-9)) / M
    return c, mpx_min, sides.max() / M


def _measure(img, H, obj):
    """One refinement pass. Returns points (image px) and a validity mask.
    Large, moderately tilted tags are refined directly in the image; small or strongly
    foreshortened ones are first rectified (and magnified) with H so that the window is
    isotropic in tag space - a saddle is the intersection of two lines and survives the warp."""
    _, mpx, mpx_max = _geom(H)
    direct = mpx >= RECT_BELOW
    if not direct:
        s = float(np.clip(mpx_max, 8.0, 14.0))                                  # rectified px per module
        R = np.array([[1.0 / s, 0, 0.5 / s], [0, 1.0 / s, 0.5 / s], [0, 0, 1]])  # rect px -> modules
        n = int(round(M * s))
        rect = cv2.warpPerspective(img, H @ R, (n, n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_REPLICATE)
    pred = cv2.perspectiveTransform(obj, H).astype(np.float32)
    if direct:
        win = int(np.clip(WIN_FRAC * mpx, 2, 10))
        pts, inside = _subpix(img, pred, win)
        keep = inside & (np.linalg.norm(pts - pred, axis=2).ravel() < win)
    else:
        win = int(np.clip(WIN_FRAC * s, 2, 10))
        p0 = (obj * s - 0.5).astype(np.float32)
        p1, inside = _subpix(rect, p0, win)
        keep = inside & (np.linalg.norm(p1 - p0, axis=2).ravel() < win)
        pts = cv2.perspectiveTransform(((p1 + 0.5) / s).astype(np.float64), H).astype(np.float32)
    return pts, keep


GATE_MPX = 6.0          # the blur gate / pattern check works on a copy with about this many px per module
DENSE_MIN_FIT = 0.85     # the dense result is used only if the fitted model correlates at least this well
NEAR_FIT = 0.5           # ... or at least this well, when it stays within `NEAR_DIST` modules (RMS over the tag) of the saddle pose; only for the no-straight-blur reading of a detection that passed the frame check (#256)
NEAR_DIST = 1.0
NEAR_BLUR = 0.25         # and only when the blur is at least this many modules (sigma), ...
NEAR_GROW = 0.15         # ... the dense pose spreads the tag out by at least this many modules (RMS) over the saddle pose, as blur does, ...
NEAR_WARP = 0.08         # ... and what is left of their difference after a shift, a stretch and a skew (affine) is at most this (#256)
MOTION_BELOW = 0.995      # ... and the isotropic model correlates worse than this
BLUR_WIDE = 0.5         # blur std (modules) from which the fitted model must correlate at least BLUR_MIN_FIT to count
BLUR_MIN_FIT = (0.86, 0.90)   # ... for an exact decode / a decode with corrected bits
MOTION_FROM = 1.2       # look for directional (motion) blur when the isotropic blur estimate exceeds this (px)
MOTION_FROM_DARK = 0.8  # ... or this px (#253: only when some side of the quiet zone is dark, as the surround makes the blur read low; #262: on any surround,
                        # since a short straight line, about 4 px, reads at 1.1 to 1.25 px; the name stays, it is the lower limit of the search)

MOTION_GAIN = 0.002     # a line is taken only if it raises the score by more than this
LINE_CLEAR_FIT = 0.99     # a straight reading this good, ...
LINE_CLEAR_GAIN = 0.005   # ... whose line raised the gate's score by more than this ...
LINE_CLEAR_BLUR = 0.45    # ... on a tag whose isotropic estimate is below this many modules (sigma), is not judged again


def _template(tag_id, ppm):
    """Tag image at 16, 8 or 4 px per module (area-averaged), with a quiet zone of _TQ modules."""
    key = (tag_id, ppm)
    if key not in _TEMPLATES:
        base = draw(tag_id, _TPPM, _TQ)
        f = _TPPM // ppm
        _TEMPLATES[key] = base if f == 1 else cv2.resize(base, (base.shape[1] // f, base.shape[0] // f),
                                                         interpolation=cv2.INTER_AREA)
    return _TEMPLATES[key], np.array([[1.0 / ppm, 0, 0.5 / ppm - _TQ], [0, 1.0 / ppm, 0.5 / ppm - _TQ], [0, 0, 1]])


_DIRECT_AREA = 49       # largest kernel area applied with filter2D; OpenCV 5.1 float32 switches to a
                        # slower DFT above area 49 on arm64 (130 on x86), so stay on the direct path


@functools.lru_cache(maxsize=512)
def _line_kernel(length, theta, presmooth):
    """Linear motion blur as (kernel, anchor, taps): the line is sampled at m offsets with bilinear weights,
    merged per integer shift (out(y, x) = sum c * img(y - a, x - b)). The kernel is cropped to the bounding
    box of the taps; for a wide one it is None and the taps (a, b, c) are summed shift by shift instead.
    Cached: the blur search asks for the same few (length, theta, sigma)."""
    if length <= 7.0:                       # short: dense sampling
        m = 4 * int(np.ceil(length)) + 1
    else:                                   # long: sample spacing up to 2 sigma
        m = int(np.ceil(length / float(np.clip(2.0 * presmooth, 1.0, 4.0)))) + 1
    ct, sn = float(np.cos(theta)), float(np.sin(theta))
    corners = ({}, {}, {}, {})              # the four bilinear corners of every sample, summed corner by corner
    for i in range(m):
        o = (i + 0.5) / m * length - length / 2.0
        x, y = o * ct, o * sn
        b, a = math.floor(x), math.floor(y)
        fx, fy = x - b, y - a
        for t, key, c in ((corners[0], (a, b), (1 - fx) * (1 - fy)), (corners[1], (a, b + 1), fx * (1 - fy)),
                          (corners[2], (a + 1, b), (1 - fx) * fy), (corners[3], (a + 1, b + 1), fx * fy)):
            if c > 1e-9:
                t.setdefault(key, []).append(c)
    taps = {}
    for t in corners:
        for key, cs in t.items():
            for c in cs:
                taps[key] = taps.get(key, 0.0) + c
    total = sum(taps.values())
    taps = tuple((a, b, c / total) for (a, b), c in taps.items())
    amin, amax = min(t[0] for t in taps), max(t[0] for t in taps)
    bmin, bmax = min(t[1] for t in taps), max(t[1] for t in taps)
    if (amax - amin + 1) * (bmax - bmin + 1) > _DIRECT_AREA:
        return None, None, taps
    k = np.zeros((amax - amin + 1, bmax - bmin + 1), np.float32)
    for a, b, c in taps:                    # kernel row j reads img(y + j - amax)
        k[amax - a, bmax - b] += c
    k.setflags(write=False)
    return k, (bmax, amax), taps


def _line_blur(img, length, theta, presmooth=0.5):
    """Linear motion blur of `length` px along direction theta (edges replicated). `presmooth` is the
    Gaussian sigma the image was already blurred with: the samples may then be spaced up to 2 sigma apart."""
    k, anchor, taps = _line_kernel(float(length), float(theta), float(presmooth))
    if k is not None:
        return cv2.filter2D(img, -1, k, anchor=anchor, borderType=cv2.BORDER_REPLICATE)
    r = max(max(abs(a), abs(b)) for a, b, _ in taps)
    h, w = img.shape
    pad = cv2.copyMakeBorder(img, r, r, r, r, cv2.BORDER_REPLICATE)
    acc = np.zeros_like(img)
    for a, b, c in taps:
        cv2.scaleAdd(pad[r - a:r - a + h, r - b:r - b + w], c, acc, acc)
    return acc


MODEL_MIN_STD = 0.5     # a blur model flatter than this (std over the mask) scores 0


def _area_resize(img, size):
    """Shrink an 8-bit image to `size` = (w, h) by the area mean, like cv2.resize(INTER_AREA) (a pixel may
    differ by 1 level from rounding). With a fractional factor cv2.resize takes a slow path; here the cell
    sums come from the integral image, read between its grid points by linear interpolation (exact, since
    a pixel is constant over its area). The int32 sums hold for images up to 8.4 Mpx."""
    (w, h), (ow, oh) = img.shape[::-1], size
    if ow > w or oh > h or (w % ow == 0 and h % oh == 0):   # not a shrink, or a whole-number factor (fast in cv2)
        return cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    s = cv2.integral(img, sdepth=cv2.CV_32S)
    y, x = np.arange(oh + 1) * (h / oh), np.arange(ow + 1) * (w / ow)
    y0, x0 = np.minimum(y.astype(np.intp), h - 1), np.minimum(x.astype(np.intp), w - 1)
    ty, tx = (y - y0)[:, None], x - x0
    r = s[y0] * (1 - ty) + s[y0 + 1] * ty
    r = r[:, x0] * (1 - tx) + r[:, x0 + 1] * tx
    r = r[1:] - r[:-1]
    return np.rint((r[:, 1:] - r[:, :-1]) * (ow * oh / (w * h))).astype(np.uint8)


class _Model:
    """Rendering of the decoded tag under homography H, cropped to the tag's bounding box and
    optionally decimated by `scale`. The image is modelled as
        clip(a * blur(sharp) + b),   blur = Gaussian(sigma) [* line(length, theta)]
    Blur parameters are in model pixels (image px * scale)."""

    _lbase = None                                                    # (sigma, L, theta, model): see set_line_base

    def __init__(self, gray, tag_id, H, mpx, scale=1.0):
        self.ok = False
        c = cv2.perspectiveTransform(_SRC_SQ.reshape(-1, 1, 2).astype(np.float64), H).reshape(4, 2)
        pad = int(mpx * 1.5 + 6)
        x0, y0 = np.floor(c.min(0)).astype(int) - pad
        x1, y1 = np.ceil(c.max(0)).astype(int) + pad
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, gray.shape[1]), min(y1, gray.shape[0])
        w, h = int(x1 - x0), int(y1 - y0)
        if w < 16 or h < 16 or w * h > 1_500_000:
            return
        real = gray[y0:y1, x0:x1]
        G = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])
        self.scale = 1.0
        if scale < 0.8:
            size = (max(12, int(round(w * scale))), max(12, int(round(h * scale))))
            sx, sy = size[0] / w, size[1] / h
            real = _area_resize(real, size)
            G = np.array([[sx, 0, 0.5 * sx - 0.5], [0, sy, 0.5 * sy - 0.5], [0, 0, 1]]) @ G
            self.scale = float(np.sqrt(sx * sy))
        self.G, self.H = G, H                                        # G: image px -> model px
        Hm = G @ H
        mm = mpx * self.scale
        tmpl, TS = _template(tag_id, 4 if mm <= 2.5 else 8 if mm <= 5 else 16)
        size = (real.shape[1], real.shape[0])
        self.sharpf = cv2.warpPerspective(tmpl, Hm @ TS, size, flags=cv2.INTER_LINEAR,
                                          borderValue=255).astype(np.float32)
        sat = real >= 250
        self.top = 255.0
        if LINEARIZE is not None:            # undo the camera's gamma: blur is symmetric only in linear light
            real = cv2.LUT(real, LINEARIZE)
            self.top = float(LINEARIZE[255])
        real = real.astype(np.float32)
        c = cv2.perspectiveTransform(c.reshape(-1, 1, 2), G).reshape(4, 2)
        cc = c.mean(0) + (c - c.mean(0)) * (1 + 2.0 * QUIET_USED / M)   # tag + part of the quiet zone
        self.cc = cc
        self.mask = np.zeros(real.shape, np.uint8)
        cv2.fillConvexPoly(self.mask, np.round(cc).astype(np.int32), 255)
        m = self.mask.astype(bool)
        self.n = cv2.countNonZero(self.mask)
        if self.n < 60:
            return
        self.clipped = np.count_nonzero(sat & m) / self.n > 0.01                  # over-exposed: model the clipping too
        if self.clipped and float(real[m & ~sat].std()) < CLIP_MIN_STD:
            self.clipped = False    # e.g. an exact 0/255 image: the unsaturated pixels are all black, no gain to fit
        self.unsat = (m & ~sat).ravel() if self.clipped else None
        self.real = real
        self.realf = real.ravel()
        self.r0 = ((real - real[m].mean()) * m).ravel()              # zero mean inside the mask, 0 outside
        self.rn = float(np.sqrt(self.r0 @ self.r0)) + 1e-6
        self.L, self.theta = 0.0, 0.0
        self._gcache = None
        self.ok = True

    def _model(self, sigma, L=None, theta=None):
        L = self.L if L is None else L
        theta = self.theta if theta is None else theta
        s = max(sigma, 0.3)
        lb = self._lbase
        if lb is not None and L > 0.5 and L == lb[1] and theta == lb[2] and s >= lb[0]:
            # line and Gaussian commute: G(s) * line = G(sqrt(s^2 - sb^2)) * [line * G(sb)]
            v = lb[3]
            if s > lb[0] * (1 + 1e-9):
                v = cv2.GaussianBlur(v, (0, 0), float(np.sqrt(s * s - lb[0] * lb[0])))
        else:
            gc = self._gcache                                        # reuse the last Gaussian (never modified in place)
            if gc is not None and gc[0] == s:
                v = gc[1]
            else:
                v = cv2.GaussianBlur(self.sharpf, (0, 0), s)
                v.setflags(write=False)
                self._gcache = (s, v)
            if L > 0.5:
                v = _line_blur(v, L, theta, s)
        if self.clipped:                                             # gain/offset from unsaturated pixels, then clip
            x, y = v.ravel()[self.unsat], self.realf[self.unsat]
            xm, ym = x.mean(), y.mean()
            a = float(((x - xm) @ (y - ym)) / (((x - xm) @ (x - xm)) + 1e-6))
            v = cv2.min(a * v + (ym - a * xm), self.top)
        return v

    def set_line_base(self, sigma):
        """Build the line blur once (on a Gaussian of `sigma`); `_model(s)` for s >= sigma with the same
        L and theta then only adds the missing Gaussian instead of redoing the long line."""
        self._lbase = None
        if self.L > 0.5:
            sb = max(sigma, 0.3)
            v = _line_blur(cv2.GaussianBlur(self.sharpf, (0, 0), sb), self.L, self.theta, sb)
            v.setflags(write=False)
            self._lbase = (sb, self.L, self.theta, v)

    @functools.cached_property
    def maskf(self):
        return (self.mask > 0).astype(np.float32)

    def score(self, sigma, L=None, theta=None):
        v = self._model(sigma, L, theta)
        w = cv2.multiply(v, self.maskf).ravel()     # the std inside the mask from dot products (cheaper than meanStdDev)
        mean = float(w.sum()) / self.n
        var = float(w @ w) / self.n - mean * mean
        if var > 1e-3 * mean * mean:
            sd = math.sqrt(var)
        else:                                       # nearly flat: the difference above has lost its digits in float32
            sd = float(cv2.meanStdDev(v, mask=self.mask)[1][0, 0])
        if sd < MODEL_MIN_STD:                     # a flat model correlates with anything (division by ~0)
            return 0.0
        return float(v.ravel() @ self.r0) / (self.rn * sd * math.sqrt(self.n) + 1e-6)

    def blur_sigma(self, lo, hi, n=4, known=None):
        """Blur sigma that makes the model correlate best with the image: coarse log-spaced scan,
        then the vertex of a parabola through the best three. Returns (sigma, score)."""
        x = np.linspace(np.log(lo), np.log(hi), n)
        y = [known[0] if (known and i == known[1]) else self.score(float(np.exp(v))) for i, v in enumerate(x)]
        i = int(np.clip(np.argmax(y), 1, n - 2))
        den = y[i - 1] - 2 * y[i] + y[i + 1]
        if den >= -1e-12:
            j = int(np.argmax(y))
            return float(np.exp(x[j])), y[j]
        xs = x[i] + 0.5 * (x[i] - x[i - 1]) * (y[i - 1] - y[i + 1]) / den
        return float(np.exp(np.clip(xs, x[i - 1], x[i + 1]))), max(y)

    def motion_search(self, sigma_iso, score_iso, sigma_min, exists=False):
        """Directional blur: line(L, theta) on top of a small Gaussian. Coarse grid over direction and
        length, then one parabolic step each for direction, length and the base sigma.
        Keeps the result (sets self.L / self.theta, returns sigma) only if it explains the image better.
        `exists=True`: the caller only asks whether there is a line (a result or None). The search then stops at the first
        coarse line that is clearly better (twice the margin asked for below), without setting self.L / self.theta: do not use
        the model's line after such a call."""
        s0 = float(np.clip(0.6 * sigma_iso, sigma_min, sigma_iso))
        L0 = np.sqrt(max(24.0 * (sigma_iso ** 2 - s0 ** 2), 1.0))
        best = (-1.0, 0.0, 0.0)
        for th in np.arange(4) * np.pi / 4:
            for L in (L0, 1.5 * L0):
                sc = self.score(s0, L, th)
                if exists and sc > score_iso + 2 * MOTION_GAIN:
                    return s0, sc
                if sc > best[0]:
                    best = (sc, L, th)
        sc, L, th = best

        def vertex(f, x, step, y1):
            y0, y2 = f(x - step), f(x + step)
            den = y0 - 2 * y1 + y2
            if den >= -1e-12:
                return (x - step, y0) if y0 > max(y1, y2) else (x + step, y2) if y2 > y1 else (x, y1)
            return float(np.clip(x + 0.5 * step * (y0 - y2) / den, x - step, x + step)), None

        th, y = vertex(lambda a: self.score(s0, L, a), th, np.pi / 8, sc)
        sc = self.score(s0, L, th) if y is None else y
        lg, y = vertex(lambda a: self.score(s0, float(np.exp(a)), th), np.log(L), np.log(1.3), sc)
        L = float(np.exp(lg))
        sc = self.score(s0, L, th) if y is None else y
        lg, y = vertex(lambda a: self.score(float(np.exp(a)), L, th), np.log(s0), np.log(1.4), sc)
        s0 = max(float(np.exp(lg)), 0.3)
        sc = self.score(s0, L, th) if y is None else y
        if sc > score_iso + MOTION_GAIN:
            self.L, self.theta = L, th
            return s0, sc
        return None

    def rescaled(self, other_scale):
        return other_scale / self.scale

    def align(self, sigma):
        """Align the blurred model to the image (photometrically normalised). Returns the refined H."""
        tm = self._model(sigma)
        if ALIGNER == "ecc":
            W = np.eye(3, dtype=np.float32)
            try:
                _, W = cv2.findTransformECC(tm, self.real, W, cv2.MOTION_HOMOGRAPHY, _ECC_CRIT, self.mask, 1)
            except cv2.error:
                return None
            W = W.astype(np.float64)
        else:
            W = _ic_align(tm, self.real, self.mask, grid=self._grid())
            if W is None:
                return None
        return np.linalg.inv(self.G) @ W @ self.G @ self.H

    def _edge_geo(self):
        """Mask pixel indices and, per side of the mask outline, their distance inward from that side (model px)."""
        g = getattr(self, "_geo", None)
        if g is None:
            idx = np.flatnonzero(self.mask.ravel() > 0)
            w = self.mask.shape[1]
            ys = (idx // w).astype(np.float32)
            xs = idx.astype(np.float32) - ys * np.float32(w)
            cen = self.cc.mean(0)
            ds = []
            for k in range(4):
                a, b = self.cc[k], self.cc[(k + 1) % 4]
                nrm = np.array([a[1] - b[1], b[0] - a[0]])
                nrm /= np.linalg.norm(nrm) + 1e-12
                if (cen - a) @ nrm < 0:
                    nrm = -nrm
                ds.append((xs - np.float32(a[0])) * np.float32(nrm[0]) + (ys - np.float32(a[1])) * np.float32(nrm[1]))
            g = self._geo = (idx, ds)
        return g

    def _edge_bases(self, sigma):
        """(4, n) what a uniform brightness outside each side adds inside the mask: an edge blurred by sigma."""
        sg = max(float(np.hypot(sigma * EDGE_WIDTH, EDGE_FLOOR)), 1e-3)
        k = np.float32(50.0 / sg)
        return np.array([_PHI[np.clip(d * k + np.float32(300.5), 0, 600).astype(np.intp)]
                         for d in self._edge_geo()[1]], np.float32)

    def edge_rho(self, sigma):
        """Brightness outside each side as a fraction of the model's black-white range: 0 = paper white,
        -1 = as dark as the black modules. Solved with the model's gain and offset. Zeros if the gain is lost."""
        idx = self._edge_geo()[0]
        v = self._model(sigma).ravel()[idx]
        A = np.vstack([v[None], np.ones((1, len(idx)), np.float32), self._edge_bases(sigma)]).astype(np.float64)
        co = np.linalg.solve(A @ A.T + 1e-9 * np.eye(len(A)), A @ self.realf[idx].astype(np.float64))
        if co[0] * self.top < 1e-3 * 255.0:
            return np.zeros(4)
        return co[2:] / (co[0] * self.top)

    def edge_sigma(self, sigma):
        """Blur sigma measured again with the offset and the outside brightness solved out of the correlation
        (the outside edge reads as blur otherwise, and the sigma comes out too small)."""
        idx = self._edge_geo()[0]
        lo, hi, n = EDGE_SCAN
        r = self.realf[idx]
        A, Gi = _proj(np.vstack([np.ones((1, len(idx)), np.float32), self._edge_bases(EDGE_SCAN_WIDTH * sigma)]))
        ar = (A @ r).astype(np.float64)
        rr = float(r @ r) - ar @ Gi @ ar
        x = np.linspace(math.log(lo * sigma), math.log(hi * sigma), n)
        y = []
        for xv in x:
            v = self._model(math.exp(xv)).ravel()[idx]
            av = (A @ v).astype(np.float64)
            vv = float(v @ v) - av @ Gi @ av
            y.append((float(v @ r) - av @ Gi @ ar) / (math.sqrt(max(vv * rr, 0.0)) + 1e-9))
        i = int(np.clip(np.argmax(y), 1, n - 2))
        den = y[i - 1] - 2 * y[i] + y[i + 1]
        if den >= -1e-12:
            return math.exp(x[int(np.argmax(y))])
        return math.exp(float(np.clip(x[i] + 0.5 * (x[i] - x[i - 1]) * (y[i - 1] - y[i + 1]) / den, x[i - 1], x[i + 1])))

    def _grid(self):
        g = getattr(self, "_g", None)
        if g is None:
            g = self._g = _grid(self.mask)
        return g

    def dark_on(self, sigma):
        """True when some side of the quiet zone is darker than the paper by `EDGE_GATE` of the black-white range, so that
        `align_dark` acts. A brighter side does not open it: on a small tag the band outside the mask overlaps the tail of the
        blurred black frame, and the blur then reads as a brighter surround."""
        c = getattr(self, "_dk", None)
        if c is None or c[0] != sigma:
            c = self._dk = (sigma, float(-self.edge_rho(sigma).min()) >= EDGE_GATE)
        return c[1]

    def align_dark(self, sigma):
        """`align` with the brightness outside the quiet zone solved along (see `_dense`): for an isotropic blur, or for a straight
        one when `self.L`, `self.theta` carry the line (the model is built with them).
        Outside the gate (`dark_on` is False) it is `align`, bit for bit. Inside, it starts from the plain alignment and
        changes only the size of the tag, about the centre of the crop. The score, fit and blur are not touched; only
        the corners change. Returns None when the plain alignment fails, and falls back to `align` when the dark one does."""
        if not self.dark_on(sigma):
            return self.align(sigma)
        grid = self._grid()
        W0 = _ic_align(self._model(sigma), self.real, self.mask, grid=grid)
        if W0 is None:
            return None
        s = self.edge_sigma(sigma)
        W = _ic_align_dark(self._model(s), self.real, self.mask, self._edge_bases(s), W0, grid=grid)
        if W is None:
            return self.align(sigma)
        return np.linalg.inv(self.G) @ W @ self.G @ self.H


def _inv3(m):
    a, b, c, d, e, f, g, h, i = m.ravel().tolist()
    A, B, C = e * i - f * h, c * h - b * i, b * f - c * e
    det = a * A + d * B + g * C
    if abs(det) < 1e-12:
        return None
    return np.array([[A, B, C], [f * g - d * i, a * i - c * g, c * d - a * f],
                     [d * h - e * g, b * g - a * h, a * e - b * d]]) / det


def _grid(mask):
    """(indices of the mask pixels, their x and y, the centre and the scale) in the coordinates the aligners use."""
    h, w = mask.shape
    idx = np.flatnonzero(mask.ravel() > 0)
    cx, cy, s = (w - 1) / 2.0, (h - 1) / 2.0, max(w, h) / 2.0
    ys = idx.astype(np.int32) // np.int32(w)
    xs = idx.astype(np.int32) - ys * np.int32(w)
    x = ((np.arange(w) - cx) / s).astype(np.float32)[xs]       # the coordinates from a table per column and per row
    y = ((np.arange(h) - cy) / s).astype(np.float32)[ys]
    return idx, x, y, cx, cy, s


def _ic_align(tmpl, real, mask, iters=10, grid=None):
    """Inverse-compositional Gauss-Newton alignment of `real` to `tmpl` with a homography.
    The Jacobian and Hessian depend only on the template, so they are built once; every iteration
    is one warp of the crop plus a few dot products. Brightness and contrast are normalised inside
    the mask at each iteration. Returns P with real(P x) ~ tmpl(x), or None."""
    h, w = tmpl.shape
    idx, x, y, cx, cy, s = grid if grid is not None else _grid(mask)
    n = len(idx)
    if n < 50:
        return None
    gx = cv2.Sobel(tmpl, cv2.CV_32F, 1, 0, ksize=3).ravel()[idx] * np.float32(s / 8.0)   # d/d(normalised coords)
    gy = cv2.Sobel(tmpl, cv2.CV_32F, 0, 1, ksize=3).ravel()[idx] * np.float32(s / 8.0)
    q = -(gx * x + gy * y)
    J = np.empty((8, n), np.float32)
    J[0], J[1], J[2], J[3], J[4], J[5], J[6], J[7] = gx * x, gx * y, gx, gy * x, gy * y, gy, q * x, q * y
    try:
        Hinv = np.linalg.inv((J @ J.T).astype(np.float64) + 1e-9 * np.eye(8))
    except np.linalg.LinAlgError:
        return None
    t0 = tmpl.ravel()[idx]
    tsum = float(t0.sum())
    tmean = tsum / n
    tstd = float(np.sqrt(max(float(t0 @ t0) / n - tmean * tmean, 1e-12)))
    Jt0 = J @ t0
    Jsum = J @ np.ones(n, np.float32)
    Nm = np.array([[1 / s, 0, -cx / s], [0, 1 / s, -cy / s], [0, 0, 1]])
    Ni = np.array([[s, 0, cx], [0, s, cy], [0, 0, 1]])
    P = np.eye(3)
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    for _ in range(iters):
        iw = cv2.warpPerspective(real, P, (w, h), flags=flags, borderMode=cv2.BORDER_REPLICATE).ravel()[idx]
        m = float(iw.sum()) / n
        sd = float(np.sqrt(max(float(iw @ iw) / n - m * m, 1e-12)))
        g = tstd / sd
        # J @ (g * (iw - m) + tmean - t0), without forming the residual
        r = (g * (J @ iw) + (tmean - g * m) * Jsum - Jt0).astype(np.float64)
        dp = Hinv @ r
        dWi = _inv3(np.array([[1 + dp[0], dp[1], dp[2]], [dp[3], 1 + dp[4], dp[5]], [dp[6], dp[7], 1.0]]))
        if dWi is None:
            return None
        P = P @ Ni @ dWi @ Nm
        P /= P[2, 2]
        # largest corner motion of this update, in pixels
        if (abs(dp[0]) + abs(dp[1]) + abs(dp[2]) + abs(dp[3]) + abs(dp[4]) + abs(dp[5])
                + 2 * (abs(dp[6]) + abs(dp[7]))) * s < IC_EPS:
            break
    return P


_PHI = np.array([0.5 * math.erfc(z / math.sqrt(2.0)) for z in np.arange(-6, 6.001, 0.02)], np.float32)   # P(N > z)


def _proj(A):
    """(rows of A that are not flat, inverse of their Gram matrix): for projecting those rows out of a vector."""
    A = A[np.einsum('ij,ij->i', A, A) > 1e-6 * A.shape[1]]
    G = (A @ A.T).astype(np.float64)
    G += 1e-9 * np.trace(G) / len(G) * np.eye(len(G))
    return A, np.linalg.inv(G)


def _ic_align_dark(tmpl, real, mask, E, W0, *, grid=None, iters=10):
    """The plain alignment `W0` refined with the offset, the rows of `E` (the brightness outside each side) and the blur
    width (the template's Laplacian) solved along instead of normalised away, and the gain (the template itself) taken
    out of the Jacobian. Only one parameter moves: the size of the tag, about the centre of the crop. That is what a
    dark surround biases. The tilt, the shear and the shift stay as `W0` has them: moving them too lets the extra
    unknowns scatter them, and a small tag then picks the wrong one of its two pose solutions more often."""
    h, w = tmpl.shape
    idx, x, y, cx, cy, s = grid if grid is not None else _grid(mask)
    n = len(idx)
    if n < 50:
        return None
    gx = cv2.Sobel(tmpl, cv2.CV_32F, 1, 0, ksize=3).ravel()[idx] * np.float32(s / 8.0)
    gy = cv2.Sobel(tmpl, cv2.CV_32F, 0, 1, ksize=3).ravel()[idx] * np.float32(s / 8.0)
    J = gx * x + gy * y
    t0 = tmpl.ravel()[idx]
    lap = cv2.Laplacian(tmpl, cv2.CV_32F, ksize=3).ravel()[idx]
    A, Gi = _proj(np.vstack([np.ones((1, n), np.float32), E, lap[None]]))
    Gi32 = Gi.astype(np.float32)
    Jp = J - ((A @ J) @ Gi32) @ A
    t0p = t0 - ((A @ t0) @ Gi32) @ A
    tt = float(t0p @ t0p)
    Jp = Jp - (Jp @ t0p) / np.float32(max(tt, 1e-12)) * t0p      # the gain is solved along: no part of J along the template
    jj = float(Jp @ Jp) + 1e-9
    Nm = np.array([[1 / s, 0, -cx / s], [0, 1 / s, -cy / s], [0, 0, 1]])
    Ni = np.array([[s, 0, cx], [0, s, cy], [0, 0, 1]])
    P = W0 / W0[2, 2]
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    for _ in range(iters):
        iw = cv2.warpPerspective(real, P, (w, h), flags=flags, borderMode=cv2.BORDER_REPLICATE).ravel()[idx]
        qi = (A @ iw).astype(np.float64)
        ii = max(float(iw @ iw) - float(qi @ Gi @ qi), 1e-9)
        g = math.sqrt(tt / ii)
        d = g * float(Jp @ iw) / jj
        dWi = _inv3(np.array([[1 + d, 0, 0], [0, 1 + d, 0], [0, 0, 1.0]]))
        if dWi is None:
            return None
        P = P @ Ni @ dWi @ Nm
        P /= P[2, 2]
        if 2 * abs(d) * s < IC_EPS:
            break
    return P


def _dense_fine_first(gray, tag_id, H, mpx, sd, sigma, L, theta):
    """Round 0 at the full crop size (what the coarse-first shortcut skipped). Used when round 1 fails after a
    round 0 on the coarse gate model, so that the result is never less precise than without the shortcut.
    Returns the refined H, or the original H if this fails too."""
    m = _Model(gray, tag_id, H, mpx, sd)
    if not m.ok:
        return H
    m.L, m.theta = L * m.scale, theta
    H2 = m.align(sigma * m.scale)
    return H if H2 is None else H2


class _Reading(NamedTuple):
    """One blur reading refined by `_rounds`: pose `H`, its dense `fit`, blur `sigma` (image px), whether the last alignment was
    `align_dark`'s (`used`) and where it started (`pre`), the `score` after the rounds, the decimation `sd`. `ok` = usable."""
    ok: bool
    H: np.ndarray
    fit: float
    sigma: float
    used: bool
    pre: object
    score: float
    sd: float
    want_dark: object = None     # a trial reading: call it to learn whether the real one would end with `align_dark`'s (None: no)
    rescued: bool = False        # `ok` only because of `near` (#256)


_NEAR_GRID = np.array([[x, y] for x in np.linspace(1.0, M - 1.0, 5) for y in np.linspace(1.0, M - 1.0, 5)], np.float64).reshape(-1, 1, 2)


def _near(H, H1, mpx):
    """True when the poses `H` and `H1` put a grid of points over the tag no further apart than `NEAR_DIST` modules (RMS)."""
    a = cv2.perspectiveTransform(_NEAR_GRID, H).reshape(-1, 2)
    b = cv2.perspectiveTransform(_NEAR_GRID, H1).reshape(-1, 2)
    return float(np.sqrt(((a - b) ** 2).sum(1).mean())) <= NEAR_DIST * mpx


def _blur_shift(H, H1, mpx, sigma):
    """True when the dense pose `H1` differs from the saddle pose `H` the way blur does: the blur is at least `NEAR_BLUR`
    modules, `H1` spreads the grid out by at least `NEAR_GROW` modules (RMS, after taking out the shift) and the rest of
    the difference after an affine fit is at most `NEAR_WARP` modules (RMS). A shadow edge across the tag makes the fit
    bend in perspective and swap the two solutions instead, and does not pass."""
    if sigma < NEAR_BLUR * mpx:
        return False
    a = cv2.perspectiveTransform(_NEAR_GRID, H).reshape(-1, 2)
    b = cv2.perspectiveTransform(_NEAR_GRID, H1).reshape(-1, 2)
    df = (b - a) / mpx
    dq = (a - a.mean(0)) / mpx
    n2 = float((dq ** 2).sum())
    e = df - df.mean(0)
    grow = float((e * dq).sum()) / n2 * np.sqrt(n2 / len(dq))
    X = np.c_[dq, np.ones(len(dq))]
    rest = df - X @ np.linalg.lstsq(X, df, rcond=None)[0]
    return grow >= NEAR_GROW and float(np.sqrt((rest ** 2).sum(1).mean())) <= NEAR_WARP


def _rounds(gray, d, H, mpx, g, sigma, L, theta, fit, score, dark_ok=True, near=False):
    """The alignment rounds of `_dense` for one blur reading (`sigma`, `L` in image px, `theta`), starting at `H` with the
    gate model `g` and the gate's `fit`. Does not touch `d` except for reading `id` and `hamming`; returns a `_Reading`
    whose `ok` is False when the model does not explain the image well enough (the caller keeps the saddle solution)."""
    sg = g.scale
    sd = min(1.0, DEC_SIGMA / sigma)                             # a blurred image can be decimated
    H1 = H
    used, pre = False, None
    want_dark = None
    sigma0 = sigma
    coarse_first = False                                         # round 0 was done on the coarse gate model
    for it in range(ROUNDS):
        same_res = abs(sd / sg - 1.0) < 0.1 and (sd >= 0.8) == (sg >= 0.8)
        if it == 0 and ((L > 0 and sg < sd) or same_res):
            m = g              # same resolution as the gate, or (line blur only) the gate is coarser: reuse it
            coarse_first = not same_res
        else:
            m = _Model(gray, d.id, H1, mpx, sd)
        if not m.ok:
            if it > 0 and coarse_first:
                H1 = _dense_fine_first(gray, d.id, H, mpx, sd, sigma0, L, theta)
            break
        m.L, m.theta = L * m.scale, theta
        s = sigma * m.scale
        if it > 0:                                               # blur and pose refine each other
            m.set_line_base(0.8 * s)                             # one long line for all the sigmas below
            s, fit = m.blur_sigma(0.8 * s, 1.25 * s, 3)
            sigma = s / m.scale
            # a blur this wide (std >= BLUR_WIDE modules) erases the data modules, so the frame alone would carry
            # the correlation: such a fit may lift the score only if it is very good
            if fit >= BLUR_MIN_FIT[min(d.hamming, 1)] or sigma * sigma + L * L / 12.0 < (BLUR_WIDE * mpx) ** 2:
                score = max(score, fit)
        # last round: the dark surround must not pull the corners (a clipped image and the other aligner keep the
        # plain alignment). A straight blur is aligned like an isotropic one: its model, with the line, is what is solved
        dark = it == ROUNDS - 1 and not m.clipped and ALIGNER == "ic"
        if dark and not dark_ok:                                 # a trial reading (#248): plain alignment; what the real one would do is worked out only when asked
            want_dark = functools.partial(m.dark_on, s)
            dark = False
        H2 = m.align_dark(s) if dark else m.align(s)
        dark = dark and m.dark_on(s)                             # outside the gate `align_dark` is `align`: nothing to re-judge
        pre = H1                                                 # where the plain alignment would have started
        if H2 is None:
            if it > 0 and coarse_first:
                H1 = _dense_fine_first(gray, d.id, H, mpx, sd, sigma0, L, theta)
            break
        H1 = H2
        used = dark
    ok = not (H1 is H or fit < DENSE_MIN_FIT)       # else e.g. a shadow edge or an occluder: the model does not explain the image
    resc = False
    if near and not ok and H1 is not H and fit >= NEAR_FIT and _near(H, H1, mpx) and _blur_shift(H, H1, mpx, sigma):
        ok = resc = True     # a poor fit (dark surround) that still agrees with the saddle pose: the saddles are the biased ones (#256)
    return _Reading(ok, H1, fit, sigma, used, pre, score, sd, want_dark, resc)


def _finish(d, rd, L, theta, mpx):
    """Writes the reading `rd` into `d` (its `score` too, usable or not, as the rounds always did); returns H or None."""
    d.score = rd.score
    if not rd.ok:
        return None
    d.blur = (rd.sigma, L, theta)
    d.fit = rd.fit
    d._pre = (rd.pre, rd.H, mpx, rd.sd) if rd.used else None    # read by `_curved_corners`: the last alignment was `align_dark`'s
    return rd.H


def _dense(gray, d, H, mpx):
    """Pattern check, blur gate and - only for blurred or tiny tags - dense refinement.
    Saddle points drift under heavy blur because neighbouring modules bleed into the window; once
    the id is known the whole pattern is known, so fit it directly. Returns the refined H or None.

    When the gate takes a straight blur, that was seen from the saddle pose, and a strongly blurred tag with a poor
    pose looks straight (#248). So the straight reading is refined (its last round is `align_dark`'s since #253), the tag is also aligned as
    isotropic (a plain alignment, no `align_dark`), and the kind of blur is judged again from that pose. If no
    straight blur is taken there, the isotropic reading is returned (aligned again with `align_dark` when the surround
    is dark); otherwise the straight reading, as before. A straight reading that is clearly right (`LINE_CLEAR_*`) skips the
    second judgement. Without a straight gate the result is as before.
    Since #253 a straight reading is aligned with `align_dark` too, so its corners are no longer those of `align`, also on a
    white surround: the smear of the line can make a side of the quiet zone read dark, and the gate (`dark_on`) is judged on the
    model with its line. Tuning images (white, two seeds): 15 of the 287 straight readings had corners move (at most 0.56 px).
    The straight blur is looked for from `MOTION_FROM_DARK` (0.8 px), below `MOTION_FROM` (1.2 px) too. On a dark surround the
    blur reads low (the dark edge reads as blur), and a straight blur of a few px passes for a plain one (#253). A line of
    about 4 px reads at 1.1 to 1.25 px also on a white surround, so it was not looked at when the lower limit needed a dark one (#262).
    A tag that entered the search only below `MOTION_FROM` keeps the straight reading only when it fits better than the
    plain reading (fit and score); otherwise the plain reading is returned, as before (#253).
    `d.iso` is the gate's value from the first pose; `d._gate_line` records that the first gate took a straight blur."""
    sg = min(1.0, GATE_MPX / mpx)
    g = _Model(gray, d.id, H, mpx, sg)
    if not g.ok:
        return None
    sg = g.scale
    thr = max(DENSE_FROM * mpx, 0.6) * sg                        # model px
    s_thr = g.score(thr)
    s_lo = g.score(0.7 * thr)
    d.score = max(s_thr, s_lo)                                   # how well the whole pattern matches the image
    if s_lo >= s_thr:                                            # sharp enough: keep the saddle solution
        d.blur = (0.7 * thr / sg, 0.0, 0.0)
        return None
    sigma, sc = g.blur_sigma(thr, max(2 * thr, 0.6 * mpx * sg), 5, known=(s_thr, 0))
    d.iso = sc
    r = None
    if sc < MOTION_BELOW and sigma / sg >= MOTION_FROM_DARK:
        r = g.motion_search(sigma, sc, 0.5 * sg if sg < 1 else 0.5)
    score = d.score
    if r is None:
        rd = _rounds(gray, d, H, mpx, g, sigma / sg, 0.0, 0.0, sc, score, near=not d._weak)
        Hn = _finish(d, rd, 0.0, 0.0, mpx)
        d._resc = True if rd.rescued else None      # `_refine` puts the saddle reading here (#256)
        return Hn
    sig_line, L_line, th_line = r[0] / sg, g.L / sg, g.theta     # image px
    d._gate_line = L_line > 0.5
    line = _rounds(gray, d, H, mpx, g, sig_line, L_line, th_line, sc, score)       # the straight reading (its last alignment may be `align_dark`'s, #253)
    if (line.ok and line.fit > LINE_CLEAR_FIT and r[1] - sc > LINE_CLEAR_GAIN
            and MOTION_FROM <= sigma / sg < LINE_CLEAR_BLUR * mpx):     # clearly a line: no need to judge it again
        return _finish(d, line, L_line, th_line, mpx)
    iso = _rounds(gray, d, H, mpx, g, sigma / sg, 0.0, 0.0, sc, score, dark_ok=False)
    if iso.ok:
        g2 = _Model(gray, d.id, iso.H, mpx, sg)                  # the same judgement from the aligned pose
        if g2.ok:
            sg2 = g2.scale                                       # the model's scale follows the pose
            thr2 = max(DENSE_FROM * mpx, 0.6) * sg2
            s2, sc2 = g2.blur_sigma(thr2, max(2 * thr2, 0.6 * mpx * sg2), 5)
            if g2.motion_search(s2, sc2, 0.5 * sg2 if sg2 < 1 else 0.5, exists=True) is None:
                new_in = sigma / sg < MOTION_FROM                # searched only because sigma is below MOTION_FROM (#253, #262)
                if iso.want_dark is not None and iso.want_dark():     # the surround is dark: the last alignment is `align_dark`'s
                    full = _rounds(gray, d, H, mpx, g, sigma / sg, 0.0, 0.0, sc, score)
                    iso = full if (full.ok or new_in) else iso
                if new_in:                                       # back to the reading as it was: no straight-blur gate either
                    d._gate_line = False
                return _finish(d, iso, 0.0, 0.0, mpx)
    if sigma / sg < MOTION_FROM and not (line.ok and line.fit > iso.fit and line.score >= iso.score):
        # searched only because sigma is below MOTION_FROM (#253, #262), and the straight reading is not better: the reading as it was before.
        # `iso` has the fit and score of that reading (they are set before the last alignment); it is computed only when it is returned
        d._gate_line = False
        rd = _rounds(gray, d, H, mpx, g, sigma / sg, 0.0, 0.0, sc, score, near=not d._weak)
        Hn = _finish(d, rd, 0.0, 0.0, mpx)
        d._resc = True if rd.rescued else None      # `_refine` puts the saddle reading here (#256)
        return Hn
    return _finish(d, line, L_line, th_line, mpx)


def _homography(obj, pts):
    """Least-squares homography obj -> pts (inhomogeneous DLT on centred, scaled image points)."""
    X = obj.reshape(-1, 2).astype(np.float64)
    U = pts.reshape(-1, 2).astype(np.float64)
    c = U.mean(0)
    s = np.abs(U - c).max() + 1e-9
    u = (U - c) / s
    x, y = X[:, 0], X[:, 1]
    A = np.zeros((2 * len(X), 8))
    A[0::2, 0], A[0::2, 1], A[0::2, 2] = x, y, 1
    A[1::2, 3], A[1::2, 4], A[1::2, 5] = x, y, 1
    A[0::2, 6], A[0::2, 7] = -u[:, 0] * x, -u[:, 0] * y
    A[1::2, 6], A[1::2, 7] = -u[:, 1] * x, -u[:, 1] * y
    try:
        h = np.linalg.solve(A.T @ A, A.T @ u.reshape(-1))
    except np.linalg.LinAlgError:
        return None
    Hn = np.append(h, 1.0).reshape(3, 3)
    return np.array([[s, 0, c[0]], [0, s, c[1]], [0, 0, 1]]) @ Hn


def _fit(obj, pts, keep):
    H2 = _homography(obj[keep], pts[keep])
    if H2 is None:
        return None, keep
    res = np.linalg.norm(cv2.perspectiveTransform(obj, H2) - pts, axis=2).ravel()
    k2 = keep & (res < max(0.5, 3.0 * np.median(res[keep]) + 0.1))
    if k2.sum() == keep.sum():
        return H2, keep
    keep = k2
    if keep.sum() >= 6:
        H3 = _homography(obj[keep], pts[keep])
        if H3 is not None:
            H2 = H3
    return H2, keep


SKIP_SADDLE_MPX = 3.0   # below this module size go straight from the quad to the dense fit


def _saddle_fit(gray, obj, H):
    pts, keep = None, np.zeros(len(obj), bool)
    for _ in range(2):
        pts, keep = _measure(gray, H, obj)
        if keep.sum() < 6:
            break
        H2, keep = _fit(obj, pts, keep)
        if H2 is None:
            break
        H = H2
    return H, pts, keep


def _remeasure(gray, d, obj, meas):
    """Saddles measured once more at the final `H`, kept in `d._remeas` for `Detection.pose()` to ask when `_meas` gives
    no answer (#217). Only after the dense fit: when there is no `_meas` (first group) and the tag is blurred by less
    than `_PICK_BLUR2` modules, or when `_meas` lies `_PICK_STALE` modules or more from the final `H` (the saddles
    were measured before the dense fit moved `H`) and the blur is under `_PICK_BLUR`. Fewer than `_PICK_MIN_PTS` found: none.
    `_meas` and everything else stay as they were."""
    _, mpx, _ = _geom(d.H)
    bl = 0.0 if d.blur is None else float(np.sqrt(d.blur[0] ** 2 + d.blur[1] ** 2 / 12.0)) / mpx
    if meas is None:
        if not bl < _PICK_BLUR2:
            return
    else:
        mod, pt = meas
        pr = cv2.perspectiveTransform(mod.reshape(-1, 1, 2).astype(np.float64), d.H).reshape(-1, 2)
        if not (float(np.sqrt(((pt - pr) ** 2).sum(1).mean())) / mpx >= _PICK_STALE and bl < _PICK_BLUR):
            return
    pts, keep = _measure(gray, d.H, obj)
    if keep.sum() >= _PICK_MIN_PTS:
        d._remeas = (d.obj_modules[keep], pts[keep].reshape(-1, 2).astype(np.float64))


def _refine(gray, d):
    """Sub-pixel refinement at full resolution: two saddle passes with outlier rejection, then,
    only if the tag is strongly blurred relative to its module size, dense model alignment.
    Tags with very small modules skip the saddle passes (their saddles are not resolvable)."""
    obj = d.obj_modules.reshape(-1, 1, 2)
    H = d.H
    d._resc = None
    _, mpx, _ = _geom(H)
    if DENSE_FROM > 0 and mpx < SKIP_SADDLE_MPX:
        Hd = _dense(gray, d, H, mpx)
        if Hd is not None:
            if d._resc is True:          # taken by `near` only: keep the saddle reading, `pose_cov` checks the order of its two solutions (#256)
                Hs, ps, ks = _saddle_fit(gray, obj, H)
                if ps is None or ks.sum() < 6:
                    d._resc = (d.obj_modules, cv2.perspectiveTransform(obj, H).reshape(-1, 2).astype(np.float64), H, False)
                else:
                    d._resc = (d.obj_modules[ks], ps[ks].reshape(-1, 2).astype(np.float64), Hs, True)
            d.saddles = cv2.perspectiveTransform(obj, Hd).reshape(-1, 2)
            d.H = Hd
            _remeasure(gray, d, obj, None)
            return
    H, pts, keep = _saddle_fit(gray, obj, H)
    if pts is None or keep.sum() < 6:        # fall back to the coarse quad
        d.saddles = cv2.perspectiveTransform(obj, d.H).reshape(-1, 2)
        return
    measured = True         # `pts[keep]` are saddles read from the image (not points taken from a homography)
    if DENSE_FROM > 0 and mpx >= SKIP_SADDLE_MPX:
        _, mpx, _ = _geom(H)
        if mpx < SMALL_MPX:                  # small tag: saddles may have drifted; keep the better start
            thr = max(DENSE_FROM * mpx, 0.6)
            ma, mb = _Model(gray, d.id, H, mpx), _Model(gray, d.id, d.H, mpx)
            if ma.ok and mb.ok and mb.score(thr) > ma.score(thr):
                H = d.H
                pts = cv2.perspectiveTransform(obj, H).astype(np.float32)
                keep = np.ones(len(obj), bool)
                measured = False
        Hd = _dense(gray, d, H, mpx)
        if Hd is not None:
            if d._resc is True:          # taken by `near` only: keep the saddle reading, `pose_cov` checks the order of its two solutions (#256)
                d._resc = (d.obj_modules[keep], pts[keep].reshape(-1, 2).astype(np.float64), H, measured)
            # However far it moved: under a strong blur the saddles are what is off, by up to several modules (#178).
            # `fit` is measured before the last align, which moves the result by 0.15 module at most (measured)
            d.saddles = cv2.perspectiveTransform(obj, Hd).reshape(-1, 2)     # all saddles, consistent with the dense fit
            d.H = Hd
            if measured:        # keep what was measured: `pose()` uses it to tell the two plane solutions apart (#190)
                d._meas = (d.obj_modules[keep], pts[keep].reshape(-1, 2).astype(np.float64))
            _remeasure(gray, d, obj, d._meas)
            return
    d.saddles = pts[keep].reshape(-1, 2).astype(np.float64)
    d.obj_modules = d.obj_modules[keep]
    d.H = H
    if measured:
        d._meas = (d.obj_modules, d.saddles.copy())


def _dedupe(dets):
    out = []
    for d in dets:
        c = _plane_corners(d).mean(0)
        same = [i for i, o in enumerate(out) if o.id == d.id and np.linalg.norm(c - _plane_corners(o).mean(0)) <= 4]
        if not same:
            out.append(d)
        elif getattr(out[same[0]], "_weak", False) and not getattr(d, "_weak", False):
            out[same[0]] = d    # a detection that passed the frame check beats one that failed it at the same place
    return out


_REACQUIRE_MAX_GAP = 32     # redetect_every=0: longest gap between searches for a lost tag


_VOTE_WINDOW = 5
_VOTE_CURVED = 4.0       # added to a frame's vote for the branch the surface fit supports (#193), in log(rms ratio) units


def _rot_angle(r1, r2):
    R = cv2.Rodrigues(np.asarray(r1, float))[0] @ cv2.Rodrigues(np.asarray(r2, float))[0].T
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def _vote_step(prev, hist, rvecs, rms, ev=False):
    """One frame of the two-branch vote (#65). `prev`: [rA, rB] of the previous frame (or None), `hist`: per
    frame, log(rms of branch A / rms of branch B) for the last frames. `rvecs`, `rms`: the two solutions of
    this frame. Each solution is tied to the branch it is nearer in rotation (the pairing with the smaller
    sum wins); the branch with the smaller sum of log(rms) over the last 5 frames is chosen, a tie gives the
    first solution. Without a previous frame (`prev` is None) the first solution is returned (its log ratio
    is still put in `hist`). `ev`: the surface fit of this frame supports `rvecs[0]` (`Detection._poses_ev`, #193);
    then `_VOTE_CURVED` is added to that frame's value in favour of the branch `rvecs[0]` is tied to, so a sharp
    frame that sees the bend outweighs the plane's rms ratio, for as long as it stays in the window.
    Returns (index of the chosen solution, new prev, new hist)."""
    ia = 0
    if prev is not None:
        keep = _rot_angle(rvecs[0], prev[0]) + _rot_angle(rvecs[1], prev[1])
        swap = _rot_angle(rvecs[0], prev[1]) + _rot_angle(rvecs[1], prev[0])
        ia = 0 if keep <= swap else 1
    d = float(np.log(max(rms[ia], 1e-6) / max(rms[1 - ia], 1e-6)))     # < 0: branch A fits better
    if ev:
        d += -_VOTE_CURVED if ia == 0 else _VOTE_CURVED
    hist = (list(hist) + [d])[-_VOTE_WINDOW:]
    tot = sum(hist)
    if prev is None:
        k = 0
    else:
        k = ia if tot < 0 else (1 - ia if tot > 0 else 0)
    return k, [rvecs[ia], rvecs[1 - ia]], hist


_PRED_MAX_DEV = 0.04   # a read from the predicted outline may be this far (corner RMS / tag size in the image) from it


def _align_predicted(crop, quad, tag_id):
    """The predicted corners `quad` after aligning the pattern of `tag_id` to `crop` from there, or None."""
    H = cv2.getPerspectiveTransform(_SRC_SQ, quad.astype(np.float32))
    for _ in range(2):
        mpx = _geom(H)[1]
        if not mpx > 0:
            return None
        g = _Model(crop, tag_id, H, mpx, min(1.0, GATE_MPX / mpx))
        H = g.align(max(DENSE_FROM * mpx, 0.6) * g.scale) if g.ok else None
        if H is None or not np.isfinite(H).all():
            return None
    q = _geom(H)[0]
    return q if np.isfinite(q).all() and cv2.isContourConvex(q.astype(np.float32).reshape(-1, 1, 2)) else None


def _read_predicted(crop, quad, side, tag_id, curved=False):
    """Read `tag_id` in `crop` with the predicted corners `quad` as the only candidate, without looking for an outline
    (strong blur or an object over the frame breaks the outline, not the position the tracker expects).
    The crop is used at its own scale. A read that ends up far from the prediction is dropped.
    Near the limit of what can be read, corners a fraction of a module off are enough to lose the tag, so when nothing
    is read the corners are aligned to the image with the known pattern and read once more (#270). The distance is
    still taken from the prediction."""
    crop = np.ascontiguousarray(crop)

    def read(q):
        ds = detect(crop, work_size=max(crop.shape), small_tags="off", tilted=False,
                    _quads=([_quad_outline(q.astype(np.float64))], crop, 1.0, 1.0, np.zeros(crop.shape, np.uint8)),
                    curved=curved, _top=False)
        return [d for d in ds if d.id == tag_id
                and np.sqrt(((_plane_corners(d) - quad) ** 2).sum(1).mean()) <= _PRED_MAX_DEV * side]

    ds = read(quad)
    if not ds:
        q = _align_predicted(crop, quad, tag_id)
        if q is not None:
            ds = read(q)
    if curved:
        _curved_corners(crop, ds)      # only the reads that survive the prediction test
    return ds


_FAR_FINE_IDLE = 4          # Tracker: while nothing is tracked, the look at small quadrilaterals runs in one full-frame detection of this many (#201)

_RS_MIN_DEN = 0.2            # Tracker(rolling_shutter): a point whose two sightings are this close in time (frame intervals) gets no correction


def _hp(H, mod):
    """`mod` (n, 2) module coordinates through the homography `H`: (n, 2) pixels."""
    return cv2.perspectiveTransform(np.asarray(mod, np.float64).reshape(-1, 1, 2), H).reshape(-1, 2)


def _rs_velocity(H0, hist, r, h, mod):
    """Where each point of `mod` is going now, in px per frame interval, from the homographies of the last frames (rolling shutter,
    #223). `hist` = [(H1, dt1)] or [(H1, dt1), (H2, dt2)], newest first: `dt1` is the gap from H1's frame to this one, `dt2`
    the gap from H2's frame to H1's. `r` = readout time / frame interval, `h` = image height. Two sightings of one point are
    `dt` plus the difference of their rows times `r / h` apart. With two gaps the velocity is extrapolated (second order) to now;
    with one it is the mean velocity of the last gap. None when a sighting pair is too close in time (see `_RS_MIN_DEN`)."""
    (H1, dt1) = hist[0]
    x, y = _hp(H0, mod), _hp(H1, mod)
    den = dt1 + r * (x[:, 1:] - y[:, 1:]) / h
    if np.any(np.abs(den) < _RS_MIN_DEN):
        return None
    v = (x - y) / den
    if len(hist) == 1:
        return v
    (H2, dt2) = hist[1]
    z = _hp(H2, mod)
    den2 = dt2 + r * (y[:, 1:] - z[:, 1:]) / h
    if np.any(np.abs(den2) < _RS_MIN_DEN):
        return v
    u = (y - z) / den2
    return v + (v - u) * dt1 / (dt1 + dt2)


def _rs_corrected(d, hist, r, h):
    """A shallow copy of `d` whose saddles (and `_meas`, `_remeas`, `_resc`) are moved to the time the row of the tag's centre was read;
    `d` itself is not changed. `d` unchanged (returned as it is) when the velocity cannot be found."""
    yc = _hp(d.H, [[M / 2.0, M / 2.0]])[0, 1]
    e = copy.copy(d)

    def fix(mod, p):
        v = _rs_velocity(d.H, hist, r, h, mod)
        if v is None or not np.all(np.isfinite(v)):
            return None
        return p - (r * (p[:, 1] - yc) / h)[:, None] * v

    e.saddles = fix(d.obj_modules, d.saddles)
    if e.saddles is None:
        return d
    for a in ("_meas", "_remeas"):
        m = getattr(d, a, None)
        if m is not None:
            q = fix(m[0], m[1])
            if q is None:
                return d
            setattr(e, a, (m[0], q))
    rs = getattr(d, "_resc", None)
    if isinstance(rs, tuple):       # the saddle reading of a rescued dense reading (#256) is moved with the others
        q = fix(rs[0], rs[1])
        if q is None:
            return d
        e._resc = (rs[0], q, rs[2], rs[3])
    return e


class Tracker:
    """Video mode: once a tag is found, only a region around its last position is searched, so the
    per-frame cost no longer depends on the image resolution. A full-frame detection runs when a
    tracked tag is lost, when nothing is tracked, and every `redetect_every` frames (this is what
    picks up new tags). With `redetect_every=0` there is no periodic detection: new tags are not
    searched for on purpose (one that happens to be in view during a search for a lost tag is
    picked up too, but that is not guaranteed). A tag that was tracked and lost is looked for
    again with full-frame detections 1, 2, 4, ... frames apart (at most 32 apart, for as long as
    it stays lost), so it is picked up again after at most min(frames it was gone, 32) - 1 frames.
    `strong_blur` and `backlight` (default `None`: automatic, `False`: never) are passed on to the full-frame detections: one in
    which nothing was found gets the extra looks of `detect` (#212). While nothing is tracked these too run in only one frame
    of 4, see below. With `strong_blur=True`, `detect(..., strong_blur=True)` is used for the full-frame detections and for the
    second look in the crop (see `detect`). With `backlight=True`, `detect(..., backlight=True)` is used for the
    full-frame detections only (see `detect`).

    With `far_tags` (default `None`, same as `True`; `False` turns it off, #195), the full-frame detections use
    `detect(..., far_tags=True)`: a small tag far away is found in a frame in which a big tag is also read, not
    only in a frame with no tag. The crops never use it. With one tag in view it costs about +1 to 3 % on the mean
    time of a frame (720p, default `redetect_every`), all of it in the full-frame detections. A small tag that is
    found this way is then tracked like any other, and its crop is read in every frame (about +6 to 16 % on the mean
    with one big and one small tag, a rough figure).

    A tracked tag that is not found in its region is looked for once more in the same crop with
    `detect(..., occluded=True)` before falling back to a full-frame detection. This is the default
    (`occluded=None`, same as `True`); `occluded=False` turns it off
    (if the rescue succeeds, a finger over the frame no longer costs the track; if it fails, the tag is
    lost as before and a full-frame detection follows). The full-frame detections use the automatic look of
    `detect(..., occluded=None)` (a tag that is hidden from the start is found in a frame in which nothing else is;
    while nothing is tracked, in every 4th frame, as for `far_tags`); with `occluded=False` they do not.
    When a full-frame detection runs anyway (periodic, or for another lost tag) and misses a tracked tag,
    that tag's crop is looked at in the same way and what it gives is kept.

    If the crop gives nothing in both looks, the corners predicted from the last two frames are read as they are,
    without looking for an outline (#176): this keeps the track through a strong straight blur. Only a read with the
    same ID whose corners are within 4 % of the tag size of the prediction is used. This is the default
    (`predicted=None`, same as `True`); `predicted=False` turns it off. If the previous frame had wrong corners,
    the read can confirm them.

    The look of `far_tags` at small quadrilaterals of the full-resolution frame (#201) costs about as much as the rest of
    a full-frame detection, so while nothing is tracked it runs in the first frame and then only in every 4th frame
    (a tag that appears is found at most 3 frames later); while a tag is tracked, every full-frame detection runs it.

    With `K` and `size` (and optionally `dist`) the tracker also remembers, per ID, the two IPPE
    solutions of the last frames, and `pose(d)` returns the one a vote over the last 5 frames
    prefers (#65). The first frame of an ID (and any frame where the same ID is seen twice) gives
    the first IPPE solution, the same pose as `d.pose(K, dist, size)`; an ID that is missing from one `update()` loses its memory. `update()` returns the same detections
    with or without `K`. The vote is right more often than IPPE's first solution on synthetic
    video, not always: it can replace a correct first solution with a wrong one.

    `rolling_shutter` (default `None`: off; `0` is the same) corrects `pose()` for a camera that reads the image row by row
    (#223): the time to read the whole image from its top row to its bottom row, divided by the frame interval (positive for a
    camera that reads from the top, negative from the bottom; -1 to 1). The tag moves while it is read, which bends its image
    and tilts the pose. With it, `pose(d)` moves each saddle back to the time the row of the tag's centre was read, with
    the velocity that the homographies of the last two frames (one, for the second frame of an ID) give, and returns the pose of
    that moment. It needs `K` and `size`, and the image height is that of the `gray` given to `update()` (for a cropped image,
    pass the readout time of its rows only). The first frame of an ID, a frame after the ID was missing from one `update()`,
    and a frame with the same ID twice are not corrected. `update()` returns the same detections and `Detection.pose()`
    is the same: only `Tracker.pose()` changes. It assumes the
    motion goes on: for a tag that has just stopped, the pose is right without the correction and wrong with it (by about a quarter
    of the shift the uncorrected pose had while it moved); a sudden start keeps about a quarter of its shift, a turn back about a half. `update(gray, dt)`: `dt` is the number of
    frame intervals since the previous `update()` (2.0 after one dropped frame); without it a dropped frame doubles the
    velocity and the correction overshoots. It is not used for tracking.

    `work_size`: long side (px) of the work image of the full-frame detections (None: `auto_work_size`).
    `margin`: how far around the predicted position a tag is searched, as a fraction of its side (8 px more).
    `small_tags`: as in `detect`, for the full-frame detections only. `curved`: as in `detect`, for the
    full-frame detections and the crops (None: `CURVED`)."""

    def __init__(self, work_size=None, margin=0.6, redetect_every=30, small_tags=None, occluded=None,
                 K=None, dist=None, size=None, strong_blur=None, backlight=None, predicted=None, far_tags=None, curved=None, rolling_shutter=None):
        self.curved = CURVED if curved is None else bool(curved)    # #214; False: as before
        if rolling_shutter is not None:
            if (isinstance(rolling_shutter, (bool, np.bool_)) or not isinstance(rolling_shutter, (int, float, np.integer, np.floating))
                    or not math.isfinite(rolling_shutter) or abs(rolling_shutter) > 1):
                raise ValueError("rolling_shutter must be None or a real number from -1 to 1")
            if rolling_shutter != 0 and (K is None or size is None):
                raise ValueError("rolling_shutter needs K and size")
        self.rolling_shutter = 0.0 if rolling_shutter is None else float(rolling_shutter)   # #223
        self._rs = {}                         # id -> [(H, dt), ...] the last two frames, newest first, dt = gap to the frame before it
        self.far_tags = far_tags is None or bool(far_tags)     # small far tags next to a read tag (#195); False: never
        self.predicted = predicted is None or bool(predicted)  # last look at the predicted outline (#176); False: never
        self._step = {}                       # id -> how far each corner moved in the last frame
        self.occluded = occluded is None or bool(occluded)     # second look in the crop (#171), automatic look in full frames (#215); False: neither
        self.backlight = backlight
        self.strong_blur = strong_blur
        self.K, self.dist, self.size = K, dist, size
        self._mem, self._pose = {}, {}        # id -> (prev solutions, vote history, for each value whether the two solutions were apart); id(detection) -> (rvec, tvec)
        self._cov_src = {}                    # id(detection) -> what `pose_cov` needs (see `_update_poses`)
        self._shape = {}                      # id -> the last `_BEND_SHAPE_N` values of the bend-shape test (#245)
        self.work_size, self.margin, self.redetect_every = work_size, margin, redetect_every
        self.small_tags = small_tags          # used for full-frame detections only
        self.tracks, self.vel, self.n = [], {}, 0
        self._fine_n = -_FAR_FINE_IDLE        # frame of the last full-frame detection that looked for small quadrilaterals (#201)
        self.full_frames = 0
        self._lost, self._gap, self._next = set(), 1, 0   # redetect_every=0: lost ids, backoff

    def _roi(self, gray, prev):
        c = _plane_corners(prev) + self.vel.get(prev.id, 0.0)     # constant-velocity prediction
        lo, hi = c.min(0), c.max(0)
        side = float((hi - lo).max())
        pad = self.margin * side + 8
        x0, y0 = max(int(lo[0] - pad), 0), max(int(lo[1] - pad), 0)
        x1, y1 = min(int(hi[0] + pad) + 1, gray.shape[1]), min(int(hi[1] + pad) + 1, gray.shape[0])
        if x1 - x0 < 24 or y1 - y0 < 24:
            return None
        f = max(side / 64.0, 0.5)                                  # tag ~64 px wide in the work image
        if f >= 1.5:
            f = float(round(f))      # whole-number factor: cv2.resize keeps its fast integer area path (a big crop
                                     # with a fractional factor takes ~9 ms at 4K, ~0.5 ms with a whole number)
        crop, ws = gray[y0:y1, x0:x1], max(x1 - x0, y1 - y0) / f
        # The second readings of a bent sheet (#214) wait in `late` until every plane reading has failed, so a flat tag
        # with a part hidden is read as with curved=False.
        late = []
        ds = _aside([d for d in detect(crop, work_size=ws, small_tags="off", tilted=False, curved=self.curved, _top=None)
                     if d.id == prev.id], late)   # the crop is already scaled to the tag: no second look needed
        if not ds and (self.occluded or self.strong_blur):
            ds = [d for d in detect(crop, work_size=ws, small_tags="off", occluded=self.occluded, tilted=False,
                                    strong_blur=self.strong_blur, curved=False) if d.id == prev.id]
        if not ds and self.predicted:
            # each corner moves on by its own last step: a turning tag moves its corners differently
            ds = _read_predicted(crop, _plane_corners(prev) + self._step.get(prev.id, 0.0) - (x0, y0), side, prev.id,
                                 self.curved and not late)
        ds = (ds or late)[:1]
        if not ds:
            return None
        if self.curved:
            _curved_corners(crop, ds)      # only the one that is returned; not again if it was measured
        return _shift(ds[0], x0, y0)

    def update(self, gray, dt=1.0):
        """Detections of one video frame (list of Detection): the tracked tags are searched near their last position,
        the full frame when needed (see the class). `gray`: 2-D uint8 array. `dt`: frame intervals since the previous
        call (2.0 after one dropped frame); only the `rolling_shutter` correction uses it. Raises ValueError unless
        `dt` is a finite number above 0."""
        if isinstance(dt, (bool, np.bool_)) or not isinstance(dt, (int, float, np.integer, np.floating)) or not (math.isfinite(dt) and dt > 0):
            raise ValueError("dt must be a finite number above 0")
        self.n += 1
        search = bool(not self.redetect_every and self._lost and self.n >= self._next)
        out, full = [], (not self.tracks) or bool(self.redetect_every and self.n % self.redetect_every == 0) or search
        tried = []                       # what the crops gave in this frame, in the order of self.tracks
        if not full:
            for p in self.tracks:
                d = self._roi(gray, p)
                tried.append(d)
                if d is None:
                    full = True
                    break
                out.append(d)
        if full:
            self.full_frames += 1
            fine = bool(self.tracks) or self.n - self._fine_n >= _FAR_FINE_IDLE
            if fine:
                self._fine_n = self.n
            out = detect(gray, self.work_size, small_tags=self.small_tags, strong_blur=self.strong_blur,
                         backlight=self.backlight, far_tags=self.far_tags, _fine=fine,
                         occluded=None if self.occluded else False, curved=self.curved)
            if self.occluded or self.predicted:     # a tracked tag the full frame misses may still be found in its crop (#171, #176)
                seen = {d.id for d in out}
                for i, p in enumerate(self.tracks):
                    if p.id not in seen:
                        d = tried[i] if i < len(tried) else self._roi(gray, p)
                        if d is not None:
                            out.append(d)
            if not self.redetect_every:
                seen = {d.id for d in out}
                gone = {p.id for p in self.tracks} - seen
                self._lost = (self._lost - seen) | gone
                if gone:
                    self._gap = 1
                elif search:
                    self._gap = min(2 * self._gap, _REACQUIRE_MAX_GAP)
                self._next = self.n + self._gap
        prev = {p.id: p for p in self.tracks}
        self.vel = {d.id: _plane_corners(d).mean(0) - _plane_corners(prev[d.id]).mean(0) for d in out if d.id in prev}
        self._step = {d.id: _plane_corners(d) - _plane_corners(prev[d.id]) for d in out if d.id in prev}
        self.tracks = out
        if self.K is not None and self.size is not None:
            self._update_poses(out, gray.shape[0], float(dt))
        return out

    def _update_poses(self, out, h=None, dt=1.0):
        from ._cov import apart as _cov_apart
        self._pose = {}
        if not hasattr(self, "_shape"):       # a Tracker pickled before #245
            self._shape = {}
        self._cov_src = {}                    # id(detection) -> (detection the poses were solved from, solutions, chosen index, the vote window is split); an old pickle has 3
        count = {}
        for d in out:
            count[d.id] = count.get(d.id, 0) + 1
        r = self.rolling_shutter
        for d in out:
            e = d
            if r != 0.0 and count[d.id] == 1 and d.id in self._rs:
                old = self._rs[d.id]
                rh = [(old[0][0], dt)] + ([(old[1][0], old[0][1])] if len(old) > 1 else [])   # gap now-prev, then prev-prev2
                e = _rs_corrected(d, rh, r, h)
            bent = []
            qs = None if count[d.id] > 1 else self._shape.setdefault(d.id, [])
            sols, ev = e._poses_ev(self.K, self.dist, self.size, bent, qs)
            if len(sols) < 2 or count[d.id] > 1:     # one solution, or the same ID twice in this frame: no memory
                self._mem.pop(d.id, None)
                if count[d.id] > 1:
                    self._shape.pop(d.id, None)
                self._pose[id(d)] = bent[0] if bent else (sols[0][0], sols[0][1])
                self._cov_src[id(d)] = (e, sols, 0, False)
                continue
            prev, hist, *rest = self._mem.get(d.id, (None, []))
            apt = list(rest[0]) if rest and len(rest[0]) == len(hist) else [False] * len(hist)    # an old pickle has no record of which frames were apart: they do not vote on the split
            k, prev, hist = _vote_step(prev, hist, [s[0] for s in sols], [s[2] for s in sols], ev)
            here = _cov_apart(sols)
            apt = ([False] * len(hist) + apt + [here])[-len(hist):]       # one entry per value of `hist`, in the same call: they are kept, cut and dropped together
            far = [h for h, a in zip(hist, apt) if a]       # a frame whose two solutions are not apart in rotation has no tilt to vote on: its sign is noise
            split = bool(here and far and min(far) < 0 < max(far))    # the frames of the window that saw the two solutions apart do not all favour the same branch (`pose_cov` reports it)
            self._mem[d.id] = (prev, hist, apt)
            self._pose[id(d)] = bent[0] if bent else (sols[k][0], sols[k][1])    # a fitted surface goes before the vote
            self._cov_src[id(d)] = (e, sols, 0 if bent else k, split)    # a fitted surface: the plane solution `poses()` puts first
        for i in set(self._mem) - {d.id for d in out}:
            del self._mem[i]
        for i in set(self._shape) - {d.id for d in out}:
            del self._shape[i]
        if r != 0.0:
            new = {}
            for d in out:
                if count[d.id] == 1:
                    new[d.id] = [(d.H, dt)] + self._rs.get(d.id, [])[:1]
            self._rs = new

    def pose(self, d):
        """(rvec, tvec) of `d`, a detection returned by the last `update()`: the solution the vote over
        the last 5 frames prefers. Each frame's vote is the plane's log(rms ratio) of the two solutions; a sharp
        frame whose surface fit clearly supports one of them (the same test `pose()` uses, #190, #217) adds a fixed `_VOTE_CURVED`
        for it, until the frame leaves the window (#193). One vote is worth several frames of the plane's log(rms ratio), but
        not all: four or more frames of a plane that fits the other solution well can still outweigh it.
        The first frame of an ID (no memory) gives the first IPPE solution, the same
        pose as `d.pose(K, dist, size)`; so does an ID that appears twice in one frame, and its memory is dropped.
        Where `d.pose()` is the pose of a fitted cylinder (#231) that pose is returned in every frame, whatever the vote says
        (the vote still runs on the two plane solutions); the value can jump when that use starts or stops. Whether the cylinder is
        used also looks at how the curvature changes along the bend (#245): this test takes the median of the last 5 frames of
        the ID in which the cylinder passed the residual and ratio tests (a frame without one is not remembered), so a single
        noisy frame does not switch the cylinder off, and from the second frame on the choice can differ from `d.pose()`'s,
        which looks at its own frame only. The same lag shows when a cylinder turns into a gently waving sheet: the cylinder
        stays for about 2 frames until the median passes the limit.
        With `rolling_shutter` it is the pose at the time the row of the tag's centre was read, from the corrected saddles (see the class).
        Raises ValueError without `K` and `size`, or when `d` is not from the last `update()`."""
        if self.K is None or self.size is None:
            raise ValueError("Tracker.pose needs K and size")
        if not any(d is p for p in self.tracks) or id(d) not in self._pose:
            raise ValueError("d is not a detection returned by the last update()")
        return self._pose[id(d)]

    def pose_cov(self, d):
        """`(cov, ambiguous)` of the pose `pose(d)` returns (after the vote and the `rolling_shutter` correction), as
        `Detection.pose_cov` (a 6x6 covariance of a small rotation from the left and a shift, in camera axes). `ambiguous`
        is `Detection.pose_cov`'s test on this frame's two solutions, and also True while the frames of the vote window
        (the last 5) do not all favour the same branch: one frame that tips the vote the other way, or a long run
        of frames that fits the other branch better, is a sign that the tilt is not settled even when this frame alone
        looks clear. This is looked at only where this frame's two solutions are more than `AMB_ROT_DEG` apart in rotation, and only among the frames of the window whose two solutions were (a nearly frontal tag has two almost equal ones, and which is first is noise: so is the sign of that frame's vote). It can be True when the vote has settled the tilt. In a frame that returned the pose of a
        fitted surface (#231) it is around the plane solution nearer to that pose (`Detection.poses()[0]`). Computed when
        called. Raises ValueError as `pose()` does."""
        self.pose(d)
        from ._cov import pose_cov
        e, sols, k, *rest = self._cov_src[id(d)]       # a Tracker pickled before the vote window was checked has no 4th item
        C, amb = pose_cov(e, self.K, self.dist, self.size, sols, k)
        return C, bool(amb or (rest and rest[0]))


# Make st.lens.Fisheye / st.lens.Brown work after `import saddletag as st`. Importing the submodule sets the
# package attribute without binding the name `lens` here (detect has a parameter of that name).
importlib.import_module(".lens", __name__)
from .layout import Layout, LayoutPose  # noqa: F401
