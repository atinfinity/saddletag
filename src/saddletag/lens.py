"""Lens models for `detect(..., lens=...)`: a strongly distorting lens (wide angle, fisheye) is undone locally.

`detect(gray, lens=Fisheye(K))` first runs the normal detector, then takes a second look at each candidate
(the centre of each detection and up to MAX_CANDIDATES convex, textured blobs) in a crop rendered by a virtual
pinhole camera that looks along the candidate's ray. In that crop the tag is a plain perspective image again,
so the normal detector and its dense fit (one homography) apply. The points found there are mapped back to the
original pixels through the lens model.

Pixel convention: as everywhere in saddletag, integer coordinates are pixel centres.
"""
import numpy as np
import cv2

from . import _stretch

MAX_THETA = np.deg2rad(85.0)     # rays farther than this from the optical axis are not used (NaN)
MAX_CANDIDATES = 8               # blobs (largest first) that get a rectified second look per image
CROP_SCALE = 2.2                 # crop side = this x the diagonal of the candidate's bounding box ...
CROP_MAX = 512                   # ... at most this many pixels
CROP_MIN = 32
HULL_MIN = 0.7                   # a blob must fill this fraction of its convex hull
STEEP_CROPS = 3                  # tilted="steep": at most this many places of the image get a crop with the stretched look (#231) ...
STEEP_PLACES = 1                 # ... and in each crop, at most this many thin blobs
MAX_HAMMING = 1                  # a crop detection needing a 2-bit correction is dropped (misreads near the rim)
# A candidate whose narrow side (minimum-area rectangle) is below M * MIN_MODULE_PX pixels is not looked at again:
# its modules would be thinner than the detector's smallest module in that direction (seen almost edge-on),
# and decoding there can return a wrong ID (#60 sieve).
_CRIT = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 60, 1e-14)


def _check_K(K):
    if K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError(f"K must be a finite 3x3 camera matrix with positive fx and fy, got shape {K.shape}")


def check(lens):
    """Raise TypeError unless `lens` is a Brown or a Fisheye, ValueError if its K or dist is unusable."""
    if not isinstance(lens, (Brown, Fisheye)):
        raise TypeError(f"lens must be saddletag.lens.Fisheye(K) or saddletag.lens.Brown(K, dist), "
                        f"not {type(lens).__name__}")
    _check_K(lens.K)
    if isinstance(lens, Brown) and (lens.dist.size not in (4, 5, 8, 12, 14) or not np.isfinite(lens.dist).all()):
        raise ValueError(f"dist must hold 4, 5, 8, 12 or 14 finite coefficients, got {lens.dist.size}")


class Brown:
    """OpenCV's pinhole + Brown distortion model (`dist` as for cv2.projectPoints; None = no distortion)."""

    def __init__(self, K, dist=None):
        self.K = np.asarray(K, float)
        self.dist = np.zeros(5) if dist is None else np.asarray(dist, float).ravel()
        check(self)

    def project(self, P):
        """Camera-frame points (N, 3) -> pixels (N, 2); NaN behind the camera or beyond MAX_THETA."""
        P = np.asarray(P, float).reshape(-1, 3)
        uv = cv2.projectPoints(P.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.K, self.dist)[0].reshape(-1, 2)
        uv[np.arctan2(np.hypot(P[:, 0], P[:, 1]), P[:, 2]) >= MAX_THETA] = np.nan
        return uv

    def unproject(self, uv):
        """Pixels (N, 2) -> normalised coordinates (x/z, y/z)."""
        uv = np.ascontiguousarray(uv, np.float64).reshape(-1, 1, 2)
        return cv2.undistortPoints(uv, self.K, self.dist, None, None, None, _CRIT).reshape(-1, 2)

    def undistort(self, uv):
        """Pixels -> pixels of the distortion-free camera K: pass them to cv2.solvePnP(..., K, None)."""
        xy = self.unproject(uv)
        return xy @ self.K[:2, :2].T + self.K[:2, 2]


class Fisheye:
    """Equidistant fisheye (r = f * theta). Only the focal length K[0, 0] and the principal point are used."""

    def __init__(self, K):
        self.K = np.asarray(K, float)
        _check_K(self.K)
        self.f = float(self.K[0, 0])
        self.c = self.K[:2, 2].copy()

    def project(self, P):
        """Camera-frame points (N, 3) -> pixels (N, 2); NaN beyond MAX_THETA."""
        P = np.asarray(P, float).reshape(-1, 3)
        r = np.hypot(P[:, 0], P[:, 1])
        th = np.arctan2(r, P[:, 2])          # valid up to and beyond 90 degrees
        s = np.where(r > 1e-12, self.f * th / np.maximum(r, 1e-12), self.f / np.maximum(P[:, 2], 1e-12))
        uv = np.c_[P[:, 0] * s, P[:, 1] * s] + self.c
        uv[th >= MAX_THETA] = np.nan
        return uv

    def unproject(self, uv):
        """Pixels (N, 2) -> normalised coordinates (x/z, y/z); NaN beyond MAX_THETA."""
        d = np.asarray(uv, float).reshape(-1, 2) - self.c
        rd = np.hypot(d[:, 0], d[:, 1])
        th = rd / self.f
        bad = th >= MAX_THETA
        r = np.tan(np.where(bad, 0.0, th))
        k = np.where(rd > 1e-12, r / np.maximum(rd, 1e-12), 1.0 / self.f)
        xy = d * k[:, None]
        xy[bad] = np.nan
        return xy

    def undistort(self, uv):
        """Pixels -> pixels of the distortion-free camera K: pass them to cv2.solvePnP(..., K, None)."""
        xy = self.unproject(uv)
        return xy @ self.K[:2, :2].T + self.K[:2, 2]


# ------------------------------------------------------------------ virtual pinhole views
def _frame(z):
    """Rotation whose third column is z; its x axis follows the image x axis where possible."""
    a = np.array([1.0, 0, 0]) if abs(z[0]) < 0.999 else np.array([0, 1.0, 0])
    x = a - a.dot(z) * z
    x /= np.linalg.norm(x)
    return np.c_[x, np.cross(z, x), z]


def view(lens, center, diag):
    """Virtual pinhole looking along the ray of pixel `center`: (Rv, fv, S) or None.
    Its focal length fv matches the local magnification of the lens there; the crop is S x S pixels."""
    xy = lens.unproject(np.asarray(center, float).reshape(1, 2))[0]
    if not np.isfinite(xy).all():
        return None
    z = np.r_[xy, 1.0]
    z /= np.linalg.norm(z)
    Rv = _frame(z)
    e = 1e-3
    q = lens.project(np.array([[0, 0, 1.0], [e, 0, 1.0], [0, e, 1.0]]) @ Rv.T)
    if not np.isfinite(q).all():
        return None
    fv = float(np.sqrt(abs(np.linalg.det(np.c_[q[1] - q[0], q[2] - q[0]] / e))))
    if not fv > 1e-6:
        return None
    S = int(min(CROP_MAX, max(CROP_MIN, np.ceil(CROP_SCALE * diag))))
    return Rv, fv, S


def to_image(lens, v, p):
    """Crop pixels -> original pixels (NaN where the lens has no image)."""
    Rv, fv, S = v
    c = (S - 1) / 2.0
    p = np.asarray(p, float).reshape(-1, 2)
    return lens.project(np.c_[(p - c) / fv, np.ones(len(p))] @ Rv.T)


def render_view(gray, lens, v, fill=None):
    """The crop of view v (bilinear). Pixels without an image (outside the frame or beyond MAX_THETA) get `fill`
    (default: the median of gray)."""
    S = v[2]
    u, w = np.meshgrid(np.arange(S, dtype=np.float64), np.arange(S, dtype=np.float64))
    q = to_image(lens, v, np.c_[u.ravel(), w.ravel()])
    q = np.nan_to_num(q, nan=-1e4).astype(np.float32).reshape(S, S, 2)
    fill = float(np.median(gray)) if fill is None else fill
    return cv2.remap(gray, np.ascontiguousarray(q[..., 0]), np.ascontiguousarray(q[..., 1]), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=fill)


# ------------------------------------------------------------------ second look
def _blobs(gray, work_size):
    """(area, centre, diagonal, narrow side) of convex, textured blobs in the work image, in original pixels,
    largest first."""
    import saddletag as st
    h, w = gray.shape
    f = max(0.5, max(h, w) / float(work_size))
    if abs(f - 1.0) > 1e-3:
        small = cv2.resize(gray, (int(round(w / f)), int(round(h / f))),
                           interpolation=cv2.INTER_AREA if f > 1 else cv2.INTER_CUBIC)
    else:
        small = gray
    fx, fy = w / small.shape[1], h / small.shape[0]
    kc = st._contrast_scale(small)
    if kc < 1.0:
        adapt_c, min_std, src = max(st.ADAPT_C * kc, st.ADAPT_C_MIN), 14 * kc, cv2.blur(small, (3, 3))
    else:
        adapt_c, min_std, src = st.ADAPT_C, 14, small
    blk = max(15, (min(small.shape) // 12) | 1)
    b = cv2.adaptiveThreshold(src, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, blk, adapt_c)
    b = cv2.bitwise_and(b, cv2.threshold(cv2.blur(b, (3, 3)), 255 * 2.5 / 9, 255, cv2.THRESH_BINARY)[1])
    cs, _ = cv2.findContours(b, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        if len(c) < 4 * st.M * st.MIN_MODULE_PX:
            continue
        area = cv2.contourArea(c)
        hull = cv2.contourArea(cv2.convexHull(c))
        if hull <= 0 or area < HULL_MIN * hull:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        inner = small[by + bh // 4:by + bh - bh // 4, bx + bw // 4:bx + bw - bw // 4]
        if not inner.size or float(inner.std()) <= min_std:
            continue
        ctr = np.array([(bx + bw / 2.0) * fx - 0.5, (by + bh / 2.0) * fy - 0.5])
        narrow = min(cv2.minAreaRect(c)[1]) * max(fx, fy)
        out.append((area * fx * fy, ctr, float(np.hypot(bw * fx, bh * fy)), float(narrow)))
    out.sort(key=lambda a: -a[0])
    return out


def _center(d):
    return d.corners.mean(0)


def _diag(d):
    return float(np.linalg.norm(d.corners.max(0) - d.corners.min(0)))


def _narrow(pts):
    return float(min(cv2.minAreaRect(np.asarray(pts, np.float32).reshape(-1, 1, 2))[1]))


def _back(lens, v, d, sad, cor):
    """Put the crop detection `d` (read in view `v`) into the original pixels: `sad` and `cor` are its saddles and
    corners already mapped. False (and `d` unchanged) when no homography can be made of them."""
    Hm, _ = cv2.findHomography(d.obj_modules.astype(np.float64), sad, 0)
    if Hm is None:
        return False
    d.saddles, d.corners, d.H = sad, cor, Hm
    plane = getattr(d, "_plane", None)
    if plane is not None:
        p2 = to_image(lens, v, plane)          # the corners of the plane, kept apart from the measured edge (#214)
        d._plane = np.asarray(p2 if np.isfinite(p2).all() else cor).view(type(plane))
    meas = getattr(d, "_meas", None)
    rem = getattr(d, "_remeas", None)
    m = to_image(lens, v, meas[1]) if meas is not None else None
    m_ok = m is not None and np.isfinite(m).all()
    r = to_image(lens, v, rem[1]) if rem is not None else None
    r_ok = r is not None and np.isfinite(r).all()
    if meas is not None and rem is not None and not (m_ok and r_ok):
        m_ok = r_ok = False      # a stale `_meas` and its `_remeas` go together: when one is lost, keep neither
    if meas is not None:
        d._meas = (meas[0], m) if m_ok else None
    if rem is not None:
        d._remeas = (rem[0], r) if r_ok else None
    rs = getattr(d, "_resc", None)
    if isinstance(rs, tuple):       # the saddle reading of a rescued dense reading (#256): its points and its `H` go to the original pixels too
        q = to_image(lens, v, rs[1])
        Hq = cv2.findHomography(rs[0].astype(np.float64), q, 0)[0] if np.isfinite(q).all() and len(q) >= 4 else None
        d._resc = (rs[0], q, Hq, rs[3]) if Hq is not None else None
    return True


def _stretch_in_crop(lens, v, crop, c, dg, found):
    """`tilted="steep"` through a lens (#231): the crop `crop` of view `v` read nothing, so the stretched look
    (`_stretch.look`) is made in it, with the same conditions as without a lens (correlation, thinness) and the
    conditions of a crop (`MAX_HAMMING`, the centre near the candidate `c` of diagonal `dg`). What it reads goes, in the
    original pixels, to the list `found`."""
    import saddletag as st
    kc = st._contrast_scale(crop)
    got = _stretch.look(crop, st.detect, kc, [], STEEP_PLACES, st.STEEP_LEVELS, st.STEEP_MIN_SCORE0, st.STEEP_MIN_SCORE2,
                        st.STEEP_MIN_ASPECT)
    for d in got:
        if d.hamming > MAX_HAMMING:
            continue
        sad = to_image(lens, v, d.saddles)
        cor = to_image(lens, v, d.corners)
        if not (np.isfinite(sad).all() and np.isfinite(cor).all()) or np.linalg.norm(cor.mean(0) - c) > 0.5 * dg:
            continue
        if _back(lens, v, d, sad, cor):
            found.append(d)


def relook(gray, dets, lens, work_size=None, late=None, steep=None, **kw):
    """Second look through `lens` (see the module docstring). `dets` are the normal detections of `gray`;
    `kw` are passed on to `detect` for the crops. A crop keeps only a detection whose centre lies within half the
    candidate's diagonal of the candidate's centre, and only one with `hamming <= MAX_HAMMING`. Returns the merged list: a crop detection replaces a normal one
    of the same ID whose centre lies within a quarter of its diagonal; normal detections without a crop result
    are kept as they are.

    In a detection from a crop, `saddles` and `corners` are mapped back to the original pixels; `H` is the
    least-squares homography from `obj_modules` to the mapped saddles (an approximation: under a distorting lens
    no homography is exact); `blur`, `score`, `iso` and `fit` refer to the crop.

    `steep` (#231, `detect(..., tilted="steep")`): a list, or None for no such look. The thin places of fine texture that no detection
    (of `dets` or of `late`) covers (at most `STEEP_CROPS`; a tag seen at a very flat angle makes no blob of its own) get a view of their own,
    unless a crop above read something at that place, and in it the stretched look (`_stretch.look`; no plain look is made there). What it
    reads goes to the list `steep`, in the original pixels, and nowhere else: the returned list and `late` are what they are without it.
    `_add_steep` joins the list to the final result once everything else is in.

    `late` (#214): the list of the second readings of a bent sheet that `detect` made of `gray` (a list, changed in
    place). They only add to the plane readings: what is looked at and what is replaced follows `dets` alone, as without
    `curved`; a second reading that a crop makes goes to `late`, never into the returned list. Each of `late` that the
    looks at `dets` and the blobs did not cover is looked at as a candidate of its own, after them; one that no crop
    reads again stays as it is."""
    import saddletag as st
    if work_size is None:
        work_size = st.auto_work_size(*gray.shape[:2])
    thin = st.M * st.MIN_MODULE_PX
    cands = [(_center(d), _diag(d)) for d in dets if _narrow(d.corners) >= thin]
    blobs = []
    for _, c, dg, narrow in _blobs(gray, work_size):
        if len(blobs) >= MAX_CANDIDATES:
            break
        if narrow < thin:
            continue
        if any(np.linalg.norm(c - c2) < 0.25 * max(dg, d2) for c2, d2 in cands + blobs):
            continue                                    # same place as a detection or a larger blob
        blobs.append((c, dg))
    seen = cands + blobs
    extra = []
    for d in late or ():
        c, dg = _center(d), _diag(d)
        if _narrow(d.corners) >= thin and not any(np.linalg.norm(c - c2) < 0.25 * max(dg, d2) for c2, d2 in seen + extra):
            extra.append((c, dg))
    new, again = [], []
    readat = []
    fill = None                                         # the median of gray, the same for every crop: measured once
    for n, (c, dg) in enumerate(cands + blobs + extra):
        v = view(lens, c, dg)
        if v is None:
            continue
        fill = float(np.median(gray)) if fill is None else fill
        crop = render_view(gray, lens, v, fill)
        # the second readings of the crop come apart from the plane readings before the corners are measured
        got = st.detect(crop, work_size=max(crop.shape), tilted=False, _top=False, **kw)
        second = []
        plain = st._aside(got, second)
        read = 0
        if (st.CURVED if kw.get("curved") is None else kw["curved"]) and kw.get("refine", True):
            st._curved_corners(crop, plain)
        # candidates of `extra` take the plane readings of their crop as second readings: they add to `dets` only
        for d, sink in [(d, new if n < len(cands) + len(blobs) else again) for d in plain] + [(d, again) for d in second]:
            if d.hamming > MAX_HAMMING:
                continue
            sad = to_image(lens, v, d.saddles)
            cor = to_image(lens, v, d.corners)
            if not (np.isfinite(sad).all() and np.isfinite(cor).all()):
                continue
            if np.linalg.norm(cor.mean(0) - c) > 0.5 * dg:
                continue          # each crop answers for its own candidate only (a tag near the rim is seen obliquely)
            if not _back(lens, v, d, sad, cor):
                continue
            read += 1
            if any(o.id == d.id and np.linalg.norm(_center(o) - _center(d)) < 0.25 * _diag(o) for o in sink):
                continue
            sink.append(d)
        if read:
            readat.append((c, dg))
    if steep is not None:
        # the stretched look, in the crops of the thin places of fine texture (as without a lens) that no detection covers: a
        # tag seen so flatly that it makes no blob of its own is there. Not at a crop that read something.
        for _, c, _, sides in _stretch.places(gray, [st._plane_corners(d) for d in list(dets) + list(late or ())], STEEP_CROPS):
            dg = float(np.hypot(*sides))
            v = None if any(np.linalg.norm(c - c2) < 0.25 * max(dg, d2) for c2, d2 in readat) else view(lens, c, dg)
            if v is not None:
                fill = float(np.median(gray)) if fill is None else fill
                _stretch_in_crop(lens, v, render_view(gray, lens, v, fill), c, dg, steep)
    keep = [o for o in dets if not any(d.id == o.id and np.linalg.norm(_center(o) - _center(d)) < 0.25 * _diag(o)
                                       for d in new)]
    if late is not None:
        late[:] = again + [o for o in late if not any(d.id == o.id and np.linalg.norm(_center(o) - _center(d)) < 0.25 * _diag(o)
                                                      for d in again)]
    out = new + keep
    return out


def _add_steep(out, found):
    """The reads `found` of the look of `relook(steep=...)` that `out` (the whole result of `detect`, every other look and the
    second readings in) does not have: not on a tag of `out` (a margin of 4 px, as without a lens), not of the same ID as one of `out`
    or of the reads kept before it, whose centre lies within a quarter of its diagonal. Returned in the order of `found`; `detect` puts
    them at the end of its result."""
    import saddletag as st
    quads = [st._plane_corners(o) for o in out]
    added = []
    for d in found:
        if _stretch.on_tag(d.corners.mean(0), quads, 4):
            continue
        if any(d.id == o.id and np.linalg.norm(_center(o) - _center(d)) < 0.25 * _diag(o) for o in list(out) + added):
            continue
        added.append(d)
    return added
