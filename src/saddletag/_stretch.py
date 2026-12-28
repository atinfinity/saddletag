"""The look of `detect(..., tilted="steep")` (#231): a tag seen at a very flat angle, read in a crop that is stretched
so that the thin direction is as wide as the long one."""
import cv2
import numpy as np

T = 9              # fine-texture strength (grey levels, |image - blur| smoothed at half size) that counts as texture
OPEN = 5           # the texture mask is opened with an ellipse of this size
ASPECT = 1.5       # a blob must be this many times longer than wide
FILL = 0.6         # ... and fill this much of its rectangle
LONG = 300         # long side (px, full resolution) at most
MIN_SIDE = 24      # ... and at least; an image with a shorter side has no such blob
SIDE = 96          # the tag's side in the crop (px)
MARGIN = 2.2       # the crop is this many tag sides wide
RANGE = 20         # a crop whose middle spans less than this many grey levels gets no threshold look


def _map(A, p):
    return cv2.perspectiveTransform(np.asarray(p, np.float64).reshape(-1, 1, 2), A).reshape(-1, 2)


def on_tag(p, quads, margin=0):
    """Whether the point `p` is in one of the quadrilaterals `quads`, or at most `margin` px outside it."""
    p = float(p[0]), float(p[1])
    return any(cv2.pointPolygonTest(np.float32(q), p, True) >= -margin for q in quads)


def places(gray, found=(), most=4):
    """(rank, centre, axes, side lengths) of the thin blobs of dense fine texture, full-resolution px: the best `most`,
    not on a tag of `found` (a list of quadrilaterals)."""
    d = cv2.absdiff(gray, cv2.blur(gray, (5, 5)))
    q = cv2.blur(cv2.resize(d, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), (3, 3))
    m = cv2.threshold(q, T, 255, cv2.THRESH_BINARY)[1]
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN, OPEN)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
    ln = np.maximum(stats[:, 2], stats[:, 3]) * 2
    res = []
    for i in np.nonzero((stats[:, 4] >= 30) & (ln <= LONG) & (ln >= MIN_SIDE))[0]:
        if i == 0:
            continue
        x, y, w, h, _ = stats[i]
        mk = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
        mo = cv2.moments(mk, True)
        s, V = np.linalg.eigh(np.array([[mo["mu20"], mo["mu11"]], [mo["mu11"], mo["mu02"]]]) / mo["m00"])
        s = np.sqrt(np.maximum(s, 0.05) * 12)
        if s[1] < ASPECT * s[0] or mo["m00"] < FILL * s[0] * s[1]:
            continue
        c = (np.array([mo["m10"], mo["m01"]]) / mo["m00"] + (x, y) + 0.5) * 2 - 0.5
        if on_tag(c, found):
            continue
        res.append((cv2.mean(q[y:y + h, x:x + w], mk)[0] * min(s[0], 24) ** 0.5, c, V, 2 * s))
    return sorted(res, key=lambda r: -r[0])[:most]


def _aspect(q):
    """How thin the quadrilateral `q` is: the ratio of the two principal axes of its four corners (1 for a square seen
    from the front or turned in its plane; about 1 / cos(angle) for one tilted by that angle, whatever the direction of
    the tilt: a tag tilted about a diagonal has four sides of nearly the same length)."""
    s = np.linalg.svd(q - q.mean(0), compute_uv=False)
    return float(s[0] / max(s[1], 1e-9))


def look(gray, detect, kc, found, most, levels, min0, min2, min_aspect):
    """The tags read in stretched crops of the thin blobs of `gray`, in the coordinates of `gray`. `detect` is the
    detector (called on the crops), `kc` its contrast scale, `found` the quadrilaterals already read; `most`, `levels`,
    `min0`, `min2` and `min_aspect` are STEEP_MAX, STEEP_LEVELS, STEEP_MIN_SCORE0, STEEP_MIN_SCORE2 and
    STEEP_MIN_ASPECT."""
    if min(gray.shape) < MIN_SIDE:
        return []
    def sure(d):
        return d.score is None or d.score >= (min2 if d.hamming >= 1 else min0)

    out = []
    n = int(SIDE * MARGIN)
    c0 = (n - 1) / 2
    kw = dict(work_size=n, small_tags="off", tilted=False, curved=False, _top=False, _exact=True)
    for _, c, V, s in places(gray, found, most):
        A = np.eye(3)
        A[:2, :2] = np.diag(SIDE / s) @ V.T
        if np.linalg.det(A) < 0:
            A[0] *= -1
        A[:2, 2] = c0 - A[:2, :2] @ c
        crop = cv2.warpAffine(gray, A[:2], (n, n), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        ds = [d for d in detect(crop, _k=kc, **kw) if sure(d)]
        if not ds:
            a = (n - SIDE) // 2
            lo, hi = np.percentile(crop[a:n - a, a:n - a], (4, 97))
            for f in levels if hi - lo >= RANGE else ():
                b = ((crop < lo + f * (hi - lo)) * 255).astype(np.uint8)
                q = [x for x in cv2.findContours(b, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]
                     if 2 * SIDE < len(x) < 6 * SIDE and cv2.pointPolygonTest(x, (c0, c0), False) > 0
                     and len(cv2.approxPolyDP(x, 0.03 * len(x), True)) == 4]
                if q:
                    ds = [d for d in detect(crop, _quads=(q, crop, 1.0, 1.0, b), **kw) if sure(d)]
                if ds:
                    break
        Ai = np.linalg.inv(A)
        for d in ds:
            d.H = Ai @ d.H
            d.H = d.H / d.H[2, 2]
            d.saddles = _map(Ai, d.saddles)
            d.corners = _map(Ai, d.corners)
            if _aspect(d.corners) < min_aspect:
                continue            # not thin in the image: a small tag seen from the front is not for this look
            for name in ("_meas", "_remeas"):
                v = getattr(d, name, None)
                if v is not None:
                    setattr(d, name, (v[0], _map(Ai, v[1])))
            rs = getattr(d, "_resc", None)
            if isinstance(rs, tuple):       # the saddle reading of a rescued dense reading (#256): in the same pixels as `saddles`
                Hs = Ai @ rs[2]
                d._resc = (rs[0], _map(Ai, rs[1]), Hs / Hs[2, 2], rs[3])
            d._plane = None
            d.blur = d.iso = None       # measured in the stretched crop: not a blur of the image
            out.append(d)
    return out
