"""#148: the numpy pre-test in _rescue_quad must not change its output (reference = the original brute-force loop)."""
import itertools
import math

import cv2
import numpy as np

import saddletag as st
from saddletag import _isect, _RESCUE_BB_ASP, _RESCUE_BB_MIN, _RESCUE_COL_ANG, _RESCUE_COL_OFF, _RESCUE_COVER, _RESCUE_EPS, _RESCUE_EPS_MIN, _RESCUE_NLINES, _RESCUE_SEG_MIN, _RESCUE_SUP, _RESCUE_TOL


def _ref_rescue_quad(cnt):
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
    for comb in itertools.combinations(range(len(lines)), 4):
        for order in ((0, 1, 2, 3), (0, 1, 3, 2), (0, 2, 1, 3)):
            ls = [lines[comb[o]] for o in order]
            pts = [_isect(ls[a - 1][:4], ls[a][:4]) for a in range(4)]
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


def _contours(rng):
    for _ in range(250):
        k = int(rng.integers(5, 14)); r = rng.uniform(15, 200)
        ang = np.sort(rng.uniform(0, 2 * np.pi, k)); rad = r * rng.uniform(0.6, 1.0, k)
        pts = np.stack([300 + rad * np.cos(ang), 300 + rad * np.sin(ang)], 1)
        if rng.random() < 0.5: pts = np.round(pts / 10) * 10      # axis-aligned: many parallel lines
        m = np.zeros((600, 600), np.uint8); cv2.fillPoly(m, [np.int32(pts).reshape(-1, 1, 2)], 255)
        for c in cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
            if len(c) >= 20: yield c


def test_rescue_quad_matches_reference():
    n = hits = 0
    for c in _contours(np.random.default_rng(3)):
        a, b = _ref_rescue_quad(c), st._rescue_quad(c)
        n += 1; hits += a is not None
        assert (a is None) == (b is None) and (a is None or np.array_equal(a, b))
    assert n > 100 and hits > 20
