"""Synthetic camera renderer: supersampled perspective warp + lens blur + over-exposure + noise."""
import numpy as np
import cv2

SS = 4          # supersampling factor
PPM = 48        # source pixels per module
QUIET = 2       # quiet zone (modules) of white paper around the tag


def background(w, h, rng, clutter=True):
    bg = np.full((h, w), 120, np.uint8)
    if clutter:
        for _ in range(60):
            x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
            ww, hh = int(rng.integers(10, 200)), int(rng.integers(10, 200))
            cv2.rectangle(bg, (x, y), (x + ww, y + hh), int(rng.integers(20, 235)), -1)
        for _ in range(40):
            p = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            cv2.putText(bg, "fiducial 0123", p, cv2.FONT_HERSHEY_SIMPLEX, float(rng.uniform(0.4, 1.5)),
                        int(rng.integers(0, 255)), 2)
        bg = cv2.GaussianBlur(bg, (0, 0), 1.0)
    return bg


def pose_from(dist, tilt_deg, azim_deg, roll_deg, offset=(0.0, 0.0)):
    """Tag pose in the camera frame. tilt = angle between tag normal and optical axis."""
    t, a, r = np.deg2rad([tilt_deg, azim_deg, roll_deg])
    axis = np.array([np.cos(a), np.sin(a), 0.0])
    R1, _ = cv2.Rodrigues(axis * t)
    R2, _ = cv2.Rodrigues(np.array([0, 0, 1.0]) * r)
    R = R1 @ R2
    tvec = np.array([offset[0], offset[1], dist], float)
    return R, tvec


def render(modules, size, K, R, tvec, bg, rng, blur=0.7, noise=2.0, gain=1.0,
           white=215, black=30, occ=None):
    """modules: k x k array (1 white / 0 black) of the tag incl. border; `size` = outer edge length."""
    k = modules.shape[0]
    src = np.kron(np.pad(modules, QUIET, constant_values=1),
                  np.ones((PPM, PPM), np.uint8))
    src = (src * (white - black) + black).astype(np.uint8)
    if occ is not None:      # occluder (x0, y0, x1, y1, gray) in tag units: 0..1 spans the outer edge
        o = [int(round((v * k + QUIET) * PPM)) for v in occ[:4]]
        cv2.rectangle(src, (max(o[0], 0), max(o[1], 0)), (o[2] - 1, o[3] - 1), int(occ[4]), -1)
    # src px -> modules -> metres -> camera px
    S = np.array([[1.0 / PPM, 0, 0.5 / PPM - QUIET], [0, 1.0 / PPM, 0.5 / PPM - QUIET], [0, 0, 1]])
    Mm = np.array([[size / k, 0, -size / 2], [0, size / k, -size / 2], [0, 0, 1]])
    Hc = K @ np.c_[R[:, 0], R[:, 1], tvec] @ Mm            # modules -> image px
    H = Hc @ S
    hs, ws = src.shape
    cs = cv2.perspectiveTransform(np.float64([[[0, 0], [ws, 0], [ws, hs], [0, hs]]]) - 0.5, H)[0]
    hh, ww = bg.shape
    pad = int(6 + 4 * blur)
    x0 = int(max(0, np.floor(cs[:, 0].min()) - pad)); y0 = int(max(0, np.floor(cs[:, 1].min()) - pad))
    x1 = int(min(ww, np.ceil(cs[:, 0].max()) + pad)); y1 = int(min(hh, np.ceil(cs[:, 1].max()) + pad))
    cw, ch = x1 - x0, y1 - y0
    crop = None
    if cw > 0 and ch > 0:        # else the tag is entirely off screen: draw nothing
        A = np.array([[SS, 0, (SS - 1) / 2.0], [0, SS, (SS - 1) / 2.0], [0, 0, 1]])
        T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])
        Hh = A @ T @ H
        hi = cv2.resize(bg[y0:y1, x0:x1], (cw * SS, ch * SS), interpolation=cv2.INTER_LINEAR)
        cv2.warpPerspective(src, Hh, (cw * SS, ch * SS), dst=hi, flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_TRANSPARENT)
        if blur > 0:
            hi = cv2.GaussianBlur(hi, (0, 0), blur * SS)
        if gain != 1.0:                                           # over-exposure: saturate AFTER the lens blur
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
    return img, Hc
