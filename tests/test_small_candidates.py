"""small_tags="auto" (#128): the second look is limited to outer outlines of dark blobs with a busy pattern.
Synthetic only; "thorough" must stay as it was."""
import cv2
import numpy as np

import saddletag as st
from saddletag import render as rd

W, H = 1280, 720
F = 920.0
K = np.array([[F, 0, W / 2 - .5], [0, F, H / 2 - .5], [0, 0, 1]])


def _frames(n, dist=2.5, seed=5):
    rng = np.random.default_rng(seed)
    bg = rd.background(W, H, rng)
    out = []
    for _ in range(n):
        R, t = rd.pose_from(dist, rng.uniform(0, 40), rng.uniform(0, 360), rng.uniform(0, 360),
                            (rng.uniform(-.2, .2) * dist, rng.uniform(-.1, .1) * dist))
        sid = int(rng.integers(0, len(st.CODES)))
        out.append((sid, rd.render(st.module_matrix(sid), 0.1, K, R, t, bg, rng, 0.7, 2.0)[0]))
    return out


def test_outer_outline_is_negative_and_hole_positive():
    img = np.full((40, 40), 255, np.uint8)
    img[10:30, 10:30] = 0
    img[17:23, 17:23] = 255                          # a hole in the dark square
    binary = 255 - img
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    signs = sorted(np.sign(cv2.contourArea(c, True)) for c in contours)
    assert signs == [-1.0, 1.0]


def test_crossings_counts_changes_on_four_lines():
    b = np.zeros((30, 30), np.uint8)
    assert st._crossings(b, 0, 0, 30, 30) == 0
    b[:, ::2] = 1                                    # 29 changes along each of the 2 rows, none along the columns
    assert st._crossings(b, 0, 0, 30, 30) == 2 * 29
    b = np.zeros((30, 30), np.uint8)
    b[10, 5:9] = 1                                   # a short run on the row at 1/3: 2 changes
    assert st._crossings(b, 0, 0, 30, 30) == 2


def test_small_tag_found_without_another_id():
    found = 0
    frames = _frames(8)
    for sid, img in frames:
        ids = {d.id for d in st.detect(img)}
        assert ids <= {sid}
        found += sid in ids
    assert found >= 7


def test_few_second_looks_without_a_tag(monkeypatch):
    calls = []
    orig = st.detect

    def counting(*a, **k):
        if k.get("small_tags") == "off":
            calls.append(1)
        return orig(*a, **k)

    rng = np.random.default_rng(3)
    imgs = [rd.background(W, H, rng) for _ in range(5)]
    monkeypatch.setattr(st, "detect", counting)
    for img in imgs:
        assert orig(img, tilted=False) == []
    assert len(calls) <= len(imgs)          # main: about 4 per frame
    calls.clear()
    for img in imgs:
        assert orig(img, strong_blur=False, backlight=False, far_tags=False) == []
    assert len(calls) <= len(imgs) * (1 + st.TILT_AUTO_MAX + 1)    # #142: TILT_AUTO_MAX more on a frame with no detection; #215: and 1 nested look
    calls.clear()
    for img in imgs:
        assert orig(img, strong_blur=False, backlight=False, far_tags=False, occluded=False) == []
    assert len(calls) <= len(imgs) * (1 + st.TILT_AUTO_MAX)    # without the automatic rescue the limit of #142 holds


def test_thorough_contains_auto():
    for sid, img in _frames(6, seed=7):
        auto = {d.id for d in st.detect(img, small_tags="auto")}
        thorough = {d.id for d in st.detect(img, small_tags="thorough")}
        assert auto <= thorough


def test_glare_tag_found_through_a_hole():
    """lcd+glare images that the default finds but small_tags="off" does not (found through a hole outline)."""
    import pathlib
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "benchmarks"))
    import eval_uneven as ev
    bg = rd.background(ev.W, ev.H, np.random.default_rng(ev.BG_SEED))
    got = 0
    for sid, img, *_ in ev.condition_images(bg, "lcd+glare", 1.0, 60, 40, seed=109):
        ids = {d.id for d in st.detect(img)}
        assert ids <= {sid}
        if sid not in {d.id for d in st.detect(img, small_tags="off")}:
            got += sid in ids
    assert got >= 5
