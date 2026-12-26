"""#162: the synthetic backlit-paper images of benchmarks/eval_backlight.py (small 640x360 images)."""
import importlib.util
import json
import pathlib

import cv2
import numpy as np
import pytest

import saddletag as st

_spec = importlib.util.spec_from_file_location(
    "eval_backlight", pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "eval_backlight.py")
eb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eb)

W, H = 640, 360


def _scene(layout="behind", size=96, tilt=0, i=0):
    r = np.random.default_rng(np.random.SeedSequence([162, eb.LAYOUTS.index(layout), size, tilt, i]))
    return eb.scene(r, W, H, size, tilt, layout), r


def _img(sc, level, seed=0, tid=3):
    return eb.make_image(sc, st.module_matrix(tid), eb.LEVEL[level], np.random.default_rng(seed))


def _white_img(sc, level, seed=0):
    return eb.make_image(sc, np.ones((10, 10), np.uint8), eb.LEVEL[level], np.random.default_rng(seed))


def _white_median(sc, level):
    img = _white_img(sc, level)
    m = cv2.fillConvexPoly(np.zeros(img.shape, np.uint8), np.round(eb.tag_quad(sc) * 0.5 + sc["center"] * 0.5).astype(np.int32), 1)
    return float(np.median(img[m > 0]))


def _black_mean(sc, level):
    img = eb.make_image(sc, np.zeros((10, 10), np.uint8), eb.LEVEL[level], np.random.default_rng(0)).astype(float)
    m = cv2.fillConvexPoly(np.zeros(img.shape, np.uint8), np.round(eb.tag_quad(sc) * 0.5 + sc["center"] * 0.5).astype(np.int32), 1)
    return float(img[m > 0].mean())


def test_deterministic_and_scene_shared():
    sc1, _ = _scene(i=1)
    sc2, _ = _scene(i=1)
    assert np.array_equal(_img(sc1, "EV-4"), _img(sc2, "EV-4"))
    sc3, _ = _scene(i=2)
    assert not np.array_equal(_img(sc1, "EV-4"), _img(sc3, "EV-4"))
    assert sc1["win"]["rect"] == sc2["win"]["rect"] and sc1["win"]["rect"] != sc3["win"]["rect"]
    # the scene does not depend on the level or on the method (the ID is drawn after the scene)
    r = np.random.default_rng(np.random.SeedSequence([162, 0, 96, 0, 1]))
    sc4 = eb.scene(r, W, H, 96, 0, "behind")
    assert np.allclose(sc4["t"], sc1["t"]) and sc4["win"]["rect"] == sc1["win"]["rect"]


def test_physics_levels():
    sc, _ = _scene()
    assert abs(_white_median(sc, "control") - 216) <= 6
    assert abs(_white_median(sc, "EV-4 g0") - 59) <= 6
    x0, y0, x1, y1 = sc["win"]["rect"]
    mx, my, _, _ = sc["win"]["mullion"]
    q = eb.tag_quad(sc, 0.5)
    pts = [(x, y) for x in range(max(x0, 0), min(x1, W), 7) for y in range(max(y0, 0), min(y1, H), 7)
           if abs(x - mx) > 15 and abs(y - my) > 15 and not (q[:, 0].min() < x < q[:, 0].max() and q[:, 1].min() < y < q[:, 1].max())]
    x, y = pts[len(pts) // 2]                           # a window pixel away from the paper and the mullion
    assert _img(sc, "EV-2")[y, x] == 255
    assert _img(sc, "EV-6")[y, x] < 255
    b1, b4, b0 = _black_mean(sc, "EV-4"), _black_mean(sc, "EV-4 g4%"), _black_mean(sc, "EV-4 g0")
    assert b4 > b1 > b0
    assert _black_mean(sc, "EV-6 Rw256") > _black_mean(sc, "EV-6")


def test_side_window_brightens_near_edge():
    for i in range(20):
        sc, _ = _scene("side", 96, 0, i)
        if sc["win"]["direction"] == "right":
            break
    assert sc["win"]["direction"] == "right"
    img = _white_img(sc, "EV-4 g4%").astype(float)
    cx = sc["center"][0]
    sl = lambda lo, hi: img[int(sc["center"][1]) - 3:int(sc["center"][1]) + 3, int(lo):int(hi)].mean()   # noqa: E731
    assert sl(cx + 0.2 * 96, cx + 0.45 * 96) > sl(cx - 0.45 * 96, cx - 0.2 * 96)


def test_behind_window_contains_paper():
    for tilt in (0, 60):
        for i in range(10):
            sc, _ = _scene("behind", 96, tilt, i)
            q = eb.tag_quad(sc, eb.PAPER_MARGIN)
            x0, y0, x1, y1 = sc["win"]["rect"]
            assert x0 <= q[:, 0].min() - 90 and x1 >= q[:, 0].max() + 90
            assert y0 <= q[:, 1].min() - 90 and y1 >= q[:, 1].max() + 90


def test_tag_free_has_no_paper():
    sc, _ = _scene()
    free = eb.make_image(sc, None, eb.LEVEL["control"], np.random.default_rng(0)).astype(float)
    expected = cv2.GaussianBlur(sc["bg"].astype(np.float32), (0, 0), 0.7).astype(float)
    # control has no window: the free image is the background (through the sRGB curve) only
    lin = expected / 255 * eb.EXPOSE_WHITE / eb.PAPER_WHITE
    ref = np.rint(eb.srgb(lin) * 255)
    assert np.abs(free - ref).mean() < 3
    paper = eb.paper_alpha(np.ones((10, 10), np.uint8), sc, W, H) > 0.5
    assert np.abs(free - ref)[paper].mean() < 3


def _c(did, corners):
    return (did, np.asarray(corners, float))


def test_classify():
    gt = np.array([[100, 100], [200, 100], [200, 200], [100, 200]], float)
    ctr = gt.mean(0)
    cl = lambda dets: eb.classify(dets, 5, ctr, gt, 100)   # noqa: E731
    r = cl([_c(5, gt + 0.3)])
    assert r["ok"] and not r["wrong"] and r["far"] == 0 and not r["loose"] and abs(r["err"] - 0.3 * np.sqrt(2)) < 1e-6
    assert cl([_c(5, np.roll(gt, 2, 0) + 0.3)])["ok"]                      # another cyclic order
    assert cl([_c(5, gt[::-1] + 0.3)])["ok"]                               # reversed order (AprilTag)
    r = cl([_c(5, gt + np.array([5, 0]))])
    assert r["ok"] and r["loose"]
    r = cl([_c(6, gt + 1)])
    assert r["wrong"] and not r["ok"] and r["far"] == 0
    r = cl([_c(5, gt + 400)])
    assert not r["ok"] and r["far"] == 1
    r = cl([_c(5, gt), _c(7, gt + 1), _c(8, gt + 300)])
    assert r["ok"] and r["wrong"] and r["far"] == 1
    assert cl([])["ok"] is False


def test_table_and_resume(tmp_path):
    def row(level, layout, size, ok, n, errs, free=None):
        r = {"SaddleTag": dict(ok=ok, wrong=1, far=2, loose=0, errs=errs)}
        return dict(level=level, layout=layout, size=size, tilt=0, n=n, r=r, hits={"SaddleTag": "1" * ok + "0" * (n - ok)})
    rows = [row("EV-2", "behind", 96, 3, 4, [0.1, 0.3, 0.2]), row("EV-2", "side", 96, 1, 4, [0.4]),
            dict(level="EV-2", layout="free", size=0, tilt=0, n=10, r={"SaddleTag": dict(images=1, dets=2)})]
    summary, by_layout, conds = eb.summarize(rows, ["SaddleTag"])
    e = summary["EV-2"]["SaddleTag"]
    assert (e["n"], e["ok"], e["wrong"], e["far"], e["free_n"], e["free_images"], e["free_dets"]) == (8, 4, 2, 4, 10, 1, 2)
    assert e["rate"] == 0.5 and e["corner_px_med"] == pytest.approx(0.25)
    assert by_layout["EV-2"]["behind"]["SaddleTag"] == 0.75 and by_layout["EV-2"]["side"]["SaddleTag"] == 0.25
    assert len(conds) == 2 and conds[0]["hits"]["SaddleTag"] == "1110"
    # tasks: 10 levels x 12 conditions + control 6 + 11 tag-free
    ts = eb.tasks_of(30, 50, False)
    assert len(ts) == 10 * 12 + 6 + 11
    assert [t for t in ts if t[0] == 0 and t[2] > 0][0][4] == 60


def test_run_skips_done(tmp_path, capsys):
    out = tmp_path / "o.jsonl"
    rows = [dict(level=eb.LEVELS[t[0]][0], layout=t[1], size=t[2], tilt=t[3], n=t[4], r={}) for t in eb.tasks_of(1, 1, False)]
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))

    class A:
        pass
    a = A()
    a.out, a.n, a.nfree, a.baselines, a.only, a.workers = str(out), 1, 1, False, "", 1
    eb.cmd_run(a)
    assert "0 tasks left" in capsys.readouterr().out


def test_saddletag_smoke():
    ok, errs = 0, []
    for i in range(5):
        sc, r = _scene("behind", 96, 0, i)
        tid = int(r.integers(0, len(st.CODES)))
        img = _img(sc, "control", i, tid)
        c = eb.classify(eb.detect_corners("SaddleTag", img), tid, sc["center"], sc["corners"], 96)
        ok += c["ok"]
        if c["err"] is not None:
            errs.append(c["err"])
    assert ok >= 4 and max(errs) < 1.0
    sc, _ = _scene()
    for i in range(3):
        free = eb.make_image(sc, None, eb.LEVEL["EV-4"], np.random.default_rng(i))
        assert st.detect(free) == []


def test_the_default_column_is_the_plain_call_on_the_same_image():
    assert eb.OWN == ("SaddleTag", eb.DEFAULT, eb.BACKLIGHT) and eb.METHODS[:3] == eb.OWN
    r = eb.run_task((eb.LEVELS.index(("EV-6", -6, 64, 0.01)), "behind", 96, 0, 3, False, 640, 360))
    assert list(r["r"]) == list(eb.OWN) and set(r["hits"]) == set(eb.OWN)
    assert all(len(h) == 3 for h in r["hits"].values())
    assert r["r"][eb.DEFAULT]["wrong"] == 0 and r["r"][eb.BACKLIGHT]["wrong"] == 0
    assert all(b >= a for a, b in zip(r["hits"]["SaddleTag"], r["hits"][eb.DEFAULT]))      # a read frame stays read
    img = eb.make_image(_scene()[0], st.module_matrix(3), eb.LEVEL["EV-6"], np.random.default_rng(0))
    got, ref = eb.detect_corners(eb.DEFAULT, img), st.detect(img)
    assert [i for i, _ in got] == [int(d.id) for d in ref]
    assert all(np.array_equal(c, d.corners) for (_, c), d in zip(got, ref))


def test_baselines_read_control():
    pytest.importorskip("pupil_apriltags")
    sc, r = _scene("behind", 96, 0, 0)
    for m in ("ArUco", "AprilTag"):
        tid = int(r.integers(0, eb.ed.n_ids(m)))
        img = eb.make_image(sc, eb.ed.modules_of(m, tid), eb.LEVEL["control"], np.random.default_rng(0))
        c = eb.classify(eb.detect_corners(m, img), tid, sc["center"], sc["corners"], 96)
        assert c["ok"] and c["err"] < 1.5


def test_view_outside_the_window():
    """`view` scales only the window: 1 everywhere is the default image, a darker view leaves the tag dark."""
    sc, _ = _scene()
    def img(view):
        return eb.make_image(sc, st.module_matrix(3), eb.LEVEL["EV-6"], np.random.default_rng(0), view=view)
    base = _img(sc, "EV-6")
    assert np.array_equal(img(np.ones((H, W), np.float32)), base)
    half = img(np.full((H, W), 0.5, np.float32))
    win = cv2.erode(eb.window_mask(sc, W, H), np.ones((15, 15)))
    win = cv2.fillConvexPoly(win, np.round(eb.tag_quad(sc, 0.6)).astype(np.int32), 0) > 0
    tag = cv2.fillConvexPoly(np.zeros((H, W), np.uint8), np.round(eb.tag_quad(sc, -0.1)).astype(np.int32), 1) > 0
    assert win.sum() > 1000
    assert np.median(base[win]) - np.median(half[win]) > 40
    assert abs(base[tag].mean() - half[tag].mean()) < 15
