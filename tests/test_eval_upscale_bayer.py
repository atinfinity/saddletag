"""#186: the upscale / Bayer-demosaic evaluation of benchmarks/eval_upscale_bayer.py (coordinates, processes, rules)."""
import importlib.util
import json
import pathlib

import cv2
import numpy as np
import pytest

import saddletag as st

_spec = importlib.util.spec_from_file_location(
    "eval_upscale_bayer", pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "eval_upscale_bayer.py")
eu = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eu)
ec = eu.ec


def _centroid(a):
    y, x = np.mgrid[0:a.shape[0], 0:a.shape[1]]
    return np.array([(a * x).sum(), (a * y).sum()]) / a.sum()


def _blob(c=(33.3, 27.6)):
    yy, xx = np.mgrid[0:60, 0:80].astype(float)
    return (200 * np.exp(-((xx - c[0]) ** 2 + (yy - c[1]) ** 2) / (2 * 3.0 ** 2))).astype(np.float32), np.array(c)


def test_coordinate_map_of_resize():
    b, c = _blob()
    for z in (1.5, 2, 3, 4):
        for interp in ("linear", "cubic") + (("nearest",) if float(z).is_integer() else ()):
            got = _centroid(eu.up(b, z, interp))
            assert np.abs(got - eu.to_out(c, z)).max() < 0.01, (z, interp)


def test_nearest_needs_integer_zoom():
    b, _ = _blob()
    with pytest.raises(AssertionError):
        eu.up(b, 1.5, "nearest")
    assert not any(s[2] == "nearest" and not float(s[1]).is_integer() for _, steps in eu.PROCS for s in steps if s[0] == "up")


def test_bayer_uniform_and_phase_invariant_centroid():
    flat = np.full((40, 48), 117.5, np.float32)
    for kind in ("bil", "ea"):
        for ph in range(4):
            assert np.abs(eu.bayer(flat, kind, ph)[4:-4, 4:-4] - 117.5).max() < 1 / 256 + 1e-6
    b, c = _blob()
    for kind in ("bil", "ea"):
        for ph in range(4):
            assert np.abs(_centroid(eu.bayer(b, kind, ph)) - c).max() < 0.01, (kind, ph)


def test_bayer_uint16_roundtrip_is_exact_to_1_256():
    g = np.linspace(0, 255, 64 * 64, dtype=np.float32).reshape(64, 64)
    m = np.clip(np.rint(g * 256), 0, 65535).astype(np.uint16)
    assert np.abs(m / 256 - g).max() <= 1 / 512 + 1e-4
    rgb = cv2.cvtColor(m, eu.BIL[0])
    assert rgb.dtype == np.uint16                          # no 8-bit rounding in between


def test_none_is_passthrough_and_sizes():
    r = np.random.default_rng(0)
    sc = ec.scene(r, eu.W0, eu.H0, 32, 0)
    base = ec.base_image(sc, st.module_matrix(3), 2.0, 0.0, np.random.default_rng(1))
    assert np.array_equal(eu.apply_proc(base, eu.PROC["none"]), ec.to_u8(base))
    assert eu.PROCS[0] == ("none", []) and len(eu.PROCS) == 16 and len(set(eu.PROC_NAMES)) == 16
    for name, steps in eu.PROCS:
        out = eu.apply_proc(base, steps, 2)
        z = eu.zoom_of(steps)
        assert out.dtype == np.uint8 and out.shape == (round(360 * z), round(640 * z)), name
    keep = base.copy()
    eu.apply_proc(base, eu.PROC["bil+x3 cubic"])
    assert np.array_equal(base, keep)
    assert [eu.zoom_of(eu.PROC[p]) for p in eu.REF_PROCS] == [4, 4]
    assert not set(eu.REF_PROCS) & set(eu.JUDGED)


def test_saddletag_corners_after_x2_cubic_in_capture_pixels():
    errs = []
    for i in range(3):
        r = np.random.default_rng(np.random.SeedSequence([186, 48, i]))
        sc = ec.scene(r, eu.W0, eu.H0, 48, 0)
        tid = int(r.integers(0, len(st.CODES)))
        base = ec.base_image(sc, st.module_matrix(tid), 0.0, 0.0, np.random.default_rng(0))
        res = eu.judge("SaddleTag", eu.apply_proc(base, eu.PROC["x2 cubic"]), tid, sc, 48, 2, (0.0, 0.0))
        assert res[:3] == [1, 0, 0]
        errs.append(res[3])
    assert max(errs) < 0.3


def test_judge_divides_error_by_zoom():
    gt = np.array([[100, 100], [200, 100], [200, 200], [100, 200]], float)
    sc = dict(center=gt.mean(0), corners=gt)
    z = 2
    out = eu.to_out(gt, z)
    det = out + (1.0, 0.0)                                   # 1 output px off = 0.5 capture px
    orig = ec.detect_corners
    ec.detect_corners = lambda m, img, off: [(5, det)]
    try:
        assert eu.judge("SaddleTag", None, 5, sc, 100, z, (0, 0))[:1] == [1]
        assert eu.judge("SaddleTag", None, 5, sc, 100, z, (0, 0))[3] == pytest.approx(0.5)
    finally:
        ec.detect_corners = orig


def _im(none, procs):
    other = [1, 0, 0, 0.3]
    rec = {"none": {"SaddleTag": none, "ArUco": other, "AprilTag": other}}
    for p, v in procs.items():
        rec[p] = {"SaddleTag": v, "ArUco": other, "AprilTag": other}
    return rec


def _row(size, imgs, chunk=0, tilt=0, sigma=2.0):
    return dict(size=size, tilt=tilt, sigma=sigma, chunk=chunk, n=len(imgs), imgs=imgs, april_off=[0.5, 0.5])


def _cell(j, p):
    return [c for c in j["cells"] if c["proc"] == p][0]


def test_rules_L1_to_W3_and_reference_not_judged():
    good, bad = [1, 0, 0, 0.2], [0, 0, 0, None]
    n = 100
    imgs = [_im(good, {"x2 cubic": bad if i < 12 else good, "x4 cubic": bad}) for i in range(n)]
    j = eu.judge_cells([_row(24, imgs)])
    e = _cell(j, "x2 cubic")
    assert e["rules"] == ["L1", "W1"] and e["rate"] == 0.88
    assert "x4 cubic" not in {c["proc"] for c in j["cells"]}                      # reference values are not judged
    imgs = [_im(good, {"x2 cubic": bad if i < 9 else good}) for i in range(n)]
    assert "L1" not in _cell(eu.judge_cells([_row(24, imgs)]), "x2 cubic")["rules"]
    imgs = [_im(good, {"x2 cubic": [1, 0, 0, 0.75]}) for _ in range(60)]           # +0.55 px, threshold max(0.5, 0.24) in capture px
    assert _cell(eu.judge_cells([_row(24, imgs)]), "x2 cubic")["rules"] == ["L2", "W2"]
    imgs = [_im(good, {"x2 cubic": [1, 0, 0, 0.65]}) for _ in range(60)]
    assert _cell(eu.judge_cells([_row(24, imgs)]), "x2 cubic")["rules"] == []
    imgs = [_im(good, {"x2 cubic": [1, 0, 0, 6.0] if i < 2 else good}) for i in range(n)]
    assert "L3" in _cell(eu.judge_cells([_row(48, imgs)]), "x2 cubic")["rules"]
    imgs = [_im(good, {"x2 cubic": [1, 0, 0, 6.0] if i < 1 else good}) for i in range(n)]
    assert "L3" not in _cell(eu.judge_cells([_row(48, imgs)]), "x2 cubic")["rules"]
    imgs = [_im(good if i < 70 else bad, {"x2 cubic": bad}) for i in range(n)]
    e = _cell(eu.judge_cells([_row(24, imgs)]), "x2 cubic")
    assert e["skipped"] and e["rules"] == []
    imgs = [_im(good, {"x2 cubic": [1, 1, 0, 0.2] if i == 0 else good}) for i in range(n)]
    j = eu.judge_cells([_row(24, imgs)])
    assert [(w["proc"], w["new_wrong"]) for w in j["w3"]] == [("x2 cubic", 1)]
    assert (24, 0, 2.0, "x2 cubic", "W3") in eu.hit_keys(j)


def test_rule_W4_tag_free():
    def im(base, p):
        return {q: {m: (base if q == "none" else p) for m in eu.METHODS} for q in eu.PROC_NAMES}
    def row(ps):
        return dict(size=0, tilt=0, sigma=2.0, chunk=0, n=len(ps), imgs=[im(0, p) for p in ps], april_off=[0, 0])
    f = eu.judge_cells([row([1, 0, 0, 0])])["free"]
    assert [x["rule"] for x in f if x["method"] == "SaddleTag" and x["proc"] == "x2 cubic"] == ["limit"]
    f = eu.judge_cells([row([1, 2, 0, 0])])["free"]
    assert [x["rule"] for x in f if x["method"] == "SaddleTag" and x["proc"] == "x2 cubic"] == ["W4"]
    assert [x["rule"] for x in f if x["method"] == "SaddleTag" and x["proc"] == "x4 cubic"] == [None]        # reference
    assert all(x["rule"] is None for x in f if x["method"] != "SaddleTag")


def _rates(base, table):
    """base: (ok, n) の基準。table: {(size, proc): ok}（n = 100）。それ以外のセルは基準 ok = 100。"""
    r = {}
    for s in eu.SIZES:
        for p in eu.PROC_NAMES:
            r[("SaddleTag", s, 0, 2.0, p)] = (table.get((s, p), base.get(s, 100) if p == "none" else base.get(s, 100)), 100)
    return r


def test_hypotheses_H1_H2_G1():
    # everything equal: H1 holds, no G1, no H2
    hy = eu.hypotheses(_rates({}, {}))
    assert hy["h1_holds"] and hy["g1"] == [] and hy["h2"] == [] and hy["n"] == 11 * len(eu.SIZES)
    assert hy["h2_pairs"] == 15 and hy["max_abs_diff"] == 0           # 12x2, 16x1.5, 16x2, 16x3, 24x2, 32x1.5 x (linear/cubic/nearest...)
    # a 9-point difference is inside H1, 10 points is not; +10 is G1
    hy = eu.hypotheses(_rates({16: 50}, {(16, "x2 cubic"): 59}))
    assert hy["h1_holds"] and hy["g1"] == []
    hy = eu.hypotheses(_rates({16: 50}, {(16, "x2 cubic"): 60}))
    assert not hy["h1_holds"] and [x[:4] for x in hy["g1"]] == [(16, 0, 2.0, "x2 cubic")]
    # H2: the 32-px native cell reads 100%, the 16 px x2 cell reads 90% -> counted (10 points); 91% is not
    t = {(16, "x2 linear"): 90, (16, "x2 cubic"): 91, (16, "x2 nearest"): 100}
    hy = eu.hypotheses(_rates({16: 100}, t))
    assert [(x[0], x[1], x[2]) for x in hy["h2"]] == [(16, 2, "x2 linear")]
    # bayer-only processes are not part of H1; combined ones with bayer are (but not of H2)
    hy = eu.hypotheses(_rates({16: 100}, {(16, "bayer-bil"): 0, (16, "bil+x2 cubic"): 0}))
    assert [x[3] for x in hy["h1_out"]] == ["bil+x2 cubic"] and hy["h2"] == []


def test_chunks_resume_and_cells(tmp_path, capsys):
    ts = eu.tasks_of(100, 300)
    assert len(ts) == len(eu.SIZES) * len(eu.TILTS) * len(eu.SIGMAS) * 2 + len(eu.SIGMAS) * 6
    assert len({(t["size"], t["tilt"], t["sigma"], t["chunk"]) for t in ts}) == len(ts)
    rep = eu.tasks_of(100, 300, seed=4321, cells=[(16, 0, 2.0), (24, 45, 8.0)])
    assert len(rep) == 4 and {t["seed"] for t in rep} == {4321}
    out = tmp_path / "o.jsonl"
    out.write_text("".join(json.dumps({k: t[k] for k in ("size", "tilt", "sigma", "chunk", "n", "seed")}) + "\n" for t in ts))

    class A:
        pass
    a = A()
    a.out, a.n, a.nfree, a.chunk, a.seed_base, a.cells = str(out), 100, 300, 50, 1234, None
    a.root, a.tag, a.workers, a.budget = "", "t", 1, 1
    eu.cmd_run(a)
    assert "0 tasks left" in capsys.readouterr().out
    a.seed_base = 4321
    a.cells = ["16,0,2"]
    a.budget = 0
    orig = eu.ec.measure_april_off
    eu.ec.measure_april_off = lambda seed=0: [0.5, 0.5]
    try:
        eu.cmd_run(a)
    finally:
        eu.ec.measure_april_off = orig
    assert "2 tasks left" in capsys.readouterr().out


def test_run_task_reproducible_and_resumable():
    pytest.importorskip("pupil_apriltags")
    a = dict(size=24, tilt=0, sigma=2.0, chunk=0, n=2, seed=1234, april_off=[0.0, 0.0])
    r1, r2 = eu.run_task(a), eu.run_task(a)
    assert r1["imgs"] == r2["imgs"] and set(r1["imgs"][0]) == set(eu.PROC_NAMES)
    assert eu.run_task(dict(a, chunk=1, n=1))["imgs"][0] == r1["imgs"][1]           # the numbering continues across chunks
    f = eu.run_task(dict(a, size=0, tilt=0, n=1))
    assert f["imgs"][0]["none"]["SaddleTag"] == 0


def test_pick_examples_rule():
    good, bad = [1, 0, 0, 0.2], [0, 0, 0, None]
    def img(none, proc_v):
        return {p: {m: (none if p == "none" else proc_v) for m in eu.METHODS} for p in eu.PROC_NAMES}
    rows = [_row(s, [img(good, good) for _ in range(10)]) for s in (16, 24, 48)]
    ex = eu.pick_examples(rows)
    assert [c["size"] for c in ex["success"]] == [16, 24, 48] and ex["failure"] == [] and not ex["reference"]   # no failure at all
    # a failure only in a reference condition is shown as a reference; 5 failures -> the 3 with the smallest image numbers
    rows = [_row(24, [img(good, good) if i not in (2, 4, 5, 7, 9) else {**img(good, good), "x4 cubic": {m: bad for m in eu.METHODS}} for i in range(10)])]
    ex = eu.pick_examples(rows)
    assert ex["reference"] and [(c["proc"], c["i"]) for c in ex["failure"]] == [("x4 cubic", 2), ("x4 cubic", 4), ("x4 cubic", 5)]


def _others(base_ok, proc_rec):
    return {"ArUco": proc_rec, "AprilTag": proc_rec}


def test_W1_W2_need_the_other_methods_to_be_better():
    good, bad = [1, 0, 0, 0.2], [0, 0, 0, None]
    def im(st_none, st_proc, oth_none, oth_proc):
        return {"none": {"SaddleTag": st_none, "ArUco": oth_none, "AprilTag": oth_none},
                "x2 cubic": {"SaddleTag": st_proc, "ArUco": oth_proc, "AprilTag": oth_proc}}
    # L1 for SaddleTag (88%), but ArUco / AprilTag fall to 0%: a limit (L1) only, not W1
    imgs = [im(good, bad if i < 12 else good, good, bad) for i in range(100)]
    assert _cell(eu.judge_cells([_row(24, imgs)]), "x2 cubic")["rules"] == ["L1"]
    # the others are at 80% (8 points above SaddleTag's 88%? no: below it): still no W1; at 100% they are 12 points above -> W1
    imgs = [im(good, bad if i < 12 else good, good, bad if i < 20 else good) for i in range(100)]
    assert _cell(eu.judge_cells([_row(24, imgs)]), "x2 cubic")["rules"] == ["L1"]
    imgs = [im(good, bad if i < 12 else good, good, good) for i in range(100)]
    assert _cell(eu.judge_cells([_row(24, imgs)]), "x2 cubic")["rules"] == ["L1", "W1"]
    # L2 for SaddleTag (+0.55 px) while ArUco / AprilTag move by +1.0 px: no W2; they stay at 0.3 px -> W2
    worse = [1, 0, 0, 0.75]
    imgs = [im(good, worse, [1, 0, 0, 0.3], [1, 0, 0, 1.3]) for _ in range(60)]
    assert _cell(eu.judge_cells([_row(24, imgs)]), "x2 cubic")["rules"] == ["L2"]
    imgs = [im(good, worse, [1, 0, 0, 0.3], [1, 0, 0, 0.3]) for _ in range(60)]
    assert _cell(eu.judge_cells([_row(24, imgs)]), "x2 cubic")["rules"] == ["L2", "W2"]
    # L3 (5 of 100 become > 5 px) while the others lose 10 of 100: no W2; they lose 1 of 100 -> W2
    def l3(k):
        return [im(good, [1, 0, 0, 6.0] if i < 5 else good, good, [1, 0, 0, 6.0] if i < k else good) for i in range(100)]
    assert "W2" not in _cell(eu.judge_cells([_row(48, l3(10))]), "x2 cubic")["rules"]
    assert "W2" in _cell(eu.judge_cells([_row(48, l3(1))]), "x2 cubic")["rules"]


def test_phase_and_order_of_processes():
    pytest.importorskip("pupil_apriltags")
    r = np.random.default_rng(0)
    sc = ec.scene(r, eu.W0, eu.H0, 32, 0)
    base = ec.base_image(sc, st.module_matrix(3), 2.0, 0.0, np.random.default_rng(1))
    # the demosaic phase matters, and make_case / run_task use image number % 4
    assert not np.array_equal(eu.apply_proc(base, eu.PROC["bayer-bil"], 0), eu.apply_proc(base, eu.PROC["bayer-bil"], 1))
    d = eu.make_case(32, 0, 2.0, 6, "bayer-ea")
    r6 = np.random.default_rng(np.random.SeedSequence([1234, eu.ISSUE, 32, 0, 6]))
    sc6 = ec.scene(r6, eu.W0, eu.H0, 32, 0)
    tid = int(r6.integers(0, eu.ed.n_ids("SaddleTag")))
    rn = np.random.default_rng(np.random.SeedSequence([eu.NOISE_SEED, eu.ISSUE, 32, 0, 20, 6]))
    b6 = ec.base_image(sc6, eu.ed.modules_of("SaddleTag", tid), 2.0, 0.0, rn)
    assert np.array_equal(d["img"], eu.apply_proc(b6, eu.PROC["bayer-ea"], 2))
    assert not np.array_equal(d["img"], eu.apply_proc(b6, eu.PROC["bayer-ea"], 0))
    seen = []
    orig_apply = eu.apply_proc
    eu.apply_proc = lambda b, steps, phase=0: (seen.append(phase), orig_apply(b, steps, phase))[1]
    try:
        eu.run_task(dict(size=24, tilt=0, sigma=2.0, chunk=1, n=2, seed=1, april_off=[0, 0]))     # images 2 and 3
    finally:
        eu.apply_proc = orig_apply
    assert set(seen[:48]) == {2} and set(seen[48:]) == {3}            # 16 procs x 3 methods per image
    # order: demosaic first, then the zoom (the opposite order gives another image)
    assert [s[0] for s in eu.PROC["bil+x3 cubic"]] == ["bayer", "up"]
    want = ec.to_u8(eu.up(eu.bayer(base, "bil", 0), 2, "cubic"))
    assert np.array_equal(eu.apply_proc(base, eu.PROC["bil+x2 cubic"], 0), want)
    assert not np.array_equal(want, ec.to_u8(eu.bayer(eu.up(base, 2, "cubic"), "bil", 0)))
