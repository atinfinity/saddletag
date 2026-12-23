"""#185: paper curve / wrinkle evaluation of benchmarks/eval_paper_curve.py (small images)."""
import importlib.util
import json
import pathlib

import cv2
import numpy as np
import pytest

import saddletag as st

_spec = importlib.util.spec_from_file_location(
    "eval_paper_curve", pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "eval_paper_curve.py")
pc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pc)

W, H = 640, 360
M = st.module_matrix(7)
K = M.shape[0]
SIZE = pc.SIZE


def _scene(size=96, tilt=0, i=0):
    return pc.scene_of(1234, size, tilt, i, W, H)[0]


def test_flat_matches_ed_render_inside_the_tag():
    from eval_backlight import tag_quad
    for size, tilt in ((96, 45), (48, 0)):
        sc = _scene(size, tilt)
        ref = pc.ed.render(M, size, sc["K"], sc["R"], sc["t"], sc["bg"], ("gauss", 0.0))
        a = pc.render_curved(M, sc, pc.profile("flat", 0), 0.0)
        inner = np.zeros(a.shape, np.uint8)
        cv2.fillConvexPoly(inner, np.int32(np.rint(tag_quad(sc, 0.08))), 1)
        assert np.abs(a - ref)[inner > 0].max() < 0.5


def test_profile_keeps_length_and_shape():
    S = SIZE
    s, X, Z, th = pc.profile("cyl", 0.8)
    seg = np.hypot(np.diff(X), np.diff(Z))
    assert np.allclose(seg, s[1] - s[0], rtol=1e-3)                  # arc length is kept: the paper does not stretch
    i = np.abs(s) <= 0.5 * S
    r = S / 0.8
    assert np.allclose(np.hypot(X[i], Z[i] - r) , r, rtol=1e-3)          # a circle of radius S / c, centre on the far side
    assert Z[np.argmin(np.abs(s - 0.4 * S))] > 0                       # + : the edges go away from the camera (centre nearest)
    s, X, Z, _ = pc.profile("lift", 0.05)
    assert -Z[np.argmin(np.abs(s - S / 2))] == pytest.approx(0.05 * S, rel=0.05)      # the edge of the tag is lifted by h toward the camera
    assert abs(Z[np.argmin(np.abs(s + S / 2))]) < 1e-9                                   # the other side stays flat
    s, X, Z, th = pc.profile("wave", (0.02, 0.5), phi0=0.3)
    i = (np.abs(s) <= 0.8 * S)
    assert (Z[i].max() - Z[i].min()) / 2 == pytest.approx(0.02 * S, rel=0.15)           # amplitude a (peak to peak 2a)
    assert pc.strength_deg(pc.COND["cyl+0.8@0"]) == pytest.approx(np.degrees(0.4), rel=0.01)


def test_inverse_round_trip():
    sc = _scene(96, 45)
    for kind, p, phi in (("cyl", 0.8, 0.3), ("cyl", -0.4, 0.0), ("wave", (0.02, 0.5), 0.0), ("lift", 0.05, 0.0)):
        prof = pc.profile(kind, p, phi0=0.7)
        g = np.linspace(-pc.QUIET, K + pc.QUIET, 9)
        mod = np.array([[a, b] for a in g for b in g])
        px = pc.project(sc, prof, phi, mod, K)
        want = (mod - K / 2) * SIZE / K
        got = np.array([np.ravel(pc.inverse(sc, prof, phi, np.array([q[0]]), np.array([q[1]]), iters=12)[:2]) for q in px])
        assert np.abs(got - want).max() / (SIZE / 96) < 1e-6          # px at the tag scale


def test_fast_solver_equals_full_newton():
    sc = _scene(96, 45)
    for kind, p, phi in (("cyl", 0.8, 0.3), ("wave", (0.02, 0.5), 0.0), ("lift", 0.05, 0.0)):
        prof = pc.profile(kind, p, phi0=0.7)
        if pc.grazing_max_deg(sc, prof, phi, K) > pc.GRAZING_DEG:
            continue
        a = pc.render_curved(M, sc, prof, phi)
        b = pc.render_curved(M, sc, prof, phi, fast=False)
        assert np.abs(a - b).max() < 0.5


def test_shading():
    th = np.linspace(-0.7, 0.7, 201)
    light = pc.light_vec(+1)
    f = pc.shading(th, light)
    assert pc.shading(np.zeros(1), light)[0] == pytest.approx(1.0)       # flat paper: factor 1
    assert f.max() <= 1 / np.cos(np.radians(30)) + 1e-9 and f.min() >= 0
    assert 215 * f.max() < 255                                            # white does not saturate
    assert f[-1] > 1 > f[0]                                               # the side facing the light is brighter
    assert pc.shading(th, pc.light_vec(-1))[0] > 1
    sc = _scene(96, 0)
    prof = pc.profile("cyl", 0.4)
    img = pc.render_curved(M, sc, prof, 0.0, light=light)
    flat = pc.render_curved(M, sc, prof, 0.0)
    assert np.abs(img - flat).max() > 10
    sc0 = _scene(96, 0)
    assert np.array_equal(pc.render_curved(M, sc0, pc.profile("flat", 0), 0.0, light=light), pc.render_curved(M, sc0, pc.profile("flat", 0), 0.0)) or \
        np.abs(pc.render_curved(M, sc0, pc.profile("flat", 0), 0.0, light=light) - pc.render_curved(M, sc0, pc.profile("flat", 0), 0.0)).max() < 1e-3


def test_kabsch_and_truth_pose():
    rng = np.random.default_rng(0)
    P = rng.normal(size=(30, 3))
    Rt, _ = cv2.Rodrigues(np.array([0.3, -0.5, 0.2]))
    R, t = pc.kabsch(P, P @ Rt.T + np.array([0.1, 0.2, 0.3]))
    assert np.allclose(R, Rt) and np.allclose(t, [0.1, 0.2, 0.3])
    sc = _scene(96, 45)
    R, t = pc.truth_pose(sc, pc.profile("flat", 0), 0.0)
    assert np.allclose(R, sc["R"]) and np.allclose(t, sc["t"])
    # cylinder along e_x: the best flat tag is the tangent plane at the centre (rotation), and moves only along the normal
    prof = pc.profile("cyl", 0.8)
    Rk, tk = pc.kabsch(np.c_[np.mgrid[-5:6, -5:6].reshape(2, -1).T * SIZE / 10, np.zeros(121)],
                       pc.to3d(prof, 0.0, np.mgrid[-5:6, -5:6].reshape(2, -1).T * SIZE / 10))
    assert np.allclose(Rk, np.eye(3), atol=1e-6)          # symmetric about the centre: the plane stays parallel
    assert abs(tk[0]) < 1e-9 and abs(tk[1]) < 1e-9 and tk[2] > 0       # only along the normal, away from the camera (convex = edges recede)
    # phi 0 gives the same plane as phi 90 with the axes swapped
    R90, t90 = pc.truth_pose(sc, prof, np.pi / 2)
    R0, t0 = pc.truth_pose(sc, prof, 0.0)
    assert np.allclose(R0, sc["R"], atol=1e-6) and np.allclose(R90, sc["R"], atol=1e-6)
    assert np.linalg.norm(t0 - t90) < 1e-9 and np.linalg.norm(t0 - sc["t"]) > 1e-3
    d = pc.pose_diff((R0, t0), (sc["R"], sc["t"]))
    assert d[0] < 1e-4 and d[1] > 0


def test_grazing():
    for tilt, c, want in ((60, 1.6, True), (0, 0.4, False)):
        flags = []
        for i in range(6):
            sc = pc.scene_of(1234, 96, tilt, i, 1280, 720)[0]
            flags.append(pc.grazing_max_deg(sc, pc.profile("cyl", c), 0.0, K) > pc.GRAZING_DEG)
        assert any(flags) == want and (want or not any(flags))


def test_corner_phys_zero_for_flat_and_positive_for_cylinder():
    sc = _scene(96, 45)
    assert pc.corner_phys(sc, pc.profile("flat", 0), 0.0, K) < 1e-3
    assert pc.corner_phys(sc, pc.profile("cyl", 0.8), 0.0, K) == pytest.approx(4.67, rel=0.02)     # interior points only (with the corners it is 4.18)


def test_conditions_table():
    assert len(pc.CONDS) == 29 and len(pc.JUDGED) == 26 and len(pc.REFS) == 3
    assert sum(1 for c in pc.CONDS if not c["ref"] and not c["shade"]) == 21
    assert sum(c["shade"] for c in pc.CONDS) == 5 and all(c["phi"] == 0 for c in pc.CONDS if c["shade"] or c["ref"])
    assert len({c["id"] for c in pc.CONDS}) == 29
    ts = pc.tasks_of(100)
    assert len(ts) == 4 * 10
    refs = {(t["size"], t["tilt"]): [c for c in t["conds"] if c in pc.REFS] for t in ts}
    assert all((len(v) == 3) == (tl == 0) for (s, tl), v in refs.items())
    rep = pc.tasks_of(100, seed=4321, cells=[(48, 0, "cyl+0.8@0"), (96, 45, "lift0.05@0")])
    assert len(rep) == 20 and {t["seed"] for t in rep} == {4321}
    assert pc.strength_deg(pc.COND["cyl+0.8@0"]) < pc.REF_BORDER_DEG < min(pc.strength_deg(pc.COND[c]) for c in pc.REFS)


def test_scene_is_deterministic():
    a, b = pc.scene_of(1234, 48, 45, 3, W, H), pc.scene_of(1234, 48, 45, 3, W, H)
    assert a[1:] == b[1:] and np.array_equal(a[0]["bg"], b[0]["bg"]) and np.array_equal(a[0]["R"], b[0]["R"])
    assert pc.scene_of(4321, 48, 45, 3, W, H)[1:] != a[1:]
    n1, n2 = pc.noise_for((H, W), 48, 45, 3, 0), pc.noise_for((H, W), 48, 45, 3, 0)
    assert np.array_equal(n1, n2) and not np.array_equal(n1, pc.noise_for((H, W), 48, 45, 3, 1))
    assert 1.8 < n1.std() < 2.2


def test_saddletag_reads_a_mild_cylinder_and_pose_triple():
    sc, ids, phi0, sign = pc.scene_of(1234, 96, 0, 0, W, H)
    out = {}
    for cid in (None, "cyl+0.2@0", "wave0.01/0.5@0"):
        geo = pc.geometry(sc, pc.COND[cid] if cid else None, phi0, sign, K)
        img = pc.ec.to_u8(pc.render_curved(pc.ed.modules_of("SaddleTag", ids["SaddleTag"]), sc, geo["prof"], geo["phi"], geo["light"])
                          + pc.noise_for((H, W), 96, 0, 0, 0))
        out[cid] = pc.judge_image("SaddleTag", img, ids["SaddleTag"], geo, sc, 96, (0.0, 0.0), K)
    for cid, r in out.items():
        assert r[:3] == [1, 0, 0], cid
    base = out[None]
    assert base[3] < 0.3 and base[4] < 0.5 and base[8] < 1e-3         # flat: oracle = truth, so total = det and phys = 0
    assert base[4] == pytest.approx(base[6], abs=1e-3)
    assert out["cyl+0.2@0"][3] > base[3]


def test_baselines_are_judged_with_corner_poses():
    pytest.importorskip("pupil_apriltags")
    sc, ids, phi0, sign = pc.scene_of(1234, 96, 0, 0, W, H)
    geo = pc.geometry(sc, None, phi0, sign, K)
    for mi, m in enumerate(pc.METHODS[1:], 1):
        img = pc.ec.to_u8(pc.render_curved(pc.ed.modules_of(m, ids[m]), sc, geo["prof"], geo["phi"], None) + pc.noise_for((H, W), 96, 0, 0, mi))
        r = pc.judge_image(m, img, ids[m], geo, sc, 96, (0.0, 0.0), K)
        assert r[0] == 1 and r[3] < 2.5 and r[4] is not None and r[8] < 1e-3, (m, r)


# ---- 判定は手で作った行で
def _rec(st_=None, ar=None, ap=None):
    return {"SaddleTag": st_, "ArUco": ar, "AprilTag": ap}


def _img(i, none, cond, cid="cyl+0.8@0", cphys=1.0, graz=40.0):
    return dict(i=i, graz={"none": 40.0, cid: graz}, cphys={"none": 0.0, cid: cphys}, r={"none": none, cid: cond})


def _x(err=0.2, tot=(0.1, 0.1), det=None, phys=(0.0, 0.0)):
    det = det or tot
    return [1, 0, 0, err, tot[0], tot[1], det[0], det[1], phys[0], phys[1]]


BAD = [0, 0, 0, None] + [None] * 6


def _row(size, imgs, tilt=0):
    return dict(size=size, tilt=tilt, chunk=0, n=len(imgs), seed=1234, conds=["cyl+0.8@0"], april_off=[0, 0], imgs=imgs)


def _cell(rows, cid="cyl+0.8@0"):
    return [e for e in pc.judge_cells(rows)["cells"] if e["cond"] == cid][0]


def _make(n, f_st, f_ar=None, f_ap=None, base=None):
    base = base or _x()
    f_ar = f_ar or (lambda i: _x(0.3))
    f_ap = f_ap or (lambda i: _x(0.3))
    return [_img(i, _rec(base, _x(0.3), _x(0.3)), _rec(f_st(i), f_ar(i), f_ap(i))) for i in range(n)]


def test_rules_L1_L2_L3_W1_W2():
    e = _cell([_row(48, _make(100, lambda i: BAD if i < 12 else _x()))])
    assert e["rules"] == ["L1", "W1"] and e["rate"] == 0.88
    assert "L1" not in _cell([_row(48, _make(100, lambda i: BAD if i < 9 else _x()))])["rules"]
    assert _cell([_row(48, _make(60, lambda i: _x(0.71)))])["rules"] == ["L2", "W2"]
    assert _cell([_row(48, _make(60, lambda i: _x(0.69)))])["rules"] == []
    assert _cell([_row(48, _make(49, lambda i: _x(1.5)))])["rules"] == []                # common set < 50
    assert "L2" not in _cell([_row(96, _make(60, lambda i: _x(0.9)))])["rules"]            # 1% of 96 = 0.96
    assert "L2" in _cell([_row(96, _make(60, lambda i: _x(1.3)))])["rules"]
    assert "L3" in _cell([_row(96, _make(100, lambda i: _x(6.0) if i < 2 else _x()))])["rules"]
    assert "L3" not in _cell([_row(96, _make(100, lambda i: _x(6.0) if i < 1 else _x()))])["rules"]
    assert "L3" in _cell([_row(24, _make(100, lambda i: _x(1.5) if i < 5 else _x()))])["rules"]          # 5% of 24 = 1.2
    e = _cell([_row(48, [_img(i, _rec(_x(), _x(), _x()), _rec(BAD, BAD, BAD)) for i in range(100)])])
    assert "L1" in e["rules"] and "W1" not in e["rules"]                                  # everybody loses: a limit, not a weakness


def test_skipped_ref_grazing_and_w3():
    imgs = _make(100, lambda i: BAD, base=_x())
    for i in range(30):
        imgs[i]["r"]["none"]["SaddleTag"] = BAD
    e = _cell([_row(48, imgs)])
    assert e["skipped"] and e["rules"] == []
    # grazing images are left out and counted
    imgs = _make(100, lambda i: BAD)
    for i in range(40):
        imgs[i]["graz"]["cyl+0.8@0"] = 88.0
    e = _cell([_row(48, imgs)])
    assert e["n"] == 60 and e["n_graz"] == 40 and e["rate"] == 0.0
    # references are listed, not judged
    imgs = _make(100, lambda i: BAD, )
    for im in imgs:
        im["r"]["ref:cyl+1.6@0"] = im["r"].pop("cyl+0.8@0")
        im["graz"]["ref:cyl+1.6@0"] = im["graz"].pop("cyl+0.8@0")
        im["cphys"]["ref:cyl+1.6@0"] = 1.0
    e = _cell([_row(48, imgs)], "ref:cyl+1.6@0")
    assert e["ref"] and e["rules"] == [] and e["rate"] == 0.0
    # W3: a new wrong ID
    imgs = _make(100, lambda i: [1, 1, 0] + _x()[3:] if i == 0 else _x())
    j = pc.judge_cells([_row(48, imgs)])
    assert [(w["cond"], w["new_wrong"]) for w in j["w3"]] == [("cyl+0.8@0", 1)]
    assert (48, 0, "cyl+0.8@0", "W3") in pc.hit_keys(j)


def test_pose_rules_L4_L5_W6_W7():
    # L4: total rotation 1.2 deg worse than the base (det = total here, so this is also W6 while ArUco / AprilTag stay at 0.1)
    e = _cell([_row(48, _make(60, lambda i: _x(0.2, tot=(1.3, 0.1)), f_ar=lambda i: _x(0.3, tot=(0.1, 0.1)), f_ap=lambda i: _x(0.3, tot=(0.1, 0.1))))])
    assert e["rules"] == ["L4", "W6"]
    # 0.9 deg: no L4
    assert _cell([_row(48, _make(60, lambda i: _x(0.2, tot=(1.0, 0.1))))])["rules"] == []
    # translation by 1.0 %
    assert "L4" in _cell([_row(48, _make(60, lambda i: _x(0.2, tot=(0.1, 1.2))))])["rules"]
    # the paper's shape alone (phys large, det small): L4 yes, W6 no
    e = _cell([_row(48, _make(60, lambda i: _x(0.2, tot=(3.0, 0.1), det=(0.1, 0.1), phys=(3.0, 0.1))))])
    assert e["rules"] == ["L4"] and e["st"]["phys_rot"] == 3.0
    # W6 needs a worse total than the better baseline: if they are as bad, no W6
    e = _cell([_row(48, _make(60, lambda i: _x(0.2, tot=(1.3, 0.1)), f_ar=lambda i: _x(0.3, tot=(1.3, 0.1)), f_ap=lambda i: _x(0.3, tot=(1.3, 0.1))))])
    assert "L4" in e["rules"] and "W6" not in e["rules"]
    # L5: 10 of 60 flip (det > 20 deg), base 0 -> 16.7 points; W7 when the others do not flip
    flip = lambda i: _x(0.2, tot=(30, 0.1)) if i < 10 else _x()           # noqa: E731
    e = _cell([_row(48, _make(60, flip))])
    assert "L5" in e["rules"] and "W7" in e["rules"]
    e = _cell([_row(48, _make(60, flip, f_ar=flip, f_ap=flip))])
    assert "L5" in e["rules"] and "W7" not in e["rules"]
    # 2 of 60 = 3.3 points: no L5
    assert "L5" not in _cell([_row(48, _make(60, lambda i: _x(0.2, tot=(30, 0.1)) if i < 2 else _x()))])["rules"]


def test_chunks_resume(tmp_path, capsys, monkeypatch):
    ts = pc.tasks_of(100)
    out = tmp_path / "o.jsonl"
    out.write_text("".join(json.dumps(dict(size=t["size"], tilt=t["tilt"], chunk=t["chunk"], n=t["n"], seed=t["seed"], conds=t["conds"])) + "\n"
                           for t in ts))

    class A:
        pass
    a = A()
    a.out, a.n, a.chunk, a.seed_base, a.cells = str(out), 100, 10, 1234, None
    a.root, a.tag, a.workers, a.budget = "", "t", 1, 1
    pc.cmd_run(a)
    assert "0 tasks left" in capsys.readouterr().out
    a.cells, a.seed_base = ["48,0,cyl+0.8@0"], 4321
    monkeypatch.setattr(pc.ec, "measure_april_off", lambda seed=0: [0.5, 0.5])
    a.budget = 0
    pc.cmd_run(a)
    assert "10 tasks left" in capsys.readouterr().out
    a.cells, a.seed_base = ["48,0,cyl+0.8@0"], 1234
    pc.cmd_run(a)
    assert "10 tasks left" in capsys.readouterr().out        # a different set of conditions is not "already done"


def test_run_task_smoke_and_reproducible():
    pytest.importorskip("pupil_apriltags")
    a = dict(size=96, tilt=0, chunk=0, n=1, seed=1234, conds=["cyl+0.4@0", "wave0.02/0.5@0:sh", "ref:lift0.1@0"], april_off=[0.0, 0.0], W=W, H=H)
    r1, r2 = pc.run_task(a), pc.run_task(a)
    assert r1["imgs"] == r2["imgs"]
    im = r1["imgs"][0]
    assert set(im["r"]) == {"none", *a["conds"]} and set(im["r"]["none"]) == set(pc.METHODS)
    assert im["r"]["none"]["SaddleTag"][0] == 1
    # the numbering continues across chunks: chunk 1 of n=1 is image 1
    assert pc.run_task(dict(a, chunk=1))["imgs"][0]["i"] == 1
    assert json.loads(json.dumps(r1)) == r1


# ---- april なしで走る確認（検出の代わりに手で作った点を返す）
def test_solve_pose_is_the_synth_common_procedure():
    """solve_pose は synth_common.pose_from_points（IPPE + LM）の写し。april が入っていれば、同じ値になることを確かめる。"""
    sc = _scene(96, 45)
    obj = np.c_[(np.float64([[0, 0], [K, 0], [K, K], [0, K]]) - K / 2) * (pc.SIZE / K), np.zeros(4)]
    geo = pc.geometry(sc, None, 0.0, 1.0, K)
    R, t = pc.solve_pose(obj, geo["gt"], sc["K"])
    assert np.abs(R - sc["R"]).max() < 1e-2 and np.abs(t - sc["t"]).max() < 1e-1 * max(1.0, np.abs(sc["t"]).max())
    sy = pytest.importorskip("synth_common")
    r, tt = sy.pose_from_points(obj, geo["gt"], sc["K"], None)
    assert np.array_equal(cv2.Rodrigues(r)[0], R) and np.array_equal(np.ravel(tt), t)


def test_baseline_corner_order_is_aligned_to_the_truth(monkeypatch):
    sc, ids, phi0, sign = pc.scene_of(1234, 96, 0, 0, W, H)
    geo = pc.geometry(sc, None, phi0, sign, K)
    c = np.roll(geo["gt"], 1, 0) + 0.05                                   # the same corners, listed from another one
    monkeypatch.setattr(pc, "detect_full", lambda m, img, off: [(5, c, np.float64([[0, 0], [1, 0], [1, 1], [0, 1]]), c, None)])
    r = pc.judge_image("ArUco", np.zeros((H, W), np.uint8), 5, geo, sc, 96, (0.0, 0.0), K)
    assert r[0] == 1 and r[4] < 0.5 and r[6] < 0.5 and r[8] < 1e-3, r


def test_run_task_uses_the_same_noise_and_skips_grazing(monkeypatch):
    seen = []
    monkeypatch.setattr(pc.ed, "detectors", lambda: None)
    monkeypatch.setattr(pc.ed, "modules_of", lambda m, tid: M)
    monkeypatch.setattr(pc, "render_curved", lambda mods, sc, prof, phi, light=None, fast=True: np.zeros(sc["bg"].shape, np.float32))
    monkeypatch.setattr(pc, "judge_image", lambda m, img, *a: (seen.append((m, img.copy())), [1, 0, 0, 0.0] + [0.0] * 6)[1])
    a = dict(size=48, tilt=0, chunk=0, n=1, seed=1234, conds=["cyl+0.1@0"], april_off=[0.0, 0.0], W=W, H=H)
    r = pc.run_task(a)
    assert len(seen) == 2 * len(pc.METHODS)                              # base and the condition, for each method
    for m in pc.METHODS:
        base, cond = [im for mm, im in seen if mm == m]
        assert np.array_equal(base, cond), m                             # the same noise array for the base and the condition
    assert not np.array_equal(seen[0][1], seen[2][1])                    # the noise differs between methods
    orig = pc.geometry
    monkeypatch.setattr(pc, "geometry", lambda sc, cond, phi0, sign, k: dict(orig(sc, cond, phi0, sign, k), **({} if cond is None else {"graz": 90.0})))
    seen.clear()
    r = pc.run_task(a)
    assert len(seen) == len(pc.METHODS) and r["imgs"][0]["r"]["cyl+0.1@0"] == {}      # a grazing image is not rendered or judged


def test_shading_is_applied_only_when_asked_and_on_the_right_side(monkeypatch):
    sc = _scene(96, 0)
    prof = pc.profile("cyl", 0.8)
    for c, expect in (("cyl+0.8@0", None), ("cyl+0.8@0:sh", "light")):
        geo = pc.geometry(sc, pc.COND[c], 0.0, 1.0, K)
        assert (geo["light"] is None) == (expect is None)
    assert pc.geometry(sc, None, 0.0, 1.0, K)["light"] is None
    for sg in (1.0, -1.0):                                                              # the light follows the scene's random sign
        assert np.array_equal(pc.geometry(sc, pc.COND["cyl+0.8@0:sh"], 0.0, sg, K)["light"], pc.light_vec(sg))
    light = pc.light_vec(+1)
    plain = pc.render_curved(M, sc, prof, 0.0)
    shaded = pc.render_curved(M, sc, prof, 0.0, light=light)
    q = pc.QUIET
    pts = pc.project(sc, prof, 0.0, np.array([[K + 0.5 * q, K / 2], [-0.5 * q, K / 2]]), K)        # the white margin at the +s end and at the -s end
    (xa, ya), (xb, yb) = (np.rint(p).astype(int) for p in pts)
    assert shaded[ya, xa] / plain[ya, xa] > 1.1 and shaded[yb, xb] / plain[yb, xb] < 0.8      # the end that faces the light (+s for sign +1) is brighter
    monkeypatch.setattr(pc, "shading", lambda th, light: np.full_like(th, 0.5))
    assert np.array_equal(pc.render_curved(M, sc, prof, 0.0), plain)                      # no light: the shading is not used
    assert pc.render_curved(M, sc, prof, 0.0, light=light).mean() < plain.mean()


def test_ideal_pose_depends_on_the_points_used():
    """理想の姿勢（描画なし）は、四隅なら取り違えず、内側の格子点だけだと取り違える画像がある（48 px、傾き 0°、凹の円筒）。"""
    e = pc.ideal_rotation_errors(1234, 48, 0, "cyl-0.4@0", 100, pc.W0, pc.H0)
    assert (e["corners"] > 20).sum() == 0 and (e["inner"] > 20).sum() >= 40
    e = pc.ideal_rotation_errors(1234, 48, 0, "cyl-0.8@0", 100, pc.W0, pc.H0)
    assert (e["corners"] > 20).sum() == 0 and (e["inner"] > 20).sum() >= 60


def test_w7_has_no_common_set_condition_and_base_flips_count():
    flip = lambda i: _x(0.2, tot=(30, 0.1)) if i < 10 else _x()           # noqa: E731
    # the others detect only 20 images (common set < 50): W7 still applies, as the posted rule says
    few = lambda i: _x(0.3) if i < 20 else BAD                            # noqa: E731
    e = _cell([_row(48, _make(60, flip, f_ar=few, f_ap=few))])
    assert "L5" in e["rules"] and "W7" in e["rules"]
    # a base that flips as often as the condition is not an L5
    imgs = [_img(i, _rec(_x(0.2, tot=(30, 0.1)) if i < 10 else _x(), _x(0.3), _x(0.3)), _rec(flip(i) if i < 13 else _x(), _x(0.3), _x(0.3)))
            for i in range(60)]
    assert "L5" not in _cell([_row(48, imgs)])["rules"]
    # 13 of 60 flipping in the condition against 10 of 60 in the base: +5.0 points is exactly L5 at 15 of 60 -> use 13 (+5.0) and 12 (+3.3)
    imgs2 = [_img(i, _rec(_x(0.2, tot=(30, 0.1)) if i < 10 else _x(), _x(0.3), _x(0.3)), _rec(_x(0.2, tot=(30, 0.1)) if i < 12 else _x(), _x(0.3), _x(0.3)))
             for i in range(60)]
    assert "L5" not in _cell([_row(48, imgs2)])["rules"]
    # the boundary: the condition at 13 of 60 against the base at 10 of 60 is exactly +5.0 points and hits L5
    imgs3 = [_img(i, _rec(_x(0.2, tot=(30, 0.1)) if i < 10 else _x(), _x(0.3), _x(0.3)), _rec(_x(0.2, tot=(30, 0.1)) if i < 13 else _x(), _x(0.3), _x(0.3)))
             for i in range(60)]
    assert "L5" in _cell([_row(48, imgs3)])["rules"]


def test_table_marks_unmeasured_replication(tmp_path, capsys):
    main, rep = tmp_path / "m.jsonl", tmp_path / "r.jsonl"
    imgs = _make(60, lambda i: _x(0.2, tot=(30, 0.1)) if i < 10 else _x())
    row = dict(_row(48, imgs), april_off=[0.0, 0.0])
    main.write_text(json.dumps(row) + "\n")
    other = dict(row, imgs=[dict(im, r={"none": im["r"]["none"], "cyl+0.4@0": im["r"]["cyl+0.8@0"]}, graz={"none": 40.0, "cyl+0.4@0": 40.0},
                                 cphys={"none": 0.0, "cyl+0.4@0": 1.0}) for im in imgs])
    rep.write_text(json.dumps(other) + "\n")

    class A:
        pass
    a = A()
    a.cur, a.rep, a.write = str(main), [str(rep)], False
    pc.cmd_table(a)
    out = capsys.readouterr().out
    assert "追試は未測定" in out and "追試で測っていない当たりの条件: 1" in out and "追試では当たらず" not in out


def test_figure_words_and_failure_picks():
    assert pc.cond_words("cyl-0.2@0") == "へこんだ円筒 5.7°"
    assert pc.cond_words("cyl+0.4@45") == "出っ張った円筒 11.4°（曲がりの軸 45°）"
    assert pc.cond_words("lift0.05@0:sh") == "端の浮き 19.1°、陰影つき"
    # the failure examples are fixed in advance and need a replicated hit; failure is judged by the total rotation
    imgs = [dict(i=i, graz={"none": 40.0, "cyl-0.2@0": 40.0}, cphys={"none": 0.0, "cyl-0.2@0": 1.0},
                 r={"none": _rec(_x(), _x(), _x()), "cyl-0.2@0": _rec(_x(0.2, tot=(30, 0.1), det=(30, 0.1)) if i % 2 else _x(), _x(), _x())}) for i in range(10)]
    rows = [dict(size=48, tilt=45, chunk=0, n=10, seed=1234, conds=["cyl-0.2@0"], april_off=[0, 0], imgs=imgs)]
    assert [x[3] for x in pc.pick_examples(rows, {(48, 45, "cyl-0.2@0", "W7")})[1]] == [1, 3]
    assert pc.pick_examples(rows, {(48, 0, "cyl-0.4@0", "W7")})[1] == []


def test_success_examples_cover_three_kinds_and_have_small_rotation_error():
    """成功例は、凸の円筒（軸 0°）・端の浮き・波を 1 つずつ。正解との回転が 5° 以下の画像から、四隅のずれが中央値に近いものを選ぶ。"""
    def rows_for(cell_conds):
        out = []
        for (size, tilt), cond in cell_conds.items():
            imgs = []
            for i in range(11):
                # the corner error grows with i; image 5 has the median error but a large total rotation
                st_ = _x(0.1 * (i + 1), tot=(30.0, 0.1) if i == 5 else (1.0, 0.1))
                imgs.append(dict(i=i, graz={"none": 40.0, cond: 40.0}, cphys={"none": 0.0, cond: 1.0},
                                 r={"none": _rec(_x(), _x(), _x()), cond: _rec(st_, _x(), _x())}))
            out.append(dict(size=size, tilt=tilt, chunk=0, n=11, seed=1234, conds=[cond], april_off=[0, 0], imgs=imgs))
        return out
    cells = {(48, 45): "cyl+0.8@0", (96, 0): "lift0.05@0", (96, 45): "wave0.02/1@0"}
    ok, _ = pc.pick_examples(rows_for(cells))
    assert [(x[0], x[1], x[2]) for x in ok] == [(48, 45, "cyl+0.8@0"), (96, 0, "lift0.05@0"), (96, 45, "wave0.02/1@0")]
    assert all(x[3] in (4, 6) for x in ok)                  # 5 (the median error) is excluded for its 30 degree total rotation; 4 and 6 are next to the median
    # a kind in the wrong cell (a concave cylinder where a convex one is expected) is not used
    assert pc.pick_examples(rows_for({(48, 45): "cyl-0.8@0"}))[0] == []
