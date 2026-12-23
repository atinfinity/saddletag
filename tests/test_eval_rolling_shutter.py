"""#184: the rolling-shutter evaluation of benchmarks/eval_rolling_shutter.py (small images; the AprilTag part is skipped without pupil_apriltags)."""
import importlib.util
import pathlib

import cv2
import numpy as np
import pytest

import saddletag as st

_B = pathlib.Path(__file__).resolve().parents[1] / "benchmarks"
_spec = importlib.util.spec_from_file_location("eval_rolling_shutter", _B / "eval_rolling_shutter.py")
er = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(er)
ec, ed = er.ec, er.ed

W, H = 640, 360


def _scene(size=80, tilt=0, i=0, seed=1234):
    sc, ids = er.make_scene(seed, size, tilt, i, W, H)
    return sc, ids


def test_zero_motion_equals_static_render_inside_tag():
    sc, ids = _scene(80, 45)
    M = st.module_matrix(ids["SaddleTag"])
    ref = ed.render(M, 80, sc["K"], sc["R"], sc["t"], sc["bg"], ("gauss", 0.0))
    img, gt, w = er.render_proc(M, sc, "base", W, H)
    assert not w.any()
    c = sc["corners"].mean(0)
    mask = np.zeros(img.shape, np.uint8)
    cv2.fillConvexPoly(mask, np.round((sc["corners"] - c) * 1.08 + c).astype(np.int32), 1)
    assert np.abs(img - ref)[mask > 0].max() < 0.5
    assert np.allclose(gt, sc["corners"])


@pytest.mark.parametrize("kind", ["h", "down", "up", "diag"])
def test_omega_moves_center_by_D(kind):
    sc, _ = _scene(80, 0)
    D = 72.0
    w = er.omega_for(sc["K"], sc["center"], D * np.array(er.DIRS[kind]))
    e = 1e-5          # the speed (px per readout) at the centre's row; over a whole readout the image motion is not exactly linear
    q = er.G(sc["K"], w, [e])[0] @ np.r_[sc["center"], 1]
    d = (q[:2] / q[2] - sc["center"]) / e
    assert np.allclose(d, D * np.array(er.DIRS[kind]), rtol=0.005, atol=0.05)


def test_apparent_shear_and_stretch():
    sc, _ = _scene(80, 0)
    c = sc["center"]
    pts = np.array([c + [0, dy] for dy in (-40.0, 0.0, 40.0)])
    assert np.allclose(er.apparent(sc, np.zeros(3), pts, 1.0, H), pts)
    # horizontal: the shift grows linearly with the row (about D * (v - vc) / H)
    D = 36.0
    w = er.omega_of(sc, D, "h")
    sh = er.apparent(sc, w, pts, 1.0, H)[:, 0] - pts[:, 0]
    assert abs(sh[1]) < 1e-6
    assert abs(sh[2] + sh[0]) < 0.05 * abs(sh[2] - sh[0]) + 1e-6          # odd in the row
    assert abs((sh[2] - sh[0]) / 80 - D * 1.0 / H * 1.0) < 0.2 * D / H     # slope ~ D / H
    # down: vertical stretch by 1 / (1 - D / H) (rows read while the image moves in the reading direction)
    w = er.omega_of(sc, 36.0, "down")
    y = er.apparent(sc, w, pts, 1.0, H)[:, 1]
    assert abs((y[2] - y[0]) / 80 - 1 / (1 - 36.0 / H)) < 0.01
    # global shutter: no row term
    assert np.allclose(er.apparent(sc, w, pts, 0.0, H), pts)


def test_noiseless_160px_d72_corners_match_apparent_position():
    # the acceptance criterion (1280x720, as in the evaluation): against the corners where the tag appears, below 0.5 px
    # (the static corners are 5 px or more off)
    n = 0
    for i in range(6):
        for kind in ("h", "down"):
            sc, ids = er.make_scene(1234, 160, 45, i)
            M = st.module_matrix(ids["SaddleTag"])
            img, gt, w = er.render_proc(M, sc, f"{kind} 72")
            u8 = er.noisy(img, 0, 1)
            c = ec.classify([(i_, c_) for i_, c_, _ in er.detect_full("SaddleTag", u8)], ids["SaddleTag"], gt.mean(0), gt, 160)
            assert c[0] == 1 and c[3] < 0.5, c
            assert ec.corner_max_err(gt, sc["corners"]) > 3.0
            n += 1
    assert n == 12


def test_record_has_pose_triplet_and_phys_is_det_independent():
    sc, ids = _scene(160, 45, seed=7)
    M = st.module_matrix(ids["SaddleTag"])
    base, gt0, w0 = er.render_proc(M, sc, "base", W, H)
    img, gt, w = er.render_proc(M, sc, "h 72", W, H)
    truth = (sc["R"], sc["t"])
    r0 = er.judge_one("SaddleTag", er.detect_full("SaddleTag", er.noisy(base, 0, 1)), ids["SaddleTag"], sc, 160, gt0, 1.0, w0, truth, H)
    r1 = er.judge_one("SaddleTag", er.detect_full("SaddleTag", er.noisy(img, 0, 1)), ids["SaddleTag"], sc, 160, gt, 1.0, w, truth, H)
    assert len(r0) == len(r1) == 10 and r0[0] == r1[0] == 1
    assert r0[4] < 1.0 and abs(r0[4] - r0[6]) < 1e-3 and r0[8] < 1e-3     # baseline: total = det, phys = 0
    assert r1[8] > 1.0 and abs(r1[4] - r1[8]) < 1.0 and r1[6] < 1.0       # the shear itself moves the pose; the detector follows it


def test_global_shutter_blur_close_to_line_psf():
    sc, ids = _scene(160, 0, seed=3)
    M = st.module_matrix(ids["SaddleTag"])
    D = 72.0
    img = er.render_rs(M, sc, er.omega_of(sc, D, "h"), 0.0, er.EXPO, er.nsub_of(D), W, H)
    # the blur is a short line along the image motion of length D / 8 = 9 px; compare with the static image blurred by that line
    st_img = er.render_rs(M, sc, np.zeros(3), 1.0, 0.0, 1, W, H)
    L = int(round(D * er.EXPO))
    k = np.zeros((1, L), np.float32)
    k[0, :] = 1.0 / L
    ref = cv2.filter2D(st_img, -1, k, borderType=cv2.BORDER_REPLICATE)
    c = sc["corners"].mean(0)
    m = np.zeros(img.shape, np.uint8)
    cv2.fillConvexPoly(m, np.round((sc["corners"] - c) * 0.9 + c).astype(np.int32), 1)
    assert np.abs(img - ref)[m > 0].mean() < 1.0


def _row(ok=1, err=0.1, rot=0.5, tr=0.5, det_rot=None, det_tr=None, ph=(0.0, 0.0)):
    return [ok, 0, 0, err if ok else None, rot if ok else None, tr if ok else None,
            (rot if det_rot is None else det_rot) if ok else None, (tr if det_tr is None else det_tr) if ok else None, ph[0], ph[1]]


def _cell_rows(base, procs, n=100, size=48, tilt=45, blur=0):
    """n images; base/procs are functions i -> {method: record}."""
    imgs = [dict({"base": base(i)}, **{p: f(i) for p, f in procs.items()}) for i in range(n)]
    return [dict(size=size, tilt=tilt, blur=blur, chunk=0, n=n, seed=0, april_off=[0, 0], imgs=imgs)]


def _all(rec):
    return {m: list(rec) for m in er.METHODS}


def _rules(rows):
    return {(e["proc"]): e["rules"] for e in er.judge_cells(rows)["cells"]}


def test_judgement_rules():
    good = _row()
    # L1 + W1: SaddleTag loses 20 points, the others do not
    def p(i):
        return {"SaddleTag": _row(ok=int(i >= 20)), "ArUco": list(good), "AprilTag": list(good)}
    r = _rules(_cell_rows(lambda i: _all(good), {"h 36": p}))
    assert "L1" in r["h 36"] and "W1" in r["h 36"]
    # L2 (corner error +0.5 px, 48 px tag) and W2 (others unchanged)
    r = _rules(_cell_rows(lambda i: _all(good), {"h 36": lambda i: {"SaddleTag": _row(err=0.8), "ArUco": list(good), "AprilTag": list(good)}}))
    assert "L2" in r["h 36"] and "W2" in r["h 36"] and "L1" not in r["h 36"]
    # L2 without W2 when every method gets worse
    r = _rules(_cell_rows(lambda i: _all(good), {"h 36": lambda i: _all(_row(err=0.8))}))
    assert "L2" in r["h 36"] and "W2" not in r["h 36"]
    # L3: 2% of the common images move to > 5 px
    r = _rules(_cell_rows(lambda i: _all(good), {"h 36": lambda i: {"SaddleTag": _row(err=9.0 if i < 2 else 0.1), "ArUco": list(good), "AprilTag": list(good)}}))
    assert "L3" in r["h 36"]
    # L4 rotation +1 deg; W6 needs det to move too and the others to be better
    bad = lambda i: {"SaddleTag": _row(rot=2.0, det_rot=1.8, ph=(0.2, 0.0)), "ArUco": list(good), "AprilTag": list(good)}     # noqa: E731
    r = _rules(_cell_rows(lambda i: _all(good), {"h 36": bad}))
    assert "L4" in r["h 36"] and "W6" in r["h 36"]
    # physical shift only (det small): L4 but not W6
    phys = lambda i: _all(_row(rot=2.0, det_rot=0.1, ph=(2.0, 0.0)))     # noqa: E731
    r = _rules(_cell_rows(lambda i: _all(good), {"h 36": phys}))
    assert "L4" in r["h 36"] and "W6" not in r["h 36"] and "W7" not in r["h 36"]
    # L5 and W7: 10% of SaddleTag's det rotations exceed 20 deg, the others none
    sw = lambda i: {"SaddleTag": _row(rot=30 if i < 10 else 0.5, det_rot=30 if i < 10 else 0.5), "ArUco": list(good), "AprilTag": list(good)}     # noqa: E731
    r = _rules(_cell_rows(lambda i: _all(good), {"h 36": sw}))
    assert "L5" in r["h 36"] and "W7" in r["h 36"]
    # W6 on the translation side: rotation fine, translation +3% with det moving too; the others are better
    trb = lambda i: {"SaddleTag": _row(rot=0.5, tr=3.5, det_tr=3.4), "ArUco": list(good), "AprilTag": list(good)}     # noqa: E731
    r = _rules(_cell_rows(lambda i: _all(good), {"h 36": trb}))
    assert "L4" in r["h 36"] and "W6" in r["h 36"]
    # L5 without W7: the others swap just as often
    sw_all = lambda i: _all(_row(rot=30 if i < 10 else 0.5, det_rot=30 if i < 10 else 0.5))     # noqa: E731
    r = _rules(_cell_rows(lambda i: _all(good), {"h 36": sw_all}))
    assert "L5" in r["h 36"] and "W7" not in r["h 36"]
    # baseline detection under 80%: not judged
    rows = _cell_rows(lambda i: {m: _row(ok=int(i < 60)) for m in er.METHODS}, {"h 36": lambda i: {m: _row(ok=0) for m in er.METHODS}})
    e = er.judge_cells(rows)["cells"][0]
    assert e["skipped"] and e["rules"] == []
    # the reference value (D = 144) is not judged
    rows = _cell_rows(lambda i: _all(good), {"h 144": lambda i: _all(_row(ok=0)), "h 36": lambda i: _all(good)})
    assert [e["proc"] for e in er.judge_cells(rows)["cells"]] == ["h 36"]
    # a new wrong ID is listed as W3; the blur cells compare rs_blur with gs_blur
    wrong = _row(); wrong[1] = 1
    rows = _cell_rows(lambda i: _all(good), {"h 36": lambda i: {"SaddleTag": wrong, "ArUco": list(good), "AprilTag": list(good)}})
    assert er.judge_cells(rows)["w3"][0]["new_wrong"] == 100
    rows = [dict(size=48, tilt=45, blur=1, chunk=0, n=100, seed=0, april_off=[0, 0],
              imgs=[{"gs_blur h 36": _all(good), "rs_blur h 36": _all(_row(ok=0))} for _ in range(100)])]
    assert "L1" in _rules(rows)["rs_blur h 36"]


def _full_imgs(n, f):
    """every PROCS entry present; f(proc, i) -> {method: record}."""
    return [{p: f(p, i) for p in er.PROCS} for i in range(n)]


def test_summary_by_size_by_tilt_use_the_common_set():
    # h 72, 100 images per cell:
    #   0-19  : base detected, missed after the shift (phys 1.0 deg; not in the common set)
    #   20-59 : base missed, detected after the shift with a huge rotation (not in the common set either)
    #   60-99 : detected in both (the common set: total 9.0 / det 0.1 / phys 8.9 deg, 3.0 / 0.1 / 2.9 %)
    def rec(p, i):
        if p == "base":
            return _all(_row(ok=int(not 20 <= i < 60), rot=0.0, tr=0.0))
        if p == "h 72":
            if i < 20:
                return _all(_row(ok=0, ph=(1.0, 1.0)))
            if i < 60:
                return _all(_row(rot=40.0, tr=40.0, det_rot=30.0, det_tr=30.0, ph=(39.0, 39.0)))
            return _all(_row(rot=9.0, tr=3.0, det_rot=0.1, det_tr=0.1, ph=(8.9, 2.9)))
        return _all(_row(ok=1, rot=1.0, tr=1.0))
    rows = [dict(size=48, tilt=t, blur=0, chunk=0, n=100, seed=0, april_off=[0, 0], imgs=_full_imgs(100, rec)) for t in (0, 45)]
    s = er.summary_of(rows)["h 72"]["SaddleTag"]
    assert s["n"] == 200 and s["ok"] == 160 and s["common_n"] == 80
    assert (s["rot_med"], s["tr_med"], s["det_rot_med"], s["phys_rot_med"], s["swap_frac"]) == (9.0, 3.0, 0.1, 8.9, 0.0)
    b = er.by_size(rows)["h 72"]["48"]["SaddleTag"]
    assert (b["n"], b["ok"], b["common_n"]) == (200, 160, 80)
    assert (b["rot_med"], b["tr_med"], b["det_rot_med"], b["phys_rot_med"], b["phys_tr_med"]) == (9.0, 3.0, 0.1, 8.9, 2.9)
    assert er.by_size(rows)["h 72"]["32"]["SaddleTag"]["n"] == 0
    for tilt in ("0", "45"):
        t = er.by_tilt(rows)["h 72"][tilt]["SaddleTag"]
        assert t["common_n"] == 40 and t["rot_med"] == 9.0 and t["rot_p90"] == 9.0 and t["rot_gt20"] == 0.0
        assert t["det_gt20"] == 0.0 and t["phys_rot_med"] == 8.9
    # a tail over 20 deg inside the common set is counted
    rows[1]["imgs"] = _full_imgs(100, lambda p, i: _all(_row(rot=25.0 if i % 5 == 0 else 5.0, det_rot=1.0)) if p == "h 72" else _all(_row()))
    t = er.by_tilt(rows)["h 72"]["45"]["SaddleTag"]
    assert t["rot_gt20"] == pytest.approx(0.2) and t["rot_p90"] == 25.0 and t["det_gt20"] == 0.0 and t["common_n"] == 100


def test_free_images_w4():
    mk = lambda i: {"base": {m: 0 for m in er.METHODS}, "h 36": {"SaddleTag": 1 if i < 2 else 0, "ArUco": 0, "AprilTag": 0}}     # noqa: E731
    rows = [dict(size=0, tilt=0, blur=0, chunk=0, n=10, seed=0, april_off=[0, 0], imgs=[mk(i) for i in range(10)])]
    f = [x for x in er.judge_cells(rows)["free"] if x["method"] == "SaddleTag" and x["proc"] == "h 36"][0]
    assert f["rule"] == "W4" and f["new"] == 2


def test_run_task_is_deterministic():
    pytest.importorskip("pupil_apriltags")
    a = dict(size=80, tilt=45, blur=0, chunk=0, n=2, seed=1234, april_off=[0.0, 0.0], W=W, H=H)
    r1, r2 = er.run_task(a), er.run_task(dict(a))
    assert r1["imgs"] == r2["imgs"]
    assert set(r1["imgs"][0]) == set(er.PROCS) and set(r1["imgs"][0]["base"]) == set(er.METHODS)
    f = er.run_task(dict(a, size=0, n=2))
    assert set(f["imgs"][0]) == set(er.FREE_PROCS)
