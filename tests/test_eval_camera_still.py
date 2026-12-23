"""#180: the still-image camera-pipeline evaluation of benchmarks/eval_camera_still.py (small images, no exact JPEG bytes)."""
import importlib.util
import json
import pathlib

import cv2
import numpy as np
import pytest

import saddletag as st

_spec = importlib.util.spec_from_file_location(
    "eval_camera_still", pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "eval_camera_still.py")
ec = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ec)

W, H = 640, 360


def _scene(size=80, tilt=0, i=0):
    r = np.random.default_rng(np.random.SeedSequence([180, size, tilt, i]))
    return ec.scene(r, W, H, size, tilt), r


def _base(sc, tid=3, sigma=2.0, blur=0.0, seed=0, psf=None):
    return ec.base_image(sc, st.module_matrix(tid), sigma, blur, np.random.default_rng(seed), psf)


def _args(**k):
    a = dict(size=160, tilt=0, sigma=2.0, blur=0.0, chunk=0, n=2, seed=1234, ablate=False, april_off=[0.0, 0.0], W=W, H=H)
    a.update(k)
    return a


def test_truth_corners_match_render_without_noise():
    # the ground-truth corners come from the same formula as the render: no half-pixel offset
    errs = []
    for size, tilt in ((48, 0), (80, 45), (160, 60)):
        for i in range(3):
            sc, r = _scene(size, tilt, i)
            tid = int(r.integers(0, len(st.CODES)))
            c = ec.judge("SaddleTag", ec.to_u8(_base(sc, tid, sigma=0.0)), tid, sc, size)
            assert c[0] == 1 and c[1] == 0 and c[2] == 0
            errs.append(c[3])
    assert max(errs) < 0.2          # max over the 4 corners, px


def test_baselines_truth_without_noise():
    pytest.importorskip("pupil_apriltags")
    sc, r = _scene(160, 0, 0)
    off = ec.measure_april_off(n=6, W=1280, H=720)
    assert all(v in (0.0, 0.5, 1.0, -0.5, -1.0) for v in off)          # rounded to 0.5 px
    for m, lim in (("ArUco", 1.5), ("AprilTag", 0.7)):
        tid = int(r.integers(0, ec.ed.n_ids(m)))
        img = ec.to_u8(ec.base_image(sc, ec.ed.modules_of(m, tid), 0.0, 0.0, np.random.default_rng(0)))
        c = ec.judge(m, img, tid, sc, 160, off)
        assert c[0] == 1 and c[3] < lim, (m, c)


def test_none_is_passthrough():
    sc, _ = _scene()
    base = _base(sc)
    assert base.dtype == np.float32
    assert ec.PROCS[0] == ("none", [])
    assert np.array_equal(ec.apply_proc(base, ec.PROC["none"]), np.clip(np.rint(base), 0, 255).astype(np.uint8))
    u8 = ec.to_u8(base)
    assert np.array_equal(ec.apply_proc(u8.astype(np.float32), []), u8)          # already 8 bit: untouched
    assert len(set(ec.PROC_NAMES)) == len(ec.PROC_NAMES)
    for name, steps in ec.PROCS[1:]:
        out = ec.apply_proc(base, steps)
        assert out.shape == base.shape and out.dtype == np.uint8 and not np.array_equal(out, u8), name
    for name in ("all weak", "all strong"):
        assert [k for k, _ in ec.PROC[name]] == ["denoise", "sharpen", "jpeg"]
    # 1-step-removed sets of the strong set
    assert [k for k, _ in ec.PROC["strong -denoise"]] == ["sharpen", "jpeg"]
    assert [k for k, _ in ec.PROC["strong -sharpen"]] == ["denoise", "jpeg"]
    assert [k for k, _ in ec.PROC["strong -jpeg"]] == ["denoise", "sharpen"]


def test_deterministic_and_paired_across_procs():
    sc1, _ = _scene(i=1)
    sc2, _ = _scene(i=1)
    sc3, _ = _scene(i=2)
    psf, _ = ec.sk.make_psf("line", 6.0, np.random.default_rng(1))
    a, b = _base(sc1, blur=6.0, psf=psf), _base(sc2, blur=6.0, psf=psf)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, _base(sc3, blur=6.0, psf=psf))
    for _, steps in ec.PROCS:
        assert np.array_equal(ec.apply_proc(a, steps), ec.apply_proc(b, steps))
    # none and JPEG 95 start from the very same float base image: the base is not changed by a process
    keep = a.copy()
    ec.apply_proc(a, ec.PROC["jpeg95"])
    ec.apply_proc(a, ec.PROC["all strong"])
    assert np.array_equal(a, keep)


def test_chunk_is_the_same_with_and_without_ablation():
    pytest.importorskip("pupil_apriltags")
    # the noise seed has no process name in it: two runs of a chunk give the same per-image results for the shared "none"
    r1 = ec.run_task(_args(n=2, size=160))
    r2 = ec.run_task(_args(n=2, size=160, ablate=True))
    assert [im["none"] for im in r1["imgs"]] == [im["none"] for im in r2["imgs"]]
    assert set(r1["procs"]) == set(ec.PROC_NAMES) and set(r2["procs"]) == set(ec.ABLATE_PROCS)
    assert set(ec.run_task(_args(blur=6.0, n=1))["procs"]) == set(ec.BLUR_PROCS)


def test_blur_and_noise_levels():
    sc, _ = _scene()
    clean = _base(sc, sigma=0.0)
    d = _base(sc, sigma=8.0) - clean
    assert 7.0 < d.std() < 9.0 and abs(d.mean()) < 0.3
    psf, _ = ec.sk.make_psf("line", 6.0, np.random.default_rng(1))
    blurred = _base(sc, sigma=0.0, blur=6.0, psf=psf)
    assert cv2.Laplacian(blurred, cv2.CV_32F).var() < cv2.Laplacian(clean, cv2.CV_32F).var()


def test_process_sanity():
    sc, _ = _scene()
    base = _base(sc, sigma=8.0)
    x = ec.to_u8(base).astype(float)
    dd = {q: np.abs(ec.jpeg(ec.to_u8(base), q).astype(float) - x).mean() for q in (95, 50, 15)}
    assert dd[95] < dd[50] < dd[15] < 20
    flat = np.full((64, 64), 128, np.float32)
    n = np.empty(flat.shape, np.float32)
    cv2.setRNGSeed(3)
    cv2.randn(n, 0, 8)
    nf = flat + n
    assert ec.denoise(nf, "weak").std() < nf.std() and ec.denoise(nf, "strong").std() < ec.denoise(nf, "weak").std()
    edge = np.full((64, 64), 30, np.float32)
    edge[:, 32:] = 215
    edge = cv2.GaussianBlur(edge, (0, 0), 0.7)
    ov = ec.overshoot()
    assert ov["none"]["over_pct"] == 0 and ov["sharpen strong"]["over_pct"] > ov["sharpen weak"]["over_pct"] > 0
    assert ov["denoise strong"]["over_pct"] == 0          # an edge-preserving smoother does not overshoot a step
    ws, ss = ec.sharpen(edge, "weak"), ec.sharpen(edge, "strong")
    assert ss.max() > ws.max() > edge.max() and ss.min() < ws.min() < edge.min()


def test_saddletag_reads_processed_images():
    sc, r = _scene(160, 0, 0)
    tid = int(r.integers(0, len(st.CODES)))
    base = _base(sc, tid)
    for p in ("none", "jpeg95", "jpeg75", "denoise weak", "sharpen weak"):
        c = ec.judge("SaddleTag", ec.apply_proc(base, ec.PROC[p]), tid, sc, 160)
        assert c[0] == 1 and c[1] == 0 and c[2] == 0, p
    free = ec.base_image(sc, None, 2.0, 0.0, np.random.default_rng(0))
    for p in ec.PROC_NAMES:
        assert st.detect(ec.apply_proc(free, ec.PROC[p])) == [], p


def test_corner_max_err_and_classify():
    gt = np.array([[100, 100], [200, 100], [200, 200], [100, 200]], float)
    assert ec.corner_max_err(np.roll(gt, 1, 0), gt) == 0 and ec.corner_max_err(gt[::-1], gt) == 0
    c = gt.copy()
    c[2] += (3, 4)
    assert ec.corner_max_err(c, gt) == pytest.approx(5.0)          # the largest of 4 corners, not the mean
    ctr = gt.mean(0)
    assert ec.classify([(5, gt)], 5, ctr, gt, 100) == [1, 0, 0, 0.0]
    assert ec.classify([(6, gt + 1)], 5, ctr, gt, 100)[:3] == [0, 1, 0]
    assert ec.classify([(5, gt + 300)], 5, ctr, gt, 100)[:3] == [0, 0, 1]
    assert ec.classify([], 5, ctr, gt, 100) == [0, 0, 0, None]


def _im(none, procs):
    """none / procs: SaddleTag の [ok, wrong, far, err]。ArUco と AprilTag は ok で err 0.3（基準・処理後とも）。"""
    other = [1, 0, 0, 0.3]
    rec = {"none": {"SaddleTag": none, "ArUco": other, "AprilTag": other}}
    for p, v in procs.items():
        rec[p] = {"SaddleTag": v, "ArUco": other, "AprilTag": other}
    return rec


def _row(size, imgs, chunk=0, sigma=2.0):
    return dict(size=size, tilt=0, sigma=sigma, blur=0.0, chunk=chunk, n=len(imgs), imgs=imgs, april_off=[0.5, 0.5])


def test_rules_L1_to_W3():
    good, bad = [1, 0, 0, 0.2], [0, 0, 0, None]
    n = 100
    # jpeg30: 12 of 100 lose detection (L1); all of the others stay at 0.2 px -> no L2 / L3
    imgs = [_im(good, {"jpeg30": bad if i < 12 else good}) for i in range(n)]
    j = ec.judge_cells([_row(48, imgs)])
    e = [c for c in j["cells"] if c["proc"] == "jpeg30"][0]
    assert e["rules"] == ["L1", "W1"]          # ArUco / AprilTag stay at 100%, SaddleTag is 12 points lower
    assert e["rate"] == 0.88 and e["base_rate"] == 1.0
    # 9 points down: no L1
    imgs = [_im(good, {"jpeg30": bad if i < 9 else good}) for i in range(n)]
    assert "L1" not in [c for c in ec.judge_cells([_row(48, imgs)])["cells"] if c["proc"] == "jpeg30"][0]["rules"]
    # L2: median error rises by 0.51 px (0.49 does not count) (size 48 -> max(0.5, 0.48)); ArUco / AprilTag stay at 0.3 -> W2 as well
    imgs = [_im(good, {"jpeg30": [1, 0, 0, 0.71]}) for _ in range(60)]
    e = [c for c in ec.judge_cells([_row(48, imgs)])["cells"] if c["proc"] == "jpeg30"][0]
    assert e["rules"] == ["L2", "W2"]
    imgs = [_im(good, {"jpeg30": [1, 0, 0, 0.69]}) for _ in range(60)]
    assert [c for c in ec.judge_cells([_row(48, imgs)])["cells"] if c["proc"] == "jpeg30"][0]["rules"] == []
    # L2 needs a common set of at least 50
    imgs = [_im(good, {"jpeg30": [1, 0, 0, 1.5]}) for _ in range(49)]
    assert [c for c in ec.judge_cells([_row(48, imgs)])["cells"] if c["proc"] == "jpeg30"][0]["rules"] == []
    # size 160: the L2 threshold is 1% of the size = 1.6 px
    imgs = [_im(good, {"jpeg30": [1, 0, 0, 1.7]}) for _ in range(60)]
    assert "L2" not in [c for c in ec.judge_cells([_row(160, imgs)])["cells"] if c["proc"] == "jpeg30"][0]["rules"]
    imgs = [_im(good, {"jpeg30": [1, 0, 0, 1.9]}) for _ in range(60)]
    assert "L2" in [c for c in ec.judge_cells([_row(160, imgs)])["cells"] if c["proc"] == "jpeg30"][0]["rules"]
    # L3: 2 of 100 go from <= 5 px to > 5 px; 1 of 100 does not
    imgs = [_im(good, {"jpeg30": [1, 0, 0, 6.0] if i < 2 else good}) for i in range(n)]
    assert "L3" in [c for c in ec.judge_cells([_row(160, imgs)])["cells"] if c["proc"] == "jpeg30"][0]["rules"]
    imgs = [_im(good, {"jpeg30": [1, 0, 0, 6.0] if i < 1 else good}) for i in range(n)]
    assert "L3" not in [c for c in ec.judge_cells([_row(160, imgs)])["cells"] if c["proc"] == "jpeg30"][0]["rules"]
    # L3 by the relative rule: 24 px tag, 1.5 px (> 5% = 1.2) while the base was 0.2
    imgs = [_im(good, {"jpeg30": [1, 0, 0, 1.5] if i < 5 else good}) for i in range(n)]
    assert "L3" in [c for c in ec.judge_cells([_row(24, imgs)])["cells"] if c["proc"] == "jpeg30"][0]["rules"]
    # skipped: base rate under 80% (no rules, still listed)
    imgs = [_im(good if i < 70 else bad, {"jpeg30": bad}) for i in range(n)]
    e = [c for c in ec.judge_cells([_row(48, imgs)])["cells"] if c["proc"] == "jpeg30"][0]
    assert e["skipped"] and e["rules"] == []
    # W3: new wrong ID, and jpeg15 (a reference value) is not judged
    imgs = [_im(good, {"jpeg30": [1, 1, 0, 0.2] if i == 0 else good, "jpeg15": [0, 1, 0, None]}) for i in range(n)]
    j = ec.judge_cells([_row(48, imgs)])
    assert [(w["proc"], w["new_wrong"]) for w in j["w3"]] == [("jpeg30", 1)]
    assert "jpeg15" not in {c["proc"] for c in j["cells"]}
    assert (48, 0, 2.0, 0.0, "jpeg30", "W3") in ec.hit_keys(j)


def test_rule_W1_needs_baselines_to_be_better():
    good, bad = [1, 0, 0, 0.2], [0, 0, 0, None]
    worse = {"none": {m: good for m in ec.METHODS}, "jpeg30": {"SaddleTag": bad, "ArUco": bad, "AprilTag": bad}}
    imgs = [dict(worse) for _ in range(100)]
    e = [c for c in ec.judge_cells([_row(48, imgs)])["cells"] if c["proc"] == "jpeg30"][0]
    assert "L1" in e["rules"] and "W1" not in e["rules"]          # everybody loses: a limit, not a weakness


def test_rule_W4_tag_free():
    def im(base, p):
        return {"none": {m: base for m in ec.METHODS}, "jpeg30": {m: p for m in ec.METHODS}}
    def row(ps):
        return dict(size=0, tilt=0, sigma=2.0, blur=0.0, chunk=0, n=len(ps), imgs=[im(0, p) for p in ps], april_off=[0, 0])
    f = ec.judge_cells([row([1, 0, 0, 0])])["free"]
    assert [x["rule"] for x in f if x["method"] == "SaddleTag" and x["proc"] == "jpeg30"] == ["limit"]
    f = ec.judge_cells([row([1, 2, 0, 0])])["free"]
    x = [x for x in f if x["method"] == "SaddleTag" and x["proc"] == "jpeg30"][0]
    assert x["rule"] == "W4" and x["new"] == 2 and x["dets"] == 3 and x["images"] == 2 and x["n"] == 4
    assert [y["rule"] for y in f if y["method"] != "SaddleTag"] == [None, None]
    # a detection already present in the base image is not counted as new
    j = ec.judge_cells([dict(size=0, tilt=0, sigma=2.0, blur=0.0, chunk=0, n=2, april_off=[0, 0], imgs=[im(1, 1), im(1, 1)])])
    assert all(y["new"] == 0 and y["rule"] is None for y in j["free"])


def test_chunks_resume_and_replication_args(tmp_path, capsys, monkeypatch):
    ts = ec.tasks_of(200, 300)
    s1 = len(ec.SIZES) * len(ec.TILTS) * len(ec.SIGMAS)
    s3 = len(ec.SIZES_BLUR) * len(ec.TILTS) * len(ec.SIGMAS)
    assert len(ts) == (s1 + s3) * 4 + len(ec.SIGMAS) * 6
    assert len({(t["size"], t["tilt"], t["sigma"], t["blur"], t["chunk"]) for t in ts}) == len(ts)
    assert all(t["blur"] == 0.0 for t in ts if t["size"] in (24, 32))                   # blur is only for 48 / 80 / 160
    rep = ec.tasks_of(200, 300, seed=4321, cells=[(48, 0, 2.0, 0.0), (80, 45, 8.0, 6.0)])
    assert len(rep) == 8 and {t["seed"] for t in rep} == {4321}
    out = tmp_path / "o.jsonl"
    out.write_text("".join(json.dumps(dict(size=t["size"], tilt=t["tilt"], sigma=t["sigma"], blur=t["blur"], chunk=t["chunk"],
                                           n=t["n"], seed=t["seed"], ablate=t["ablate"])) + "\n"
                           for t in ts))

    class A:
        pass
    a = A()
    a.out, a.n, a.nfree, a.chunk, a.seed_base, a.cells, a.ablate = str(out), 200, 300, 50, 1234, None, False
    a.root, a.tag, a.workers, a.budget = "", "t", 1, 1
    ec.cmd_run(a)
    assert "0 tasks left" in capsys.readouterr().out
    monkeypatch.setattr(ec, "measure_april_off", lambda seed=0: [0.5, 0.5])           # no heavy work here
    a.cells, a.budget = ["48,0,2,0"], 0
    # the same file: another seed or the ablation is not "already done"
    for seed, ablate, left in ((1234, False, 0), (4321, False, 4), (1234, True, 4)):
        a.seed_base, a.ablate = seed, ablate
        ec.cmd_run(a)
        assert f"{left} tasks left" in capsys.readouterr().out


def test_run_task_smoke():
    pytest.importorskip("pupil_apriltags")
    r = ec.run_task(_args(n=2))
    assert len(r["imgs"]) == 2 and set(r["imgs"][0]) == set(ec.PROC_NAMES)
    assert all(r["imgs"][i]["none"]["SaddleTag"][0] == 1 for i in range(2))
    f = ec.run_task(_args(size=0, tilt=0, n=2))
    assert f["imgs"][0]["none"]["SaddleTag"] == 0
    # chunk 1 of n=1 is image 1 of chunk 0 of n=2 (the numbering continues, so a resumed run is the same run)
    assert ec.run_task(_args(chunk=1, n=1))["imgs"][0] == r["imgs"][1]
