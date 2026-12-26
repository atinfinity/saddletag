import importlib.util
import json
from pathlib import Path

import cv2

RESULTS = Path(__file__).resolve().parents[1] / "benchmarks" / "results"
# These three import benchmarks/bench.py, which needs the bench group (not installed in CI): they are drawn only where it is installed.
NEEDS_BENCH = {"occlusion", "pose_small", "fake_grid"}
HAS_BENCH = importlib.util.find_spec("pupil_apriltags") is not None


def _load():
    path = Path(__file__).resolve().parents[1] / "scripts" / "make_doc_figures.py"
    spec = importlib.util.spec_from_file_location("make_doc_figures", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_doc_figures(tmp_path):
    """All 35 figures (32 without the bench group) are drawn (failure, defocus, uneven, backlight and the limitations figures with 2 images per condition) and stay small."""
    mod = _load()
    assert len(mod.FIGURES) == 35
    names = [k for k in mod.FIGURES if HAS_BENCH or k not in NEEDS_BENCH]
    stats = mod.main(tmp_path, only=names, n=2)
    assert sorted(stats) == sorted(names) and len(stats) >= 32
    for name, (path, shape, _) in stats.items():
        img = cv2.imread(str(path))
        assert img is not None and img.shape == shape, name
        assert path.stat().st_size < (330_000 if name in ("backlight", "far_tags", "low_contrast") else 200_000), name      # 3 rows, a whole frame and 6 crops, brightened noise
    s = {k: v[2] for k, v in stats.items()}
    assert s["algo_marker_structure"]["saddles"] == 28                   # ID 0
    assert s["decode"]["id"] == s["decode"]["true"] and s["decode"]["erased"] >= 1
    assert s["candidates"]["tags"] == 3
    assert s["blurdec"]["got"] == s["blurdec"]["tid"]
    assert s["kcheck"]["got"] != s["kcheck"]["tid"] and s["kcheck"]["ok"] and not s["kcheck"]["got_ok"]
    assert s["saddle_window"]["meas_med"] < s["saddle_window"]["pred_med"]
    assert s["dense_fit"]["rms1"] < s["dense_fit"]["rms0"]
    assert s["lens_view"]["found"] == 1
    assert s["getting_started"]["frames"] == 30
    assert s["layout_a4"]["used"] == (1, 2, 3) and s["layout_a4"]["rot"] < 0.1 and s["layout_a4"]["pos"] < 0.5
    for key in ("failures", "defocus", "uneven", "backlight"):
        for count, n, _ in s[key].values():
            assert 0 <= count <= n
    assert s["pose_cov"]["n"] >= 150 and all(0.8 <= v <= 1.0 for v in s["pose_cov"]["inside"].values())
    assert len(s["defocus"]) == 8 and len(s["uneven"]) == 8 and len(s["backlight"]) == 12      # 4 conditions x (SaddleTag without the looks, SaddleTag by default, ArUco)
    assert s["pose_points"]["corners"] == 4 and 24 <= s["pose_points"]["saddles"] <= 36
    assert s["threshold_free"]["bits"] == [1, 1, 1]


def test_top_page_charts_match_results(tmp_path):
    """The charts' value labels are the numbers of the results JSON (the top page table shows the same)."""
    mod = _load()
    stats = mod.main(tmp_path, only=["error_chart", "rate_chart"])
    err = stats["error_chart"][2]["values"]
    res = json.loads((RESULTS / "results.json").read_text())
    robust = json.loads((RESULTS / "results_robust.json").read_text())
    d25 = [c for c in res["distance"] if c["cond"]["dist"] == 2.5][0]["res"]
    assert err["distance 2.5 m"] == [d25[m]["t_med"] for m in ("SaddleTag", "AprilTag", "ArUco")]
    m12 = [c for c in robust["motion_px"] if c["cond"]["motion"] == 12][0]["res"]
    assert err["line blur 12 px (0.75 m)"] == [m12[m]["t_med"] for m in ("SaddleTag", "AprilTag", "ArUco")]
    occ = json.loads((RESULTS / "results_occlusion.json").read_text())
    r10 = [c for c in occ["edge"] if c["frac"] == 0.1][0]["res"]
    rate = stats["rate_chart"][2]["values"]
    assert rate["edge 10% covered"] == [round(100 * r10[m]["rate"]) for m in ("SaddleTag occluded", "AprilTag", "ArUco")]
    for path, _, _ in stats.values():
        assert path.stat().st_size < 330_000
