"""#180: the video part of the camera-pipeline evaluation (benchmarks/eval_camera_video.py).
Drawing, ground-truth corners, the judging rules and the aggregation run without ffmpeg; the H.264 round trip is skipped
when ffmpeg / libx264 is missing, and the ArUco / AprilTag parts when pupil_apriltags is missing."""
import importlib.util
import json
import pathlib
import sys

import numpy as np
import pytest

import saddletag as st

_bench = pathlib.Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(_bench))
_spec = importlib.util.spec_from_file_location("eval_camera_video", _bench / "eval_camera_video.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)

needs_ffmpeg = pytest.mark.skipif(not ev.have_ffmpeg(), reason="ffmpeg with libx264 is not installed")
try:
    import pupil_apriltags  # noqa: F401
    HAVE_APRIL = True
except ImportError:
    HAVE_APRIL = False
needs_april = pytest.mark.skipif(not HAVE_APRIL, reason="pupil_apriltags is not installed")
SW, SH = 640, 360


def _video(S=64, speed=0.0, noise=0.0, i=0, method="SaddleTag", **kw):
    kw.setdefault("nframes", 4)
    return ev.Video(S, speed, noise, i, method, w=SW, h=SH, **kw)


def _quad(c, s):
    return np.asarray(c, float) + s / 2 * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])


# ---------------------------------------------------------------- 描画と真値
def test_deterministic_and_scene_shared():
    a, ta = _video(i=1, noise=2.0).frames(3)
    b, tb = _video(i=1, noise=2.0).frames(3)
    assert np.array_equal(a, b) and np.array_equal(ta, tb)
    c, tc = _video(i=2, noise=2.0).frames(3)
    assert not np.array_equal(a, c) and not np.allclose(ta, tc)
    assert not np.array_equal(a[0], a[1])                              # noise differs from frame to frame
    # the scene (position, pose, background) does not depend on the noise level; ids differ by method
    n2, t2 = _video(i=1, noise=2.0).frames(2)
    n8, t8 = _video(i=1, noise=8.0).frames(2)
    assert np.array_equal(t2, t8) and not np.array_equal(n2, n8)
    # the tilt is random in 0..50 and fixed within a video
    tilts = [_video(i=i).tilt for i in range(12)]
    assert min(tilts) >= 0 and max(tilts) <= 50 and len(set(tilts)) == 12


@needs_april
def test_ids_shared_by_methods():
    assert _video(i=1, method="ArUco").ids == _video(i=1).ids


def test_truth_corners_match_detection_without_noise_or_motion():
    for S, i in ((48, 0), (64, 1), (96, 2)):
        v = _video(S, 0.0, 0.0, i)
        fr, truth = v.frames(1)
        ds = [d for d in st.detect(fr[0]) if d.id == v.tid]
        assert len(ds) == 1
        assert np.linalg.norm(ds[0].corners - truth[0], axis=1).max() < 0.15, S    # same order, no half-pixel offset


def test_truth_corners_with_motion_blur():
    v = _video(80, 11.75, 0.0, 0)
    fr, truth = v.frames(4)
    assert not np.array_equal(fr[0], fr[1])
    for k in range(4):
        ds = [d for d in st.detect(fr[k]) if d.id == v.tid]
        assert ds, k
        assert ev.corner_error(ds[0].corners, truth[k]) < 0.6
    assert abs(np.linalg.norm(truth[1].mean(0) - truth[0].mean(0)) - 11.75) < 0.3     # 11.75 px per frame
    d = truth[1].mean(0) - truth[0].mean(0)
    ang = np.degrees(np.arctan2(d[1], abs(d[0])))
    assert abs(ang) < 15.5                                                       # within 15 degrees of horizontal


def test_path_stays_in_frame_for_every_speed():
    for sp in ev.SPEEDS:
        for i in range(6):
            v = ev.Video(32, sp, 2.0, i)                                 # full size, 90 frames
            c = np.array([v.center(k) for k in (0, ev.N_FRAMES - 1)])
            assert (c >= v.m - 1e-6).all() and (c[:, 0] <= ev.W - v.m + 1e-6).all() and (c[:, 1] <= ev.H - v.m + 1e-6).all()


def test_blur_only_when_moving_and_tagless_video_has_no_truth():
    still, _ = _video(64, 0.0, 0.0, 3).frames(1)
    mov, _ = _video(64, 3.25, 0.0, 3).frames(1)
    assert _video(64, 0.0).psf is None and _video(64, 3.25).psf is not None
    assert not np.array_equal(still, mov)
    fr, truth = ev.Video(0, 0.0, 2.0, 0, w=SW, h=SH).frames(2)
    assert truth is None and fr.shape == (2, SH, SW) and not np.array_equal(fr[0], fr[1])


# ---------------------------------------------------------------- 採点
def test_corner_error_is_max_distance_and_order_free():
    gt = _quad([100, 100], 60)
    c = gt.copy()
    c[2] += [3, 4]
    assert ev.corner_error(c, gt) == pytest.approx(5.0)
    assert ev.corner_error(c[::-1], gt) == pytest.approx(5.0)
    assert ev.corner_error(np.roll(c, 1, 0), gt) == pytest.approx(5.0)


def test_classify_frame():
    S, c = 64, np.array([100.0, 100.0])
    gt = _quad(c, S)
    r = ev.classify_frame([(5, gt + 0.5)], 5, gt, S)
    assert r["ok"] and r["wrong"] == 0 and r["far"] == 0 and r["err"] == pytest.approx(0.5 * np.sqrt(2))
    assert ev.classify_frame([(6, gt)], 5, gt, S) == dict(ok=False, wrong=1, far=0, err=None)
    r = ev.classify_frame([(5, gt), (9, _quad(c + 300, S))], 5, gt, S)
    assert r["ok"] and r["far"] == 1 and r["wrong"] == 0
    assert ev.classify_frame([(5, _quad(c + [0.4 * S, 0], S))], 5, gt, S)["wrong"] == 1      # 0.3..0.5 side: wrong
    assert ev.classify_frame([(5, _quad(c + [0.6 * S, 0], S))], 5, gt, S)["far"] == 1
    assert ev.classify_frame([], 5, gt, S) == dict(ok=False, wrong=0, far=0, err=None)
    assert ev.classify_frame([(5, gt), (7, gt)], None, None, 0)["far"] == 2                  # tagless: everything is far


def test_lost_runs():
    assert ev.lost_runs([1, 1, 0, 0, 0, 1, 0, 1]) == [3, 1]
    assert ev.lost_runs([0, 0, 1]) == [2] and ev.lost_runs([1, 0, 0]) == [2] and ev.lost_runs([1, 1]) == []


# ---------------------------------------------------------------- 判定の規則（L1〜L3、W1〜W5）の計算
def _row(cell, i, cond, method, mode, ok, err=None, wrong=None, far=None, types=None, seed=1234):
    n = len(ok)
    err = err if err is not None else [0.1 if o else None for o in ok]
    r = dict(ok=list(ok), wrong=wrong or [0] * n, far=far or [0] * n, err=err)
    return dict(cell=list(cell), i=i, seed=seed, cond=cond, method=method, n=n, tid=1, kbps=None if cond == "raw" else 100.0,
                types=types or ("I" + "P" * (n - 1)), x264=None, ffmpeg=None, psnr=None, r={mode: r}, full_frames=None)


def _cells(cell, cond, method, mode, oks, errs=None, base_oks=None, base_errs=None, **kw):
    """V 本の動画（各 F フレーム）。oks[v] は処理後、base_oks[v] は基準（既定は全部検出、ずれ 0.1）"""
    rows = []
    for v, ok in enumerate(oks):
        b = base_oks[v] if base_oks else [1] * len(ok)
        rows.append(_row(cell, v, "raw", method, mode, b, base_errs[v] if base_errs else None))
        rows.append(_row(cell, v, cond, method, mode, ok, errs[v] if errs else None, **{k: x[v] for k, x in kw.items()}))
    return rows


S32 = 32
CELL = (48, 3.25, 2.0)


def _cmp(oks, errs=None, base_oks=None, base_errs=None, S=48, **kw):
    cb = ev.cube(_cells(CELL, "crf28", "SaddleTag", "detect", oks, errs, base_oks, base_errs, **kw))
    return ev.compare(cb[(CELL, "crf28", "SaddleTag", "detect")], cb[(CELL, "raw", "SaddleTag", "detect")], S)


def test_L1_needs_both_the_drop_and_enough_videos():
    F = 20
    full, low = [1] * F, [1] * 18 + [0] * 2                     # 90 % in a video: a 10-point drop
    c = _cmp([low] * 4 + [full] * 8)
    assert c["videos_dropped"] == 4 and c["rate"] == pytest.approx(1 - 8 / 240) and not c["L1"]     # overall drop 3.3 points
    drop = [1] * 10 + [0] * 10                                   # 50 %
    c = _cmp([drop] * 3 + [full] * 9)
    assert c["videos_dropped"] == 3 and not c["L1"]              # overall drop 12.5 points, but only 3 videos
    c = _cmp([drop] * 4 + [full] * 8)
    assert c["videos_dropped"] == 4 and c["L1"]                  # 16.7 points and 4 videos
    c = _cmp([[1] * 18 + [0] * 2] * 12)                          # exactly 10 points everywhere: >= counts
    assert c["rate"] == pytest.approx(0.9) and c["videos_dropped"] == 12 and c["L1"]
    c = _cmp([[1] * 19 + [0]] * 12)                              # 5 points
    assert not c["L1"]


def test_cells_with_a_weak_baseline_are_not_judged():
    F = 20
    base = [[1] * 15 + [0] * 5] * 12                             # 75 % at baseline
    c = _cmp([[0] * F] * 12, base_oks=base)
    assert not c["judged"] and not c["L1"] and not c["L2"] and not c["L3"] and c["base_rate"] == pytest.approx(0.75)
    c = _cmp([[0] * F] * 12, base_oks=[[1] * 16 + [0] * 4] * 12)         # 80 % is judged
    assert c["judged"] and c["L1"]


def test_L2_systematic_shift_threshold_and_minimum_count():
    F = 20
    def run(shift, S, nv=12):
        e = [[0.1 + shift] * F] * nv
        return _cmp([[1] * F] * nv, errs=e, base_errs=[[0.1] * F] * nv, S=S)
    assert run(0.5, 48)["L2"] and not run(0.49, 48)["L2"]       # max(0.5, 1 % of 48 = 0.48) = 0.5
    assert run(0.8, 80)["L2"] and not run(0.79, 80)["L2"]       # 1 % of 80 = 0.8 > 0.5
    c = run(0.5, 48, nv=2)                                      # 40 common frames < 50
    assert c["common_n"] == 40 and not c["L2"]
    c = run(0.5, 48, nv=3)
    assert c["common_n"] == 60 and c["L2"]


def test_L3_big_misses_and_the_two_definitions():
    F = 20
    ok = [[1] * F] * 12                                          # 240 frames
    base = [[0.1] * F] * 12
    def with_big(k, val, S=48):
        e = [[val] * k + [0.1] * (F - k) if v == 0 else [0.1] * F for v in range(12)]
        return _cmp(ok, errs=e, base_errs=base, S=S)
    assert with_big(5, 6.0)["big"] == 5 and with_big(5, 6.0)["L3"]            # 5 / 240 = 2.08 %
    assert with_big(4, 6.0)["big"] == 4 and not with_big(4, 6.0)["L3"]        # 1.67 %
    assert with_big(5, 4.0, 48)["big"] == 5 * 0 + with_big(5, 4.0, 48)["big"] and with_big(5, 4.0, 48)["L3"]   # 4 px > 5 % of 48 = 2.4 px
    assert with_big(5, 4.0, 160)["big"] == 0                                  # 4 px < 5 % of 160 = 8 px and <= 5 px
    assert with_big(5, 5.0, 160)["big"] == 0                                  # exactly 5 px is not above 5 px
    # a frame that was already bad at baseline is not a new big miss
    c = _cmp(ok, errs=[[9.0] * F] * 12, base_errs=[[9.0] * F] * 12, S=48)
    assert c["big"] == 0 and not c["L3"]


def test_new_wrong_ids_and_new_far_detections_are_counted_against_the_baseline():
    F = 6
    ok = [[1] * F] * 2
    c = _cmp(ok, wrong=[[0, 1, 0, 1, 0, 0], [0] * F], far=[[0, 0, 2, 0, 0, 1], [0] * F])
    assert c["new_wrong"] == 2 and c["new_far"] == 2 and c["wrong_total"] == 2
    # frames that already had a wrong ID at baseline do not count
    rows = _cells(CELL, "crf28", "SaddleTag", "detect", ok, wrong=[[1, 1, 0, 0, 0, 0]] * 2)
    for r in rows:
        if r["cond"] == "raw":
            r["r"]["detect"]["wrong"] = [1, 0, 0, 0, 0, 0]
    cb = ev.cube(rows)
    c = ev.compare(cb[(CELL, "crf28", "SaddleTag", "detect")], cb[(CELL, "raw", "SaddleTag", "detect")], 48)
    assert c["new_wrong"] == 2                                   # frame 1 only, in both videos


def _rows_for_W(sad, other=None, tracker=None, cell=CELL, cond="crf28", nv=12, F=20):
    """sad / other / tracker: 処理後の ok のリスト（全動画で同じ）。基準は全部検出、ずれ 0.1"""
    rows = _cells(cell, cond, "SaddleTag", "detect", [sad] * nv)
    for m in ("ArUco", "AprilTag"):
        if other is not None:
            rows += _cells(cell, cond, m, "detect", [other] * nv)
    if tracker is not None:
        rows += _cells(cell, cond, "SaddleTag", "tracker", [tracker] * nv)
    return rows


def test_W1_needs_L1_and_a_10_point_gap_to_the_better_other_method():
    F = 20
    drop, full = [1] * 10 + [0] * 10, [1] * F
    _, h, _ = ev.judge(_rows_for_W(drop, other=full))
    assert (CELL, "crf28") in h["W1"]
    _, h, _ = ev.judge(_rows_for_W(drop, other=[1] * 10 + [0] * 10))      # the others drop equally
    assert not h["W1"]
    _, h, _ = ev.judge(_rows_for_W(drop, other=[1] * 11 + [0] * 9))       # 5 points better only
    assert not h["W1"]
    _, h, _ = ev.judge(_rows_for_W(full, other=full))
    assert not h["W1"]
    _, h, _ = ev.judge(_rows_for_W(drop))                                  # no comparison available
    assert not h["W1"]


def test_W2_compares_corner_error_with_the_better_other_method():
    F = 20
    sad_rows = _cells(CELL, "crf28", "SaddleTag", "detect", [[1] * F] * 12, errs=[[0.9] * F] * 12, base_errs=[[0.1] * F] * 12)
    good = []
    for m in ("ArUco", "AprilTag"):
        good += _cells(CELL, "crf28", m, "detect", [[1] * F] * 12, errs=[[0.5] * F] * 12, base_errs=[[0.1] * F] * 12)
    _, h, _ = ev.judge(sad_rows + good)
    assert (CELL, "crf28", "L2") in h["W2"]                              # 0.9 - 0.1 >= 0.5 and worse than 0.5
    worse = []
    for m in ("ArUco", "AprilTag"):
        worse += _cells(CELL, "crf28", m, "detect", [[1] * F] * 12, errs=[[1.5] * F] * 12, base_errs=[[0.1] * F] * 12)
    _, h, _ = ev.judge(sad_rows + worse)
    assert not h["W2"]                                                    # the others are worse: no weakness
    few = []
    for m in ("ArUco", "AprilTag"):
        few += _cells(CELL, "crf28", m, "detect", [[1] * F] * 2, errs=[[0.5] * F] * 2, base_errs=[[0.1] * F] * 2)
    _, h, _ = ev.judge(sad_rows + few)
    assert not h["W2"]                                                    # < 50 common frames: not comparable
    e = [[6.0] * 5 + [0.1] * 15] * 12                                      # L3: 25 % big misses
    big = _cells(CELL, "crf28", "SaddleTag", "detect", [[1] * F] * 12, errs=e, base_errs=[[0.1] * F] * 12)
    ok_other = []
    for m in ("ArUco", "AprilTag"):
        ok_other += _cells(CELL, "crf28", m, "detect", [[1] * F] * 12, errs=[[0.1] * F] * 12, base_errs=[[0.1] * F] * 12)
    _, h, _ = ev.judge(big + ok_other)
    assert (CELL, "crf28", "L3") in h["W2"]


def test_W3_any_new_wrong_id_in_the_real_range_but_not_the_reference_conditions():
    F = 6
    for cond, hit in (("crf28", True), ("crf40", False)):
        rows = _cells(CELL, cond, "SaddleTag", "detect", [[1] * F] * 2, wrong=[[0, 0, 1, 0, 0, 0], [0] * F])
        _, h, _ = ev.judge(rows)
        assert bool(h["W3"]) is hit, cond


def test_W4_two_new_far_detections_in_one_condition_over_the_tagless_videos():
    F = 6
    cell0 = (0, 0.0, 2.0)
    def tagless(k):
        far = [[1] * k + [0] * (F - k)] + [[0] * F] * 5
        return _cells(cell0, "crf28", "SaddleTag", "detect", [[0] * F] * 6, far=far)
    _, h, note = ev.judge(tagless(1))
    assert not h["W4"] and note["W4_by_cond"]["crf28"]["detect"] == 1        # one frame is only a limit
    _, h, _ = ev.judge(tagless(2))
    assert ("crf28",) in h["W4"]
    rows = _cells(cell0, "crf28", "SaddleTag", "detect", [[0] * F] * 6, far=[[1, 1, 0, 0, 0, 0]] * 6)
    for r in rows:
        if r["cond"] == "raw":
            r["r"]["detect"]["far"] = [1, 1, 0, 0, 0, 0]                          # already there at baseline
    _, h, _ = ev.judge(rows)
    assert not h["W4"]
    rows = _cells(cell0, "crf40", "SaddleTag", "detect", [[0] * F] * 6, far=[[1, 1, 0, 0, 0, 0]] * 6)
    _, h, _ = ev.judge(rows)
    assert not h["W4"]                                                        # reference conditions are not judged


def test_W5_tracker_rule_is_separate_from_the_comparison_with_other_methods():
    F = 20
    drop, full = [1] * 10 + [0] * 10, [1] * F
    _, h, _ = ev.judge(_rows_for_W(full, tracker=drop))                       # tracker L1 and 50 points below detect
    assert (CELL, "crf28") in h["W5"]
    _, h, _ = ev.judge(_rows_for_W(drop, tracker=drop))                       # tracker L1 but not below detect
    assert not h["W5"]
    _, h, _ = ev.judge(_rows_for_W(full, tracker=[1] * 18 + [0] * 2))         # tracker 10 points below detect but 4 videos...
    assert (CELL, "crf28") in h["W5"]
    _, h, _ = ev.judge(_rows_for_W(full, tracker=[1] * 19 + [0]))             # 5 points: no L1
    assert not h["W5"]
    rows = _rows_for_W(full, tracker=full)
    for r in rows:
        if r["method"] == "SaddleTag" and "tracker" in r["r"] and r["cond"] == "crf28" and r["i"] == 0:
            r["r"]["tracker"]["wrong"][3] = 1                                   # new wrong ID in the tracker
    _, h, _ = ev.judge(rows)
    assert (CELL, "crf28") in h["W5"] and not h["W3"]


def test_by_type_and_baseline_pairing_and_json_output():
    F = 10
    rows = _cells(CELL, "crf28", "SaddleTag", "detect", [[1, 0] * 5] * 2, types=["IPPPPIPPPP"] * 2)
    res, h, _ = ev.judge(rows)
    r = [x for x in res if x["cond"] == "crf28"][0]
    assert r["by_type"] == {"I": dict(n=4, rate=0.5), "P": dict(n=16, rate=0.5)}
    assert r["group"] == "real" and r["videos"] == 2 and r["n"] == 2 * F
    json.dumps(res)                                                          # serialisable (no numpy scalars)
    # videos pair with the baseline of the same i only
    rows = [x for x in rows if not (x["cond"] == "raw" and x["i"] == 1)]
    res, _, _ = ev.judge(rows)
    assert [x for x in res if x["cond"] == "crf28"][0]["videos"] == 1


def test_conditions_table():
    assert ev.CONDS["raw"]["args"] is None
    assert ev.REAL == ["crf18", "crf23", "crf28", "crf35", "fix28", "fix35", "b28", "b35"] and ev.CONDS["crf40"]["group"] == "ref"
    assert [c for c, d in ev.CONDS.items() if d["other"]] == ["raw", "crf23", "crf28", "crf35", "fix28", "fix35"]
    assert "gray" in ev.BASE and "yuv420p" not in ev.BASE and f"keyint={ev.GOP}:min-keyint={ev.GOP}:scenecut=0" in ev.BASE
    assert "-bf" in ev.VFAST and ev.VFAST[ev.VFAST.index("-bf") + 1] == "0" and ev.MEDIUM_B[-1] == "3"
    assert ev.CONDS["fix28"]["rate_of"] == "crf28" and ev.CONDS["fix35"]["rate_of"] == "crf35"
    assert ev.SPEEDS == (0.0, 3.25, 11.75) and ev.SIZES == (32, 48, 80) and ev.NOISES == (2.0, 8.0)


# ---------------------------------------------------------------- ffmpeg が要るもの
@needs_ffmpeg
def test_lossless_gray_roundtrip_is_exact_and_keeps_frame_count_and_order(tmp_path):
    fr, _ = _video(48, 3.25, 2.0, 0).frames(8)
    dec, info = ev.roundtrip(fr, ["-qp", "0"] + ev.VFAST, tmp_path)
    assert dec.shape == fr.shape and np.array_equal(dec, fr)                     # gray: no range conversion
    assert info["types"][0] == "I" and len(info["types"]) == 8 and info["x264"].startswith("core")
    assert not list(tmp_path.iterdir())                                          # no file left behind


@needs_ffmpeg
def test_gop_and_frame_types_and_b_frames(tmp_path):
    fr, _ = _video(48, 3.25, 2.0, 1).frames(35)
    _, info = ev.roundtrip(fr, ev.VFAST + ["-crf", "28"], tmp_path)
    t = info["types"]
    assert len(t) == 35 and set(t) <= {"I", "P"} and t[0] == "I" and t[30] == "I" and t.count("I") == 2     # GOP 30, no B
    _, info = ev.roundtrip(fr, ev.MEDIUM_B + ["-crf", "28"], tmp_path)
    assert "B" in info["types"] and info["types"][0] == "I"


@needs_ffmpeg
def test_lossy_roundtrip_changes_pixels_and_fixed_rate_follows_the_target(tmp_path):
    fr, _ = _video(64, 3.25, 2.0, 1).frames(30)
    dec, info = ev.roundtrip(fr, ev.VFAST + ["-crf", "35"], tmp_path)
    assert not np.array_equal(dec, fr) and ev.psnr(fr, dec) < 50 and info["kbps"] > 0
    dec2, info2 = ev.roundtrip(fr, ev.VFAST, tmp_path, rate=info["kbps"] * 1000)
    assert 0.3 * info["kbps"] < info2["kbps"] < 3 * info["kbps"] and len(dec2) == 30


@needs_ffmpeg
def test_decode_count_mismatch_raises(tmp_path):
    fr, _ = _video(48, 0.0, 2.0, 0).frames(5)
    ev.encode(fr, ["-qp", "0"] + ev.VFAST, tmp_path / "v.mkv")
    with pytest.raises(RuntimeError):
        ev.decode(tmp_path / "v.mkv", SW, SH, 6)


@needs_ffmpeg
@needs_april
def test_run_scene_rows_fixed_rate_source_and_methods(monkeypatch):
    monkeypatch.setattr(ev, "calibrate", lambda n=30: dict(april_off=[0.5, 0.5], saddle_med=0.0))
    rows = ev.run_scene((64, 0.0, 2.0, 0, ev.SEED, ["raw", "fix28", "crf28"], 4))
    keys = {(r["method"], r["cond"]) for r in rows}
    assert keys == {("SaddleTag", "raw"), ("SaddleTag", "crf28"), ("SaddleTag", "fix28"), ("ArUco", "raw"), ("ArUco", "crf28"),
                    ("ArUco", "fix28"), ("AprilTag", "raw"), ("AprilTag", "crf28"), ("AprilTag", "fix28")}
    by = {(r["method"], r["cond"]): r for r in rows}
    assert set(by[("SaddleTag", "raw")]["r"]) == {"detect", "tracker"} and set(by[("ArUco", "raw")]["r"]) == {"detect"}
    # the fixed-rate condition targets the average rate of the CRF 28 file of the same scene
    assert by[("SaddleTag", "fix28")]["rate_target"] == pytest.approx(by[("SaddleTag", "crf28")]["kbps"] * 1000)
    assert all(len(r["r"]["detect"]["ok"]) == 4 for r in rows)
    assert by[("SaddleTag", "raw")]["types"] == "----" and by[("SaddleTag", "crf28")]["types"][0] == "I"
    assert by[("SaddleTag", "raw")]["r"]["detect"]["ok"] == [1, 1, 1, 1]
    json.dumps(rows)


def test_run_scene_refuses_when_the_truth_is_off(monkeypatch):
    monkeypatch.setattr(ev, "calibrate", lambda n=30: dict(april_off=[0, 0], saddle_med=0.9))
    with pytest.raises(RuntimeError):
        ev.run_scene((64, 0.0, 2.0, 0, ev.SEED, ["raw"], 2))


@needs_april
def test_calibration_uses_160px_baseline_and_truth_is_close():
    c = ev.calibrate(n=6)
    assert c["saddle_med"] is not None and c["saddle_med"] < 0.5          # the ground truth is the right definition
    assert c["n_april"] >= 5 and all(abs(x * 2 - round(x * 2)) < 1e-9 for x in c["april_off"]) and max(map(abs, c["april_off_raw"])) < 1.5


@needs_ffmpeg
@needs_april
def test_run_scene_can_be_limited_to_the_missing_methods(monkeypatch):
    monkeypatch.setattr(ev, "calibrate", lambda n=30: dict(april_off=[0.5, 0.5], saddle_med=0.0))
    rows = ev.run_scene((64, 0.0, 2.0, 0, ev.SEED, ["raw", "fix28"], 3, ["ArUco"]))
    assert {(r["method"], r["cond"]) for r in rows} == {("ArUco", "raw"), ("ArUco", "fix28")}


def test_nearest_frame_finds_a_repeated_frame():
    v = _video(48, 6.0, 2.0, 0)
    fr, truth = v.frames(4)
    dec = fr.copy()
    dec[2] = fr[1]                                                        # the coder repeated the previous picture
    assert [ev.nearest_frame(dec[k], fr, truth, k, 48) for k in range(4)] == [0, 1, 1, 3]
