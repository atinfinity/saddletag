"""#223: benchmarks/eval_rs_correct.py (the scene, the time shapes and the pass / fail rules)."""
import importlib.util
import json
import pathlib

import cv2
import numpy as np
import pytest

_B = pathlib.Path(__file__).resolve().parents[1] / "benchmarks"
_spec = importlib.util.spec_from_file_location("eval_rs_correct", _B / "eval_rs_correct.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)
rs, ed, st = ev.rs, ev.ed, ev.st


def test_static_scene_equals_the_still_render_inside_the_tag():
    sc, ids = rs.make_scene(5, 80, 45, 0)
    mod = ed.modules_of("SaddleTag", ids["SaddleTag"])
    ref = ed.render(mod, 80, sc["K"], sc["R"], sc["t"], sc["bg"], ("gauss", 0.0))
    img = ev.Scene(sc, "static", 0.0).render(mod, 0)
    c = sc["corners"].mean(0)
    mask = np.zeros(img.shape, np.uint8)
    cv2.fillConvexPoly(mask, np.round((sc["corners"] - c) * 1.08 + c).astype(np.int32), 1)
    assert np.abs(img - ref)[mask > 0].max() < 0.5
    S = ev.Scene(sc, "static", 0.0)
    assert np.allclose(S.apparent(ev.CENTER, 0)[0], sc["center"], atol=0.05)
    assert np.allclose(S.apparent(ev.CENTER, -2)[0], sc["center"], atol=0.05)


def test_time_shapes():
    s = np.array([-3.0, -1.0, -0.5, -0.25, 0.0, 1.0])
    assert np.allclose(ev.phase("const", s, 0), s)
    assert np.allclose(ev.phase("stop", s, 0), [-2.5, -0.5, 0.0, 0.0, 0.0, 0.0])         # moves until the middle of the interval before 0
    assert np.allclose(ev.phase("start", s, 0), [-0.5, -0.5, -0.5, -0.25, 0.0, 1.0])
    assert np.allclose(ev.phase("rev", s, 0), [-2.0, 0.0, 0.5, 0.25, 0.0, -1.0])
    for p in ("const", "stop", "start", "rev", "sine"):
        assert abs(float(ev.phase(p, 0.0, 1.234))) < 1e-12                                 # 0 at the centre row of frame 0
    assert np.isclose(ev.phase("rev", -0.5, 0), 0.5) and np.isclose(ev.phase("rev", 0.5, 0), -0.5)
    assert np.isclose(float(ev.phase("sine", 1e-6, 0.3) / 1e-6), np.cos(0.3), atol=1e-4)    # the slope at 0 is cos(psi)


@pytest.mark.parametrize("mo", list(ev.M))
def test_truth_at_frame_zero_is_the_static_pose(mo):
    sc, _ = rs.make_scene(5, 80, 45, 0)
    S = ev.Scene(sc, mo, 0.7)
    R, t = S.truth(0)
    assert np.allclose(R, sc["R"], atol=1e-9) and np.allclose(t, sc["t"], atol=1e-9)


def test_truth_is_the_pose_at_the_time_the_centre_row_is_read():
    sc, _ = rs.make_scene(5, 80, 45, 0)
    S = ev.Scene(sc, "down72", 0.0)
    for f in (-2, 1, 3):
        R, t = S.truth(f)
        q = sc["K"] @ t                                                      # the centre of the tag at that pose ...
        q = q[:2] / q[2]
        assert np.allclose(q, S.apparent(ev.CENTER, f)[0], atol=0.02)          # ... is where the image shows it
        assert not np.allclose(t, S.RT(f)[1][0], atol=1e-6 * abs(t[2]))        # not the time of the row it had in frame 0


def test_uncut_counts_the_scenes_without_history():
    rows = _rows("h72", 14.0, 0.1, n=3) + [_row("h72", 0, 3, [[14.0, 25.0, 1, 1, 0.0, 0]]), _row("h72", 0, 3, [None])]
    u = ev._uncut(rows, "h72", 0)
    assert u["n"] == 4 and u["excluded"] == 1 and u["frac20"] == 0.25
    assert any("除いていた 1 / 4" in x for x in ev.report_only(rows)[0])


def test_a_moving_scene_moves_and_shears():
    sc, _ = rs.make_scene(5, 160, 0, 0)
    S = ev.Scene(sc, "h72", 0.0)
    c0, c1 = S.apparent(ev.CENTER, 0)[0], S.apparent(ev.CENTER, 1)[0]
    assert abs((c1 - c0)[0] - 72) < 6 and abs((c1 - c0)[1]) < 3            # D px per frame (r = 1)
    mid = np.array([[st.M / 2, 0.0], [st.M / 2, float(st.M)]])
    q = S.apparent(mid, 0)
    height = abs(q[1, 1] - q[0, 1])
    assert abs(abs(q[1, 0] - q[0, 0]) - 72 * height / 720) < 0.4 * 72 * height / 720          # the lower end is read later: sheared by D * height / H
    S2 = ev.Scene(sc, "h72", 0.0, ratio_scale=1.2)
    assert np.isclose(S2.r_tracker, 1.0) and np.isclose(S2.r, 1 / 1.2)


def _row(mo, tilt=0, frames=3, ev_=None, same=True, off=None, seed=1, g=1.0):
    return dict(size=80, tilt=tilt, mo=mo, i=0, seed=seed, frames=frames, g=g, ev=ev_, same=same, off=off)


def _rows(mo, none, rs_, n=40, between=0.0, tilt=0, frames=3, **kw):
    return [_row(mo, tilt, frames, [[none, rs_, 1.0, 0.1, between, 1]], **kw) for _ in range(n)]


def _by(res, code, desc=None):
    return [j for j in res if j[0] == code and (desc is None or desc in j[1])]


def test_judge_passes_a_good_run_and_fails_each_limit():
    good = []
    for mo in ev.A1_MO:
        good += _rows(mo, 14.0, 0.1, tilt=0)
    for mo in ev.A2_MO:
        good += _rows(mo, 7.0, 0.05, tilt=45)
    good += _rows("static", 0.02, 0.02, between=0.001)
    good += _rows("h72 stop", 0.02, 1.7) + _rows("h72 start", 7.0, 1.8) + _rows("h72 rev", 7.0, 3.5) + _rows("h72 sine", 5.0, 0.6)
    good += [_row("h72", 0, 8, [[7.0, 0.05, 1, 0.1, 5, 0]] * 3, same=True, off=True)] + [_row("static", 0, 8, [[0.02, 0.02, 1, 1, 0, 0]] * 3)]
    res, num = ev.judge(good)
    assert all(j[3] for j in res if j[0] in ("A1", "A3", "A4", "A5", "A6", "A7", "A10")), res
    assert all(j[3] for j in res if j[0] == "A2")
    assert _by(res, "A8")[0][3]
    # each limit, one by one
    def worse(extra):
        return ev.judge(good + extra)[0]
    assert not _by(worse(_rows("h72", 14.0, 0.7, n=200, tilt=0)), "A1", "h72")[0][3]                 # median above 0.5
    assert not _by(worse(_rows("h72", 14.0, 25.0, n=2, tilt=0)), "A1", "h72")[0][3]                  # 2 of 42: over 20 degrees above 1%
    assert not _by(worse(_rows("h18", 2.0, 0.4, n=100)), "A2", "h18")[0][3]                           # median above 0.15
    assert not _by(worse(_rows("static", 0.02, 0.03, n=1, between=0.08)), "A3")[0][3]                 # one pair 0.08 degrees apart
    assert not _by(worse(_rows("h72 stop", 0.02, 4.0, n=300)), "A4")[0][3]
    assert not _by(worse(_rows("h72 start", 0.5, 4.0, n=100)), "A5")[0][3]                            # worse than none by > 0.5 deg in 3%+
    assert not _by(worse(_rows("h72 rev", 7.0, 8.0, n=300)), "A6")[0][3]
    assert not _by(worse(_rows("h72 sine", 5.0, 3.0, n=300)), "A7")[0][3]
    assert not _by(worse([_row("h72", same=False, ev_=[])]), "A8")[0][3]
    bad10 = [_row("h72", 0, 8, [[7.0, 30.0, 1, 1, 1, 0]] * 40)]
    assert not _by(ev.judge(good + bad10)[0], "A10", "h72")[0][3]


def test_missing_data_is_not_a_pass():
    res, _ = ev.judge(_rows("h72", 14.0, 0.1))
    assert all(j[3] is None for j in res if j[0] in ("A3", "A4", "A10"))


def test_history_less_scenes_are_left_out_of_the_three_frame_pools():
    rows = [_row("h72", 0, 3, [[14.0, 14.0, 1, 1, 0.0, 0]]), _row("h72", 0, 3, [[14.0, 0.1, 1, 1, 14.0, 1]]), _row("h72", 0, 3, [None])]
    a, miss, nh = ev._pool(rows, "h72", 3)
    assert len(a) == 1 and miss == 1 and nh == 1


def test_merge_reads_parts_and_splits_by_seed(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in _rows("h72", 14.0, 0.1, seed=777) + _rows("h72", 14.0, 0.1, seed=778)) + "\n")
    res = ev.merge([str(p)])
    assert set(res) == {"777", "778"}
    assert "| A1 |" in ev.render_table(res)


def test_plan_lists_every_motion_used_by_the_criteria():
    names = " ".join(ev.plan())
    for mo in ev.CORE3:
        assert mo in names
    assert set(ev.CORE3) <= set(ev.M)
