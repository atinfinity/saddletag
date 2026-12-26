"""#229: the judging of benchmarks/eval_pose_cov.py (C1 to C9) and a few small scenes."""
import importlib.util
import pathlib
import sys

_B = pathlib.Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(_B))
_spec = importlib.util.spec_from_file_location("eval_pose_cov", _B / "eval_pose_cov.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)
sys.path.remove(str(_B))


def _row(i, d2=3.0, px=55.0, bg=110.0, amb=False, rot=(0.5, 20.0), **kw):
    r = dict(seed=1, i=i, what="single", px=px, tilt=20.0, blur=0.6, noise=2.0, bg=bg, det=1, d2=d2, z=[0.5] * 6, amb=amb,
             rot=list(rot), meas=False)
    r.update(kw)
    return r


def test_criteria_are_the_designed_numbers():
    c = ev.CRIT
    assert c["C1"] == dict(lo=0.90, hi=0.99) and c["C2"] == dict(small=0.84, mid=0.87, big=0.93)
    assert c["C3"] == dict(each=0.88) and c["C4"] == dict(comp_lo=0.4, comp_hi=1.4, med_d2=0.3)
    assert c["C5"] == dict(unflagged=0.002, flagged=0.85) and c["C6"] == dict(px40=0.03, px80=0.005)
    assert c["C7"] == dict(cover=0.85) and c["C9"] == dict(lo=0.85, hi=0.995)
    assert ev.SPEED_EXTRA_MS == 0.15


def test_judge_single_passes_and_fails():
    rows = [_row(i, d2=3.0 if i % 20 else 30.0, px=ev.PX[i % 8], bg=ev.BG[i % 3]) for i in range(2400)]
    j, rep = ev.judge_single(rows)
    assert all(v["passed"] for v in j.values()), j
    assert abs(j["C1"]["values"]["cover"] - 0.95) < 1e-9
    bad = [_row(i, d2=3.0 if i % 4 else 30.0, px=ev.PX[i % 8], bg=ev.BG[i % 3]) for i in range(2400)]   # cover 0.75
    jb, _ = ev.judge_single(bad)
    assert not jb["C1"]["passed"] and not jb["C2"]["passed"] and not jb["C3"]["passed"]
    swap = rows + [_row(5000 + k, rot=(30.0, 1.0)) for k in range(10)]        # unflagged swaps
    assert not ev.judge_single(swap)[0]["C5"]["passed"]
    flagged = rows + [_row(5000 + k, rot=(30.0, 1.0), amb=True) for k in range(10)]
    assert ev.judge_single(flagged)[0]["C5"]["passed"]
    amb = rows + [_row(6000 + k, px=200.0, amb=True) for k in range(40)]
    assert not ev.judge_single(amb)[0]["C6"]["passed"]


def test_judge_other_layout_range():
    rows = [dict(seed=1, i=i, what="layout", d2=3.0 if i % 10 else 30.0, z=[0.5] * 6, amb=False, ndet=2, used=2, px=30.0) for i in range(500)]
    j, _ = ev.judge_other(rows, "layout")
    assert j["passed"] and abs(j["values"]["cover"] - 0.9) < 1e-9
    j2, _ = ev.judge_other([dict(r, d2=3.0) for r in rows], "layout")          # 1.0 is above 0.995
    assert not j2["passed"]


def test_scene_runs_and_is_the_same_when_split():
    a = ev.run_single(777, 3, "single")
    b = ev.run_single(777, 3, "single")
    assert a == b
    assert ev.single_scene(777, 4, "occ")[4]["px"] >= 55


def test_judge_other_counts_the_ambiguous_ones_too():
    """C7 and C9 are judged on every detection (C9: of 2 tags or more), as the criteria are worded."""
    occ = [_row(i, what="occ", d2=3.0) for i in range(90)] + [_row(100 + i, what="occ", d2=30.0, amb=True) for i in range(10)]
    j, _ = ev.judge_other(occ, "occ")
    assert abs(j["values"]["cover"] - 0.9) < 1e-9 and abs(j["values"]["cover_unflagged"] - 1.0) < 1e-9 and j["passed"]
    occ2 = [_row(i, what="occ", d2=3.0) for i in range(80)] + [_row(100 + i, what="occ", d2=30.0, amb=True) for i in range(20)]
    assert not ev.judge_other(occ2, "occ")[0]["passed"]                 # 0.80 of all, though 1.0 without the ambiguous ones
    lay = [_row(i, what="layout", d2=3.0, ndet=2, used=2) for i in range(95)] + [_row(200 + i, what="layout", d2=30.0, ndet=3, used=1, amb=True) for i in range(5)]
    lay += [_row(300 + i, what="layout", d2=30.0, ndet=1, used=1) for i in range(50)]           # one tag detected: not counted (two detected and one used: counted)
    j, _ = ev.judge_other(lay, "layout")
    assert j["values"]["n"] == 100 and abs(j["values"]["cover"] - 0.95) < 1e-9 and j["passed"]


def test_speed_without_main_src_is_not_a_pass():
    """C11 needs the ratios against main: a speed file without them is 'not measured' and does not pass."""
    import json
    import tempfile
    rows = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False)
    spd = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump(dict(calls=1, poses_ms=0.3, pose_cov_ms=0.35, extra_ms=0.05), spd)
    spd.close()
    rows.close()
    import io
    import contextlib
    ns = type("A", (), dict(files=[rows.name], speed=spd.name, write=False))()
    open(rows.name, "w").write(json.dumps(_row(0, what="occ")) + "\n")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ev.cmd_table(ns)
    line = [x for x in buf.getvalue().splitlines() if x.startswith("| C11")][0]
    assert "不合格" in line and "未測定" in line
