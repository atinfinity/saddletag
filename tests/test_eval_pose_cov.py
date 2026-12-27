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


# ---- #249: main との対比の判定（run の対比つきの行から作る）
import shutil  # noqa: E402

import pytest  # noqa: E402


def _cmp_row(i, d2_new=3.0, d2_main=3.0, z_new=0.5, z_main=0.5, px=55.0, bg=110.0, amb=False, what="single", **kw):
    """対比つきの 1 場面: row が新、row["main"] が main。"""
    base = dict(det=1, amb=amb, rot=[0.5, 20.0], meas=False, weak=False, bn=False, q=0.2, ch="a", ph="p", tp="t", dsig="d")
    r = dict(seed=1, i=i, what=what, px=px, tilt=20.0, blur=0.6, noise=2.0, bg=bg, **base, d2=d2_new, z=[z_new] * 6)
    r["main"] = dict(base, d2=d2_main, z=[z_main] * 6)
    r.update(kw)
    return r


def _by_id(items):
    return {it["id"]: it for it in items}


def _single_rows(n=2400, **kw):
    return [_cmp_row(i, px=ev.PX[i % 8], bg=ev.BG[i % 3], d2_new=3.0 if i % 20 else 30.0, d2_main=3.0 if i % 20 else 30.0, **kw) for i in range(n)]


def test_cmp_single_passes_when_equal_and_components_move():
    rows = _single_rows()
    for r in rows:                                                         # 新は成分の大きさが 3 倍（main は小さすぎた）
        r["z"] = [0.6] * 6
        r["main"]["z"] = [0.3] * 6
    it = _by_id(ev.judge_what("single", rows))
    assert it["S1"]["ok"] and abs(float(it["S1"]["new"]) - 0.95) < 1e-3 and it["S1"]["margin"] > 0.04
    assert it["S5"]["ok"] and it["S6a"]["ok"] and it["S4"]["ok"]
    assert not it["S7"]["ok"]                                              # 回転の中央比が main から 0.03 を超えて動いた
    assert all(it[k]["ok"] for k in ("E1", "E2", "E3", "E4"))


def test_cmp_single_fails_where_the_criteria_say():
    rows = _single_rows()
    for r in rows:
        r["main"]["z"] = r["z"] = [0.5] * 6
    it = _by_id(ev.judge_what("single", rows))
    assert not it["S5"]["ok"]                                              # 新が main の 2 倍になっていない
    drop = _single_rows()
    for r in drop:
        if r["px"] == 80 and r["i"] % 3 == 0:
            r["d2"] = 30.0                                                 # 新だけ 80 px の被覆が落ちる
    it = _by_id(ev.judge_what("single", drop))
    assert not it["S2"]["ok"] and it["S2"]["main"] != it["S2"]["new"]
    assert not _by_id(ev.judge_what("single", [dict(r, d2=3.0) for r in _single_rows()]))["S1"]["ok"]     # c95 1.0 は 0.99 を超える


def test_cmp_exactness_catches_each_difference():
    for key, ident in (("dsig", "E1"), ("ph", "E2"), ("tp", "E3"), ("ch", "E4")):
        rows = _single_rows(60)
        for r in rows:
            r["main"]["bn"] = True
        assert _by_id(ev.judge_what("single", rows))[ident]["ok"]
        rows[3][key] = "other"
        assert not _by_id(ev.judge_what("single", rows))[ident]["ok"], key
    rows = _single_rows(60)
    rows[5]["ch"] = "other"
    rows[5]["main"]["bn"] = False                                          # blur が None でない検出の pose_cov の違いは E4 に入らない
    assert _by_id(ev.judge_what("single", rows))["E4"]["ok"]


def test_cmp_occ_line_layout_dark_bounds():
    occ = [_cmp_row(i, what="occ", d2_new=3.0 if i % 10 else 30.0, d2_main=3.0 if i % 10 else 30.0) for i in range(400)]
    assert _by_id(ev.judge_what("occ", occ))["O1"]["ok"]
    occ2 = [dict(r, d2=3.0 if i % 5 else 30.0) for i, r in enumerate(occ)]                    # 新の c95 0.8
    assert not _by_id(ev.judge_what("occ", occ2))["O1"]["ok"]
    line = [_cmp_row(i, what="line", d2_new=3.0 if i % 2 else 30.0, d2_main=3.0 if i % 2 else 30.0) for i in range(200)]
    assert _by_id(ev.judge_what("line", line))["L1"]["ok"]
    line2 = [dict(r, d2=3.0 if i % 2 and i % 3 else 30.0) for i, r in enumerate(line)]       # 0.5 -> 0.4 は -0.02 を超える
    assert not _by_id(ev.judge_what("line", line2))["L1"]["ok"]
    lay = [_cmp_row(i, what="layout", ndet=2, used=2, d2_new=3.0 if i % 10 else 30.0, d2_main=3.0 if i % 10 else 30.0, bg=110.0) for i in range(500)]
    for r in lay:
        r["main"]["ndet"] = 2
        r["main"]["used"] = 2
    assert all(it["ok"] for it in ev.judge_what("layout", lay))
    assert "Y3" not in _by_id(ev.judge_what("layout", lay))
    lay_hi = [dict(r, d2=3.0) for r in lay]                                                    # 1.0 は 0.995 を超える
    assert not _by_id(ev.judge_what("layout", lay_hi))["Y1"]["ok"]
    lay_z = [dict(r, z=[1.6] * 6) for r in lay]                                                # 中央比 1.6 / 0.674 ... > 1.4
    assert not _by_id(ev.judge_what("layout", lay_z))["Y2"]["ok"]
    dark = [_cmp_row(i, what="dark", cond=f"c{i % 4}", d2_new=3.0 if i % 10 else 30.0, d2_main=3.0 if i % 10 else 30.0) for i in range(400)]
    assert _by_id(ev.judge_what("dark", dark))["D1"]["ok"]
    dark2 = [dict(r, d2=30.0 if i % 20 < 3 else r["d2"]) for i, r in enumerate(dark)]         # 全体 -0.005 を超えて落ちる
    assert not _by_id(ev.judge_what("dark", dark2))["D1"]["ok"]
    q = [dict(r, ch="x") for r in dark]
    for r in q:
        r["main"]["q"] = 0.5
    assert not _by_id(ev.judge_what("dark", q))["E5"]["ok"]


def test_pooled_judgement_and_per_seed_column():
    good = [_cmp_row(i, what="occ", seed=1) for i in range(100)]
    bad = [_cmp_row(i, what="occ", seed=2, d2_new=30.0) for i in range(100)]         # 乱数 2 だけ新の c95 が 0
    items, per = ev.pool_judge("occ", {1: good, 2: bad})
    o1 = _by_id(items)["O1"]
    assert o1["ok"] is False and abs(float(o1["new"]) - 0.5) < 1e-9                    # 判定はまとめた標本（0.5）
    assert o1["per"] == "1.000 / 0.000" and set(per) == {1, 2}
    ok_items, _ = ev.pool_judge("occ", {1: good, 2: [_cmp_row(i, what="occ", seed=2) for i in range(100)]})
    assert ev.all_pass(ok_items)
    lines = ev.render_items(items)
    assert "|---|" in "\n".join(lines) and all(line.count("|") == 9 for line in lines)


def test_cmp_needs_five_seeds_and_enough_scenes(tmp_path):
    import json
    f = tmp_path / "a.jsonl"
    f.write_text("\n".join(json.dumps(_cmp_row(i, what="occ", seed=1 + i % 2)) for i in range(10)))
    (tmp_path / "a.jsonl.meta.json").write_text(json.dumps(dict(main_hash="a", new_hash="b", same=False, main_src="m", new_src="n", main_rev="")))
    ns = lambda **k: type("A", (), dict(files=[str(f)], expect_same=False, tuning=False, diff_rev="", bend="", speed=[], write=False, **k))()
    with pytest.raises(SystemExit, match="乱数が 5 つでない"):
        ev.cmd_cmp(ns())


def test_judge_speed_median_and_bend():
    sp = lambda e, **k: dict(poses_ms=0.4, pose_cov_ms=0.4 + e, extra_ms=e, **k)
    assert _by_id(ev.judge_speed([sp(0.2), sp(0.1), sp(0.1)]))["T1"]["ok"]                  # 中央値 0.1
    assert not _by_id(ev.judge_speed([sp(0.2), sp(0.2), sp(0.1)]))["T1"]["ok"]
    assert _by_id(ev.judge_speed([sp(0.15)]))["T1"]["ok"] and not _by_id(ev.judge_speed(sp(0.151)))["T1"]["ok"]
    it = _by_id(ev.judge_speed([sp(0.1, detect_ratio=1.05, tracker_ratio=0.9, main_extra_ms=0.06)]))
    assert it["T2"]["ok"] is None and it["T3"]["ok"] is None and it["T1"]["main"] == "0.060"
    assert _by_id(ev.judge_speed([sp(0.1)]))["T2"]["new"] == "未測定"


def test_judge_diff_only_cov_and_layout(monkeypatch):
    import subprocess

    def fake(names):
        return lambda *a, **k: type("R", (), dict(stdout="\n".join(names)))()
    monkeypatch.setattr(subprocess, "run", fake(["src/saddletag/_cov.py", "src/saddletag/layout.py"]))
    assert ev.judge_diff("rev")[0]["ok"]
    monkeypatch.setattr(subprocess, "run", fake(["src/saddletag/_cov.py", "src/saddletag/tracker.py"]))
    assert not ev.judge_diff("rev")[0]["ok"]


# ---- #249 まとめて判定する基準の境目
def _z_rows(n=2400, **kw):
    return _single_rows(n, **kw)


def _set_z(rows, idx, z, side="z"):
    for k in idx:
        if side == "z":
            rows[k]["z"] = [0.5, 0.5, 0.5, z, z, z]
        else:
            rows[k]["main"]["z"] = [0.5, 0.5, 0.5, z, z, z]


def test_criteria_of_the_pooled_judgement_are_the_designed_numbers():
    c = ev.CMP_CRIT
    assert (c["single"]["vs"], c["single"]["cls"], c["single"]["bg"], c["single"]["c999"], c["single"]["comp_lo"]) == (0.005, 0.015, 0.010, 0.005, 0.4)
    assert (c["occ"]["vs"], c["line"]["vs"], c["bend"]["vs"], c["dark"]["vs"]) == (0.010, 0.010, 0.005, 0.003)
    assert "vs" not in c["layout"] and "rms" not in c["layout"] and ev.CMP_SEEDS == 5


def test_s6a_clipped_rms_boundary():
    for z, ok in ((1.19, True), (1.21, False)):
        rows = _z_rows(200)
        _set_z(rows, range(200), z)
        assert _by_id(ev.judge_what("single", rows))["S6a"]["ok"] is ok, z
    rows = _z_rows(200)
    _set_z(rows, range(200), 100.0)                                         # 頭打ち 8 の RMS は 8 > 1.2、頭打ちなしの報告は 100
    it = _by_id(ev.judge_what("single", rows))
    assert not it["S6a"]["ok"] and it["S6r"]["new"].split()[0] == "100.000" and it["S6a"]["new"].split()[0] == "8.000"
    rows = _z_rows(2000)
    _set_z(rows, [0], 100.0)                                                # 1 件の外れは、頭打ちで RMS 1.2 に収まる（sqrt((1999 * 0.25 + 64) / 2000) = 0.53）
    assert _by_id(ev.judge_what("single", rows))["S6a"]["ok"]


def test_s6b_coverage_boundary():
    for step, ok in ((19, False), (21, True)):                              # z 2.5 が 1 / step: 被覆 0.947 と 0.952
        rows = _z_rows(2000)
        _set_z(rows, range(0, 2000, step), 2.5)
        assert _by_id(ev.judge_what("single", rows))["S6b"]["ok"] is ok, step


def test_s6c_count_increase_boundary():
    for k, ok in ((3, True), (4, False)):                                   # 3 / 2400 = 0.00125、4 / 2400 = 0.00167（上限 0.0015）
        rows = _z_rows(2400)
        _set_z(rows, range(k), 9.0)
        it = _by_id(ev.judge_what("single", rows))["S6c"]
        assert it["ok"] is ok and it["new"].startswith(str(k)), k
    rows = _z_rows(2400)
    _set_z(rows, range(4), 9.0)
    _set_z(rows, range(4), 9.0, "main")                                     # main にも同じ 4 件: 増えていない
    assert _by_id(ev.judge_what("single", rows))["S6c"]["ok"]


def test_s6d_over_three_boundary():
    for k, ok in ((30, True), (40, False)):                                 # 30 / 2400 = 1.25%、40 / 2400 = 1.67%（上限 1.5%）
        rows = _z_rows(2400)
        _set_z(rows, range(k), 4.0)
        assert _by_id(ev.judge_what("single", rows))["S6d"]["ok"] is ok, k


def _px80(rows, step, z, side="z"):
    """80 px の場面のうち、step 個に 1 つの z の並進を z にする。"""
    _set_z(rows, [k for k in range(len(rows)) if rows[k]["px"] == 80][::step], z, side)


def test_s6e_size_class_boundary_and_main_drop():
    rows = _z_rows(2400)
    _px80(rows, 10, 2.5)                                                    # 80 px の被覆 0.9 < 0.92
    assert not _by_id(ev.judge_what("single", rows))["S6e"]["ok"]
    rows = _z_rows(2400)
    _px80(rows, 20, 2.5)                                                    # 0.95: 0.92 以上、main も同じなので main -0.03 以内
    _px80(rows, 20, 2.5, "main")
    assert _by_id(ev.judge_what("single", rows))["S6e"]["ok"]
    rows = _z_rows(2400)
    _px80(rows, 20, 2.5)                                                    # 新 0.95、main 1.0: 0.05 の低下は main -0.03 を超える
    assert not _by_id(ev.judge_what("single", rows))["S6e"]["ok"]
    rows = _z_rows(2400)
    for r in rows:                                                          # 20・24 px の列は S6e に入らない
        if r["px"] in (20, 24):
            r["z"] = [0.5, 0.5, 0.5, 3.0, 3.0, 3.0]
    assert _by_id(ev.judge_what("single", rows))["S6e"]["ok"]


def test_s9_unflagged_swaps_up_to_main_plus_two():
    def swaps(k_new, k_main=0, n=10):
        out = []
        for i in range(n):
            r = _cmp_row(9000 + i, rot=[30.0, 1.0], amb=i >= k_new)
            r["main"]["rot"] = [30.0, 1.0]
            r["main"]["amb"] = i >= k_main
            out.append(r)
        return out
    for k, ok in ((2, True), (3, False)):
        rows = _single_rows(200) + swaps(k)
        it = _by_id(ev.judge_what("single", rows))["S9"]
        assert it["ok"] is ok and it["main"] == "0 / 10" and it["new"] == f"{k} / 10", k
    assert _by_id(ev.judge_what("single", _single_rows(200) + swaps(6, 4)))["S9"]["ok"]         # main も 4 件ある: +2 まで


def test_y0_layout_estimates_equal_main_where_not_single():
    def lay(n=100, **kw):
        rows = [_cmp_row(i, what="layout", ndet=2, used=2, **kw) for i in range(n)]
        for r in rows:
            r["main"]["ndet"], r["main"]["used"] = 2, 2
        return rows
    assert _by_id(ev.judge_what("layout", lay()))["Y0"]["ok"]
    for key, val in (("d2", 3.1), ("z", [0.5] * 5 + [0.51]), ("amb", True)):
        rows = lay()
        rows[7][key] = val
        assert not _by_id(ev.judge_what("layout", rows))["Y0"]["ok"], key
    rows = lay()
    rows[7]["d2"] = 3.1
    rows[7]["main"]["used"] = 1                                             # main が 1 枚に落ちた場面は対象外
    assert _by_id(ev.judge_what("layout", rows))["Y0"]["ok"]
    rows = lay()
    rows[7]["d2"], rows[7]["used"] = 3.1, 1                                 # 新が 1 枚に落ちた場面も対象外
    assert _by_id(ev.judge_what("layout", rows))["Y0"]["ok"]
    bg = lay()
    bg[7]["d2"] = 3.1
    it = _by_id(ev.judge_what("layoutbg", [dict(r, what="layoutbg", bg=110.0, blur=0.6) for r in bg]))
    assert it["Y0"]["ok"] is False and not it["Y0"]["ref"] and it["Y1"]["ref"] and it["Y2"]["ref"]    # layoutbg は Y0 だけ合否


def test_e6_measured_points_have_the_same_pose_cov():
    rows = _single_rows(60)
    for r in rows:
        r["meas"] = r["main"]["meas"] = True
    assert _by_id(ev.judge_what("single", rows))["E6"]["ok"]
    rows[4]["ch"] = "other"
    assert not _by_id(ev.judge_what("single", rows))["E6"]["ok"]
    rows[4]["meas"] = False                                                 # 新で測った点でないなら、E6 の対象外
    assert _by_id(ev.judge_what("single", rows))["E6"]["ok"]


def test_dark_cells_count_only_with_n_20_and_report_drops():
    rows = []
    for k, (cond, n, new_bad) in enumerate((("big", 30, 12), ("small", 5, 5))):       # big: 新 c95 0.6、small: n 5 で 0.0
        for j in range(n):
            rows.append(_cmp_row(100 * k + j, what="dark", cond=cond, d2_new=30.0 if j < new_bad else 3.0))
    it = _by_id(ev.judge_what("dark", rows))
    assert it["D2"]["main"] == "0" and it["D2"]["new"] == "1"                          # n 5 のセルは数えない
    assert it["D3"]["new"].endswith("big") and it["D4"]["notes"] and it["D4"]["notes"][0].startswith("big ")
    assert all(not n.startswith("small") for n in it["D4"]["notes"])
    rows = [_cmp_row(i, what="dark", cond=f"c{i % 6}", d2_new=30.0 if i % 6 == 0 and i % 4 == 0 else 3.0) for i in range(600)]
    assert len(_by_id(ev.judge_what("dark", rows))["D4"]["notes"]) <= 5


def test_s11_marks_conditions_that_fall_from_95_to_under_90():
    rows = _single_rows(2400)
    for r in rows:
        if r["px"] == 80 and r["bg"] == 255.0 and r["blur"] == 0.6:
            r["z"] = [0.5, 0.5, 0.5, 2.5, 2.5, 2.5]
    it = _by_id(ev.judge_what("single", rows))["S11"]
    assert it["ok"] is None and it["new"].endswith("* 1")
    assert it["notes"][0].startswith("| 条件")


def test_seed_and_source_guards(tmp_path):
    with pytest.raises(SystemExit):
        ev.check_main(pathlib.Path(ev.st.__file__).resolve().parents[1])           # 今の src を main として渡した（取り違え）
    cp = tmp_path / "src"
    shutil.copytree(pathlib.Path(ev.st.__file__).resolve().parent, cp / "saddletag", ignore=shutil.ignore_patterns("__pycache__"))
    mod, meta = ev.check_main(cp)
    assert meta["same"] and mod.detect is not ev.st.detect
    (cp / "saddletag" / "_cov.py").write_text((cp / "saddletag" / "_cov.py").read_text() + "\n# changed\n")
    assert not ev.check_main(cp)[1]["same"]
    assert not {777, 778, 246801} - set(ev.TUNING) and not set(ev.USED_SEEDS) & set(ev.TUNING)


def test_compare_run_of_the_same_source_has_no_difference(tmp_path):
    cp = tmp_path / "src"
    shutil.copytree(pathlib.Path(ev.st.__file__).resolve().parent, cp / "saddletag", ignore=shutil.ignore_patterns("__pycache__"))
    mod, _ = ev.check_main(cp)
    plain = ev.run_single(777, 0, "single")
    r = ev.run_single(777, 0, "single", mod)
    assert r["det"] == 1 and r["main"]["det"] == 1
    assert all(r[k] == plain[k] for k in plain)                                    # 既存の行のキーと値は対比で変わらない
    for k in ("d2", "z", "amb", "rot", "ph", "ch", "bn", "dsig", "tp"):
        assert r[k] == r["main"][k], k
    assert "main" not in plain and "ph" not in plain
    rl = ev.run_layout(777, 1, "layoutbg", mod)
    assert rl["what"] == "layoutbg" and rl["dsig"] == rl["main"]["dsig"] and rl["bg"] in ev.LAYOUT_BG and rl["blur"] in ev.LAYOUT_BLUR
    if "ph" in rl:
        assert rl["ph"] == rl["main"]["ph"]
    rd = ev.run_dark(777, 5, 1, mod)
    assert rd["cond"] == ev.dark_conds()[5].name and rd["dsig"] == rd["main"]["dsig"]
    assert len(ev.dark_conds()) == 420
