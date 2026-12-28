"""#229: the judging of benchmarks/eval_pose_cov.py (C1 to C9) and a few small scenes."""
import importlib.util
import pathlib
import sys

import numpy as np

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
    base = dict(det=1, amb=amb, rot=[0.5, 20.0], meas=False, weak=False, bn=False, q=0.2, ch="0123456789abcdefFalse", ph="p", tp="t", dsig="d")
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
    for r in rows:                                                         # 新は成分の大きさが 2 倍（main は小さすぎた）。成分は報告だけで、合否に入らない
        r["z"] = [0.6] * 6
        r["main"]["z"] = [0.3] * 6
    it = _by_id(ev.judge_what("single", rows))
    assert it["S1"]["ok"] and abs(float(it["S1"]["new"]) - 0.95) < 1e-3 and it["S1"]["margin"] > 0.04
    for k in ("S2", "S3", "S4", "S5", "S6a", "S6b", "S6c", "S6d", "S6e", "S7", "S8"):
        assert it[k]["ok"] is None, k
    assert it["S5"]["main"] != it["S5"]["new"]
    assert all(it[k]["ok"] for k in ("E1", "E2", "E3", "X1", "X2", "M1"))


def test_cmp_single_fails_where_the_criteria_say():
    assert not _by_id(ev.judge_what("single", [dict(r, d2=3.0) for r in _single_rows()]))["S1"]["ok"]     # c95 1.0 は 0.99 を超える
    assert not _by_id(ev.judge_what("single", [dict(r, d2=30.0) for r in _single_rows()]))["S1"]["ok"]    # 0.0 は 0.90 を下回る
    rows = _single_rows()
    for r in rows:                                                         # main も同じ c95 1.0 でも、新が 0.99 を超えれば不合格（main -0.005 の項はない）
        r["main"]["d2"] = 3.0
        r["d2"] = 3.0
    assert not _by_id(ev.judge_what("single", rows))["S1"]["ok"]
    low = _single_rows()
    for r in low:                                                          # 新だけ c95 が 0.80 に落ちる: S1 と M1 が不合格
        if r["i"] % 5 == 1:
            r["d2"] = 30.0
    it = _by_id(ev.judge_what("single", low))
    assert not it["S1"]["ok"] and not it["M1"]["ok"]


def test_cmp_exactness_catches_each_difference():
    for key, ident in (("dsig", "E1"), ("ph", "E2"), ("tp", "E3")):
        rows = _single_rows(60)
        assert _by_id(ev.judge_what("single", rows))[ident]["ok"]
        rows[3][key] = "other"
        assert not _by_id(ev.judge_what("single", rows))[ident]["ok"], key


def test_cmp_flag_only_change_passes_x1_and_m1_but_removed_flag_or_changed_cov_fails():
    def rows_flag(n=300):
        rows = _single_rows(n)
        for r in rows:
            r["main"]["amb"] = r["amb"] = False
        return rows
    rows = rows_flag()
    for r in rows[:10]:                                                    # 印だけが新しく付いた（6x6 は同じ）: ch の後ろ 5 文字は印
        r["amb"] = True
        r["ch"] = r["ch"][:16] + "True"
    it = _by_id(ev.judge_what("single", rows))
    assert it["X1"]["ok"] and it["X2"]["ok"] and it["M1"]["ok"] and it["X1"]["new"] == "0"
    rows = rows_flag()
    for r in rows[:3]:                                                     # main にあった印が新で外れた
        r["main"]["amb"] = True
    it = _by_id(ev.judge_what("single", rows))
    assert not it["X2"]["ok"] and it["X2"]["new"] == "3" and it["X1"]["ok"]
    rows = rows_flag()
    rows[4]["ch"] = "ffffffffffffffffFalse"                                # 6x6 が 1 つ違う
    it = _by_id(ev.judge_what("single", rows))
    assert not it["X1"]["ok"] and it["X1"]["new"] == "1"
    rows = rows_flag()
    rows[5]["d2"] = 30.0                                                   # 印が付いていない検出の d2 が変わると M1 が不合格
    assert not _by_id(ev.judge_what("single", rows))["M1"]["ok"]
    rows = rows_flag()
    rows[5]["d2"], rows[5]["amb"] = 30.0, True                             # 印が付いて標本から外れた検出は M1 に入らない
    assert _by_id(ev.judge_what("single", rows))["M1"]["ok"]


def test_cmp_occ_line_layout_dark_bounds():
    occ = [_cmp_row(i, what="occ", d2_new=3.0 if i % 10 else 30.0, d2_main=3.0 if i % 10 else 30.0) for i in range(400)]
    assert _by_id(ev.judge_what("occ", occ))["O1"]["ok"]
    occ2 = [dict(r, d2=3.0 if i % 5 else 30.0) for i, r in enumerate(occ)]                    # 新の c95 0.8
    assert not _by_id(ev.judge_what("occ", occ2))["O1"]["ok"]
    line = [_cmp_row(i, what="line", d2_new=3.0 if i % 2 else 30.0, d2_main=3.0 if i % 2 else 30.0) for i in range(200)]
    it = _by_id(ev.judge_what("line", line))
    assert it["L1"]["ok"] and it["L1r"]["ok"] is None
    line2 = [dict(r, d2=3.0 if i % 2 and i % 3 else 30.0) for i, r in enumerate(line)]       # 同じ印なしの検出の c95 が変わった
    assert not _by_id(ev.judge_what("line", line2))["L1"]["ok"]
    line3 = [dict(r) for r in line]
    for r in line3[:20]:                                                                       # 印が付いて標本から外れるだけなら L1 は合格、新たに印 20 件を報告
        r["amb"] = True
    it = _by_id(ev.judge_what("line", line3))
    assert it["L1"]["ok"] and "新たに印 20 件" in it["L1r"]["new"]
    lay = [_cmp_row(i, what="layout", ndet=2, used=2, d2_new=3.0 if i % 10 else 30.0, d2_main=3.0 if i % 10 else 30.0, bg=110.0) for i in range(500)]
    for r in lay:
        r["main"]["ndet"] = 2
        r["main"]["used"] = 2
        r["one"], r["main"]["one"] = [_one()], [_one()]
    assert all(it["ok"] for it in ev.judge_what("layout", lay))
    assert "Y3" not in _by_id(ev.judge_what("layout", lay))
    lay_hi = [dict(r, d2=3.0) for r in lay]                                                    # 1.0 は 0.995 を超える
    assert not _by_id(ev.judge_what("layout", lay_hi))["Y1"]["ok"]
    lay_z = [dict(r, z=[1.6] * 6) for r in lay]                                                # 中央比 1.6 / 0.674 ... > 1.4
    assert not _by_id(ev.judge_what("layout", lay_z))["Y2"]["ok"]
    dark = [_cmp_row(i, what="dark", cond=f"c{i % 4}", d2_new=3.0 if i % 10 else 30.0, d2_main=3.0 if i % 10 else 30.0) for i in range(400)]
    it = _by_id(ev.judge_what("dark", dark))
    assert it["D1"]["ok"] and it["D1r"]["ok"] is None
    dark2 = [dict(r, d2=30.0 if i % 20 < 3 else r["d2"]) for i, r in enumerate(dark)]         # 印なしの検出の c95 が変わった
    assert not _by_id(ev.judge_what("dark", dark2))["D1"]["ok"]
    q = [dict(r, ch="x" * 21) for r in dark]
    assert not _by_id(ev.judge_what("dark", q))["X1"]["ok"]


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


def test_judge_diff_only_cov_and_docstring_changes(monkeypatch):
    import subprocess
    src = {"src/saddletag/layout.py": ('"""mod"""\nclass A:\n    """doc"""\n    x = 1\n', '"""mod2"""\nclass A:\n    """other doc"""\n    x = 1\n')}

    def fake(names, code=None):
        def run(cmd, **k):
            if "show" in cmd:
                rev, n = cmd[-1].split(":", 1)
                old, new = (code or src)[n]
                return type("R", (), dict(stdout=old if rev != "HEAD" else new))()
            return type("R", (), dict(stdout="\n".join(names)))()
        return run
    monkeypatch.setattr(subprocess, "run", fake(["src/saddletag/_cov.py", "src/saddletag/layout.py"]))
    assert ev.judge_diff("rev")[0]["ok"]                                    # layout.py は docstring だけの違い
    bad = {"src/saddletag/layout.py": ('class A:\n    x = 1\n', 'class A:\n    x = 2\n')}
    monkeypatch.setattr(subprocess, "run", fake(["src/saddletag/_cov.py", "src/saddletag/layout.py"], bad))
    assert not ev.judge_diff("rev")[0]["ok"]                                # 中身が変わった
    monkeypatch.setattr(subprocess, "run", fake(["src/saddletag/_cov.py", "src/saddletag/tracker.py"]))
    assert not ev.judge_diff("rev")[0]["ok"]
    monkeypatch.setattr(subprocess, "run", fake(["src/saddletag/layout.py"]))
    assert ev.judge_diff("rev")[0]["ok"]
    assert ev.DIFF_OK == ("src/saddletag/_cov.py",)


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
    assert (c["single"]["lo"], c["single"]["hi"], c["single"]["flag_share"], c["single"]["unflag_frac"]) == (0.90, 0.99, 0.95, 0.0005)
    assert (c["single"]["amb40_plus"], c["single"]["amb80_plus"], c["single"]["small_plus"]) == (0.0010, 0.0005, 0.035)
    assert c["occ"]["vs"] == 0.010 and c["bend"]["vs"] == 0.005 and "vs" not in c["single"] and "vs" not in c["line"] and "vs" not in c["dark"]
    assert "vs" not in c["layout"] and "rms" not in c["layout"] and ev.CMP_SEEDS == 5


def test_s6_items_are_report_only_and_show_values():
    rows = _z_rows(200)
    _set_z(rows, range(200), 100.0)                                         # 頭打ち 8 の RMS は 8、頭打ちなしの報告は 100
    it = _by_id(ev.judge_what("single", rows))
    assert all(it[k]["ok"] is None for k in ("S6a", "S6b", "S6c", "S6d", "S6e"))
    assert it["S6r"]["new"].split()[0] == "100.000" and it["S6a"]["new"].split()[0] == "8.000"
    rows = _z_rows(2400)
    _set_z(rows, range(4), 9.0)
    assert _by_id(ev.judge_what("single", rows))["S6c"]["new"].startswith("4")


def _swap_rows(n_swap, n_unflag, n=2000, px=25.0):
    """n_swap 件の取り違え（rot 30・1 度）の行。先頭 n_unflag 件が印なし。"""
    out = []
    for k in range(n_swap):
        r = _cmp_row(9000 + k, px=px, rot=[30.0, 1.0], amb=k >= n_unflag)
        r["main"]["rot"] = [30.0, 1.0]
        r["main"]["amb"] = False
        out.append(r)
    return _single_rows(n) + out


def test_s9a_s9b_flag_share_and_unflagged_fraction():
    it = _by_id(ev.judge_what("single", _swap_rows(40, 2)))                  # 取り違え 40 件のうち印なし 2 件 = 95% ちょうど
    assert it["S9a"]["ok"] and abs(float(it["S9a"]["new"]) - 0.95) < 1e-9
    assert not _by_id(ev.judge_what("single", _swap_rows(40, 3)))["S9a"]["ok"]            # 92.5%
    assert _by_id(ev.judge_what("single", _swap_rows(20, 1)))["S9b"]["ok"]                # 1 / 2020 = 0.0495%
    assert not _by_id(ev.judge_what("single", _swap_rows(20, 2)))["S9b"]["ok"]            # 2 / 2020 = 0.099%
    notes = _by_id(ev.judge_what("single", _swap_rows(40, 3)))["S9b"]["notes"]
    assert len(notes) == 4 and notes[1].startswith("1・9000・25・")                         # 印が付かない取り違えを一覧に出す
    assert not _by_id(ev.judge_what("single", _single_rows(200)))["S9a"]["ok"]            # 取り違えが 0 件なら判定できず不合格


def test_s10b_s12_s13_flag_rate_increase_and_swap_share():
    def with_new_flags(px, k, swap):
        rows = _single_rows(2400)
        for r in [r for r in rows if r["px"] == px][:k]:
            r["amb"] = True
            if swap:
                r["rot"] = [30.0, 1.0]
        return rows
    n40 = sum(r["px"] >= 40 for r in _single_rows(2400))
    k = int(n40 * 0.0010)                                                   # 40 px 以上で増加 0.10 pt 以下
    assert _by_id(ev.judge_what("single", with_new_flags(55, k, False)))["S10b"]["ok"]
    assert not _by_id(ev.judge_what("single", with_new_flags(55, k + 3, False)))["S10b"]["ok"]
    assert not _by_id(ev.judge_what("single", with_new_flags(80, 4, False)))["S10b"]["ok"]  # 80 px 以上は 0.05 pt 以下
    n20 = sum(20 <= r["px"] <= 30 for r in _single_rows(2400))
    it = _by_id(ev.judge_what("single", with_new_flags(24, int(n20 * 0.03), True)))
    assert it["S12"]["ok"] and not it["S13"]["ok"]                          # main で印が付いた検出（F）が空なら、S13 は不合格
    rows = with_new_flags(24, int(n20 * 0.03), True)
    for r in [r for r in rows if r["px"] == 30][:3]:                        # F は 3 件（取り違えではない）
        r["main"]["amb"] = r["amb"] = True
    it = _by_id(ev.judge_what("single", rows))
    assert it["S12"]["ok"] and it["S13"]["ok"]                              # 増加 3 pt 以下、新しく付いたものは全部取り違え
    assert not _by_id(ev.judge_what("single", with_new_flags(24, int(n20 * 0.045), True)))["S12"]["ok"]
    rows = with_new_flags(24, 10, False)
    for r in rows[:5]:                                                      # main で印が付いたものは全部取り違え: 新しく付いたものの取り違えの割合 0 は F の 1 より低い
        r["main"]["amb"] = r["amb"] = True
        r["rot"] = r["main"]["rot"] = [30.0, 1.0]
    assert not _by_id(ev.judge_what("single", rows))["S13"]["ok"]
    assert not _by_id(ev.judge_what("single", _single_rows(2400)))["S13"]["ok"]            # N が空なら不合格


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


def _one(amb=False, dflag=None, ph="p", ch="c", used=1):
    return dict(id=1, used=used, ph=ph, ch=ch, amb=amb, dflag=amb if dflag is None else dflag)


def _y0b_rows(n=40):
    rows = [_cmp_row(i, what="layout", ndet=2, used=2) for i in range(n)]
    for r in rows:
        r["main"]["ndet"], r["main"]["used"] = 2, 2
        r["one"] = [_one(), _one()]
        r["main"]["one"] = [_one(), _one()]
    return rows


def test_y0b_one_tag_layout_pose_equals_main_and_matches_the_detection_flag():
    y = lambda rows, w="layout": _by_id(ev.judge_what(w, rows))["Y0b"]
    assert y(_y0b_rows())["ok"] and "80 件" in y(_y0b_rows())["text"]
    rows = _y0b_rows()
    for r in rows[:5]:                                                       # 新しい規則で印だけが付く（Layout の印も Detection の印と同じ）: 合格、数を報告
        r["one"][0] = _one(amb=True)
    it = y(rows)
    assert it["ok"] and "新たに 5" in it["new"]
    rows = _y0b_rows()
    rows[3]["one"][1]["ch"] = "other"                                        # 6x6 が 1 つ違う
    assert not y(rows)["ok"]
    rows = _y0b_rows()
    rows[3]["one"][0]["ph"] = "other"                                        # 姿勢が違う
    assert not y(rows)["ok"]
    rows = _y0b_rows()
    rows[3]["main"]["one"][0] = _one(amb=True)                               # main の印が新で外れた
    assert not y(rows)["ok"]
    rows = _y0b_rows()
    rows[3]["one"][0] = _one(amb=True, dflag=False)                          # Layout の印が Detection.pose_cov の印と違う
    assert not y(rows)["ok"]
    rows = _y0b_rows()
    for r in rows:                                                           # 該当 0 件は不合格
        r["one"], r["main"]["one"] = [], []
    assert not y(rows)["ok"]
    rows = _y0b_rows()
    for r in rows:
        del r["one"]
    assert not y(rows)["ok"]
    assert not y([dict(r, what="layoutbg", bg=110.0, blur=0.6) for r in rows], "layoutbg")["ok"] and y(_y0b_rows(), "layoutbg")["ref"] is False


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


def test_empty_populations_fail_instead_of_passing_with_zero():
    """#257: M1・L1・D1・X1・X2・E1〜E3・Y0・B1〜B3b は、比べる検出が 0 件なら不合格（0 == 0 で合格にしない）。"""
    it = _by_id(ev.judge_what("single", []))
    for k in ("E1", "E2", "E3", "X1", "X2"):
        assert not it[k]["ok"], k
    rows = [_cmp_row(i, px=55.0, amb=True) for i in range(5)]                # 全部に印: 両方で印なしの検出が 0 件
    for r in rows:
        r["main"]["amb"] = True
    it = _by_id(ev.judge_what("single", rows))
    assert it["M1"]["ok"] is False
    for what in ("line", "dark"):
        it = _by_id(ev.judge_what(what, rows if what == "line" else []))
        assert not it["L1" if what == "line" else "D1"]["ok"]
    rows = [_cmp_row(i, what="layout") for i in range(5)]
    for r in rows:                                                          # 複数枚の解がない
        r.update(ndet=1, used=1)
        r["main"].update(ndet=1, used=1)
    assert not _by_id(ev.judge_what("layout", rows))["Y0"]["ok"]
    it = _by_id(ev.judge_what("single", [_cmp_row(i) for i in range(3)]))
    assert it["E3"]["ok"] and it["X1"]["ok"] and it["X2"]["ok"]            # 0 件でなければ合格する
    tp_less = [_cmp_row(i) for i in range(3)]
    for r in tp_less:
        del r["tp"], r["main"]["tp"]
    assert not _by_id(ev.judge_what("single", tp_less))["E3"]["ok"]       # E3 が項目ごと消えない


def _bend_row(i, cov_scale=1.0, amb=False, used=True, sig="s0", rot=0.0, z=1.0):
    """曲がった紙の 1 場面。真の回転は単位行列、真の奥行きは 1。rot は推定の回転ベクトルの大きさ（rad）、z は推定の奥行き。"""
    R = np.eye(3)
    return dict(spec="s", size=48, tilt=0, seed=1, i=i, Rt=R, tt=np.array([0.0, 0.0, 1.0]), sig=sig, sig_all=[sig],
                pose=[np.array([rot, 0.0, 0.0]), np.array([0.0, 0.0, z])], poses=[[np.zeros(3), np.zeros(3), 0.1]],
                cov=(np.eye(6) * cov_scale).tolist(), amb=amb, used=used)


def test_judge_bend_catches_a_changed_cov_a_removed_flag_and_empty_input():
    M = [_bend_row(i) for i in range(4)]
    it = _by_id(ev.judge_bend(M, [_bend_row(i) for i in range(4)]))
    assert all(it[k]["ok"] for k in ("B1", "B2", "B3", "B3b"))
    it = _by_id(ev.judge_bend(M, [_bend_row(i, cov_scale=2.0 if i == 0 else 1.0) for i in range(4)]))
    assert not it["B3"]["ok"] and it["B3"]["new"] == "1" and it["B2"]["ok"]
    N = [_bend_row(i) for i in range(4)]
    M2 = [_bend_row(i, amb=i == 1) for i in range(4)]
    it = _by_id(ev.judge_bend(M2, N))                                         # main の印が新で外れた
    assert not it["B3b"]["ok"] and "印あり → なし 1" in it["B3b"]["new"]
    it = _by_id(ev.judge_bend(M, [_bend_row(i, amb=i == 1) for i in range(4)]))   # 印が増えるだけなら合格（報告に変化 1）
    assert it["B3b"]["ok"] and "変化 1" in it["B3b"]["new"]
    it = _by_id(ev.judge_bend([], []))
    assert not any(it[k]["ok"] for k in ("B1", "B2", "B3", "B3b"))
    it = _by_id(ev.judge_bend(M, [_bend_row(i, used=False) for i in range(4)]))   # 円筒を使ったタグが 0 枚
    assert not it["B1"]["ok"]


def test_xb1_counts_dense_to_saddle_and_fails_on_zero_rows():
    """#253: XB1 は、前の版で blur があった検出が新で blur が None（サドル点）に戻った数。0 件でなければ不合格、比べる検出が 0 件も不合格。"""
    rows = _single_rows(60)
    assert _by_id(ev.judge_what("single", rows))["XB1"]["ok"]
    rows[5]["main"]["bn"], rows[5]["bn"] = False, True              # bn は blur が None
    it = _by_id(ev.judge_what("single", rows))["XB1"]
    assert not it["ok"] and it["new"] == "1"
    rows = _single_rows(60)
    for r in rows:
        del r["bn"]
    assert not _by_id(ev.judge_what("single", rows))["XB1"]["ok"]


def test_kind_changes_judges_exact_items_on_same_fingerprint_rows_and_reports_the_rest():
    rows = _single_rows(300)
    for k in (3, 7):                                                   # 指紋が違う場面（新しく読み方が変わった）
        rows[k]["dsig"] = "other"
        rows[k]["ph"] = "other"
        rows[k]["ch"] = "ffffffffffffffffTrue"
    plain = _by_id(ev.judge_what("single", rows))
    assert not plain["E1"]["ok"] and not plain["E2"]["ok"]
    kc = _by_id(ev.judge_what("single", rows, kc=True))
    assert kc["E1"]["ok"] and kc["E2"]["ok"] and kc["X1"]["ok"] and "298 / 300" in kc["E1"]["text"]
    assert kc["KC"]["ok"] is None and "2 / 300" in kc["KC"]["text"]
    rows[11]["tp"] = "other"                                           # 指紋が同じ場面での違いは不合格のまま
    assert not _by_id(ev.judge_what("single", rows, kc=True))["E3"]["ok"]


def test_kind_changes_makes_s13_report_only():
    rows = _single_rows(300)
    kc = _by_id(ev.judge_what("single", rows, kc=True))
    assert kc["S13"]["ok"] is None and "報告だけ" in kc["S13"]["text"]


def _small_rows(n=40, what="tgt"):
    """tgt・shade の対比つきの行（前と新が同じ）。"""
    rows = []
    for i in range(n):
        base = dict(det=1, amb=False, rot=[0.5, 20.0], meas=True, weak=False, bn=False, kd="i", ce=0.2, tz=0.2, q=0.2, dsig="d", dk=[[7, 0, "i", "h"]], d2=3.0, z=[0.5] * 6)
        r = dict(base, seed=1, i=i, what=what, px=30.0, tilt=20.0, blur=1.5, noise=2.0, bg=30.0, tid=7)
        r["main"] = dict(base)
        rows.append(r)
    return rows


def test_judge_small_fails_on_a_lost_detection_a_new_event_a_worse_rotation_or_depth_and_on_zero_rows():
    """#253（design4）: tgt・影は、読めなくなった検出 0、前になくて新にある事象 0（1 件ずつ）、変わった検出の回転 5° 超・奥行き 1 ポイント超の悪化 0。"""
    for what, q in (("tgt", "TG"), ("shade", "SH")):
        ok = _by_id(ev.judge_what(what, _small_rows(40, what), kc=True))
        assert all(ok[f"{q}{k}"]["ok"] for k in (1, 2, 3, 4)) and ok["XB1"]["ok"]
        rows = _small_rows(40, what)
        rows[3]["det"] = 0                                                  # 読めなくなった
        assert not _by_id(ev.judge_what(what, rows))[f"{q}1"]["ok"]
        rows = _small_rows(40, what)
        rows[4]["z"] = [0.5, 0.5, 0.5, 9.0, 0.5, 0.5]                       # 新しい事象（新だけ）
        it = _by_id(ev.judge_what(what, rows))[f"{q}2"]
        assert not it["ok"] and "新だけ 1" in it["new"]
        rows[5]["main"]["z"] = [0.5, 0.5, 0.5, 9.0, 0.5, 0.5]               # 別の検出で事象が解消しても、差し引きにはしない
        it = _by_id(ev.judge_what(what, rows))[f"{q}2"]
        assert not it["ok"] and "新だけ 1" in it["new"] and "解消）1" in it["text"]
        rows = _small_rows(40, what)
        rows[4]["z"] = [0.5, 0.5, 0.5, 9.0, 0.5, 0.5]
        rows[4]["amb"] = True                                               # 印が付けば事象ではない
        assert _by_id(ev.judge_what(what, rows))[f"{q}2"]["ok"]
        rows = _small_rows(40, what)
        rows[6]["dsig"], rows[6]["rot"] = "other", [5.6, 20.0]               # 変わった検出の回転が 5° 超悪い
        assert not _by_id(ev.judge_what(what, rows))[f"{q}3"]["ok"]
        rows[6]["rot"] = [5.4, 20.0]
        assert _by_id(ev.judge_what(what, rows))[f"{q}3"]["ok"]
        rows[6]["tz"] = 1.3                                                  # 奥行きが 1 ポイント超悪い
        assert not _by_id(ev.judge_what(what, rows))[f"{q}4"]["ok"]
        rows[6]["tz"] = 1.1
        assert _by_id(ev.judge_what(what, rows))[f"{q}4"]["ok"]
        rows[6]["tz"], rows[6]["amb"] = 1.3, True                           # 変更 A・B（承認済み）: 印のある悪化は、良くなった数以下ならよい
        assert not _by_id(ev.judge_what(what, rows))[f"{q}4"]["ok"]        # 良くなった検出が 0 件なら 1 > 0 で不合格
        rows[7]["dsig"], rows[7]["tz"] = "other", 0.0
        rows[7]["main"]["tz"] = 1.3                                          # 1 ポイント超良くなった 1 件
        assert _by_id(ev.judge_what(what, rows))[f"{q}4"]["ok"]
        rows[8]["dsig"], rows[8]["tz"] = "other", 1.4                        # 印のない悪化はほかが良くなっても不合格
        assert not _by_id(ev.judge_what(what, rows))[f"{q}4"]["ok"]
        rows = _small_rows(40, what)
        rows[7]["dsig"], rows[7]["rot"], rows[7]["tz"] = "other", [9.0, 20.0], 3.0   # 指紋が同じ検出の悪化は、ここでは見ない（変わった検出だけ）
        rows[7]["dsig"] = "d"
        assert _by_id(ev.judge_what(what, rows))[f"{q}3"]["ok"]
        for r in _small_rows(40, what):
            r["main"]["det"] = 0
        none = _small_rows(40, what)
        for r in none:
            r["main"]["det"] = 0
        it = _by_id(ev.judge_what(what, none))
        assert not any(it[f"{q}{k}"]["ok"] for k in (1, 2, 3, 4))           # 比べる検出が 0 件は不合格


def test_judge_small_reports_the_iso_to_line_detections_and_their_corner_error():
    rows = _small_rows(40)
    for k in range(10):
        rows[k]["main"]["kd"], rows[k]["kd"] = "i", "l"
        rows[k]["main"]["ce"], rows[k]["ce"] = 0.2, 0.2 + 0.06 * (k + 1)
        rows[k]["dsig"] = "other"
    it = _by_id(ev.judge_what("tgt", rows))["TG8"]
    assert it["ok"] is None and "{'i→l': 10}" in it["text"] and "等方 → 直線 10 件" in it["text"]
    assert it["main"] == "0.200" and it["new"].endswith("+0.600") and it["new"].split("、")[1] == "9・8"


def test_kind_changes_explains_every_differing_scene_or_reports_it():
    """#253: 指紋が前と違う場面は、読みの種類が変わった検出・直線 → 直線で四隅が動いた検出・検出の増減のどれかで説明する。説明できない場面は数えて報告する。"""
    rows = _small_rows(60)
    for k in (0, 1):                                                       # 種類が変わった（等方 → 直線）
        rows[k]["dsig"], rows[k]["dk"] = "x", [[7, 0, "l", "h2"]]
    for k in (2, 3, 4):                                                    # 直線 → 直線で四隅が動いた
        rows[k]["dsig"], rows[k]["dk"] = "x", [[7, 0, "l", "h2"]]
        rows[k]["main"]["dk"] = [[7, 0, "l", "h1"]]
    rows[5]["dsig"], rows[5]["main"]["dsig"], rows[5]["dk"], rows[5]["main"]["dk"] = "x", "y", [[7, 0, "l", "h2"]], []     # 新しく読めた
    rows[5]["main"]["det"] = 0
    ex = _by_id(ev.judge_what("tgt", rows, kc=True))["KX"]
    assert "読みの種類が変わった検出がある 2" in ex["text"] and "四隅が動いた検出だけ 3" in ex["text"] and "検出の増減（タグ 1 つの出入り）1" in ex["text"]
    assert "説明できない 0" in ex["text"] and ex["new"] == "説明できない 0 / 6" and ex["ok"] is True
    rows[6]["dsig"], rows[6]["dk"] = "x", [[7, 0, "i", "h2"]]               # 等方のまま四隅が動いた: 説明できない
    rows[7]["dsig"], rows[7]["dk"] = "x", [[7, 0, "i", "h"], [9, 1, "i", "z"]]   # ほかの検出が増えた: 説明できない
    ex = _by_id(ev.judge_what("tgt", rows, kc=True))["KX"]
    assert ex["new"] == "説明できない 2 / 8" and len(ex["notes"]) == 2 and ex["ok"] is False
    rows = _small_rows(10)
    for r in rows:
        del r["dk"]
    assert _by_id(ev.judge_what("tgt", rows, kc=True))["KX"]["new"] == "説明できない 0 / 0"      # 指紋が同じなら違う場面は 0 件


def test_small_scenes_are_the_designed_ones():
    """tgt は背景 30・ぼけ 1.5・24〜55 px。同じ [seed, i] なら同じ場面。"""
    for i in range(12):
        img, tid, R0, t0, row = ev.single_scene(777, i, "tgt")
        assert (row["bg"], row["blur"]) == (30.0, 1.5) and row["px"] in ev.SMALL_PX and row["what"] == "tgt"
        _, tid2, _, t02, row2 = ev.single_scene(777, i, "tgt")
        assert tid == tid2 and np.array_equal(t0, t02) and row == row2


def test_shade_scenes_are_the_designed_ones():
    """shade は 24〜80 px。"""
    pytest.importorskip("scipy")   # the shadow edge needs it (bench group, not installed in CI)
    for i in range(12):
        img, tid, R0, t0, row = ev.single_scene(777, i, "shade")
        assert row["px"] in ev.SHADE_PX and row["what"] == "shade" and img.shape == (480, 640) and img.dtype == np.uint8


def _il_rows(n=100, k=4, worse=0.06, rotworse=0.5):
    rows = _small_rows(n)
    for j in range(k):
        rows[j]["main"]["kd"], rows[j]["kd"] = "i", "l"
        rows[j]["main"]["ce"], rows[j]["ce"] = 0.2, 0.2 + worse
        rows[j]["rot"] = [0.5 + rotworse, 20.0]
        rows[j]["dsig"] = "other"
    return rows


def test_tgt_limits_on_iso_to_line_detections_fail_when_exceeded():
    """#253: TG5 等方 → 直線が検出の 4.5% 以下、TG6 四隅の中央値の悪化 +0.10 px 以下・0.5 px 超の悪化 0・回転 2° 超の悪化 0。0 件は不合格。"""
    r = _by_id(ev.judge_what("tgt", _il_rows()))
    assert r["TG5"]["ok"] and r["TG6"]["ok"]
    assert not _by_id(ev.judge_what("tgt", _il_rows(100, 5)))["TG5"]["ok"]          # 5% > 4.5%
    assert not _by_id(ev.judge_what("tgt", _il_rows(100, 0)))["TG5"]["ok"]          # 等方 → 直線 0 件
    assert not _by_id(ev.judge_what("tgt", _il_rows(100, 4, worse=0.11)))["TG6"]["ok"]
    rows = _il_rows(); rows[0]["ce"] = 0.75                                          # 1 件が 0.5 px 超悪い
    assert not _by_id(ev.judge_what("tgt", rows))["TG6"]["ok"]
    assert not _by_id(ev.judge_what("tgt", _il_rows(100, 4, rotworse=2.1)))["TG6"]["ok"]
    assert _by_id(ev.judge_what("tgt", _il_rows(100, 4, rotworse=1.9)))["TG6"]["ok"]


def _kc_rows(n=400, what="single"):
    rows = []
    for i in range(n):
        base = dict(det=1, amb=False, rot=[0.5, 20.0], d2=3.0, z=[0.5] * 6, dsig="d", dk=[[7, 0, "l", "h"]])
        r = dict(base, seed=1, i=i, what=what, px=30.0, tilt=20.0, blur=1.5, noise=2.0, bg=30.0, tid=7)
        r["main"] = dict(base)
        rows.append(r)
    return rows


def test_kind_changes_judges_the_differing_scenes_kc1_kc2_kc3():
    """#253: dsig が違う場面にも合否を付ける。KC1 c95、KC2 回転 5° 超の悪化・読めなくなった検出、KC3 割合の上限と空の合格。"""
    def judge(rows, what="single"):
        return _by_id(ev._kc_judge(what, rows))
    rows = _kc_rows(400)
    for r in rows[:2]:                                    # 1%（4 件まで）以下
        r["dsig"], r["dk"] = "x", [[7, 0, "l", "h2"]]
    j = judge(rows)
    assert j["KC2"]["ok"] and j["KC3"]["ok"] and j["KC1"]["ok"] is None and "判定なし" in j["KC1"]["new"]   # 30 件未満
    rows[0]["rot"] = [6.0, 20.0]                          # 回転 5° 超の悪化で印なし
    assert not judge(rows)["KC2"]["ok"]
    rows[0]["amb"] = True                                 # 印が付けばよい
    assert judge(rows)["KC2"]["ok"]
    rows[1]["dk"] = []                                    # 読めなくなった
    assert not judge(rows)["KC2"]["ok"]
    rows = _kc_rows(400)
    for r in rows[:5]:
        r["dsig"], r["dk"] = "x", [[7, 0, "l", "h2"]]
    assert not judge(rows)["KC3"]["ok"]                   # 1.25% > 1%
    allsame = _kc_rows(400)
    for r in allsame:
        r["dsig"], r["dk"] = "x", [[7, 0, "l", "h2"]]
    assert not judge(allsame, "line")["KC3"]["ok"]        # 同じ場面が 0 件
    lines = _kc_rows(400, "line")
    for r in lines[:100]:
        r["dsig"], r["dk"] = "x", [[7, 0, "l", "h2"]]
    j = judge(lines, "line")
    assert j["KC1"]["ok"] and j["KC3"]["ok"]
    for r in lines[:100]:
        r["d2"] = 99.0                                    # 新の c95 が main より悪い
    assert not judge(lines, "line")["KC1"]["ok"]


def test_kind_changes_wires_kc_items_into_the_stage_judgement():
    kc = _by_id(ev.judge_what("single", _single_rows(300), kc=True))
    assert {"KX", "KC2", "KC3"} <= set(kc) and kc["KX"]["ok"] is True and kc["KC3"]["ok"] is not None


def test_kind_changes_fails_when_a_gained_detection_is_not_a_shown_tag_and_reports_form_a():
    """#253 (design6): 増えた検出の ID が見せたタグでないものは 0 件が合否。Layout で見せたタグが 1 つ増えただけの場面は KXa に報告（合否に入れない）。"""
    rows = _small_rows(20)
    for k in (0, 1):
        r = rows[k]
        r["dsig"], r["vis"], r["tid"] = "x", [7, 8], None
        r["main"]["dk"] = [[8, 0, "i", "h"]]
        r["dk"] = [[8, 0, "i", "h"], [7, 0, "l", "g"]]
    by = _by_id(ev.judge_what("tgt", rows, kc=True))
    assert by["KX2"]["ok"] is True and by["KX2"]["new"] == "0"
    assert by["KX"]["ok"] is True and by["KXa"]["new"] == "Layout で見せたタグが増えただけの場面 2" and by["KXa"]["ok"] is None   # 変更 A: 説明できる
    rows[1]["dk"] = [[8, 0, "i", "h"], [9, 0, "l", "g"]]                     # 見せていないタグ 9
    by = _by_id(ev.judge_what("tgt", rows, kc=True))
    assert by["KX2"]["ok"] is False and by["KX2"]["new"] == "1" and by["KX"]["ok"] is False and by["KX"]["new"] == "説明できない 1 / 2"


def test_kind_changes_form_a_needs_every_main_detection_kept_and_one_shown_tag_added():
    """#253 変更 A: main の検出の 1 つでも変わるか消える、増えたのが 2 つ、見せたタグでない、は説明できない。"""
    rows = _small_rows(6)
    for r in rows:
        r["dsig"], r["vis"], r["tid"] = "x", [7, 8, 9], None
        r["main"]["dk"] = [[8, 0, "i", "h"]]
        r["dk"] = [[8, 0, "i", "h"], [7, 0, "l", "g"]]
    rows[1]["dk"] = [[8, 0, "i", "h2"], [7, 0, "l", "g"]]                    # main の検出の四隅が動いた
    rows[2]["dk"] = [[8, 0, "i", "h"], [7, 0, "l", "g"], [9, 0, "l", "k"]]    # 2 つ増えた
    rows[3]["dk"] = [[7, 0, "l", "g"], [9, 0, "l", "k"]]                      # main の検出が消えた
    rows[4]["dk"] = [[8, 0, "i", "h"], [5, 0, "l", "g"]]                      # 見せたタグでない
    by = _by_id(ev.judge_what("tgt", rows, kc=True))
    assert by["KX"]["new"] == "説明できない 4 / 6" and by["KX"]["ok"] is False
    assert by["KX2"]["ok"] is False and by["KX2"]["new"] == "1"


# ---------------------------------------------------------------------------------------------------- #263
def _dkrow(main, new, **kw):
    """dk だけ違う行（tgt）。main・new は dk（[ID, hamming, 読みの種類, 指紋] の一覧）。"""
    r = _small_rows(1)[0]
    r["dsig"], r["main"]["dsig"] = "x", "y"
    r["main"]["dk"], r["dk"] = main, new
    r.update(kw)
    return r


def test_match_dk_pairs_exact_ones_first_and_refuses_to_guess():
    """#263: ID ごとに、完全に同じ項目を先に組にし、残りが 1 つずつなら組にする。残りが 2 つ以上なら突き合わせ不能。並び順は使わない。"""
    a, b = [5, 0, "l", "a"], [7, 0, "l", "b"]
    pairs, oa, ob, amb = ev._match_dk([a, b], [b, a])
    assert sorted(pairs, key=lambda p: p[0][0]) == [(a, a), (b, b)] and not oa and not ob and not amb      # 並びが入れ替わっても同じ組
    b2 = [7, 0, "l", "b2"]
    pairs, oa, ob, amb = ev._match_dk([a, b], [b2, a])
    assert sorted(pairs, key=lambda p: p[0][0]) == [(a, a), (b, b2)] and not amb
    pairs, oa, ob, amb = ev._match_dk([b, [7, 0, "l", "c"]], [b2, [7, 0, "l", "d"]])
    assert amb                                                                                         # 同じ ID が 2 つずつ残る
    pairs, oa, ob, amb = ev._match_dk([b, [7, 0, "l", "c"]], [b, [7, 0, "l", "d"]])
    assert pairs == [(b, b), ([7, 0, "l", "c"], [7, 0, "l", "d"])] and not amb                          # 1 つ同じなら、残りは 1 つずつ
    pairs, oa, ob, amb = ev._match_dk([a], [a, b])
    assert pairs == [(a, a)] and oa == [] and ob == [b] and not amb


def test_explain_reads_a_kind_change_that_also_changes_the_hamming():
    """#263 の 1: 等方 0 → 直線 1（ID は同じ）は種類の変化。前は別の組になって説明できなかった。hamming の変化は KH が見る。"""
    assert ev._explain(_dkrow([[7, 0, "i", "h"]], [[7, 1, "l", "g"]])) == "kind"
    assert ev._explain(_dkrow([[7, 0, "i", "h"]], [[7, 0, "l", "g"]])) == "kind"


def test_explain_still_refuses_what_is_not_a_kind_change():
    """#263: 等方のまま・サドル点のまま何かが変わる、直線のまま hamming が変わる、は説明できない。"""
    assert ev._explain(_dkrow([[7, 0, "i", "h"]], [[7, 1, "i", "h"]])) is None
    assert ev._explain(_dkrow([[7, 0, "s", "h"]], [[7, 0, "s", "g"]])) is None
    assert ev._explain(_dkrow([[7, 0, "l", "h"]], [[7, 1, "l", "h"]])) is None
    assert ev._explain(_dkrow([[7, 0, "l", "h"]], [[7, 1, "l", "g"]])) is None         # 直線のまま指紋も hamming も違う
    assert ev._explain(_dkrow([[7, 0, "l", "h"]], [[7, 0, "l", "g"]])) == "ll"


def test_explain_gl_needs_every_other_detection_to_be_explained():
    """#263 の 2: 検出が 1 つ出入りする場面で、残りの検出（見せたタグでない ID）の等方の指紋が変わっていれば説明できない。前は "gl" だった。"""
    ok = _dkrow([[9, 0, "i", "k"]], [[9, 0, "i", "k"], [7, 0, "l", "g"]])
    assert ev._explain(ok) == "gl"
    moved = _dkrow([[9, 0, "i", "k"]], [[9, 0, "i", "k2"], [7, 0, "l", "g"]])
    assert ev._explain(moved) is None
    lost = _dkrow([[9, 0, "i", "k"], [7, 0, "l", "g"]], [[9, 0, "i", "k2"]])
    assert ev._explain(lost) is None
    line = _dkrow([[9, 0, "l", "k"]], [[9, 0, "l", "k2"], [7, 0, "l", "g"]])         # 残りが直線の動きなら説明できる
    assert ev._explain(line) == "gl"
    dup = _dkrow([[7, 0, "i", "h"]], [[7, 0, "i", "h"], [7, 0, "s", "z"]])           # 見せたタグの 2 つ目の検出: 変更前と同じく説明できない
    assert ev._explain(dup) is None
    dup1 = _dkrow([[7, 0, "i", "h"]], [[7, 0, "i", "h"], [7, 1, "s", "z"]])           # hamming が違えば、変更前の条件では "gl"（そのまま）
    assert ev._explain(dup1) == "gl"
    lay_moved = _dkrow([[8, 0, "l", "h"]], [[8, 0, "l", "h2"], [7, 0, "l", "g"]], vis=[7, 8], tid=None)
    assert ev._explain(lay_moved) is None                                            # Layout: main の検出が全部そのまま残るときだけ
    lay_ok = _dkrow([[8, 0, "l", "h"]], [[8, 0, "l", "h"], [7, 0, "l", "g"]], vis=[7, 8], tid=None)
    assert ev._explain(lay_ok) == "gl"
    lay_dup = _dkrow([[7, 0, "l", "h"]], [[7, 0, "l", "h"], [7, 0, "s", "z"]], vis=[7, 8], tid=None)
    assert ev._explain(lay_dup) is None
    twin = _dkrow([[7, 0, "i", "h"], [7, 0, "l", "g"]], [[7, 0, "i", "h"], [7, 0, "l", "g"], [7, 1, "s", "z"]])
    assert ev._explain(twin) is None                                                 # 同じ (ID, hamming) が重なる場面は、増えた 1 つだけでも gl にしない
    lay_twin = _dkrow([[8, 0, "l", "b"], [8, 0, "l", "b"]], [[8, 0, "l", "b"], [7, 0, "l", "c"], [8, 0, "l", "c"]], vis=[7, 8, 9], tid=None)
    assert ev._explain(lay_twin) is None                                             # Layout: main に同じ項目が 2 つあり片方が動いた場面（変更前と同じ）
    layout = _dkrow([[8, 0, "i", "h"]], [[8, 0, "i", "h2"], [7, 0, "l", "g"]], vis=[7, 8], tid=None)
    assert ev._explain(layout) is None                                               # Layout も同じ


def test_explain_matches_by_id_not_by_position():
    """#263 の 3: 並び順が入れ替わっても別の検出と比べない。片方の直線だけ動いた場面は "ll"、並びだけ違う場面と同じ ID が 2 つずつ残る場面は説明できない。"""
    swapped_moved = _dkrow([[5, 0, "i", "a"], [7, 0, "l", "b"]], [[7, 0, "l", "b2"], [5, 0, "i", "a"]])
    assert ev._explain(swapped_moved) == "ll"                                       # 前は位置どうしを比べて "kind"
    only_order = _dkrow([[5, 0, "l", "a"], [7, 0, "l", "b"]], [[7, 0, "l", "b"], [5, 0, "l", "a"]])
    assert ev._explain(only_order) is None                                          # 前は "ll"
    twins = _dkrow([[7, 0, "l", "a"], [7, 0, "l", "b"]], [[7, 0, "l", "c"], [7, 0, "l", "d"]])
    assert ev._explain(twins) is None                                               # 前は "ll"
    one_same = _dkrow([[7, 0, "l", "a"], [7, 0, "l", "b"]], [[7, 0, "l", "a"], [7, 0, "l", "d"]])
    assert ev._explain(one_same) == "ll"


def test_kx_says_where_the_hamming_changes_are_judged():
    rows = _small_rows(20)
    rows[0].update(dsig="x", dk=[[7, 1, "l", "g"]])
    kx = _by_id(ev.judge_what("tgt", rows, kc=True))["KX"]
    assert kx["ok"] is True and "KH" in kx["text"] and "読みの種類が変わった検出がある 1" in kx["text"]


def _kh_rows(n=30):
    return _small_rows(n)


def test_kh_fails_when_a_tag_is_lost_for_a_user_who_allows_no_correction():
    """#263: hamming 0 → 1（種類も変わる）が 1 件で、増えた検出がなければ h = 0 で失う 1・得る 0 で不合格。"""
    rows = _kh_rows()
    rows[0].update(dsig="x", dk=[[7, 1, "l", "g"]])
    it = _by_id(ev.judge_what("tgt", rows, kc=True))["KH"]
    assert it["ok"] is False and it["new"] == "h0 失う 1 得る 0、h1 失う 0 得る 0" and len(it["notes"]) == 1
    rows[1].update(dsig="x", dk=[[7, 0, "l", "g"]])                                  # 同じ ID で hamming 0 のまま、種類だけ変わる: 失うも得るもなし
    assert _by_id(ev.judge_what("tgt", rows, kc=True))["KH"]["ok"] is False


def test_kh_passes_when_the_same_user_gets_a_tag_for_it():
    rows = _kh_rows()
    rows[0].update(dsig="x", dk=[[7, 1, "l", "g"]])
    rows[1].update(dsig="x", dk=[[7, 0, "l", "g"]])
    rows[1]["main"].update(dk=[], det=0)                                             # 新しく読めた（hamming 0、見せたタグ）
    it = _by_id(ev.judge_what("tgt", rows, kc=True))["KH"]
    assert it["ok"] is True and it["new"] == "h0 失う 1 得る 1、h1 失う 0 得る 1"


def test_kh_does_not_count_a_second_detection_of_an_id_main_reads_as_gained():
    """レビュー: main がその場面でもう読んでいる ID の 2 つ目の検出で、本当の損失を打ち消してはいけない。新に同じ ID が 2 つ増えても 1 と数える。"""
    rows = _kh_rows()
    rows[0].update(dsig="x", dk=[[7, 1, "l", "g"]])                                  # 0 → 1 で失う 1 件
    rows[1].update(dsig="x", dk=[[7, 0, "i", "h"], [7, 0, "s", "z"]])               # main も ID 7 を読んでいる場面に、ID 7 をもう 1 つ
    rows[1]["main"]["dk"] = [[7, 0, "i", "h"]]
    it = _by_id(ev.judge_what("tgt", rows, kc=True))["KH"]
    assert it["ok"] is False and it["new"] == "h0 失う 1 得る 0、h1 失う 0 得る 0"
    rows[1].update(dk=[[7, 0, "l", "g"], [7, 0, "l", "g2"]])                          # main が読んでいない ID が 2 つ増えたときは 1 と数える
    rows[1]["main"]["dk"] = []
    it = _by_id(ev.judge_what("tgt", rows, kc=True))["KH"]
    assert it["ok"] is True and it["new"] == "h0 失う 1 得る 1、h1 失う 0 得る 1"


def test_kh_counts_the_larger_hamming_when_an_id_is_gained_twice():
    rows = _kh_rows()
    rows[0].update(dsig="x", dk=[[7, 1, "l", "g"]])                                  # 0 → 1 で失う 1 件（h = 0）
    rows[1].update(dsig="x", dk=[[7, 0, "l", "g"], [7, 1, "l", "g2"]])               # 増えた同じ ID の 2 つ: 大きいほう（1）で 1 と数える
    rows[1]["main"]["dk"] = []
    it = _by_id(ev.judge_what("tgt", rows, kc=True))["KH"]
    assert it["ok"] is False and it["new"] == "h0 失う 1 得る 0、h1 失う 0 得る 1"


def test_kh_counts_h1_too_and_only_the_shown_tags_as_gained():
    rows = _kh_rows()
    rows[0].update(dsig="x", dk=[[7, 2, "l", "g"]])
    rows[0]["main"]["dk"] = [[7, 1, "i", "h"]]                                        # 1 → 2: h = 1 で失う
    it = _by_id(ev.judge_what("tgt", rows, kc=True))["KH"]
    assert it["ok"] is False and it["new"] == "h0 失う 0 得る 0、h1 失う 1 得る 0"
    rows[1].update(dsig="x", dk=[[9, 0, "l", "g"]])                                   # 増えた検出が、見せたタグでない ID: 数えない
    rows[1]["main"]["dk"] = []
    assert _by_id(ev.judge_what("tgt", rows, kc=True))["KH"]["ok"] is False
    rows[1].update(dk=[[7, 0, "l", "g"]])                                             # 見せたタグなら数える（h = 0・1 とも）
    assert _by_id(ev.judge_what("tgt", rows, kc=True))["KH"]["ok"] is True
    lay = _kh_rows()
    lay[0].update(dsig="x", vis=[7, 8], tid=None, dk=[[7, 1, "l", "g"]])
    lay[1].update(dsig="x", vis=[8], tid=None, dk=[[7, 0, "l", "g"]])
    lay[1]["main"]["dk"] = []
    assert _by_id(ev.judge_what("tgt", lay, kc=True))["KH"]["ok"] is False             # Layout: 見せたタグ（vis）の外は数えない


def test_kh_needs_pairs_and_is_in_every_stage():
    rows = _kh_rows(5)
    for r in rows:
        del r["dk"]
    assert _by_id(ev.judge_what("tgt", rows, kc=True))["KH"]["ok"] is False                 # 組が 0 件
    for what in ("single", "tgt"):
        rows = _single_rows(60) if what == "single" else _small_rows(20, what)
        for r in rows:
            r["dk"] = r["main"]["dk"] = [[7, 0, "i", "h"]]
        assert _by_id(ev.judge_what(what, rows, kc=True))["KH"]["ok"] is True, what
    for what in ("occ", "layout", "line", "layoutbg", "dark", "shade"):                       # 段ごとの行の形に依らず、報告の一覧に入る
        assert "KH" in {it["id"] for it in ev._kind_report(_small_rows(20, what))}, what
    assert "KH" not in _by_id(ev.judge_what("tgt", _small_rows(20)))                         # --kind-changes の段だけ


# ---- judge_bend の B2・B3・B2d・B2s・B3d
def _bend(n=400, diff=(), by=None):
    """n 場面。diff の場面は main と新で sig が違う。by[i] = (main の行の引数, 新の行の引数)。"""
    by = by or {}
    M = [_bend_row(i, **by.get(i, ({}, {}))[0]) for i in range(n)]
    N = [_bend_row(i, sig="s1" if i in diff else "s0", **by.get(i, ({}, {}))[1]) for i in range(n)]
    return M, N


def test_bend_a_changed_scene_is_judged_by_its_pose_not_by_an_exact_match():
    """#263 の 4: sig が違う場面で pose が少し変わっても B2・B3 は不合格にならない（前は不合格）。同じ場面の違いは今までどおり不合格。"""
    M, N = _bend(diff={5}, by={5: ({}, dict(rot=0.02, z=1.003))})
    it = _by_id(ev.judge_bend(M, N))
    assert all(it[k]["ok"] for k in ("B1", "B2", "B2d", "B2s", "B3", "B3b")) and it["B3d"]["ok"] is None
    assert "399 / 400" in it["B2"]["text"] and it["B2"]["new"] == "0" and it["B2s"]["new"] == "0.25%"
    M, N = _bend(by={5: ({}, dict(rot=0.02))})                                       # 同じ場面で pose が違う
    it = _by_id(ev.judge_bend(M, N))
    assert not it["B2"]["ok"] and it["B2"]["new"] == "1"
    M, N = _bend(by={5: ({}, dict(cov_scale=2.0))})                                  # 同じ場面で cov が違う
    assert not _by_id(ev.judge_bend(M, N))["B3"]["ok"]
    M, N = _bend(diff={5}, by={5: ({}, dict(cov_scale=2.0))})                         # 違う場面なら B3 では見ない
    assert _by_id(ev.judge_bend(M, N))["B3"]["ok"]


def test_bend_without_sig_is_judged_as_before():
    """sig のない行は、全部を同じ場面として扱う（今と同じ厳しさ）。"""
    M, N = _bend(by={5: ({}, dict(rot=0.02))})
    for r in M + N:
        del r["sig"], r["sig_all"]
    it = _by_id(ev.judge_bend(M, N))
    assert not it["B2"]["ok"] and it["B2d"]["ok"] and "違う場面 0" in it["B2d"]["new"]       # 違う場面 0 件は合格
    M, N = _bend(by={5: ({}, dict(cov_scale=2.0))})
    for r in M + N:
        del r["sig"], r["sig_all"]
    assert not _by_id(ev.judge_bend(M, N))["B3"]["ok"]


def test_bend_every_scene_changed_fails_b2_and_b3_for_want_of_a_same_scene():
    M, N = _bend(n=10, diff=set(range(10)))
    it = _by_id(ev.judge_bend(M, N))
    assert not it["B2"]["ok"] and not it["B3"]["ok"] and not it["B2s"]["ok"]


def test_bend_b2d_fails_on_a_worse_rotation_or_depth_without_a_flag():
    d = np.radians(6.0)
    M, N = _bend(diff={5}, by={5: ({}, dict(rot=d))})                                # 回転が 6° 悪くなって印なし
    assert not _by_id(ev.judge_bend(M, N))["B2d"]["ok"]
    M, N = _bend(diff={5}, by={5: ({}, dict(rot=d, amb=True))})                      # 印があれば、回転は見ない
    assert _by_id(ev.judge_bend(M, N))["B2d"]["ok"]
    M, N = _bend(diff={5}, by={5: ({}, dict(rot=np.radians(4.0)))})                  # 4° は小さい動き
    assert _by_id(ev.judge_bend(M, N))["B2d"]["ok"]
    M, N = _bend(diff={5}, by={5: ({}, dict(z=1.02))})                               # 奥行きが 2 ポイント悪くなって印なし
    assert not _by_id(ev.judge_bend(M, N))["B2d"]["ok"]
    M, N = _bend(diff={5}, by={5: ({}, dict(z=1.005))})                              # 0.5 ポイントは小さい動き
    assert _by_id(ev.judge_bend(M, N))["B2d"]["ok"]


def test_bend_b2d_allows_a_flagged_worsening_only_up_to_the_improvements():
    M, N = _bend(diff={5}, by={5: ({}, dict(z=1.02, amb=True))})                     # 印あり 1 件の悪化・良化 0
    it = _by_id(ev.judge_bend(M, N))["B2d"]
    assert not it["ok"] and "印あり 1（良くなった 0）" in it["new"]
    M, N = _bend(diff={5, 6}, by={5: ({}, dict(z=1.02, amb=True)), 6: (dict(z=1.02), {})})   # 1 ポイント超良くなった場面が 1 件
    assert _by_id(ev.judge_bend(M, N))["B2d"]["ok"]


def test_bend_b2s_limits_the_share_of_changed_scenes():
    M, N = _bend(n=200, diff={3, 4})                                                # 1%
    it = _by_id(ev.judge_bend(M, N))
    assert not it["B2s"]["ok"] and it["B2d"]["ok"] and it["B2"]["ok"]
    M, N = _bend(n=400, diff={3, 4})                                                # 0.5%（以下）
    assert _by_id(ev.judge_bend(M, N))["B2s"]["ok"]
    M, N = _bend(n=400, diff={3, 4, 5})                                             # 0.75%
    assert not _by_id(ev.judge_bend(M, N))["B2s"]["ok"]
    assert not _by_id(ev.judge_bend([], []))["B2s"]["ok"]


def test_bend_b3d_judges_the_rotation_cover_of_changed_scenes_from_30_up():
    sick = dict(rot=0.5)                                                           # 回転の誤差 0.5 rad。cov が 1 なら被覆の内、1/100 なら外
    M, N = _bend(n=40, diff=set(range(30)), by={i: (sick, dict(sick, cov_scale=0.01)) for i in range(30)})
    it = _by_id(ev.judge_bend(M, N))["B3d"]
    assert it["ok"] is False and it["main"] == "1.000" and it["new"] == "0.000"
    M, N = _bend(n=40, diff=set(range(29)), by={i: (sick, dict(sick, cov_scale=0.01)) for i in range(29)})
    it = _by_id(ev.judge_bend(M, N))["B3d"]
    assert it["ok"] is None and "判定なし" in it["new"]
    M, N = _bend(n=40, diff=set(range(30)), by={i: (sick, dict(sick)) for i in range(30)})
    assert _by_id(ev.judge_bend(M, N))["B3d"]["ok"] is True


def test_bend_reports_the_moved_judgement_of_changed_scenes():
    M, N = _bend(diff={5}, by={5: ({}, dict(used=False))})
    assert "bent・used・n_meas が変わった数 1" in _by_id(ev.judge_bend(M, N))["B2d"]["text"]
