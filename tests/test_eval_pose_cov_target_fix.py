"""#256: benchmarks/eval_pose_cov.py の --target-fix の判定（K・G・H・OR・Tracker の段）。
悪い変更が不合格になること、標本が空・少ないときに合格にならない（判定なし）ことを確かめる。scipy と pupil_apriltags は要らない（場面を作るもの以外）。
境目の値は、しきい値から離して作る（x86 と arm で浮動小数点が少し違っても同じ答えになるように）。"""
import importlib.util
import pathlib
import sys

import numpy as np
import pytest

_B = pathlib.Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(_B))
_spec = importlib.util.spec_from_file_location("eval_pose_cov_tf", _B / "eval_pose_cov.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)
sys.path.remove(str(_B))


def _r(i, what="tgt", changed=True, tz=(3.0, 0.2), rot=(2.0, 0.5), amb=(False, False), z=0.5, meas=True, target=True, det=1, px=30.0, **kw):
    """対比つきの 1 場面。tz・rot・amb は (main, 新)。changed なら新の dsig と dp が違う。"""
    zz = lambda v: [0.5, 0.5, 0.5, v, v, v]
    zm, zn = (z if isinstance(z, tuple) else (z, z))
    m = dict(det=det, dsig="a", dp=["p"], dks=[target], nall=1, nwrong=0, tg=target, tz=tz[0], rot=[rot[0], 20.0], amb=amb[0], z=zz(zm), meas=meas,
             d2=3.0, te=[0.1, 0.1, tz[0]], ph="p", ch="c" * 16 + "False", tp="t", bn=True)
    r = dict(seed=1, i=i, what=what, px=px, tilt=20.0, blur=1.5, noise=2.0, bg=30.0, det=det, dsig="b" if changed else "a", dp=["q" if changed else "p"],
             dks=[target], nall=1, nwrong=0, tg=target, tz=tz[1], rot=[rot[1], 20.0], amb=amb[1], z=zz(zn), meas=meas, d2=3.0, te=[0.1, 0.1, tz[1]],
             ph="p", ch="c" * 16 + "False", tp="t", bn=True)
    r["main"] = m
    r.update(kw)
    return r


def _by(items):
    return {it["id"]: it for it in items}


# ---- 場面
def test_small_scene_tgt_is_unchanged_and_occs_hides_a_part():
    a = ev.small_scene(777, 5)
    b = ev.small_scene(777, 5, "tgt")
    assert np.array_equal(a[0], b[0]) and a[4] == b[4]
    assert a[4]["blur"] == 1.5 and a[4]["bg"] == 30.0
    c = ev.small_scene(777, 5, "occs")
    assert c[4]["px"] == a[4]["px"] and c[4]["tilt"] == a[4]["tilt"] and c[4]["what"] == "occs"
    assert not np.array_equal(a[0], c[0])
    assert np.array_equal(c[0], ev.single_scene(777, 5, "occs")[0])


def test_later_frames_redraw_only_the_noise():
    a0, _, R0, t0, row0 = ev.small_scene(777, 5)
    a1, _, R1, t1, row1 = ev.small_scene(777, 5, "tgt", 1)
    assert np.array_equal(R0, R1) and np.array_equal(t0, t1) and row0 == row1
    assert not np.array_equal(a0, a1)
    assert np.array_equal(a1, ev.small_scene(777, 5, "tgt", 1)[0])                         # 同じ番号なら同じ画像
    assert not np.array_equal(a1, ev.small_scene(777, 5, "tgt", 2)[0])


def test_shade_frames_keep_the_shadow(monkeypatch):
    pytest.importorskip("scipy", exc_type=ImportError)
    s0 = ev.shade_scene(777, 5)
    assert np.array_equal(s0[0], ev.shade_scene(777, 5, 0)[0])
    s1 = ev.shade_scene(777, 5, 1)
    assert s1[4] == s0[4] and not np.array_equal(s0[0], s1[0])
    assert np.array_equal(s1[0], ev.shade_scene(777, 5, 1)[0])


# ---- 完全一致の穴
def test_exact_items_gate_lets_target_changes_through_but_not_others():
    rows = [_r(i) for i in range(40)]
    it = _by(ev._exact_items(rows, what="tgt", gate=True))
    assert it["E0"]["ok"] and it["D0"]["ok"] and it["E1"]["ok"] is False     # 場面がすべて対象のとき、E1 の標本は 0 件で不合格（0 件は不合格）
    other = [_r(i) for i in range(40)] + [_r(100, target=False)]
    it = _by(ev._exact_items(other, what="tgt", gate=True))
    assert it["E0"]["ok"] is False and it["E1"]["ok"] is False                 # 対象でない検出が変わった


def test_exact_items_without_gate_see_a_changed_target_detection():
    """E1 の穴: gate なしでは、main で対象の検出が変わった場面も不一致と数える。"""
    rows = [_r(i, changed=False) for i in range(30)] + [_r(100)]
    assert _by(ev._exact_items(rows, what="occs", gate=False))["E1"]["ok"] is False
    assert _by(ev._exact_items(rows, what="occs", gate=True))["E0"]["ok"] is True
    clean = [_r(i, changed=False) for i in range(30)]
    assert _by(ev._exact_items(clean, what="occs", gate=False))["E1"]["ok"] is True


def test_exact_items_empty_and_count_changes_fail():
    it = _by(ev._exact_items([], what="single", gate=True))
    assert it["E0"]["ok"] is False and it["D0"]["ok"] is False and it["E1"]["ok"] is False
    rows = [_r(i, changed=False, target=False) for i in range(30)]
    rows[3]["nall"] = 2                                                          # 検出が 1 つ増えた
    assert _by(ev._exact_items(rows, what="single", gate=True))["D0"]["ok"] is False
    rows = [_r(i, changed=False, target=False) for i in range(30)]
    assert all(it["ok"] for it in ev._exact_items(rows, what="single", gate=True))


# ---- K 系
def _good_tgt(n=200):
    return [_r(i, tz=(3.0, 0.2), rot=(10.0, 0.5)) for i in range(n)]


def test_k_items_pass_for_a_good_change_and_fail_for_each_bad_one():
    it = _by(ev._judge_changed(_good_tgt(), "tgt", "対象"))
    assert all(it[k]["ok"] for k in ("K1", "K2", "K3", "K4", "K5")), {k: it[k]["ok"] for k in it}
    bad = _good_tgt()
    for r in bad[:30]:
        r["tz"] = 2.6                                                            # 奥行き 90% 点が 2% を超える・3% 超は 0
    assert _by(ev._judge_changed(bad, "tgt", "対象"))["K2"]["ok"] is False
    bad = _good_tgt()
    for r in bad[:40]:
        r["tz"], r["main"]["tz"] = 3.5, 1.0                                      # 0.5 ポイント超悪くなった割合 20%
    assert _by(ev._judge_changed(bad, "tgt", "対象"))["K3"]["ok"] is False
    bad = _good_tgt()
    bad[0]["rot"], bad[0]["main"]["rot"] = [9.0, 20.0], [1.0, 20.0]              # 回転が悪くなって印なし
    assert _by(ev._judge_changed(bad, "tgt", "対象"))["K4"]["ok"] is False
    bad[0]["amb"] = True                                                         # 印があれば、悪くなった数 1 <= 良 x 0.5 なので通る
    assert _by(ev._judge_changed(bad, "tgt", "対象"))["K4"]["ok"] is True
    bad = _good_tgt()
    for r in bad[:60]:
        r["z"] = [0.5, 0.5, 0.5, 4.0, 0.5, 0.5]                                  # 位置が見積もりの 3 倍超の印なし 30%
    assert _by(ev._judge_changed(bad, "tgt", "対象"))["K5"]["ok"] is False


def test_k_items_small_samples_are_failed_reported_or_not_judged():
    few = _by(ev._judge_changed(_good_tgt(100), "tgt", "対象"))                   # tgt は 150 件未満で不合格
    assert all(few[k]["ok"] is False for k in ("K1", "K2", "K3", "K4", "K5"))
    assert not _by(ev._judge_changed([], "tgt", "対象"))["K1"]["ok"]
    single = _by(ev._judge_changed(_good_tgt(20), "single", "1 枚"))              # single は 30 件未満で報告、K0 は 80 件未満で不合格
    assert single["K1"]["ok"] is None and single["K0"]["ok"] is False
    dark = _by(ev._judge_changed(_good_tgt(10), "dark", "暗い縁"))                 # dark は 20 件未満で判定なし
    assert dark["K1"]["ok"] is None and dark["K1"]["na"] and dark["K5"]["na"]
    dark2 = _good_tgt(25)
    for r in dark2[:3]:
        r["tz"], r["main"]["tz"] = 3.5, 1.0
    assert _by(ev._judge_changed(dark2, "dark", "暗い縁"))["K3"]["ok"] is False   # 25 件（40 未満）で悪くなった 3 件 > 2 件
    assert _by(ev._judge_changed(_good_tgt(25), "dark", "暗い縁"))["K3"]["ok"] is True


# ---- G 系
def _events(n_main, n_new, only=0, n=100):
    """n 検出のうち、main の事象 n_main 件、新の事象 n_new 件（そのうち only 件は main では事象でない）。"""
    rows = [_r(i, changed=False, target=False) for i in range(n)]
    for k in range(n_main):
        rows[k]["main"]["z"] = [0.5, 0.5, 0.5, 9.0, 0.5, 0.5]
    for k in range(n_new - only):
        rows[k]["z"] = [0.5, 0.5, 0.5, 9.0, 0.5, 0.5]
    for k in range(only):
        rows[n_main + k]["z"] = [0.5, 0.5, 0.5, 9.0, 0.5, 0.5]
    return rows


def test_g1_needs_no_new_only_events_and_a_quarter_or_less():
    g1 = lambda rows: _by(ev._events(rows, "1 枚", "single"))["G1"]
    assert g1(_events(8, 2))["ok"] is True                                         # 2 <= 8 / 4
    assert g1(_events(8, 3))["ok"] is False                                        # 3 > 2
    assert g1(_events(8, 0))["ok"] is True
    assert g1(_events(8, 2, only=1))["ok"] is False                                # 新だけの事象が 1 件
    assert g1(_events(40, 10))["ok"] is True and g1(_events(40, 11))["ok"] is False
    few = g1(_events(3, 0))                                                        # main が 4 件未満は判定なし
    assert few["ok"] is None and few["na"]
    assert g1([])["ok"] is False                                                   # 比べる検出が 0 件は不合格


def test_g2_and_g3():
    g = _by(ev._events(_events(60, 6), "対象", "tgt"))
    assert g["G2"]["ok"] is True
    assert _by(ev._events(_events(60, 7), "対象", "tgt"))["G2"]["ok"] is False
    assert _by(ev._events(_events(40, 0), "対象", "tgt"))["G2"]["ok"] is False        # main が 50 件未満
    assert _by(ev._events(_events(8, 2), "1 枚", "single"))["G3"]["ok"] is True
    assert _by(ev._events(_events(8, 2, only=1), "1 枚", "single"))["G3"]["ok"] is True      # 総数は 2 <= 8
    more = _events(2, 5)
    assert _by(ev._events(more, "1 枚", "single"))["G3"]["ok"] is False


# ---- H1・H2・H3
def test_shade_h1_h2():
    good = [_r(i, what="shade", tz=(3.0, 0.2), rot=(10.0, 0.5), target=False) for i in range(40)]
    it = _by(ev.judge_shade(good))
    assert it["H1"]["ok"] is True and it["H2"]["ok"] is True
    bad = [dict(r) for r in good]
    bad[0] = _r(0, what="shade", tz=(0.2, 0.2), rot=(0.5, 9.0))                    # 回転が悪くなって印なし
    assert _by(ev.judge_shade(bad))["H1"]["ok"] is False
    bad[0] = _r(0, what="shade", tz=(0.2, 3.0), rot=(0.5, 0.5))                    # 奥行きが悪くなって印なし
    assert _by(ev.judge_shade(bad))["H1"]["ok"] is False
    flagged = good[:5] + [_r(100 + k, what="shade", tz=(0.2, 3.0), rot=(0.5, 0.5), amb=(False, True)) for k in range(30)]       # 印あり悪化 30 > 良くなった 5
    assert _by(ev.judge_shade(flagged))["H1"]["ok"] is False
    rotshare = [_r(i, what="shade", tz=(3.0, 0.2), rot=(0.5, 9.0), amb=(False, True)) for i in range(40)]                          # 回転が悪くなったのが全部で、印あり
    assert _by(ev.judge_shade(rotshare))["H1"]["ok"] is False
    few = _by(ev.judge_shade(good[:10]))
    assert few["H1"]["ok"] is None and few["H1"]["na"]
    assert _by(ev.judge_shade([]))["H1"]["ok"] is False and _by(ev.judge_shade([]))["H2"]["ok"] is False
    low = [dict(r) for r in good]
    for r in low[:10]:
        r["d2"] = 30.0                                                             # 印なしの c95 が 0.75 に下がる
    assert _by(ev.judge_shade(low))["H2"]["ok"] is False


def _occs(n_same=40, n_changed=40, **kw):
    return [_r(i, what="occs", changed=False, target=False) for i in range(n_same)] + \
        [_r(1000 + i, what="occs", tz=(3.0, 0.2), rot=(10.0, 0.5), **kw) for i in range(n_changed)]


def test_h3_exact_outside_the_target_and_not_worse_inside():
    it = _by(ev.judge_occs(_occs()))
    assert it["H3"]["ok"] is True and it["H3w"]["ok"] is True
    other = _occs() + [_r(2000, what="occs", target=False)]                        # 対象でない検出が変わった
    assert _by(ev.judge_occs(other))["H3"]["ok"] is False
    bad = _occs(n_changed=40)
    bad[-1] = _r(3000, what="occs", tz=(0.2, 3.0), rot=(0.5, 0.5))                 # 対象の検出が悪くなって印なし
    assert _by(ev.judge_occs(bad))["H3"]["ok"] is False
    few = _by(ev.judge_occs(_occs(n_changed=5)))                                   # 変わった対象の検出が 30 件未満: 判定なし。合格にしない
    assert few["H3"]["ok"] is None and few["H3"]["na"] and few["H3w"]["na"]
    none = _by(ev.judge_occs(_occs(n_changed=0)))
    assert none["H3"]["ok"] is None and none["H3"]["na"]
    assert _by(ev.judge_occs([]))["H3"]["ok"] is False                             # 場面が 0 件は不合格
    nostop = _by(ev.judge_occs(_occs(n_changed=5) + [_r(2000, what="occs", target=False)]))
    assert nostop["H3"]["ok"] is False                                              # 完全一致が崩れたら、件数が少なくても不合格


# ---- 向きと印
def _orient(n_new_wrong, n_main_wrong, what="single", n=50):
    rows = []
    for i in range(n):
        r = _r(i, what=what, rot=(0.5, 0.5), changed=False)
        r["rot"] = [30.0 if i < n_new_wrong else 0.5, 1.0]
        r["main"]["rot"] = [30.0 if i < n_main_wrong else 0.5, 1.0]
        rows.append(r)
    return rows


def test_orientation_total_must_not_exceed_main_and_shade_is_always_shown():
    ok = _by(ev.judge_orient({"single": _orient(2, 3), "shade": _orient(7, 4, "shade")}))
    assert ok["OR1"]["ok"] is True and ok["OR1"]["main"] == "7" and ok["OR1"]["new"] == "9" or ok["OR1"]["ok"] is False
    # 合計: main 3 + 4 = 7、新 2 + 7 = 9 は main より多いので不合格
    assert ok["OR1"]["ok"] is False
    assert ok["OR1s"]["main"] == "4" and ok["OR1s"]["new"] == "7" and ok["OR1s"]["ok"] is None     # 影だけの数は上限を決めない（報告）
    assert "shade:4→7" in ok["OR1"]["text"] and "single:3→2" in ok["OR1"]["text"]
    fine = _by(ev.judge_orient({"single": _orient(1, 3), "shade": _orient(7, 4, "shade")}))          # 合計 8 <= 7 ... 8 > 7 なので不合格
    assert fine["OR1"]["ok"] is False
    fine = _by(ev.judge_orient({"single": _orient(0, 3), "shade": _orient(7, 4, "shade")}))          # 合計 7 <= 7
    assert fine["OR1"]["ok"] is True and fine["OR1s"]["new"] == "7"


def test_orientation_flagged_ones_are_not_counted_and_empty_is_not_judged():
    rows = _orient(5, 5)
    for r in rows[:5]:
        r["amb"] = True                                                             # 新で印が付いた（main は印なしのまま）
    it = _by(ev.judge_orient({"single": rows}))
    assert it["OR1"]["main"] == "5" and it["OR1"]["new"] == "0" and it["OR1"]["ok"] is True
    assert it["OR2"]["ok"] is None and it["OR1s"]["na"]                              # 影の行がない: 判定なし
    empty = _by(ev.judge_orient({"single": []}))
    assert empty["OR1"]["ok"] is None and empty["OR1"]["na"] and empty["OR2"]["na"]
    assert _by(ev.judge_orient({}))["OR1"]["na"]


def test_orientation_right_but_unflagged_is_a_report():
    rows = _orient(0, 0)
    for r in rows[:10]:
        r["amb"] = True
    it = _by(ev.judge_orient({"single": rows}))
    assert it["OR2"]["main"] == "50" and it["OR2"]["new"] == "40" and it["OR2"]["ok"] is None


# ---- Tracker の段
def _fr(rot=0.5, alt=20.0, amb=False, z=0.5, meas=True, ok=True, dsig="a"):
    f = dict(dsig=dsig, nall=1, nwrong=0, dp=["p"], dks=[True])
    if ok:
        f.update(ok=True, rot=rot, alt=alt, amb=amb, z=[0.5, 0.5, 0.5, z, z, z], meas=meas, tz=0.1, tg=True)
    return f


def _trow(new, main):
    return dict(seed=1, i=0, what="trk", fr=new, main=dict(fr=main))


def test_tracker_stage_counts_swaps_events_and_outside_changes():
    swap = _fr(rot=30.0, alt=1.0)
    rows = [_trow([_fr(), _fr(), _fr(), _fr()], [_fr(), _fr(), swap, swap])]
    it = _by(ev.judge_trk(rows))
    assert it["TR1"]["main"] == "2" and it["TR1"]["new"] == "0" and it["TR1"]["ok"] is None            # 合否は付けない
    assert it["TR3"]["new"] == "0"
    worse = [_trow([_fr(), _fr(), swap, _fr(rot=30.0, alt=1.0, amb=True)], [_fr()] * 4)]
    it = _by(ev.judge_trk(worse))
    assert it["TR1"]["main"] == "0" and it["TR1"]["new"] == "1" and "新だけ 1" in it["TR1"]["text"]       # 印あり（amb）は数えない
    ev9 = [_trow([_fr(), _fr(), _fr(z=9.0), _fr()], [_fr()] * 4)]
    assert _by(ev.judge_trk(ev9))["TR2"]["new"] == "1" and "新だけ 1" in _by(ev.judge_trk(ev9))["TR2"]["text"]
    outside = _fr(dsig="b")
    outside["dp"], outside["dks"] = ["q"], [False]
    main_f = _fr()
    main_f["dks"] = [False]
    assert _by(ev.judge_trk([_trow([_fr(), _fr(), outside, _fr()], [_fr(), _fr(), main_f, _fr()])]))["TR3"]["new"] == "1"
    assert all(it[k]["ok"] is None for k in ("TR1", "TR2", "TR3"))


def test_tracker_stage_with_nothing_to_compare_is_not_judged():
    it = _by(ev.judge_trk([]))
    assert all(it[k]["na"] and it[k]["ok"] is None for k in ("TR1", "TR2", "TR3"))
    nothing = _trow([_fr(ok=False)] * 4, [_fr(ok=False)] * 4)
    assert _by(ev.judge_trk([nothing]))["TR1"]["na"]


def test_run_trk_same_module_has_no_difference():
    import saddletag as st
    row = ev.run_trk(777, 3, "trk", main=st)
    assert len(row["fr"]) == ev.TRK_FRAMES and row["fr"] == row["main"]["fr"]
    it = _by(ev.judge_trk([row]))
    assert it["TR3"]["new"] == "0" and it["TR1"]["main"] == it["TR1"]["new"] and it["TR2"]["main"] == it["TR2"]["new"]


# ---- 道具の使い方
def test_default_mode_still_judges_tgt_and_shade_the_old_way():
    rows = [_r(i) for i in range(10)]
    old = {it["id"] for it in ev.judge_what("tgt", rows)}
    assert "TG1" in old and "K1" not in old
    new = {it["id"] for it in ev.judge_what("tgt", rows, tf=True)}
    assert "K1" in new and "G2" in new and "TG1" not in new and "E0" in new
    assert {"H1", "H2"} <= {it["id"] for it in ev.judge_what("shade", rows, tf=True)}
    assert {"H3"} <= {it["id"] for it in ev.judge_what("occs", rows, tf=True)}
    assert {"TR1"} <= {it["id"] for it in ev.judge_what("trk", [_trow([_fr()] * 4, [_fr()] * 4)], tf=True)}


def test_target_fix_and_kind_changes_do_not_mix(tmp_path):
    import json
    f = tmp_path / "a.jsonl"
    f.write_text(json.dumps(_r(0)))
    (tmp_path / "a.jsonl.meta.json").write_text(json.dumps(dict(main_hash="a", new_hash="b", same=False, main_src="m", new_src="n", main_rev="")))
    a = type("A", (), dict(files=[str(f)], expect_same=False, tuning=True, diff_rev="", bend="", speed=[], write=False, kind_changes=True, target_fix=True))()
    with pytest.raises(SystemExit, match="同時に使えない"):
        ev.cmd_cmp(a)


def test_judge_diff_target_fix_allows_init_only_in_that_mode(monkeypatch):
    import subprocess
    run = lambda cmd, **k: type("R", (), dict(stdout="src/saddletag/_cov.py\nsrc/saddletag/__init__.py" if "--name-only" in cmd
                                              else ("x = 2\n" if cmd[-1].startswith("HEAD:") else "x = 1\n")))()      # __init__.py は中身が変わった
    monkeypatch.setattr(subprocess, "run", run)
    assert ev.judge_diff("rev", True)[0]["ok"]
    assert not ev.judge_diff("rev")[0]["ok"]
    assert ev.DIFF_OK == ("src/saddletag/_cov.py",)


def test_judge_speed_t2_is_judged_only_in_target_fix_mode():
    sp = lambda r: dict(poses_ms=0.4, pose_cov_ms=0.5, extra_ms=0.1, detect_ratio=r, tracker_ratio=1.0)
    assert _by(ev.judge_speed([sp(1.05)]))["T2"]["ok"] is None
    assert _by(ev.judge_speed([sp(1.05)], True))["T2"]["ok"] is False
    assert _by(ev.judge_speed([sp(1.0), sp(1.0), sp(1.05)], True))["T2"]["ok"] is True      # 中央値 1.0
    assert _by(ev.judge_speed([sp(1.0)], True))["T2"]["ok"] is True
    assert _by(ev.judge_speed([dict(poses_ms=0.4, pose_cov_ms=0.5, extra_ms=0.1)], True))["T2"]["ok"] is False      # 未測定は不合格


def test_na_items_are_counted_apart_from_reports():
    its = [ev._it("A", "t", "-", "-", None, na=True), ev._it("B", "t", "-", "-", None), ev._it("C", "t", "-", "-", True)]
    assert ev.na_ids(its) == ["A"] and ev.all_pass(its)
    assert "判定なし" in "\n".join(ev.render_items(its)).split("\n")[2]


def test_single_vs_main_checks_only_in_target_fix_mode():
    base = dict(det=1, amb=False, rot=[0.5, 20.0], meas=False, weak=False, bn=False, q=0.2, ch="c" * 16 + "False", ph="p", tp="t", dsig="d",
                dp=["p"], dks=[False], nall=1, nwrong=0, tg=False, tz=0.1, te=[0.1, 0.1, 0.1])
    rows = []
    for i in range(2400):
        d2m = 3.0 if i % 20 else 30.0
        d2n = 3.0 if i % 20 else 30.0
        if i % 40 == 1:
            d2n = 30.0                                                              # 新だけ c95 が 0.9475 → 0.925... main -0.025 より下がる
        r = dict(seed=1, i=i, what="single", px=ev.PX[i % 8], tilt=20.0, blur=0.6, noise=2.0, bg=ev.BG[i % 3], **base, d2=d2n, z=[0.5] * 6)
        r["main"] = dict(base, d2=d2m, z=[0.5] * 6)
        rows.append(r)
    assert _by(ev._judge_single(rows, "single"))["S1"]["ok"] is True                # 範囲 0.90〜0.99 の中なので main の形では通る
    assert _by(ev._judge_single(rows, "single", True))["S1"]["ok"] is False        # main -0.005 より下がった


def test_target_fix_mode_keeps_the_existing_single_items():
    """既存の項目（S9b・S13・XB1・M1 など）は --target-fix でも残り、緩めていない。"""
    rows = [_r(i, what="single", changed=False, target=False) for i in range(60)]
    ids = {it["id"] for it in ev.judge_what("single", rows, tf=True)}
    assert {"S1", "S9a", "S9b", "S13", "S14", "M1", "XB1", "E0", "D0", "E1", "G1", "G3", "K0"} <= ids
    s13 = _by(ev.judge_what("single", rows, tf=True))["S13"]
    assert s13["ok"] is False                                                    # 印が新しく付いた検出がない（N が 0 件）は main と同じく不合格
