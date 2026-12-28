"""#256: benchmarks/eval_pose_cov.py の --target-fix の判定（K・G・H・OR・Tracker の段）。
悪い変更が不合格になること、標本が空・少ないときに合格にならない（判定なし）ことを確かめる。CI にないパッケージは要らない（場面を作るもの以外）。
境目の値は、しきい値から離して作る（x86 と arm で浮動小数点が少し違っても同じ答えになるように）。"""
import importlib.util
import pathlib
import sys

import cv2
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
    m = dict(det=det, dsig="a", dp=["p"], dk=[[0, 0, "k", "fp"]], dks=[target], nall=1, nwrong=0, tg=target, tz=tz[0], rot=[rot[0], 20.0], amb=amb[0], z=zz(zm), meas=meas,
             d2=3.0, te=[0.1, 0.1, tz[0]], ph="p", ch="c" * 16 + "False", tp="t", bn=True)
    r = dict(seed=1, i=i, what=what, px=px, tilt=20.0, blur=1.5, noise=2.0, bg=30.0, det=det, dsig="b" if changed else "a", dp=["q" if changed else "p"], dk=[[0, 0, "k", "fq" if changed else "fp"]], tid=0,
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
def _orient(n_new_wrong, n_main_wrong, what="single", n=50, changed=False):
    rows = []
    for i in range(n):
        r = _r(i, what=what, rot=(0.5, 0.5), changed=changed)
        r["rot"] = [30.0 if i < n_new_wrong else 0.5, 1.0]
        r["main"]["rot"] = [30.0 if i < n_main_wrong else 0.5, 1.0]
        rows.append(r)
    return rows


def _or_rows(what, n, new_wrong=0, new_flag=0, changed=True):
    """向きは main・新とも正しい（rot 0.5）n 場面。先頭 new_wrong 場面は新だけ向きが違い、末尾 new_flag 場面は新だけ印がある。"""
    rows = _orient(new_wrong, 0, what, n, changed)
    for r in rows[n - new_flag:]:
        r["amb"] = True
    return rows


def test_orientation_total_must_not_exceed_main_and_shade_is_always_shown():
    ok = _by(ev.judge_orient({"single": _orient(2, 3), "shade": _orient(7, 4, "shade")}))
    assert ok["OR1"]["ok"] is False and ok["OR1"]["main"] == "7" and ok["OR1"]["new"] == "9"       # 合計 main 3 + 4、新 2 + 7
    assert "shade:4→7" in ok["OR1"]["text"] and "single:3→2" in ok["OR1"]["text"]
    assert _by(ev.judge_orient({"single": _orient(1, 3), "shade": _orient(7, 4, "shade")}))["OR1"]["ok"] is False        # 8 > 7
    fine = _by(ev.judge_orient({"single": _orient(0, 3), "shade": _orient(7, 4, "shade")}))          # 7 <= 7
    assert fine["OR1"]["ok"] is True
    assert fine["OR1s"]["na"] and "4→7" in fine["OR1s"]["text"]                                       # 影の全検出の数も出す。影の場面が 21000 でないので判定なし


def test_or1s_judges_only_changed_shade_detections_and_only_with_the_full_scene_count():
    n = ev.OR1S_SCENES
    base = _or_rows("shade", n, new_wrong=ev.OR1S_MAX)
    it = _by(ev.judge_orient({"shade": base}))["OR1s"]
    assert it["ok"] is True and it["new"] == str(ev.OR1S_MAX)
    it = _by(ev.judge_orient({"shade": _or_rows("shade", n, new_wrong=ev.OR1S_MAX + 1)}))["OR1s"]
    assert it["ok"] is False
    assert ev.OR1S_MAX == 18
    assert _by(ev.judge_orient({"shade": _or_rows("shade", n, new_wrong=18)}))["OR1s"]["ok"] is True          # 18 件（ちょうど）
    assert _by(ev.judge_orient({"shade": _or_rows("shade", n, new_wrong=19)}))["OR1s"]["ok"] is False         # 19 件
    short = _by(ev.judge_orient({"shade": _or_rows("shade", n - 1, new_wrong=0)}))["OR1s"]
    assert short["ok"] is None and short["na"]
    unchanged = _by(ev.judge_orient({"shade": _or_rows("shade", n, new_wrong=ev.OR1S_MAX + 5, changed=False)}))["OR1s"]
    assert unchanged["ok"] is True                                                                    # 変わっていない検出は OR1s に数えない（OR1 が見る）


def test_or2_and_or2b_borders():
    m = 200
    it = _by(ev.judge_orient({"tgt": _or_rows("tgt", m, new_flag=80)}))["OR2"]                       # 120 / 200 = 0.60 >= 0.55
    assert it["ok"] is True and it["main"] == "200" and it["new"].startswith("120")
    assert _by(ev.judge_orient({"tgt": _or_rows("tgt", m, new_flag=100)}))["OR2"]["ok"] is False      # 0.50 < 0.55
    few = _by(ev.judge_orient({"tgt": _or_rows("tgt", ev.OR2_MAIN_MIN - 1)}))["OR2"]
    assert few["ok"] is None and few["na"]                                                            # main が 100 件未満
    assert _by(ev.judge_orient({"shade": _or_rows("shade", m, new_flag=100)}))["OR2"]["ok"] is False  # 影の変わった検出も数える
    assert _by(ev.judge_orient({"single": _or_rows("single", 50)}))["OR2b"]["ok"] is True
    assert _by(ev.judge_orient({"single": _or_rows("single", 50, new_flag=1)}))["OR2b"]["ok"] is False
    assert _by(ev.judge_orient({"single": _or_rows("single", 50, changed=False)}))["OR2b"]["na"]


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


# ---- Tracker の段
def _fr(rot=0.5, alt=20.0, amb=False, z=0.5, meas=True, ok=True, dsig="a", th="h", tg=True, tz=0.1, nid=1, alone=None):
    f = dict(dsig=dsig, nall=1, nwrong=0, dp=["p"], dks=[True], nid=nid)
    if alone is not None:
        f["alone"] = alone            # 単体の detect（Tracker を通さない）がその ID を検出した数。消えたフレームだけにある
    if ok:
        f.update(ok=True, rot=rot, alt=alt, amb=amb, z=[0.5, 0.5, 0.5, z, z, z], meas=meas, tz=tz, tg=tg, th=th)
    return f


def _trow(new, main, i=0):
    return dict(seed=1, i=i, what="trk", fr=new, main=dict(fr=main))


def _tr(n, new_fn=None, main_fn=None):
    """n 場面。各場面の 3 枚目（比べる 1 枚目）に new_fn(k)・main_fn(k) のフレームを置き、4 枚目と最初の 2 枚は普通のフレーム。"""
    ident = lambda k: _fr()
    return [_trow([_fr(), _fr(), (new_fn or ident)(k), _fr()], [_fr(), _fr(), (main_fn or ident)(k), _fr()], i=k) for k in range(n)]


SWAP = dict(rot=30.0, alt=1.0)


def test_tr1_swaps_without_a_flag_must_drop_by_half():
    it = lambda new_swaps: _by(ev.judge_trk(_tr(12, lambda k: _fr(**SWAP) if k < new_swaps else _fr(), lambda k: _fr(**SWAP))))
    assert it(3)["TR1"]["ok"] is True and it(3)["TR1"]["main"] == "12" and it(3)["TR1"]["new"] == "3"      # 0.25 倍
    assert it(9)["TR1"]["ok"] is False                                                                   # 0.75 倍
    few = _by(ev.judge_trk(_tr(5, None, lambda k: _fr(**SWAP))))["TR1"]
    assert few["ok"] is None and few["na"]                                                               # main が 10 件未満
    flagged = _by(ev.judge_trk(_tr(12, lambda k: _fr(amb=True, **SWAP), lambda k: _fr(**SWAP))))["TR1"]
    assert flagged["ok"] is True and flagged["new"] == "0"                                               # 印ありは数えない


def test_tr1n_new_swaps_where_main_was_right_and_unflagged():
    sw = lambda k: _fr(**SWAP)
    assert _by(ev.judge_trk(_tr(4, sw)))["TR1n"]["ok"] is False
    assert _by(ev.judge_trk(_tr(3, sw)))["TR1n"]["ok"] is True
    fl = _by(ev.judge_trk(_tr(4, sw, lambda k: _fr(amb=True))))["TR1n"]
    assert fl["ok"] is True and "報告: 4" in fl["text"]                                                  # main で印ありだったものは報告だけ


def test_tr2_events_drop_and_few_new_only_events():
    ev9 = lambda k: _fr(z=9.0)
    mk = lambda n_main, n_new, n_only=0: _tr(80, lambda k: ev9(k) if k < n_new or k >= 80 - n_only else _fr(), lambda k: ev9(k) if k < n_main else _fr())
    assert _by(ev.judge_trk(mk(16, 2)))["TR2"]["ok"] is True                                              # 0.125 倍
    assert _by(ev.judge_trk(mk(16, 8)))["TR2"]["ok"] is False                                             # 0.5 倍
    assert _by(ev.judge_trk(mk(60, 0, 12)))["TR2"]["ok"] is True                                          # trk は新だけ 12 場面まで
    assert _by(ev.judge_trk(mk(60, 0, 13)))["TR2"]["ok"] is False                                         # 13 場面
    assert _by(ev.judge_trk(mk(20, 0, 3), stage="trks"))["TR2"]["ok"] is not False                        # trks は 3 場面のまま
    assert _by(ev.judge_trk(mk(20, 0, 4), stage="trks"))["TR2"]["ok"] is False
    few = _by(ev.judge_trk(mk(3, 0)))["TR2"]
    assert few["ok"] is None and few["na"]


def test_tr3_changed_share_is_only_reported_trk_worse_must_not_exceed_better_trks_worse_at_most_8():
    n = 600                                                                                              # 比べるフレーム 1200
    main_f = lambda k: _fr(tg=False, rot=9.0)
    assert _by(ev.judge_trk(_tr(n, None, main_f)))["TR3"]["ok"] is True
    many = lambda k: _fr(th="x", rot=9.0) if k < 12 else _fr()
    it = _by(ev.judge_trk(_tr(n, many, main_f)))["TR3"]
    assert it["ok"] is True and "変わった 12 / 600" in it["new"]                                         # 12 / 600 = 2% でも、悪化がなければ合格（割合は報告だけ）
    mk = lambda nworse, nbetter: _tr(n, lambda k: _fr(th="x", rot=15.5 if k < nworse else 2.0 if k < nworse + nbetter else 9.0), lambda k: _fr(tg=False, rot=9.0))
    assert _by(ev.judge_trk(mk(3, 3)))["TR3"]["ok"] is True                                              # trk: 悪化 3 <= 改善 3（ちょうど）
    assert _by(ev.judge_trk(mk(4, 3)))["TR3"]["ok"] is False                                             # 悪化 4 > 改善 3
    assert _by(ev.judge_trk(mk(0, 0)))["TR3"]["ok"] is True                                              # 変わったものがなければ 0 <= 0
    assert _by(ev.judge_trk(mk(9, 20)))["TR3"]["ok"] is True                                             # 改善が多ければ悪化 9 でも可（trk）
    edge = lambda d: _tr(n, lambda k: _fr(th="x", rot=9.0 + d), main_f)
    assert _by(ev.judge_trk(edge(5.0)))["TR3"]["new"].startswith("変わった 600 / 600、悪化 0")             # ちょうど 5 度は悪化でない
    assert _by(ev.judge_trk(edge(5.5)))["TR3"]["new"].startswith("変わった 600 / 600、悪化 600")           # 5 度超は悪化
    assert _by(ev.judge_trk(mk(8, 0), stage="trks"))["TR3"]["ok"] is True                                # trks: 悪化 8 以下（改善 0 でも可）
    assert _by(ev.judge_trk(mk(9, 20), stage="trks"))["TR3"]["ok"] is False                              # 悪化 9 は改善があっても不合格
    tz = _by(ev.judge_trk(_tr(n, lambda k: _fr(th="x", tz=1.5) if k == 0 else _fr(), lambda k: _fr(tg=False, tz=0.1)), stage="trks"))["TR3"]
    assert "悪化 1・" in tz["new"]                                                                       # 奥行きが 1 ポイント超悪いのも悪化
    noflag = _by(ev.judge_trk(mk(2, 0)))["TR3"]
    assert "悪化で印なし 2" in noflag["new"]


def test_tr3u_unflagged_worse_total_of_trk_and_trks_at_most_6():
    n = 20
    main_f = lambda k: _fr(tg=False, rot=9.0)
    rows = lambda w, m, amb=False: [dict(r, what=w) for r in _tr(n, lambda k: _fr(th="x", rot=15.5, amb=amb) if k < m else _fr(), main_f)]
    judge = lambda a, b, amb=False: ev.judge_tr3u({"trk": rows("trk", a, amb), "trks": rows("trks", b, amb)})[0]
    assert judge(3, 3)["ok"] is True and judge(3, 3)["new"] == "6"                                       # ちょうど 6
    assert judge(4, 3)["ok"] is False and judge(0, 7)["ok"] is False and judge(7, 0)["ok"] is False      # 7
    assert judge(20, 20, amb=True)["ok"] is True                                                         # 印ありは数えない
    assert judge(1, 0)["ok"] is True
    one_side = ev.judge_tr3u({"trk": rows("trk", 1)})[0]
    assert one_side["ok"] is None and one_side["na"]                                                     # trks の行がない: 判定なし
    assert ev.judge_tr3u({})[0]["na"]
    def gone(m):      # 先頭の m 場面は、比べる 2 フレームがどちらも新だけ消失（比べるフレームから外れる）
        return [dict(r, what="trks") for r in (_trow([_fr(), _fr(), _fr(nid=0), _fr(nid=0)] if k < m else [_fr()] * 4, [_fr()] * 4, i=k) for k in range(20))]
    ok_rows = rows("trk", 1)
    for m, na in ((0, False), (10, False), (12, True), (20, True)):       # 比べるフレーム 40 → 20 は期待の 0.5 倍ちょうど、16 と 0 は切る
        it = ev.judge_tr3u({"trk": ok_rows, "trks": gone(m)})[0]
        assert bool(it["na"]) is na and (it["ok"] is None) is na, (m, it)
    assert "trks" in ev.judge_tr3u({"trk": ok_rows, "trks": gone(20)})[0]["text"]
    assert ev.judge_tr3u({"trk": gone(20), "trks": ok_rows})[0]["na"]
    assert "trk 4（" in judge(4, 3)["text"] and "trks 3（" in judge(4, 3)["text"]                        # 内訳に場面の名前


def test_trks_tr1_tr2_are_measured_on_scenes_with_a_changed_detection_only():
    def rows(n_changed, n_same, main_swaps, new_swaps, stage_what="trks"):
        """検出が変わった場面（3 枚目の dsig が違う）n_changed と、変わらない場面 n_same（取り違えが main と新で同じだけある）。"""
        out = []
        for k in range(n_changed):
            r = _trow([_fr(), _fr(), _fr(dsig="b", **SWAP) if k < new_swaps else _fr(dsig="b"), _fr()], [_fr(), _fr(), _fr(**SWAP) if k < main_swaps else _fr(), _fr()], i=k)
            r["what"] = stage_what
            out.append(r)
        for k in range(n_same):
            r = _trow([_fr(), _fr(), _fr(**SWAP), _fr()], [_fr(), _fr(), _fr(**SWAP), _fr()], i=1000 + k)
            r["what"] = stage_what
            out.append(r)
        return out
    it = _by(ev.judge_trk(rows(12, 100, 12, 6), stage="trks"))["TR1"]
    assert it["ok"] is True and it["main"] == "12" and it["new"] == "6"                                  # 変わった場面だけ: 12 → 6（0.5 倍、ちょうど）
    assert _by(ev.judge_trk(rows(12, 100, 12, 7), stage="trks"))["TR1"]["ok"] is False                   # 7 / 12 > 0.5
    assert _by(ev.judge_trk(rows(12, 100, 12, 7)))["TR1"]["ok"] is False                                # trk は全フレームで数える: 112 → 107（変わらない場面も入る）
    few = _by(ev.judge_trk(rows(9, 100, 9, 9), stage="trks"))["TR1"]
    assert few["ok"] is True and not few["na"]                                                           # main が 10 件未満: 新が main 以下
    assert _by(ev.judge_trk(rows(9, 100, 8, 9), stage="trks"))["TR1"]["ok"] is False                     # 新が main を超える
    assert _by(ev.judge_trk(rows(0, 100, 0, 0), stage="trks"))["TR1"]["na"]                            # 変わった場面が 0: 判定なし
    early = [dict(_trow([_fr(dsig="b"), _fr(), _fr(**SWAP), _fr()], [_fr(), _fr(), _fr(**SWAP), _fr()], i=k), what="trks") for k in range(12)]
    it = _by(ev.judge_trk(early, stage="trks"))["TR1"]
    assert it["main"] == "12" and "検出が変わった 12 場面" in it["text"]                                 # 変わったのが履歴の前（1 枚目）のフレームだけでも、その場面は変わった場面
    ev9 = lambda: _fr(z=9.0)
    def tr2(main_ev, new_ev):
        out = []
        for k in range(30):
            out.append(dict(_trow([_fr(), _fr(), _fr(dsig="b", z=9.0) if k < new_ev else _fr(dsig="b"), _fr()], [_fr(), _fr(), ev9() if k < main_ev else _fr(), _fr()], i=k), what="trks"))
        for k in range(100):
            out.append(dict(_trow([_fr(), _fr(), ev9(), _fr()], [_fr(), _fr(), ev9(), _fr()], i=1000 + k), what="trks"))
        return out
    assert _by(ev.judge_trk(tr2(8, 2), stage="trks"))["TR2"]["ok"] is True                              # 8 → 2（0.25 倍、ちょうど）
    assert _by(ev.judge_trk(tr2(8, 3), stage="trks"))["TR2"]["ok"] is False                             # 3 / 8 > 0.25
    assert _by(ev.judge_trk(tr2(7, 7), stage="trks"))["TR2"]["ok"] is True                              # main が 8 件未満: 新が main 以下（7 <= 7）
    assert _by(ev.judge_trk(tr2(7, 8), stage="trks"))["TR2"]["ok"] is False


def test_tr4_scenes_with_a_changed_detection_keep_enough_right_unflagged_frames():
    def rows(n, good_scenes):
        """n 場面すべてで detect が変わり（3 枚目）、新は good_scenes 場面だけ向きが正しく印なし（3・4 枚目とも）。"""
        out = []
        for k in range(n):
            amb = k >= good_scenes
            out.append(_trow([_fr(), _fr(), _fr(dsig="b", amb=amb), _fr(amb=amb)], [_fr()] * 4, i=k))
        return out
    assert _by(ev.judge_trk(rows(12, 9)))["TR4"]["ok"] is True                                           # 18 / 24 = 0.75
    assert _by(ev.judge_trk(rows(12, 3)))["TR4"]["ok"] is False                                          # 6 / 24 = 0.25
    few = _by(ev.judge_trk(rows(4, 4)))["TR4"]
    assert few["ok"] is None and few["na"]                                                               # main が 10 件未満
    only_changed_scenes = rows(12, 3) + [_trow([_fr()] * 4, [_fr()] * 4, i=100 + k) for k in range(40)]
    assert _by(ev.judge_trk(only_changed_scenes))["TR4"]["ok"] is False                                  # 変わった検出のない場面は数えない（薄まらない）


def test_tr1n_and_tr2_count_scenes_across_seeds_separately():
    """乱数 777 と 778 の同じ i は別の場面（鍵が i だけだと 4 場面が 2 場面に数えられ、上限 3 を通ってしまった）。"""
    def two_seeds(new_fn, main_fn, n_seeds=2, per_seed=2):
        out = []
        for sd in (777, 778)[:n_seeds]:
            for i in range(per_seed):
                r = _trow([_fr(), _fr(), new_fn(), _fr()], [_fr(), _fr(), main_fn(), _fr()], i=i)
                r["seed"] = sd
                out.append(r)
        return out
    it = _by(ev.judge_trk(two_seeds(lambda: _fr(**SWAP), _fr)))
    assert it["TR1n"]["new"] == "4" and it["TR1n"]["ok"] is False                                        # 4 場面 > 3
    it = _by(ev.judge_trk(two_seeds(lambda: _fr(z=9.0), lambda: _fr(amb=True))))
    assert "新だけの事象の場面が 12 以下（4）" in it["TR2"]["text"]                                     # trk は 12 まで。4 場面は通る
    it = _by(ev.judge_trk(two_seeds(lambda: _fr(z=9.0), lambda: _fr(amb=True)), stage="trks"))
    assert "新だけの事象の場面が 3 以下（4）" in it["TR2"]["text"] and it["TR2"]["ok"] is False
    it = _by(ev.judge_trk(two_seeds(lambda: _fr(**SWAP), lambda: _fr(amb=True))))
    assert "報告: 4" in it["TR1n"]["text"]
    assert ev._scene_key(dict(what="trk", seed=1, i=5, tid=2)) != ev._scene_key(dict(what="trk", seed=2, i=5, tid=2))


def test_trn_counts_every_excluded_frame_by_kind_and_new_only_losses_fail():
    def trn(new_fn, main_fn, n=10, **kw):
        return _by(ev.judge_trk(_tr(n, new_fn, main_fn), **kw))["TRn"]
    ok = trn(lambda k: _fr(), lambda k: _fr())
    assert ok["ok"] is True
    lost = trn(lambda k: _fr(nid=0, alone=0), lambda k: _fr(alone=1))       # 新だけ消失（単体の detect 由来）: 1 件でも不合格
    assert lost["ok"] is False and "新だけ消失 10" in lost["text"] and "新だけ 10" in lost["new"]
    one = ev.judge_trk(_tr(10, lambda k: _fr(nid=0, alone=0) if k == 0 else _fr(), lambda k: _fr(alone=1)))
    assert _by(one)["TRn"]["ok"] is False and "新だけ消失 1" in _by(one)["TRn"]["text"]
    dup = trn(lambda k: _fr(nid=2), lambda k: _fr())
    assert dup["ok"] is False and "新だけ 10" in dup["new"] and "新だけ 10・main だけ 0" in dup["text"]
    both = trn(lambda k: _fr(nid=0), lambda k: _fr(nid=0))
    assert both["ok"] is True and "両方消失 10" in both["text"]                            # 両方で消えたフレームは期待に入れない
    mainonly = trn(lambda k: _fr(), lambda k: _fr(nid=0))
    assert mainonly["ok"] is True and "main だけ消失 10" in mainonly["text"] and "main だけ消失 10" in mainonly["main"] or "消失 10" in mainonly["main"]
    allmain = _by(ev.judge_trk([_trow([_fr()] * 4, [_fr(), _fr(), _fr(nid=0), _fr(nid=0)]) for _ in range(10)]))
    assert all(allmain[k]["na"] and allmain[k]["ok"] is None for k in ("TR1", "TR1n", "TR2", "TR3", "TR4", "TRn"))   # 比べるフレームが 0 / 20: 判定なし
    few = _by(ev.judge_trk([_trow([_fr(ok=False)] * 4, [_fr()] * 4) if k < 6 else _trow([_fr()] * 4, [_fr()] * 4) for k in range(10)]))
    assert few["TRn"]["ok"] is False and "結果なし 新 12" in few["TRn"]["text"]
    assert all(few[k]["na"] for k in ("TR1", "TR2", "TR4"))                                  # 比べるのが 8 / 20 = 40%: 判定なし
    it = _by(ev.judge_trk([]))
    assert all(it[k]["na"] and it[k]["ok"] is None for k in ("TR1", "TR1n", "TR2", "TR3", "TR4", "TRn"))
    nothing = _trow([_fr(ok=False)] * 4, [_fr(ok=False)] * 4)
    assert _by(ev.judge_trk([nothing]))["TR1"]["na"]
    rep = _by(ev.judge_trk(_tr(10, lambda k: _fr(nid=0), lambda k: _fr()), judged=False))["TRn"]
    assert rep["ok"] is None and not rep["na"]                                              # 動きつきの消失は報告だけ


def test_moving_scenes_are_only_reported():
    bad = _tr(12, lambda k: _fr(**SWAP), lambda k: _fr(**SWAP) if k < 6 else _fr())
    it = ev.judge_trk(bad, "Tracker・動き", judged=False)
    assert all(x["ok"] is None and not x["na"] for x in it)
    assert _by(ev.judge_trk(bad))["TR1n"]["ok"] is False                                                 # 静止の場面なら不合格になる形


def test_run_trk_same_module_has_no_difference():
    import saddletag as st
    row = ev.run_trk(777, 3, "trk", main=st)
    assert len(row["fr"]) == ev.TRK_FRAMES and row["fr"] == row["main"]["fr"]
    it = _by(ev.judge_trk([row]))
    assert it["TR3"]["new"].startswith("変わった 0 /") and it["TR1"]["main"] == it["TR1"]["new"] and it["TR2"]["main"] == it["TR2"]["new"]


def test_moved_scene_follows_motion_per_frame_and_keeps_frame_zero_and_static_scenes():
    s0, s1, s3 = (ev.single_scene(777, 5, "tgt", f, 1) for f in (0, 1, 3))
    st_ = [ev.single_scene(777, 5, "tgt", f) for f in (0, 1, 3)]
    assert np.array_equal(s0[0], st_[0][0]) and np.array_equal(s0[2], st_[0][2]) and np.array_equal(s0[3], st_[0][3])      # 0 フレーム目は静止と同じ
    assert np.array_equal(s1[0], ev.single_scene(777, 5, "tgt", 1, 1)[0])                                              # 同じ引数なら同じ画像
    assert not np.array_equal(st_[1][0], s1[0]) and np.array_equal(st_[1][2], st_[0][2])                              # 静止の場面は姿勢が動かない
    m = ev.MOTION
    uv = lambda t: (ev.K @ t)[:2] / (ev.K @ t)[2]
    assert abs(np.linalg.norm(uv(s3[3]) - uv(s0[3])) - 3 * m["px"]) < 1e-6                                              # 平行移動は 1 フレーム px 画素
    assert abs(s3[3][2] / s0[3][2] - 1) <= 3 * m["scale"] + 1e-9 and abs(abs(s3[3][2] / s0[3][2] - 1) - 3 * m["scale"]) < 1e-9
    ang = lambda R: np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0]))
    d = np.degrees(np.arccos(np.clip((np.trace(s0[2].T @ s3[2]) - 1) / 2, -1, 1)))
    assert 0 < d <= 3 * (m["roll"] + m["tilt"]) + 1e-6 and ang(s0[2]) >= 0                                             # 回転は roll と tilt の合計以内
    for f in (1, 2, 3):                                                                                                # 動いても、毎フレームの真値は画像の外に出ない
        _, _, Rf, tf, _ = ev.single_scene(777, 5, "tgt", f, 1)
        assert 0 < uv(tf)[0] < ev.L.W and 0 < uv(tf)[1] < ev.L.H and tf[2] > 0


# ---- 道具の使い方
def test_default_mode_still_judges_tgt_and_shade_the_old_way():
    rows = [_r(i) for i in range(10)]
    old = {it["id"] for it in ev.judge_what("tgt", rows)}
    assert "TG1" in old and "K1" not in old
    new = {it["id"] for it in ev.judge_what("tgt", rows, tf=True)}
    assert "K1" in new and "G2" in new and "TG1" not in new and "E0" in new
    assert {"H1", "H2"} <= {it["id"] for it in ev.judge_what("shade", rows, tf=True)}
    assert {"H3"} <= {it["id"] for it in ev.judge_what("occs", rows, tf=True)}
    assert {"TR1", "TR4", "TRn"} <= {it["id"] for it in ev.judge_what("trk", [_trow([_fr()] * 4, [_fr()] * 4)], tf=True)}
    mv = ev.judge_what("trkm", [_trow([_fr()] * 4, [_fr()] * 4)], tf=True)
    assert mv and all(it["ok"] is None for it in mv)


def test_target_fix_and_kind_changes_do_not_mix(tmp_path):
    a = _cmp_args(tmp_path, [_r(0)], kind_changes=True)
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
    assert s13["ok"] is None and not s13["na"]                                   # tf では報告（N が 30 件未満）。判定なしにも不合格にもしない


# ---- レビューの直し（H1・E4・H3・HM0・D0・G1・S13・判定なしの扱い）
def _shade_good(n=40):
    return [_r(i, what="shade", tz=(3.0, 0.2), rot=(10.0, 0.5), target=False) for i in range(n)]


def test_h1_unflagged_worsening_fails_even_below_the_changed_count():
    rows = _shade_good(26) + [_r(100 + k, what="shade", tz=(0.2, 0.2), rot=(0.5, 9.0)) for k in range(3)]         # 変わった検出 29 件、印なしの悪化 3
    h1 = _by(ev.judge_shade(rows))["H1"]
    assert h1["ok"] is False and not h1["na"]
    rows = _shade_good(26) + [_r(100 + k, what="shade", tz=(0.2, 3.0), rot=(0.5, 0.5)) for k in range(3)]         # 奥行きの悪化で印なし
    assert _by(ev.judge_shade(rows))["H1"]["ok"] is False
    rows = _shade_good(7) + [_r(100 + k, what="shade", tz=(0.2, 3.0), rot=(0.5, 0.5), amb=(False, True)) for k in range(3)]      # 印あり悪化 3 > 良 7 ではないが
    assert _by(ev.judge_shade(rows))["H1"]["ok"] is None                                                            # 悪化が良くなった数以下で 30 件未満: 判定なし
    only_dep = [_r(k, what="shade", tz=(0.2, 3.0), rot=(0.5, 0.5), amb=(False, True)) for k in range(3)]
    for r in only_dep:
        r["main"]["rot"] = [1.0, 20.0]
    assert _by(ev.judge_shade(only_dep))["H1"]["ok"] is False                                                       # 奥行きの悪 3 > 良 0（件数によらず）


def test_h1_with_nothing_wrong_and_few_changes_is_not_judged():
    it = _by(ev.judge_shade(_shade_good(10)))["H1"]
    assert it["ok"] is None and it["na"]


def test_e4_same_reading_must_give_identical_pose_cov_and_flags():
    rows = [_r(i, changed=False, target=False) for i in range(30)]
    it = _by(ev._exact_items(rows, what="single", gate=True))
    assert it["E4"]["ok"] is True and it["HM0"]["ok"] is True
    for k, tgt in ((3, False), (4, True)):                                                       # 対象かどうかによらない
        bad = [_r(i, changed=False, target=tgt) for i in range(30)]
        bad[k]["ch"] = "x" * 16 + "True"                                                          # 読みは同じで cov と印だけ変わった
        assert _by(ev._exact_items(bad, what="single", gate=True))["E4"]["ok"] is False
        bad = [_r(i, changed=False, target=tgt) for i in range(30)]
        bad[k]["ph"] = "other"
        assert _by(ev._exact_items(bad, what="single", gate=True))["E4"]["ok"] is False
    assert _by(ev._exact_items([_r(i, changed=True) for i in range(30)], what="single", gate=True))["E4"]["ok"] is False      # 読みが同じ検出が 0 件は不合格


def test_e4_for_layout_compares_the_reads_of_every_tag_in_the_layout():
    rows = []
    for i in range(30):
        r = _r(i, what="layout", changed=False, target=False)
        r["vis"], r["one"], r["main"]["one"] = [0], [1], [1]
        rows.append(r)
    assert _by(ev._exact_items(rows, what="layout", gate=True))["E4"]["ok"] is True
    rows[2]["one"] = [2]
    assert _by(ev._exact_items(rows, what="layout", gate=True))["E4"]["ok"] is False


def test_hm0_hamming_increase_in_a_changed_reading_fails():
    rows = [_r(i, changed=True) for i in range(30)]
    assert _by(ev._exact_items(rows, what="tgt", gate=True))["HM0"]["ok"] is True
    rows[0]["dk"] = [[0, 2, "k", "fq"]]                                                          # 同じ ID で四隅か H が変わり、hamming が 0 → 2
    it = _by(ev._exact_items(rows, what="tgt", gate=True))["HM0"]
    assert it["ok"] is False and it["new"] == "1"
    rows[0]["main"]["dk"] = [[0, 3, "k", "fp"]]                                                  # hamming が減るなら通る
    assert _by(ev._exact_items(rows, what="tgt", gate=True))["HM0"]["ok"] is True


def test_d0_fails_when_an_id_changes_into_another_id():
    rows = [_r(i, what="layout", changed=False, target=False) for i in range(30)]
    assert _by(ev._exact_items(rows, what="layout", gate=True))["D0"]["ok"] is True
    rows[5]["dk"] = [[7, 0, "k", "fp"]]                                                          # 数は同じで ID だけ変わった
    assert _by(ev._exact_items(rows, what="layout", gate=True))["D0"]["ok"] is False


def test_h3_target_detection_with_the_same_reading_must_be_identical():
    rows = _occs()
    rows[0] = _r(0, what="occs", changed=False, target=True)
    assert _by(ev.judge_occs(rows))["H3"]["ok"] is not False
    rows[0]["ch"] = "x" * 16 + "True"                                                          # 読みが同じ対象の検出の cov と印が変わった
    h3 = _by(ev.judge_occs(rows))["H3"]
    assert h3["ok"] is False and "E4" in h3["new"]


def test_h3_unflagged_worsening_fails_and_a_shortage_alone_is_a_soft_na():
    bad = _occs(n_changed=5)
    bad[-1] = _r(3000, what="occs", tz=(0.2, 3.0), rot=(0.5, 0.5))                              # 5 件しかなくても、印なしの悪化は不合格
    it = _by(ev.judge_occs(bad))
    assert it["H3w"]["ok"] is False and it["H3"]["ok"] is False
    few = _by(ev.judge_occs(_occs(n_changed=5)))
    assert few["H3"]["na"] and few["H3"]["soft"] and few["H3w"]["soft"]


def test_g1_fails_on_new_only_events_even_when_main_has_few():
    g1 = lambda rows: _by(ev._events(rows, "1 枚", "single"))["G1"]
    assert g1(_events(3, 1, only=1))["ok"] is False                                              # main 3 件（< 4）、新だけの事象 1 件
    assert g1(_events(0, 1, only=1))["ok"] is False
    assert g1(_events(3, 0))["na"] and not g1(_events(3, 0))["soft"] if "soft" in g1(_events(3, 0)) else True


def _single_rows(n_flagged, n=2400):
    base = dict(det=1, amb=False, rot=[0.5, 20.0], meas=False, weak=False, bn=False, q=0.2, ch="c" * 16 + "False", ph="p", tp="t", dsig="d",
                dp=["p"], dks=[False], nall=1, nwrong=0, tg=False, tz=0.1, te=[0.1, 0.1, 0.1], d2=3.0, z=[0.5] * 6)
    rows = []
    for i in range(n):
        r = dict(seed=1, i=i, what="single", px=25.0, tilt=20.0, blur=0.6, noise=2.0, bg=ev.BG[i % 3], **dict(base, amb=i < n_flagged))
        r["main"] = dict(base)
        rows.append(r)
    return rows


def test_s13_is_a_report_with_a_limit_in_target_fix_mode_only():
    n = ev.S13_MAX
    low = _by(ev._judge_single(_single_rows(n - 1), "single", True))["S13"]
    assert low["ok"] is None and not low["na"]
    high = _by(ev._judge_single(_single_rows(n), "single", True))["S13"]
    assert high["ok"] is None and high["na"] and not high["soft"]                                  # N が上限以上: 判定なし（マージを止める）
    assert n == 30
    old = _by(ev._judge_single(_single_rows(n), "single"))["S13"]                                  # 既定の判定は main のまま（不合格か合格かを返す）
    assert old["ok"] is not None


def test_soft_na_does_not_stop_the_merge_but_hard_na_does():
    its = [ev._it("A", "t", "-", "-", None, na=True), ev._it("B", "t", "-", "-", None, na=True, soft=True), ev._it("C", "t", "-", "-", True)]
    assert ev.na_ids(its, False) == ["A"] and ev.na_ids(its, True) == ["B"] and ev.na_ids(its) == ["A", "B"]


def _meta(**kw):
    return dict(dict(main_hash="h", new_hash="h", same=False, main_src="m", new_src="n", main_rev="", what="shade", seed=1, offset=0, n=40, part="",
                     tool_hash=ev._tool_hash()), **kw)


def _cmp_args(tmp_path, rows, meta=None, name="a.jsonl", **kw):
    import json
    f = tmp_path / name
    f.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (tmp_path / (name + ".meta.json")).write_text(json.dumps(meta or _meta(n=len(rows))))
    return type("A", (), dict(dict(files=[str(f)], expect_same=False, tuning=True, diff_rev="", bend="", speed=[], write=False, kind_changes=False,
                                   target_fix=True, partial=True), **kw))()


@pytest.fixture
def fake_trees(monkeypatch):
    """meta の src の今の指紋が、いつも meta の指紋 h と同じ、という状態にする。"""
    monkeypatch.setattr(ev, "_tree_files", lambda src: {})
    monkeypatch.setattr(ev, "_hash_files", lambda files: "h")


def test_cmp_target_fix_shows_unmeasured_t2_e7_and_never_says_all_passed(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(ev, "_check_inputs", lambda a, tf: None)
    rows = [_r(i, what="shade", changed=False, target=False) for i in range(40)]
    rc = ev.cmd_cmp(_cmp_args(tmp_path, rows))
    out = capsys.readouterr().out
    assert rc == 1 and "未測定" in out and "全部合格" not in out
    assert any(line.startswith("| E7 ") and "判定なし" in line for line in out.splitlines())
    assert any(line.startswith("| T2 ") and "判定なし" in line for line in out.splitlines())


# ---- 古い結果・足りない job を読まない（再レビュー）
def _chk(tmp_path, **kw):
    ev._check_inputs(_cmp_args(tmp_path, [_r(i, what="shade") for i in range(40)], **kw), True)


def test_check_inputs_passes_for_a_complete_matching_set(tmp_path, fake_trees):
    _chk(tmp_path)


def test_check_inputs_stops_when_the_tool_differs(tmp_path, fake_trees):
    old = _meta(n=40)
    old["tool_hash"] = "old"
    with pytest.raises(SystemExit, match="道具の指紋"):
        _chk(tmp_path, meta=old)
    del old["tool_hash"]                                                              # 道具の指紋のない古い記録も同じ
    with pytest.raises(SystemExit, match="道具の指紋"):
        _chk(tmp_path, meta=old)


def test_check_inputs_stops_when_src_changed_after_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "_tree_files", lambda src: {})
    monkeypatch.setattr(ev, "_hash_files", lambda files: "changed")
    with pytest.raises(SystemExit, match="src が変わった"):
        _chk(tmp_path)


def test_check_inputs_stops_for_missing_parts_short_files_and_missing_kinds(tmp_path, fake_trees):
    with pytest.raises(SystemExit, match="行数"):
        ev._check_inputs(_cmp_args(tmp_path, [_r(i, what="shade") for i in range(10)], meta=_meta(n=40)), True)       # 途中で落ちた回
    with pytest.raises(SystemExit, match="部分がそろっていない"):
        ev._check_inputs(_cmp_args(tmp_path, [_r(i, what="shade") for i in range(20)], meta=_meta(n=40, part="1/2")), True)        # 0/2 がない
    with pytest.raises(SystemExit, match="予定の job が足りない"):
        ev._check_inputs(_cmp_args(tmp_path, [_r(i, what="shade") for i in range(40)], partial=False), True)
    full = _cmp_args(tmp_path, [_r(i, what="shade") for i in range(40)], partial=True)
    full.partial = False
    full.bend = "x"
    with pytest.raises(SystemExit, match="予定の job が足りない"):
        ev._check_inputs(full, True)                                                    # 種類が 1 つしかない


def test_check_inputs_stops_without_bend_when_all_kinds_are_present(tmp_path, fake_trees, monkeypatch):
    import json
    files = []
    for w in [w for w in ev.TF_WHATS if w != "calib"]:        # calib は報告だけで、そろえなくてよい
        f = tmp_path / f"{w}.jsonl"
        f.write_text(json.dumps(_r(0)) + "\n")
        (tmp_path / f"{w}.jsonl.meta.json").write_text(json.dumps(_meta(what=w, n=1)))
        files.append(str(f))
    a = type("A", (), dict(files=files, tuning=True, bend="", partial=False))()
    with pytest.raises(SystemExit, match="bend"):
        ev._check_inputs(a, True)
    a.bend = "x"
    ev._check_inputs(a, True)


def test_speed_json_must_come_from_the_same_src_and_tool(tmp_path):
    import json
    meta = _meta()
    a = type("A", (), dict(tuning=True))()
    good = dict(extra_ms=0.1, main_hash="h", new_hash="h", tool_hash=ev._tool_hash())
    f = tmp_path / "s.json"
    f.write_text(json.dumps(good))
    ev._check_speed(a, meta, [str(f)])
    for k, v in (("new_hash", "x"), ("main_hash", "x"), ("tool_hash", "x")):
        f.write_text(json.dumps(dict(good, **{k: v})))
        with pytest.raises(SystemExit, match="speed"):
            ev._check_speed(a, meta, [str(f)])
    f.write_text(json.dumps(dict(extra_ms=0.1)))                                        # 指紋のない古い形
    with pytest.raises(SystemExit, match="speed"):
        ev._check_speed(a, meta, [str(f)])


def test_part_done_needs_meta_and_the_same_src_and_tool(tmp_path):
    import json
    out = tmp_path / "p.jsonl"
    out.write_text("{}\n{}\n")
    assert ev._part_done(out, 2, ("h", "h")) is False                                    # meta がない = そろっていない
    mp = tmp_path / "p.jsonl.meta.json"
    mp.write_text(json.dumps(dict(main_hash="h", new_hash="h", tool_hash=ev._tool_hash())))
    assert ev._part_done(out, 2, ("h", "h")) is True and ev._part_done(out, 3, ("h", "h")) is False
    with pytest.raises(SystemExit, match="src の指紋"):
        ev._part_done(out, 2, ("h", "other"))
    mp.write_text(json.dumps(dict(main_hash="h", new_hash="h", tool_hash="old")))
    with pytest.raises(SystemExit, match="道具の指紋"):
        ev._part_done(out, 2, ("h", "h"))


def test_run_leaves_no_old_output_when_it_crashes(tmp_path, monkeypatch):
    out = tmp_path / "x.jsonl"
    out.write_text("old\n")
    (tmp_path / "x.jsonl.meta.json").write_text("{}")
    monkeypatch.setattr(ev, "run_single", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    monkeypatch.setattr(ev, "_setup_compare", lambda a: setattr(a, "_meta", {"x": 1}) or object())
    a = type("A", (), dict(main_src="m", part="", offset=0, n=2, out=str(out), what="single", seed=777, per=1))()
    with pytest.raises(RuntimeError):
        ev.cmd_run(a)
    assert not out.exists() and not (tmp_path / "x.jsonl.meta.json").exists()          # 古い jsonl・meta は残らない
    monkeypatch.setattr(ev, "run_single", lambda *a, **k: {"seed": 777, "i": 0})
    ev.cmd_run(a)
    assert out.exists() and (tmp_path / "x.jsonl.meta.json").exists() and not (tmp_path / "x.jsonl.part").exists()


def test_f1_diff_refuses_stale_or_mixed_results(tmp_path):
    import json
    sys.path.insert(0, str(_B))
    import eval_fp_same as fp
    sys.path.remove(str(_B))
    def mk(name, h):
        (tmp_path / name).write_text(json.dumps(dict(src="s", src_hash=h, tool_hash="t", rows=[["a", []]])))
        return str(tmp_path / name)
    args = lambda a, b, mh="", nh="": type("A", (), dict(a=a, b=b, main_hash=mh, new_hash=nh))()
    with pytest.raises(SystemExit) as e:
        fp.cmd_diff(args(mk("a.json", "m"), mk("b.json", "n"), "m", "x"))               # 測った src が run の src と違う
    assert e.value.code == 2
    with pytest.raises(SystemExit) as e:
        fp.cmd_diff(args(mk("a.json", "m"), mk("b.json", "m")))                         # main と新が同じ内容
    assert e.value.code == 2
    old = tmp_path / "o.json"
    old.write_text(json.dumps(dict(src="s", rows=[])))
    with pytest.raises(SystemExit) as e:
        fp.cmd_diff(args(str(old), mk("b.json", "n")))
    assert e.value.code == 2
    with pytest.raises(SystemExit) as e:
        fp.cmd_diff(args(mk("a.json", "m"), mk("b.json", "n"), "m", "n"))
    assert e.value.code == 1 or e.value.code == 0                                       # F1 の判定そのもの（0 枚は不合格）


# ---- Tracker の段・一般のタグ（trkg。TR5・TR5b）
def _g(n, new_fn=None, main_fn=None, tg=False):
    """n 場面。3 枚目に new_fn(k)・main_fn(k) のフレーム（対象でない検出 tg=False）を置く。5 フレーム。"""
    ident = lambda k: _fr(tg=tg, th="h")
    nf, mf = new_fn or ident, main_fn or ident
    return [dict(seed=1, i=k, what="trkg", fr=[_fr(), _fr(), nf(k), _fr(tg=tg), _fr(tg=tg)], main=dict(fr=[_fr(), _fr(), mf(k), _fr(tg=tg), _fr(tg=tg)])) for k in range(n)]


def test_tr5_extra_flags_on_a_correct_plain_tag_are_limited_to_half_a_percent():
    # 場面 100 x 比べるフレーム 3 = 300。0.5% は 1.5 フレーム
    flag = lambda k: _fr(tg=False, amb=True, th="g")
    assert _by(ev.judge_trkg(_g(100)))["TR5"]["ok"] is True
    one = _by(ev.judge_trkg(_g(100, lambda k: flag(k) if k < 1 else _fr(tg=False))))
    assert one["TR5"]["ok"] is True and "（1）" in one["TR5"]["text"]                            # 1 / 300 = 0.33%
    many = _by(ev.judge_trkg(_g(100, lambda k: flag(k) if k < 6 else _fr(tg=False))))["TR5"]
    assert many["ok"] is False and "（6）" in many["text"]                                         # 6 / 300 = 2%
    assert many["new"].startswith("6 / 300")


def test_tr5_counts_only_correct_orientation_unflagged_in_main_and_non_target():
    flag = lambda k: _fr(tg=False, amb=True, th="g")
    mk = lambda **kw: _by(ev.judge_trkg(_g(100, flag, lambda k: _fr(tg=False, **kw))))["TR5"]
    assert mk()["ok"] is False                                                                       # 向きが正しく main は印なし: 数える
    assert mk(amb=True)["ok"] is True                                                                # main も印あり: 余計ではない
    assert mk(rot=30.0)["ok"] is True                                                                # main の向きが誤り: 余計ではない（印が正しい）
    wrong = _by(ev.judge_trkg(_g(100, lambda k: _fr(tg=False, amb=True, rot=30.0, th="g"), lambda k: _fr(tg=False))))["TR5"]
    assert wrong["ok"] is True                                                                       # 新の向きが誤りで印あり: 余計ではない
    tgt = _by(ev.judge_trkg(_g(100, lambda k: _fr(tg=True, amb=True, th="g"), lambda k: _fr(tg=True), tg=True)))
    assert tgt["TR5"]["ok"] is None and tgt["TR5"]["na"] and tgt["TR5b"]["na"]                     # main で対象の検出だけ: 判定なし


def test_tr5b_pose_changes_are_reported_and_worse_without_a_flag_fails():
    ch = _by(ev.judge_trkg(_g(20, lambda k: _fr(tg=False, th="x"))))["TR5b"]
    assert ch["ok"] is True and "変わった 20" in ch["new"] and "悪化で印なし 0" in ch["new"]
    worse = _by(ev.judge_trkg(_g(20, lambda k: _fr(tg=False, th="x", rot=9.0), lambda k: _fr(tg=False, rot=1.0))))["TR5b"]
    assert worse["ok"] is False and "悪化で印なし 20" in worse["new"]
    flagged = _by(ev.judge_trkg(_g(20, lambda k: _fr(tg=False, th="x", rot=9.0, amb=True), lambda k: _fr(tg=False, rot=1.0))))["TR5b"]
    assert flagged["ok"] is True                                                                    # 印ありの悪化は報告だけ（TR3 と同じ）
    assert _by(ev.judge_trkg([]))["TR5b"]["na"]


def test_trkg_is_wired_to_the_batch_and_the_judge():
    assert "trkg" in ev.TRK_WHATS and "trkg" in ev.TF_WHATS and ev.CMP_N_TF["trkg"] == 1500 and ev.TRK_CRIT["tr5_frac"] == 0.005
    for w in ("trkg", "trkgm"):
        assert w in ev.TRK_WHATS and w in ev.TF_WHATS and ev.CMP_N_TF[w] == 1500 and w in ev.CMP_PER_PART_TF
        assert [it["id"] for it in ev._judge_what_tf(w, _g(10))] == ["TR5", "TR5b", "TR5n"]
    for w in ev.STAGE_WHATS:
        assert w in ev.TF_WHATS and ev.CMP_N_TF[w] == 200 and w in ev.CMP_PER_PART_TF


def test_single_scene_frames_redraw_noise_only_and_frame_zero_is_unchanged():
    a0, a1, a2 = (ev.single_scene(777, 4, "single", f) for f in (0, 1, 2))
    assert np.array_equal(a0[0], ev.single_scene(777, 4, "single")[0])
    assert not np.array_equal(a0[0], a1[0]) and not np.array_equal(a1[0], a2[0])
    assert np.array_equal(a1[0], ev.single_scene(777, 4, "single", 1)[0]) and a0[1] == a1[1]
    assert np.allclose(a0[3], a1[3]) and np.array_equal(a0[2], a1[2])                               # 姿勢は同じ


def test_run_trkg_same_module_has_five_frames_and_no_difference():
    import saddletag as st
    row = ev.run_trk(777, 3, "trkg", main=st)
    assert len(row["fr"]) == ev.TRKG_FRAMES == 5 and row["fr"] == row["main"]["fr"]
    it = _by(ev._judge_what_tf("trkg", [row]))
    assert it["TR5"]["main"] == "-" and not it["TR5"]["ok"] is False


def test_tr5_fails_for_the_measured_extra_flags_of_the_detector_under_review():
    """負の対照（合成の記録）: 乱数 777 の 400 場面で、検出器 0945828 を実測したときの数（比べるフレーム 980 のうち、余計な印 65 = 6.6%）。直した検出器の想定（3 = 0.3%）は合格。"""
    flag = lambda k: _fr(tg=False, amb=True, th="g")
    rows = lambda extra: [dict(seed=777, i=k, what="trkg", fr=[_fr(), _fr()] + [flag(k) if (3 * k + j) < extra else _fr(tg=False) for j in range(3)],
                               main=dict(fr=[_fr(), _fr()] + [_fr(tg=False)] * 3)) for k in range(327)]       # 327 x 3 = 981 フレーム
    bad, ok = _by(ev.judge_trkg(rows(65)))["TR5"], _by(ev.judge_trkg(rows(3)))["TR5"]
    assert bad["ok"] is False and bad["new"].startswith("65 / 981") and ok["ok"] is True


def test_trkg_counts_every_excluded_frame_and_a_tiny_sample_is_not_a_pass():
    """レビューの穴: 新で検出が消えたフレームが数に出ず、「0 / 1 合格」になった。今は種類ごとに数え、新だけの消失は 1 件でも不合格、比べるフレームが半分を切れば判定なし。"""
    gone = lambda k: _fr(nid=0, alone=0)
    it = _by(ev.judge_trkg(_g(20, gone, lambda k: _fr(tg=False, th="h", alone=1))))
    assert it["TR5n"]["ok"] is False and "新だけ消失 20" in it["TR5n"]["text"] and it["TR5n"]["new"].startswith("新だけ 20")
    assert it["TR5"]["ok"] is True or it["TR5"]["ok"] is None
    few = _by(ev.judge_trkg(_g(20, gone, gone)))                                                    # 両方で消えた 20 / 全 100: 比べるのは 80 → 判定する
    assert few["TR5n"]["ok"] is True and "両方消失 20" in few["TR5n"]["text"]
    rows = _g(10, lambda k: _fr(nid=0), lambda k: _fr(nid=0))
    for r in rows:
        r["fr"][3] = _fr(nid=0)
        r["fr"][4] = _fr(nid=0)
        r["main"]["fr"][3] = _fr(nid=0)
        r["main"]["fr"][4] = _fr(nid=0)
    tiny = _by(ev.judge_trkg(rows))
    assert all(tiny[k]["na"] and tiny[k]["ok"] is None for k in ("TR5", "TR5b", "TR5n"))             # 比べるのが 0 / 30
    dup = _by(ev.judge_trkg(_g(10, lambda k: _fr(nid=2))))
    assert dup["TR5n"]["ok"] is False and "新だけ 10" in dup["TR5n"]["text"]
    exc = _g(10)
    exc[0]["fr"][3] = dict(dsig="exc", nid=0, nall=0, nwrong=0, dp=[], dks=[], exc="ValueError: x")
    assert _by(ev.judge_trkg(exc))["TR5n"]["ok"] is False
    wf = _by(ev.judge_trkg(_g(20, lambda k: _fr(tg=False, th="x", rot=9.0, amb=True), lambda k: _fr(tg=False, rot=1.0))))["TR5b"]
    assert "印ありの悪化 20（main で正しかった 20）" in wf["new"] and wf["ok"] is True


def test_stage_judge_passes_only_exceptions_loss_and_unflagged_worse_and_run_stage_same_module_is_clean():
    mk = lambda new, main: dict(seed=1, i=0, what="trke", fr=[_fr()] * 2 + new, main=dict(fr=[_fr()] * 2 + main))
    base = ev.judge_stage([mk([_fr()] * 3, [_fr()] * 3)])
    assert [it["id"] for it in base] == ["TS0", "TS1", "TS2", "TSn"] and all(it["ok"] is True for it in base[:3]) and base[3]["ok"] is None
    lost = _by(ev.judge_stage([mk([_fr(nid=0, alone=0)] * 3, [_fr(alone=1)] * 3)]))
    assert lost["TS1"]["ok"] is False and lost["TS2"]["ok"] is None and lost["TS2"]["na"]
    exc = dict(dsig="exc", nid=0, nall=0, nwrong=0, dp=[], dks=[], exc="X: y")
    assert _by(ev.judge_stage([mk([exc] * 3, [_fr()] * 3)]))["TS0"]["ok"] is False
    worse = _by(ev.judge_stage([mk([_fr(rot=9.0, th="w")] * 3, [_fr(rot=1.0)] * 3)]))
    assert worse["TS2"]["ok"] is False
    flagged = _by(ev.judge_stage([mk([_fr(rot=9.0, th="w", amb=True)] * 3, [_fr(rot=1.0)] * 3)]))
    assert flagged["TS2"]["ok"] is True and "印ありの悪化 3" in flagged["TS2"]["text"]
    assert all(it["na"] for it in ev.judge_stage([]) if it["id"] != "TSn")
    import saddletag as st
    for w in ev.STAGE_WHATS:
        row = ev.run_stage(777, 2, w, main=st)
        assert len(row["fr"]) == ev.STAGE_FRAMES and row["fr"] == row["main"]["fr"]
        assert all(e["fr"] == e["mfr"] for e in row["extra"])
        assert all(it["ok"] is not False for it in ev.judge_stage([row]))
    assert len(ev.run_stage(777, 0, "trkn")["extra"]) in (1, 2)


def test_run_trkgm_moves_and_same_module_has_no_difference():
    import saddletag as st
    row = ev.run_trk(777, 3, "trkgm", main=st)
    assert len(row["fr"]) == 5 and row["fr"] == row["main"]["fr"]
    a, b = ev.single_scene(777, 3, "single", 3, 1), ev.single_scene(777, 3, "single", 3)
    assert not np.array_equal(a[3], b[3])


EXC = dict(dsig="exc", nid=0, nall=0, nwrong=0, dp=[], dks=[], exc="E: x")


def test_new_exceptions_fail_at_any_frame_even_when_main_lost_the_id_in_every_stage():
    """レビュー 4 回目: 0〜1 フレーム目の例外と、main も消失したフレームの例外が素通りした。生の記録から数える 1 つの関数を全部の段で使う。"""
    assert ev._raw_exc([]) == (0, 0)
    g = _g(10)
    g[0]["fr"][0] = dict(EXC)
    it = _by(ev.judge_trkg(g))["TR5n"]
    assert it["ok"] is False and "例外 1）" in it["new"] and "例外 新 1" in it["text"]
    g = _g(10)
    g[0]["fr"][1] = dict(EXC)
    g[1]["main"]["fr"][1] = dict(EXC)                                                   # main だけの例外は数を出すだけ
    assert _by(ev.judge_trkg(g))["TR5n"]["ok"] is False
    g = _g(10)
    g[2]["main"]["fr"][1] = dict(EXC)
    it = _by(ev.judge_trkg(g))["TR5n"]
    assert it["ok"] is True and "例外 新 0・main 1" in it["text"]
    g = _g(10, lambda k: dict(EXC) if k == 0 else _fr(tg=False, th="h"), lambda k: _fr(nid=0) if k == 0 else _fr(tg=False, th="h"))   # main も消失したフレームの新の例外
    assert _by(ev.judge_trkg(g))["TR5n"]["ok"] is False
    t = _tr(10, lambda k: dict(EXC) if k == 0 else _fr(), lambda k: _fr(nid=0) if k == 0 else _fr())
    assert _by(ev.judge_trk(t))["TRn"]["ok"] is False
    t = _tr(10)
    t[0]["fr"][0] = dict(EXC)
    assert _by(ev.judge_trk(t))["TRn"]["ok"] is False and _by(ev.judge_trk(t))["TR3"]["ok"] is not False
    rep = _by(ev.judge_trk(t, judged=False))["TRn"]                                     # 動きつきも例外は表に出す
    assert rep["ok"] is False and "例外 1" in rep["new"]                                  # 動きつきも新の例外は不合格（ほかは報告）
    assert _by(ev.judge_trk(_tr(10, lambda k: _fr(nid=0)), judged=False))["TRn"]["ok"] is None
    mk = lambda new, main, extra=None: dict(seed=1, i=0, what="trkn", fr=new, main=dict(fr=main), **({"extra": extra} if extra else {}))
    ok5 = [_fr()] * 5
    for k in (0, 1, 3):
        n = list(ok5)
        n[k] = dict(EXC)
        assert _by(ev.judge_stage([mk(n, ok5)]))["TS0"]["ok"] is False
    n = list(ok5)
    n[3] = dict(EXC)
    m = list(ok5)
    m[3] = _fr(nid=0)
    assert _by(ev.judge_stage([mk(n, m)]))["TS0"]["ok"] is False                           # main が消失したフレーム
    both = list(ok5)
    both[3] = dict(EXC)
    it = _by(ev.judge_stage([mk(both, both)]))["TS0"]
    assert it["ok"] is False and it["main"] == "例外 1"                                      # 両方の例外
    ex = _by(ev.judge_stage([mk(ok5, ok5, [dict(tid=2, fr=n, mfr=ok5)])]))["TS0"]            # 複数のタグの extra
    assert ex["ok"] is False


def test_stage_duplicates_all_lost_and_zero_compared_frames_are_not_a_pass():
    mk = lambda new, main: dict(seed=1, i=0, what="trkn", fr=new, main=dict(fr=main))
    ok5 = [_fr()] * 5
    dup = _by(ev.judge_stage([mk([_fr()] * 2 + [_fr(nid=2)] * 3, ok5)]))
    assert dup["TS1"]["ok"] is False and "重複 3" in dup["TS1"]["new"]                        # 新だけの重複
    lost = _by(ev.judge_stage([mk([_fr()] * 2 + [_fr(nid=0, alone=0)] * 3, [_fr()] * 2 + [_fr(alone=1)] * 3)]))
    assert lost["TS1"]["ok"] is False
    for new, main in (([_fr(nid=0)] * 5, [_fr(nid=0)] * 5), ([_fr()] * 2 + [_fr(nid=2)] * 3, [_fr()] * 2 + [_fr(nid=2)] * 3)):
        it = _by(ev.judge_stage([mk(new, main)]))                                            # 両方が全部失った・両方が全部重複: 比べるフレーム 0
        assert all(it[k]["na"] and it[k]["ok"] is None for k in ("TS0", "TS1", "TS2")), (new[2], main[2])
    half = _by(ev.judge_stage([mk(ok5, [_fr()] * 2 + [_fr(nid=0)] * 3)] + [mk(ok5, ok5)] * 4))
    assert half["TS2"]["ok"] is True                                                         # 比べるのが半分以上
    few = _by(ev.judge_stage([mk([_fr()] * 2 + [_fr(rot=9.0, th="w")] * 1 + [_fr(nid=0)] * 2, [_fr()] * 2 + [_fr(rot=1.0)] * 1 + [_fr(nid=0)] * 2)]))
    assert few["TS2"]["ok"] is False                                                         # 失敗は判定なしより優先


def test_judge_rows_accounts_for_every_row_of_the_detection_kinds():
    r = lambda a, b: dict(det=a, main=dict(det=b))
    rows = [r(1, 1), r(0, 1), r(1, 0), r(0, 0), r(2, 1)]
    it = ev.judge_rows("single", rows)[0]
    assert it["ok"] is True and it["new"] == "5" and "新だけ 0 1" in it["text"] and "突き合わせない" in it["text"] and "それ以外 1" in it["text"]
    bad = ev.judge_rows("single", rows + [dict(main=dict(det=1))])[0]
    assert bad["ok"] is False
    lay = ev.judge_rows("layout", [dict(ndet=2, main=dict(ndet=2)), dict(ndet=1, main=dict(ndet=2))])[0]
    assert lay["ok"] is True and "検出の数が同じ 1" in lay["text"]
    assert [x["id"] for x in ev._judge_what_tf("single", [_r(i) for i in range(10)])][-1] == "RC"


# ---- 新だけの消失の出どころ（単体の detect 由来か、Tracker の切り出し由来か）
def _lostrows(n_new_lost, alone_new, alone_main, n_main_lost=0, n=10):
    """_tr の 3 枚目: 新だけ消失 n_new_lost 場面（新の単体 detect の数 alone_new・main の単体 detect の数 alone_main。None は記録なし）、main だけ消失 n_main_lost 場面。"""
    def new(k):
        return _fr(nid=0, alone=alone_new) if k < n_new_lost else _fr()
    def main(k):
        if k < n_new_lost:
            return _fr(alone=alone_main)
        return _fr(nid=0) if k < n_new_lost + n_main_lost else _fr()
    return _tr(n, new, main)


def test_lost_origin_alone_fails_crop_is_bounded_by_main_only_lost_and_missing_record_is_not_a_pass():
    trn = lambda rows, **kw: _by(ev.judge_trk(rows, **kw))["TRn"]
    assert trn(_lostrows(3, 1, 1, n_main_lost=3))["ok"] is True                    # 切り出し由来 3 <= main だけの消失 3（ちょうど）
    assert trn(_lostrows(4, 1, 1, n_main_lost=3))["ok"] is False                   # 4 > 3
    assert trn(_lostrows(1, 1, 1, n_main_lost=0))["ok"] is False                   # main だけの消失が 0 なら切り出し由来 1 でも不合格
    assert trn(_lostrows(0, 1, 1, n_main_lost=0))["ok"] is True                    # 消失なし
    assert trn(_lostrows(1, 0, 1, n_main_lost=9))["ok"] is False                   # 単体の detect 由来は main の消失がいくら多くても 1 件で不合格
    assert trn(_lostrows(1, 2, 1, n_main_lost=9))["ok"] is True                    # 新の単体 detect のほうが多い（新は検出している）→ 切り出し由来
    miss = trn(_lostrows(1, None, None, n_main_lost=9))
    assert miss["ok"] is None and miss["na"] and "測っていない 1" in miss["text"]  # 記録がない: 判定なし（合格にしない）
    half = _lostrows(2, 1, 1, n_main_lost=9)
    half[0]["fr"][2].pop("alone")
    assert trn(half)["ok"] is None                                                 # 1 件でも記録がなければ判定なし
    both_bad = _lostrows(2, 0, 1, n_main_lost=9)
    both_bad[0]["fr"][2].pop("alone")
    assert trn(both_bad)["ok"] is False                                            # 不合格が先（判定なしより優先）
    assert trn(_lostrows(1, None, None, n_main_lost=9), judged=False)["ok"] is None and not trn(_lostrows(1, None, None, n_main_lost=9), judged=False)["na"]   # 動きつきは報告だけ
    assert ev._lost_origin(dict(alone=0), dict(alone=1)) == "alone" and ev._lost_origin(dict(alone=1), dict(alone=1)) == "crop" and ev._lost_origin({}, dict(alone=1)) == "unk"


def test_lost_origin_in_trkg_and_stage_items():
    g = lambda na, nm, nl: _g(20, lambda k: _fr(nid=0, alone=na) if k < nl else _fr(tg=False, th="h"), lambda k: _fr(tg=False, th="h", alone=nm) if k < nl else _fr(tg=False, th="h"))
    assert _by(ev.judge_trkg(g(0, 1, 3)))["TR5n"]["ok"] is False                   # 単体由来
    assert _by(ev.judge_trkg(g(1, 1, 3)))["TR5n"]["ok"] is False                   # 切り出し由来 3 > main だけの消失 0
    assert _by(ev.judge_trkg(g(None, None, 3)))["TR5n"]["ok"] is None             # 単体の detect を測っていない: 不合格にも合格にもせず判定なし
    mk = lambda new, main: dict(seed=1, i=0, what="trkn", fr=new, main=dict(fr=main))
    ok5 = [_fr()] * 5
    new = [_fr()] * 2 + [_fr(nid=0, alone=1)] * 3
    assert _by(ev.judge_stage([mk(new, [_fr()] * 2 + [_fr(alone=1)] * 3)]))["TS1"]["ok"] is False        # 切り出し由来 3 > main だけの消失 0
    one = [mk(new, [_fr()] * 2 + [_fr(alone=1)] * 3)] + [mk(ok5, [_fr()] * 2 + [_fr(nid=0)] * 3) for _ in range(1)] + [mk(ok5, ok5)] * 6
    assert _by(ev.judge_stage(one))["TS1"]["ok"] is True                           # main だけの消失 3 と同数
    unk = _by(ev.judge_stage([mk([_fr()] * 2 + [_fr(nid=0)] * 3, [_fr()] * 2 + [_fr(nid=0)] * 0 + [_fr()] * 3)]))["TS1"]
    assert unk["ok"] is None and unk["na"]


def test_run_trk_measures_alone_only_for_new_only_lost_frames():
    frames = [(np.zeros((8, 8), np.uint8), [(np.eye(3), np.zeros(3))])] * 4
    ns = [[dict(nid=0) for _ in range(4)]]
    ms = [[dict(nid=1), dict(nid=1), dict(nid=1), dict(nid=0)]]
    class M:
        def detect(self, img):
            return []
    ev._mark_alone(M(), M(), frames, [3], ns, ms)
    assert "alone" in ns[0][2] and ns[0][2]["alone"] == 0 and ms[0][2]["alone"] == 0
    assert "alone" not in ns[0][3] and "alone" not in ns[0][0]                    # 両方消失のフレームと、履歴の前のフレームは測らない


# ---- E7: 許した 2 かたまりの本文と完全に一致する差分だけ
def _resc_diff(n, extra_after=(), mutate=None, func=None, before=None):
    w = ev.RESC_ALLOWED[n]
    added = list(w["added"]) + list(extra_after)
    if mutate:
        added = mutate(added)
    return (f"diff --git a/{n} b/{n}\n--- a/{n}\n+++ b/{n}\n"
            f"@@ -107,2 +107,{2 + len(added)} @@ {func or w['func']}gray, detect):\n"
            f" {before or w['before']}\n" + "".join(f"+{x}\n" for x in added) + f" {w['after']}\n")


LENS, STRETCH = "src/saddletag/lens.py", "src/saddletag/_stretch.py"


def test_e7_resc_only_diff_accepts_exactly_the_two_known_blocks():
    for n in (LENS, STRETCH):
        ok, why = ev.resc_only_diff(_resc_diff(n), n)
        assert ok, why
    ok, why = ev.resc_only_diff(_resc_diff(LENS))                         # ファイル名は差分の見出しから読む
    assert ok, why
    assert len(ev.RESC_ALLOWED[LENS]["added"]) == 5 and len(ev.RESC_ALLOWED[STRETCH]["added"]) == 4


def test_e7_resc_only_diff_rejects_anything_else_even_next_to_the_known_lines():
    for n in (LENS, STRETCH):
        ind = ev.RESC_ALLOWED[n]["added"][0][:len(ev.RESC_ALLOWED[n]["added"][0]) - len(ev.RESC_ALLOWED[n]["added"][0].lstrip())]
        for bad in ("d.corners[0] = 0", "d.H *= 2", 'setattr(d, "corners", None)', "out.clear()", "continue", "x = out.pop()", "d._resc = None"):
            assert not ev.resc_only_diff(_resc_diff(n, [ind + bad]), n)[0], (n, bad)       # 許した行の後ろに 1 行足した
            assert not ev.resc_only_diff(_resc_diff(n, mutate=lambda a, b=bad, i=ind: [i + b] + a), n)[0], (n, bad)   # 許した行の前に 1 行足した
        assert not ev.resc_only_diff(_resc_diff(n, mutate=lambda a: a[:-1]), n)[0]          # 1 行足りない
        assert not ev.resc_only_diff(_resc_diff(n, mutate=lambda a: [a[0].replace("_resc", "_other")] + a[1:]), n)[0]   # 1 語違う
        assert not ev.resc_only_diff(_resc_diff(n, mutate=lambda a: [" " + a[0]] + a[1:]), n)[0]                         # インデントが違う


def test_e7_resc_only_diff_rejects_removed_lines_other_hunks_and_wrong_place():
    d = _resc_diff(LENS)
    assert not ev.resc_only_diff(d.replace("@@ -107,2 +107,7", "@@ -107,3 +107,7").replace("+    rs =", "-    old\n+    rs =", 1), LENS)[0]   # 消した行がある
    assert not ev.resc_only_diff(d + "@@ -300,0 +306,1 @@ def other():\n+    x = 1\n", LENS)[0]                                        # かたまりが 2 つ
    assert not ev.resc_only_diff(_resc_diff(LENS, func="def other("), LENS)[0]                                                # 関数が違う
    assert not ev.resc_only_diff(_resc_diff(LENS, before="        y = 1"), LENS)[0]                                           # 前の行が違う
    assert not ev.resc_only_diff(_resc_diff(LENS).replace(" " + ev.RESC_ALLOWED[LENS]["after"], " return False"), LENS)[0]       # 後ろの行が違う
    assert not ev.resc_only_diff(_resc_diff(STRETCH), LENS)[0]                                                                 # 別のファイルの本文
    assert not ev.resc_only_diff(_resc_diff(LENS).replace(LENS, "src/saddletag/other.py"), "src/saddletag/other.py")[0]          # 許したファイルでない
    assert not ev.resc_only_diff("", LENS)[0]                                                                                  # 差分なし
    assert not ev.resc_only_diff("new file mode 100644\n" + d, LENS)[0]
