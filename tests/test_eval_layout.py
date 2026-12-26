"""#228: the judging of benchmarks/eval_layout.py (the rules M1 to M9) and a few small scenes."""
import argparse
import importlib.util
import json
import pathlib

import numpy as np

_B = pathlib.Path(__file__).resolve().parents[1] / "benchmarks"
_spec = importlib.util.spec_from_file_location("eval_layout", _B / "eval_layout.py")
el = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(el)


def _row(i, **kw):
    r = dict(seed=1, i=i, bg=110.0, kind="g22", px=30.0, blur=0.6, tilt=10.0, nvis=3, ndet=3,
             single=[[1.0, 1.0]] * 3, layout=[0.2, 0.1], used=3, rejected=0, scale=1.0, rms=0.1,
             bad1=[0.3, 0.2], bad1_dropped=True, bad1_good_kept=2, bad1_good=2)
    r["pitch1.02"] = [0.2, 2.0]
    r.update(kw)
    return r


def test_criteria_are_the_designed_numbers():
    c = el.CRIT
    assert c["M1"] == dict(bad=0.020, rel=0.4) and c["M2"] == dict(med_rel=0.6) and c["M3"] == dict(med_rel=1.0)
    assert c["M4"] == dict(pos_med_rel=0.3, pos_p95=1.0) and c["M5"] == dict(bad=0.05, rel=0.5)
    assert c["M6"] == dict(bad=0.03, pos_med_rel=0.3) and c["M7"] == dict(bad=0.02, dropped=0.97, kept=0.97)
    assert c["M8"] == dict(kept=0.995) and c["M9"] == dict(bad=0.020, rel=0.4, med_rel=1.3) and el.M11_MS == 2.0


def test_judge_passes_a_good_set_and_fails_each_bad_one():
    rows = [_row(i, kind="tent" if i % 3 == 0 else "g22", px=16.0 if i % 2 else 30.0,
                 **(dict(ndet=2, single=[[1.0, 1.0]] * 2) if i % 4 == 0 else {})) for i in range(100)]
    j = el.judge(rows)
    assert set(j) == {f"M{k}" for k in range(1, 10)}
    assert all(v["passed"] for v in j.values()), j
    bad = lambda **kw: el.judge([_row(i, kind="tent", px=16.0, **kw) for i in range(100)])
    assert not bad(layout=[6.0, 0.1], single=[[8.0, 1.0]] * 3)["M1"]["passed"]                  # 5 deg over, all scenes
    assert not bad(layout=[0.9, 0.1], single=[[1.0, 1.0]] * 3)["M2"]["passed"]                  # median 0.9x of single
    assert not bad(layout=[0.2, 0.5])["M4"]["passed"]                                           # position 0.5x
    assert not bad(layout=[0.2, 1.5], single=[[1.0, 9.0]] * 3)["M4"]["passed"]                  # p95 over 1.0
    assert not bad(bad1_dropped=False)["M7"]["passed"]
    assert not bad(bad1_good_kept=1)["M7"]["passed"]
    assert not bad(used=2)["M8"]["passed"]
    assert not bad(**{"pitch1.02": [0.5, 2.0]})["M9"]["passed"]


def test_judge_boundaries():
    def rows(frac_bad, n=1000):
        out = []
        for i in range(n):
            out.append(_row(i, layout=[6.0 if i < frac_bad * n else 0.1, 0.1], single=[[6.0, 1.0]],
                            ndet=3))
        return out
    assert el.judge(rows(0.020))["M1"]["passed"]                                                  # exactly 2.0%: passes
    assert not el.judge(rows(0.021))["M1"]["passed"]
    two = [_row(i, ndet=2, single=[[1.0, 1.0]] * 2, layout=[1.0, 0.1]) for i in range(10)]
    assert el.judge(two)["M3"]["passed"]                                                          # ratio 1.0: passes
    two = [_row(i, ndet=2, single=[[1.0, 1.0]] * 2, layout=[1.01, 0.1]) for i in range(10)]
    assert not el.judge(two)["M3"]["passed"]


def test_scene_is_the_same_whole_or_in_parts_and_runs():
    a, b = el.run_scene(5, 3), el.run_scene(5, 3)
    assert a == b
    img, lay, R0, t0, vis, row, _ = el.scene(5, 3)
    assert img.shape == (480, 640) and len(lay.ids) in (4, 6) and set(vis) <= set(lay.ids)
    rows = [el.run_scene(5, i) for i in range(6)]
    assert all("ndet" in r for r in rows)
    assert any("layout" in r for r in rows)
    for r in rows:
        if "layout" in r:
            assert np.isfinite(r["layout"]).all() and r["layout"][0] < 20


def test_table_gives_the_overall_verdict_only_for_the_two_final_seeds(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(el, "SCENES", 100)
    speed = tmp_path / "speed.json"
    speed.write_text(json.dumps(dict(calls=10, median_ms=1.0, p95_ms=1.5)))

    def verdict(seeds, first=0, **kw):
        files = []
        for sd in seeds:
            rows = [_row(i, seed=sd, kind="tent" if i % 3 == 0 else "g22", px=16.0 if i % 2 else 30.0,
                         **(dict(ndet=2, single=[[1.0, 1.0]] * 2) if i % 4 == 0 else {}), **kw)
                    for i in range(first, first + 100)]
            files.append(tmp_path / f"{sd}.jsonl")
            files[-1].write_text("".join(json.dumps(r) + "\n" for r in rows))
        el.cmd_table(argparse.Namespace(files=files, speed=str(speed), write=False))
        return next(s for s in capsys.readouterr().out.splitlines() if s.startswith("全部の基準"))

    a, b = el.FINAL_SEEDS
    assert verdict([a, b]) == "全部の基準: 合格"
    assert verdict([a, b], bad1_dropped=False) == "全部の基準: 不合格"
    for seeds, first in (([a], 0), ([1, 2], 0), ([a, b, 1], 0), ([a, b], 1)):
        assert "判定できない" in verdict(seeds, first)
    speed.write_text("{}")                                    # an empty file is not a measurement
    assert "判定できない" in verdict([a, b])
