"""#231: benchmarks/eval_curved_wave.py: the judging of B1 to B12 and the refusal of bad data (exit code 2)."""
import importlib.util
import json
import pathlib
import sys

import pytest

_B = pathlib.Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(_B))
_spec = importlib.util.spec_from_file_location("eval_curved_wave", _B / "eval_curved_wave.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)

SEEDS = (777, 778)
N = 2


def _row(seed, g, i, label, new_err=0.1, main_err=1.0, **kw):
    flat = g[0] == "flat"
    err = main_err if label == "main" else new_err
    if flat:
        err = 0.05
    r = dict(key=ev.key_of(g), seed=seed, i=i, skip=False, md5=f"{seed}{g}{i}", hit=True, dsig=["h"], adopted=[False], csig=["c"],
             ncsig=["n"], corners=[[0.0, 0.0]] * 4, err=err, err_plane=main_err)
    r.update(kw)
    return r


def _write(d, label, seeds=SEEDS, parts=2, mutate=None, src=None):
    d.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        for k in range(parts):
            gs = [g for j, g in enumerate(ev.GROUPS) if j % parts == k]
            body = [_row(seed, g, i, label) for g in gs for i in range(ev.n_of(g, N, N))]
            if mutate:
                body = mutate(label, seed, k, body)
            meta = dict(meta=True, label=label, seed=seed, part=[k, parts], n=N, n_flat=N, only="", set=[],
                        src=src or f"/x/{label}/saddletag/__init__.py", keys=[ev.key_of(g) for g in gs])
            (d / f"rows_{label}_{seed}.{k}of{parts}.jsonl").write_text("\n".join(json.dumps(x) for x in [meta, *body]) + "\n")


def _run(monkeypatch, d, seeds=SEEDS, time=None, extra=()):
    argv = ["x", "table", "--seeds", *map(str, seeds), "--dir", str(d), "--n", str(N), "--n-flat", str(N), *extra]
    if time is not None:
        argv += ["--time", str(time)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as e:
        ev.main()
    return e.value.code


def _time(tmp_path, diff=0.0):
    p = tmp_path / "time.json"
    p.write_text(json.dumps({k: dict(main=5.0, new=5.0 + diff, n=10, diff=diff) for k in ("flat96", "wave96")}))
    return p


@pytest.fixture
def good(tmp_path):
    d = tmp_path / "rows"
    _write(d, "main")
    _write(d, "new")
    return d


def test_all_criteria_met_exits_zero(monkeypatch, good, tmp_path, capsys):
    assert _run(monkeypatch, good, time=_time(tmp_path)) == 0
    out = capsys.readouterr().out
    for b in [f"B{k}" for k in range(1, 13)]:
        assert f"| {b} |" in out
    assert out.count("不合格") == 0


def test_without_the_time_b12_is_not_judged_and_the_exit_is_not_zero(monkeypatch, good):
    assert _run(monkeypatch, good) == 1


def test_a_slow_detect_fails_b12(monkeypatch, good, tmp_path, capsys):
    assert _run(monkeypatch, good, time=_time(tmp_path, 0.2)) == 1
    assert "| B12 |" in capsys.readouterr().out


def test_a_worse_corner_in_noise_fails_b10(monkeypatch, tmp_path, capsys):
    d = tmp_path / "rows"
    _write(d, "main")
    _write(d, "new", mutate=lambda lab, s, k, body: [dict(r, err=0.5) if "noise10" in r["key"] and r["i"] == 0 else r for r in body])
    assert _run(monkeypatch, d, time=_time(tmp_path)) == 1
    assert [x for x in capsys.readouterr().out.splitlines() if x.startswith("| B10 |")][0].endswith("不合格 |")


def test_a_changed_corner_of_a_blurred_flat_tag_fails_b9(monkeypatch, tmp_path, capsys):
    d = tmp_path / "rows"
    _write(d, "main")
    _write(d, "new", mutate=lambda lab, s, k, body: [dict(r, corners=[[0.0, 0.1]] * 4) if "blur1" in r["key"] and r["i"] == 1 else r for r in body])
    assert _run(monkeypatch, d, time=_time(tmp_path)) == 1
    assert [x for x in capsys.readouterr().out.splitlines() if x.startswith("| B9 |")][0].endswith("不合格 |")


def test_a_different_detection_fails_b11(monkeypatch, tmp_path, capsys):
    d = tmp_path / "rows"
    _write(d, "main")
    _write(d, "new", mutate=lambda lab, s, k, body: [dict(r, dsig=["other"]) if r["i"] == 0 and "cyl" in r["key"] else r for r in body])
    assert _run(monkeypatch, d, time=_time(tmp_path)) == 1
    assert [x for x in capsys.readouterr().out.splitlines() if x.startswith("| B11 |")][0].endswith("不合格 |")


def test_a_wave_that_gets_no_better_fails(monkeypatch, tmp_path):
    d = tmp_path / "rows"
    _write(d, "main")
    _write(d, "new", mutate=lambda lab, s, k, body: [dict(r, err=1.0) if r["key"].startswith("wave0.02/0.5@0||96|0") else r for r in body])
    assert _run(monkeypatch, d, time=_time(tmp_path)) == 1


def _bad(monkeypatch, tmp_path, what):
    d = tmp_path / "rows"
    _write(d, "main")
    _write(d, "new")
    what(d)
    return _run(monkeypatch, d, time=_time(tmp_path))


def test_a_missing_part_is_refused(monkeypatch, tmp_path):
    assert _bad(monkeypatch, tmp_path, lambda d: (d / "rows_new_778.1of2.jsonl").unlink()) == 2


def test_an_empty_file_is_refused(monkeypatch, tmp_path):
    assert _bad(monkeypatch, tmp_path, lambda d: (d / "rows_new_777.0of2.jsonl").write_text("")) == 2


def test_a_file_with_only_the_meta_line_is_refused(monkeypatch, tmp_path):
    def cut(d):
        p = d / "rows_main_777.0of2.jsonl"
        p.write_text(p.read_text().splitlines()[0] + "\n")
    assert _bad(monkeypatch, tmp_path, cut) == 2


def test_a_file_of_another_seed_in_the_directory_is_refused(monkeypatch, tmp_path):
    def add(d):
        _write(d, "main", seeds=(246801,))
    assert _bad(monkeypatch, tmp_path, add) == 2


def test_a_row_of_another_seed_is_refused(monkeypatch, tmp_path):
    def swap(d):
        p = d / "rows_new_777.0of2.jsonl"
        ls = p.read_text().splitlines()
        ls[1] = json.dumps(dict(json.loads(ls[1]), seed=778))
        p.write_text("\n".join(ls) + "\n")
    assert _bad(monkeypatch, tmp_path, swap) == 2


def test_a_duplicate_row_is_refused(monkeypatch, tmp_path):
    def dup(d):
        p = d / "rows_new_777.0of2.jsonl"
        ls = p.read_text().splitlines()
        ls[2] = ls[1]
        p.write_text("\n".join(ls) + "\n")
    assert _bad(monkeypatch, tmp_path, dup) == 2


def test_a_different_image_is_refused(monkeypatch, tmp_path):
    d = tmp_path / "rows"
    _write(d, "main")
    _write(d, "new", mutate=lambda lab, s, k, body: [dict(r, md5="other") if r["i"] == 1 else r for r in body])
    assert _run(monkeypatch, d, time=_time(tmp_path)) == 2


def test_the_same_source_for_both_is_refused(monkeypatch, tmp_path):
    d = tmp_path / "rows"
    _write(d, "main", src="/x/same/__init__.py")
    _write(d, "new", src="/x/same/__init__.py")
    assert _run(monkeypatch, d, time=_time(tmp_path)) == 2


def test_a_run_with_a_changed_constant_or_a_filter_is_refused(monkeypatch, tmp_path):
    d = tmp_path / "rows"
    _write(d, "main")
    _write(d, "new")
    p = d / "rows_new_777.0of2.jsonl"
    ls = p.read_text().splitlines()
    ls[0] = json.dumps(dict(json.loads(ls[0]), set=["WAVE_SIG=3"]))
    p.write_text("\n".join(ls) + "\n")
    assert _run(monkeypatch, d, time=_time(tmp_path)) == 2


def test_an_empty_time_file_is_refused(monkeypatch, good, tmp_path):
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"flat96": dict(main=1, new=1, n=0, diff=0), "wave96": dict(main=1, new=1, n=3, diff=0)}))
    assert _run(monkeypatch, good, time=p) == 2


def test_the_seeds_are_kept_apart(monkeypatch, good, tmp_path):
    """The tuning seeds and the final ones are not mixed, and a final seed needs --final."""
    assert _run(monkeypatch, good, seeds=(ev.FINAL_SEEDS[0],), time=_time(tmp_path)) not in (0, 2)     # refused with a message
    assert _run(monkeypatch, good, seeds=(777, ev.FINAL_SEEDS[0]), time=_time(tmp_path), extra=("--final",)) not in (0, 2)
    assert _run(monkeypatch, good, seeds=(777, 777), time=_time(tmp_path)) not in (0, 2)


def test_the_final_check_needs_the_agreed_number_of_images():
    ev._check_n(40, 40, False)
    ev._check_n(40, 100, True)
    for n, n_flat in ((40, 40), (39, 100), (40, 99)):
        with pytest.raises(SystemExit):
            ev._check_n(n, n_flat, True)


def test_gen_refuses_other_seeds(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["x", "gen", "--label", "new", "--seeds", str(ev.FINAL_SEEDS[0]), "--out", str(tmp_path)])
    with pytest.raises(SystemExit) as e:
        ev.main()
    assert e.value.code not in (0, None) and not list(tmp_path.iterdir())


def test_gen_set_changes_only_the_wave_constants(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["x", "gen", "--label", "new", "--seeds", "777", "--set", "MIN_EDGE=1", "--out", str(tmp_path)])
    with pytest.raises(SystemExit) as e:
        ev.main()
    assert e.value.code not in (0, None)


def test_the_groups_cover_what_the_criteria_name():
    keys = {ev.key_of(g) for g in ev.GROUPS}
    for w in ev.WAVES:
        for s, t in ev.SIZE_TILT:
            assert f"{w}||{s}|{t}" in keys
    for p in ev.FLAT_PERT + ev.NOISE_PERT + ("occ8",):
        assert all(f"flat|{p}|{s}|{t}" in keys for s, t in ev.SIZE_TILT)
    assert len(keys) == len(ev.GROUPS)


def test_the_same_image_for_the_same_arguments():
    g = ("flat", "noise10", 48, 0)
    a, b = ev.make_image(777, g, 0, 640, 360), ev.make_image(777, g, 0, 640, 360)
    assert a is not None and (a[0] == b[0]).all()
    assert (ev.make_image(777, g, 1, 640, 360)[0] != a[0]).any()
