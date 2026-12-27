"""benchmarks/eval_blur_kind.py: the judgement must never pass on missing, thin or mixed-up data, and must fail when a criterion is missed.
All data here is made by hand (no image is rendered)."""
import importlib.util
import pathlib
import pickle
import sys

import numpy as np
import pytest

_B = pathlib.Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(_B))        # eval_blur_kind imports eval_dark_edge
_spec = importlib.util.spec_from_file_location("eval_blur_kind", _B / "eval_blur_kind.py")
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)

SEEDS = (777, 778)
CORNERS = np.array([[0.0, 0], [10, 0], [10, 10], [0, 10]])


@pytest.fixture(autouse=True)
def small(monkeypatch):
    """Few scenes per condition: enough for the file logic, quick."""
    monkeypatch.setattr(E, "PER", 12)
    monkeypatch.setattr(E, "C7_N", 14)
    monkeypatch.setattr(E, "FP_N", 12)
    monkeypatch.setattr(E, "MIN_PASSES", 3)


def _row(s, c, seed, i, kind, rot=0.2, z=0.0, cerr=0.1, tag=True):
    fp = (3, 0, 0.99, None if kind == "saddle" else 0.99, (1.0, 0.0 if kind != "line" else 8.0, 0.0), 0.99)
    return dict(cond=c.name, seed=seed, i=i, tid=3, h=f"{s}-{c.name}-{seed}-{i}", dets=[(fp, kind, CORNERS + cerr, )],
                tag=(kind, z, rot, cerr) if tag else None, wrong=0, calls=(1, 1))


def _kinds(s):
    return dict(G="iso", R="line", N="iso", C7="iso")[s]


def _rows(seeds, fix=lambda s, c, seed, i, row: row):
    out = {}
    for seed in seeds:
        out[seed] = {s: [fix(s, c, seed, i, _row(s, c, seed, i, _kinds(s))) for c in E.conds_of(s) for i in range(c.n)] for s in E.SETS}
    return out


def _dump(out, label, seed, rows, fixed=None, src=None, hash_=None):
    fixed = (label == "new") if fixed is None else fixed
    pickle.dump(dict(label=label, seed=seed, src=src or f"/{label}/saddletag/__init__.py", hash=hash_ or f"hash-{label}", fixed=fixed, rows=rows[seed]),
                open(pathlib.Path(out) / f"blurkind_{label}_{seed}_all_p0of1.pkl", "wb"))


def _both(out, main_fix=None, new_fix=None, seeds=SEEDS):
    """Two trees, new = main unless `new_fix` changes a row. In main some tags of G are read as a line (the wrong kind)."""
    def wrong(s, c, seed, i, row):
        if s == "G" and i % 4 == 0:
            row["tag"] = ("line", 0.0, 4.0, 1.0)
            row["dets"] = [(row["dets"][0][0], "line", CORNERS + 1.0)]
        return (main_fix or (lambda *a: a[-1]))(s, c, seed, i, row)

    def fixed(s, c, seed, i, row):
        row = _row(s, c, seed, i, _kinds(s))
        return (new_fix or (lambda *a: a[-1]))(s, c, seed, i, row)

    for seed in seeds:
        _dump(out, "main", seed, _rows([seed], wrong))
        _dump(out, "new", seed, _rows([seed], fixed))


def _sum(out, capsys, *extra, seeds=SEEDS):
    code = E.main(["sum", "--out", str(out), "--seeds", *map(str, seeds), "--skip-fp", "--skip-time", *extra])
    return code, capsys.readouterr()


def test_good_data_passes(tmp_path, capsys):
    _both(tmp_path)
    code, o = _sum(tmp_path, capsys)
    assert code == 0, o.out
    assert "外れ 0" in o.out
    for cid in ("C1", "C2", "C3", "C4", "C5", "C7"):
        assert f"\n{cid} | " in o.out


def test_still_a_line_fails_c1(tmp_path, capsys):
    def keep_line(s, c, seed, i, row):
        if s == "G" and i % 4 == 0:
            row["tag"] = ("line", 0.0, 4.0, 1.0)
        return row
    _both(tmp_path, new_fix=keep_line)
    code, o = _sum(tmp_path, capsys)
    assert code == 1
    assert any(line.startswith("C1 | G: ") and "外れ" in line for line in o.out.splitlines())


def test_changed_iso_read_fails_c4(tmp_path, capsys):
    def move(s, c, seed, i, row):
        if s == "N" and i == 0 and seed == SEEDS[0]:
            row["dets"] = [(row["dets"][0][0], "iso", row["dets"][0][2] + 1e-9)]
        return row
    _both(tmp_path, new_fix=move)
    code, o = _sum(tmp_path, capsys)
    assert code == 1
    assert any(line.startswith("C4 | ") and "外れ" in line for line in o.out.splitlines())


def test_lost_tag_fails_c3_and_wrong_id_fails(tmp_path, capsys):
    def lose(s, c, seed, i, row):
        if s == "N" and i < 3:
            row["tag"] = None
        return row
    _both(tmp_path, new_fix=lose)
    code, o = _sum(tmp_path, capsys)
    assert code == 1 and any(line.startswith("C3 | N: 今読めて") and "外れ" in line for line in o.out.splitlines())

    def wrong_id(s, c, seed, i, row):
        if s == "G" and i == 1:
            row["wrong"] = 1
        return row
    _both(tmp_path, new_fix=wrong_id)
    code, o = _sum(tmp_path, capsys)
    assert code == 1 and any(line.startswith("C3 | G: 別の ID") and "外れ" in line for line in o.out.splitlines())


def test_real_line_turned_isotropic_fails_c5(tmp_path, capsys):
    def turn(s, c, seed, i, row):
        if s == "R":
            row["tag"] = ("iso", 0.0, 0.2, 0.1)
        return row
    _both(tmp_path, new_fix=turn)
    code, o = _sum(tmp_path, capsys)
    assert code == 1 and any(line.startswith("C5 | R: 今が直線と読んだ") and "外れ" in line for line in o.out.splitlines())


def test_a_line_read_that_differs_from_main_fails_c5(tmp_path, capsys):
    def shift(s, c, seed, i, row):
        if s == "R" and i == 0:
            row["dets"] = [(row["dets"][0][0], "line", CORNERS + 0.2)]       # still a line, but not what main read
        return row
    _both(tmp_path, new_fix=shift)
    code, o = _sum(tmp_path, capsys)
    assert code == 1 and any(line.startswith("C5 | 直線と読んだ検出") and "外れ" in line for line in o.out.splitlines())


def test_small_tag_rotation_fails_c7(tmp_path, capsys):
    def worse(s, c, seed, i, row):
        if s == "C7":
            row["tag"] = ("iso", 0.0, 6.0 if i < 4 else 0.2, 0.1)
        return row
    _both(tmp_path, new_fix=worse)
    code, o = _sum(tmp_path, capsys)
    assert code == 1 and any(line.startswith("C7 | ") and "外れ" in line for line in o.out.splitlines())


def test_missing_scene_is_a_data_error(tmp_path, capsys):
    _both(tmp_path)
    p = tmp_path / f"blurkind_new_{SEEDS[0]}_all_p0of1.pkl"
    d = pickle.load(open(p, "rb"))
    d["rows"]["N"] = d["rows"]["N"][:-1]
    pickle.dump(d, open(p, "wb"))
    code, o = _sum(tmp_path, capsys)
    assert code == 2 and "same scenes" in o.err


def test_a_different_image_is_a_data_error(tmp_path, capsys):
    _both(tmp_path, new_fix=lambda s, c, seed, i, row: dict(row, h="x") if (s, i) == ("G", 0) else row)
    code, o = _sum(tmp_path, capsys)
    assert code == 2 and "not the same image" in o.err


def test_swapped_labels_are_a_data_error(tmp_path, capsys):
    _both(tmp_path)
    for seed in SEEDS:
        p = tmp_path / f"blurkind_main_{seed}_all_p0of1.pkl"
        d = pickle.load(open(p, "rb"))
        d["fixed"] = True
        pickle.dump(d, open(p, "wb"))
    code, o = _sum(tmp_path, capsys)
    assert code == 2 and "without the fix" in o.err


def test_one_tree_for_both_labels_is_a_data_error(tmp_path, capsys):
    _both(tmp_path)
    for seed in SEEDS:
        p = tmp_path / f"blurkind_new_{seed}_all_p0of1.pkl"
        d = pickle.load(open(p, "rb"))
        d["src"], d["hash"] = "/main/saddletag/__init__.py", "hash-main"
        pickle.dump(d, open(p, "wb"))
    code, o = _sum(tmp_path, capsys)
    assert code == 2 and "two different trees" in o.err


def test_missing_seed_file_is_a_data_error(tmp_path, capsys):
    _both(tmp_path, seeds=SEEDS[:1])
    code, o = _sum(tmp_path, capsys)
    assert code == 2 and "missing" in o.err


def test_seed_rules(tmp_path, capsys):
    assert E.main(["sum", "--out", str(tmp_path), "--seeds", "123456", "--skip-fp", "--skip-time"]) == 2
    assert "pass --final" in capsys.readouterr().err
    assert E.main(["sum", "--out", str(tmp_path), "--seeds", "8850017", "--final", "--skip-fp", "--skip-time"]) == 2
    assert "already used" in capsys.readouterr().err
    assert E.main(["sum", "--out", str(tmp_path), "--seeds", "777", "777", "--skip-fp", "--skip-time"]) == 2


def test_label_must_match_the_tree(tmp_path, capsys):
    """The tree on the path is this repository's (it has the fix): it cannot be called main."""
    assert "_gate_line" in E.st.Detection.__slots__
    assert E.main(["gen", "--label", "main", "--seeds", "777", "--out", str(tmp_path)]) == 2
    assert "does not match the tree" in capsys.readouterr().err


def _fp_files(out, main_n, new_n, clutter_new=0):
    for lab, n3 in (("main", main_n), ("new", new_n)):
        for seed in SEEDS:
            rows = [("fake3bit", [(1, 4)] if i < n3 else []) for i in range(6)] + [("fake2bit", [])] * 3 + [("clutter", [(2, 0)] if (lab == "new" and i < clutter_new) else []) for i in range(3)]
            pickle.dump(dict(label=lab, seed=seed, src=f"/{lab}/x", hash=f"hash-{lab}", fixed=lab == "new", n=E.FP_N, rows=rows), open(tmp_name(out, lab, seed), "wb"))


def tmp_name(out, lab, seed):
    return pathlib.Path(out) / f"blurkind_fp_{lab}_{seed}.pkl"


def test_false_positives(tmp_path, capsys):
    _both(tmp_path)
    for new_n, clutter, code in ((2, 0, 0), (6, 0, 1), (2, 1, 1)):
        _fp_files(tmp_path, 2, new_n, clutter)
        c, o = (E.main(["sum", "--out", str(tmp_path), "--seeds", *map(str, SEEDS), "--skip-time"]), capsys.readouterr())
        assert c == code, o.out
        assert "\nC6 | " in o.out


def _time_files(out, new_extra=0.0, line_extra=0.0, alternate=True, passes=3):
    for old in pathlib.Path(out).glob("blurkind_time_*.pkl"):
        old.unlink()
    for lab in ("main", "new"):
        for p in range(passes):
            ms = {name: [2.0 + (new_extra if lab == "new" else 0.0) + (line_extra if (lab == "new" and name == "tline") else 0.0)] * E.TIME_PER
                  for name, *_ in E.TIME_CONDS}
            started = p * 10.0 + (lab == "new" if alternate else 100.0 * (lab == "new"))
            pickle.dump(dict(label=lab, src=f"/{lab}/x", hash=f"hash-{lab}", fixed=lab == "new", pass_id=p, started=started, ms=ms, dense={}),
                        open(pathlib.Path(out) / f"blurkind_time_{lab}_{p}.pkl", "wb"))


def test_time(tmp_path, capsys):
    _both(tmp_path)
    _time_files(tmp_path)
    code, o = (E.main(["sum", "--out", str(tmp_path), "--seeds", *map(str, SEEDS), "--skip-fp"]), capsys.readouterr())
    assert code == 0, o.out
    _time_files(tmp_path, line_extra=3.0)
    code, o = (E.main(["sum", "--out", str(tmp_path), "--seeds", *map(str, SEEDS), "--skip-fp"]), capsys.readouterr())
    assert code == 1 and any(line.startswith("C9 | tline") and "外れ" in line for line in o.out.splitlines())


def test_time_needs_alternating_passes_and_enough_of_them(tmp_path, capsys):
    _both(tmp_path)
    _time_files(tmp_path, alternate=False)
    code, o = (E.main(["sum", "--out", str(tmp_path), "--seeds", *map(str, SEEDS), "--skip-fp"]), capsys.readouterr())
    assert code == 2 and "alternate" in o.err
    _time_files(tmp_path, passes=2)
    code, o = (E.main(["sum", "--out", str(tmp_path), "--seeds", *map(str, SEEDS), "--skip-fp"]), capsys.readouterr())
    assert code == 2 and "passes" in o.err


def test_conditions_match_the_scenes_of_eval_dark_edge():
    """The same name, so the same image, as the conditions of #246 that are the same (the names pick the random numbers)."""
    names = {c.name for c in E.ev.CONDS}
    assert E.cond(1, 50, 3.0, 255).name == "m1_50px_b3_bg255" and "m1_50px_b3_bg255" in names
    assert len({c.name for c in E.conds_of("G")}) == 108 and len({c.name for c in E.conds_of("R")}) == 36
    assert len({c.name for c in E.conds_of("N")}) == 54 and len({c.name for c in E.conds_of("C7")}) == 10
    assert all(c.line == 0 for s in ("G", "N", "C7") for c in E.conds_of(s))
