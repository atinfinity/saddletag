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
    monkeypatch.setattr(E, "ISSUE", 248)         # `main` sets it from --issue
    """Few scenes per condition: enough for the file logic, quick."""
    monkeypatch.setattr(E, "PER", 12)
    monkeypatch.setattr(E, "C7_N", 14)
    monkeypatch.setattr(E, "FP_N", 12)
    monkeypatch.setattr(E, "MIRROR_N", 3)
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
    code = E.main(["sum", "--out", str(out), "--seeds", *map(str, seeds), "--skip-fp", "--skip-time", "--skip-de", *extra])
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

    def lose_one(s, c, seed, i, row):
        if s == "G" and c.name == E.conds_of("G")[0].name and i == 0 and seed == 777:
            row["tag"] = None
        return row
    _both(tmp_path, new_fix=lose_one)
    code, o = _sum(tmp_path, capsys)
    assert code == 1 and any(line.startswith("C3 | G: 今読めて") and "外れ" in line for line in o.out.splitlines())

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
    assert E.main(["sum", "--out", str(tmp_path), "--seeds", "123456", "--skip-fp", "--skip-time", "--skip-de"]) == 2
    assert "pass --final" in capsys.readouterr().err
    assert E.main(["sum", "--out", str(tmp_path), "--seeds", "8850017", "--final", "--skip-fp", "--skip-time", "--skip-de"]) == 2
    assert "already used" in capsys.readouterr().err
    assert E.main(["sum", "--out", str(tmp_path), "--seeds", "777", "777", "--skip-fp", "--skip-time", "--skip-de"]) == 2


def test_label_must_match_the_tree(tmp_path, capsys):
    """The tree on the path is this repository's (it has the fix): it cannot be called main."""
    assert "_gate_line" in E.st.Detection.__slots__
    assert E.main(["gen", "--label", "main", "--seeds", "777", "--out", str(tmp_path)]) == 2
    assert "does not match the tree" in capsys.readouterr().err


def _fp_files(out, main_n, new_n, clutter_new=0, mirror=(0, 0), parts=1):
    """The false-positive files, `parts` per label and seed (the rows are dealt out by j % parts)."""
    for f in pathlib.Path(out).glob("blurkind_fp_*.pkl"):
        f.unlink()
    for lab, n3, mir in (("main", main_n, mirror[0]), ("new", new_n, mirror[1])):
        for seed in SEEDS:
            rows = [("fake3bit", [(1, 4)] if i < n3 else []) for i in range(6)] + [("fake2bit", [])] * 3 + [("clutter", [(2, 0)] if (lab == "new" and i < clutter_new) else []) for i in range(3)]
            rows += [("mirror", [(5, 4)] if i < mir else []) for i in range(E.MIRROR_N)]
            for k in range(parts):
                pickle.dump(dict(label=lab, seed=seed, src=f"/{lab}/x", hash=f"hash-{lab}", fixed=lab == "new", n=E.FP_N, mirror_n=E.MIRROR_N, part=(k, parts),
                                 rows=[(j, kd, d) for j, (kd, d) in enumerate(rows) if j % parts == k]),
                            open(pathlib.Path(out) / f"blurkind_fp_{lab}_{seed}_p{k}of{parts}.pkl", "wb"))


def test_false_positives(tmp_path, capsys):
    _both(tmp_path)
    for new_n, clutter, code in ((2, 0, 0), (6, 0, 1), (2, 1, 1)):
        _fp_files(tmp_path, 2, new_n, clutter, parts=2)
        c, o = (E.main(["sum", "--out", str(tmp_path), "--seeds", *map(str, SEEDS), "--skip-time", "--skip-de"]), capsys.readouterr())
        assert c == code, o.out
        assert "\nC6 | " in o.out


def test_mirror_images_count_in_c6(tmp_path, capsys):
    """Mirrored tags: new <= main x 1.1 + 3 (the two seeds together), and a part of the files missing is a data error."""
    _both(tmp_path)
    args = ["sum", "--out", str(tmp_path), "--seeds", *map(str, SEEDS), "--skip-time", "--skip-de"]
    _fp_files(tmp_path, 2, 2, mirror=(0, 3))                 # 6 more in two seeds: 6 > 3
    c, o = E.main(args), capsys.readouterr()
    assert c == 1 and any(line.startswith("C6 | 鏡像") and "外れ" in line for line in o.out.splitlines()), o.out
    _fp_files(tmp_path, 2, 2, mirror=(1, 2))                 # 4 <= 1.1 * 2 + 3
    c, o = E.main(args), capsys.readouterr()
    assert c == 0 and any(line.startswith("C6 | 鏡像") and "合格" in line for line in o.out.splitlines()), o.out
    _fp_files(tmp_path, 2, 2, parts=2)
    next(pathlib.Path(tmp_path).glob("blurkind_fp_new_777_p1of2.pkl")).unlink()
    assert E.main(args) == 2 and "images are missing" in capsys.readouterr().err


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
    code, o = (E.main(["sum", "--out", str(tmp_path), "--seeds", *map(str, SEEDS), "--skip-fp", "--skip-de"]), capsys.readouterr())
    assert code == 0, o.out
    _time_files(tmp_path, line_extra=3.0)
    code, o = (E.main(["sum", "--out", str(tmp_path), "--seeds", *map(str, SEEDS), "--skip-fp", "--skip-de"]), capsys.readouterr())
    assert code == 1 and any(line.startswith("C9 | tline") and "外れ" in line for line in o.out.splitlines())


def test_time_needs_alternating_passes_and_enough_of_them(tmp_path, capsys):
    _both(tmp_path)
    _time_files(tmp_path, alternate=False)
    code, o = (E.main(["sum", "--out", str(tmp_path), "--seeds", *map(str, SEEDS), "--skip-fp", "--skip-de"]), capsys.readouterr())
    assert code == 2 and "alternate" in o.err
    _time_files(tmp_path, passes=2)
    code, o = (E.main(["sum", "--out", str(tmp_path), "--seeds", *map(str, SEEDS), "--skip-fp", "--skip-de"]), capsys.readouterr())
    assert code == 2 and "passes" in o.err


def test_conditions_match_the_scenes_of_eval_dark_edge():
    """The same name, so the same image, as the conditions of #246 that are the same (the names pick the random numbers)."""
    names = {c.name for c in E.ev.CONDS}
    assert E.cond(1, 50, 3.0, 255).name == "m1_50px_b3_bg255" and "m1_50px_b3_bg255" in names
    assert len({c.name for c in E.conds_of("G")}) == 108 and len({c.name for c in E.conds_of("R")}) == 36
    assert len({c.name for c in E.conds_of("N")}) == 54 and len({c.name for c in E.conds_of("C7")}) == 10
    assert all(c.line == 0 for s in ("G", "N", "C7") for c in E.conds_of(s))


# ---------------------------------------------------------------- C8 (the scenes of eval_dark_edge)
def _de_row(c, seed, i, kind="iso", z=0.0, rot=0.3, cerr=0.1, shift=0.0, tag=True, wrong=False):
    fp = (3 if not wrong else 4, 0, 0.99, None if kind == "saddle" else 0.99, (1.0, 0.0 if kind != "line" else 8.0, 0.0), 0.99)
    return dict(cond=c.name, seed=seed, i=i, tid=3, h=f"{c.name}-{seed}-{i}", gt=CORNERS, dets=[(fp, kind, CORNERS + cerr + shift, CORNERS + 1.0)],
                tag=(kind, z, rot, cerr) if tag else None)


def _de_files(out, new_fix=None, main_fix=None, seeds=SEEDS, skip=()):
    fix_m, fix_n = main_fix or (lambda c, seed, i, row: row), new_fix or (lambda c, seed, i, row: row)
    for lab, fix in (("main", fix_m), ("new", fix_n)):
        for seed in seeds:
            rows = [fix(c, seed, i, _de_row(c, seed, i)) for c in E.ev.CONDS for i in range(c.n)]
            pickle.dump(dict(label=lab, seed=seed, src=f"/{lab}/x", hash=f"hash-{lab}", fixed=lab == "new", rows=rows),
                        open(pathlib.Path(out) / f"blurkind_de_{lab}_{seed}_p0of1.pkl", "wb"))


B5 = "m1_50px_b3_bg255"


def _c8(tmp_path, capsys, **kw):
    _both(tmp_path)
    _de_files(tmp_path, **kw)
    code = E.main(["sum", "--out", str(tmp_path), "--seeds", *map(str, SEEDS), "--skip-fp", "--skip-time"])
    return code, capsys.readouterr().out.splitlines()


def _c8_failed(lines, start):
    return any(line.startswith(start) and "外れ" in line for line in lines)


def test_c8_unchanged_data_passes(tmp_path, capsys):
    code, lines = _c8(tmp_path, capsys)
    assert code == 0, "\n".join(lines)
    assert any(line.startswith("C8 B5 | 別の ID") for line in lines) and any(line.startswith("C8 B1 |") for line in lines)


def test_c8_an_isotropic_read_that_moved_fails(tmp_path, capsys):
    def move(c, seed, i, row):
        if c.name == B5 and i == 0:
            row["dets"] = [(row["dets"][0][0], "iso", row["dets"][0][2] + 0.01, row["dets"][0][3])]
        return row
    code, lines = _c8(tmp_path, capsys, new_fix=move)
    assert code == 1 and _c8_failed(lines, "C8 B5 | main が等方"), "\n".join(lines)


def _line_to_iso(z_new, n=12):
    def fix_m(c, seed, i, row):
        if c.name == B5 and i < n:
            return _de_row(c, seed, i, "line", z=-3.0)
        return row

    def fix_n(c, seed, i, row):
        if c.name == B5 and i < n:
            return _de_row(c, seed, i, "iso", z=z_new)
        return row
    return dict(main_fix=fix_m, new_fix=fix_n)


def test_c8_a_small_depth_bias_after_line_to_isotropic_passes_and_a_large_one_fails(tmp_path, capsys):
    code, lines = _c8(tmp_path, capsys, **_line_to_iso(0.2))
    assert not _c8_failed(lines, "C8 B5 |"), "\n".join(lines)
    code, lines = _c8(tmp_path, capsys, **_line_to_iso(0.9))
    assert code == 1 and _c8_failed(lines, f"C8 B5 | {B5}: 直線 → 等方"), "\n".join(lines)


def test_c8_few_tags_of_a_condition_are_pooled(tmp_path, capsys):
    code, lines = _c8(tmp_path, capsys, **_line_to_iso(0.9, n=3))
    assert code == 1 and _c8_failed(lines, "C8 B5 | 10 個未満の条件をまとめた") and not any(line.startswith(f"C8 B5 | {B5}: 直線") for line in lines)


def test_c8_wrong_id_fails_and_newly_read_tags_are_only_reported(tmp_path, capsys):
    def wrong(c, seed, i, row):
        return _de_row(c, seed, i, wrong=True) if c.name == B5 and i == 0 else row
    code, lines = _c8(tmp_path, capsys, new_fix=wrong)
    assert code == 1 and _c8_failed(lines, "C8 B5 | 別の ID")

    def lost_in_main(c, seed, i, row):
        return _de_row(c, seed, i, tag=False) if c.name == B5 and i < 5 else row
    def new_bad(c, seed, i, row):
        return _de_row(c, seed, i, z=5.0, rot=20.0) if c.name == B5 and i < 5 else row
    code, lines = _c8(tmp_path, capsys, main_fix=lost_in_main, new_fix=new_bad)
    assert any(line.startswith(f"C8 B5 | {B5}: 新しく読めたタグ") and "報告だけ" in line and "合格" in line for line in lines), "\n".join(lines)


def test_c8_other_groups_are_judged_against_main(tmp_path, capsys):
    def bias(c, seed, i, row):
        return _de_row(c, seed, i, z=0.5) if "B1" in c.groups else row
    code, lines = _c8(tmp_path, capsys, new_fix=bias)
    assert code == 1 and _c8_failed(lines, "C8 B1 |")


def test_c8_missing_or_swapped_data_is_a_data_error(tmp_path, capsys):
    _both(tmp_path)
    _de_files(tmp_path)
    next(pathlib.Path(tmp_path).glob("blurkind_de_new_778_*.pkl")).unlink()
    assert E.main(["sum", "--out", str(tmp_path), "--seeds", *map(str, SEEDS), "--skip-fp", "--skip-time"]) == 2
    capsys.readouterr()
    _de_files(tmp_path)
    for f in pathlib.Path(tmp_path).glob("blurkind_de_*.pkl"):         # main and new swapped
        d = pickle.load(open(f, "rb"))
        d["fixed"] = not d["fixed"]
        pickle.dump(d, open(f, "wb"))
    assert E.main(["sum", "--out", str(tmp_path), "--seeds", *map(str, SEEDS), "--skip-fp", "--skip-time"]) == 2
    assert "main must be" in capsys.readouterr().err


# ---------------------------------------------------------------- final
def test_final_refuses_bad_seeds_and_the_same_tree(tmp_path, capsys):
    base = ["final", "--out", str(tmp_path / "o"), "--main-src", str(tmp_path / "a"), "--new-src", str(tmp_path / "b")]
    for seeds, extra, msg in (((777, 778, 246801), [], "never used"), ((8850017, 8850041, 8850071), ["--final"], ""),
                              ((777, 778), ["--rehearsal"], "3 seeds"), ((123, 456, 789), ["--rehearsal"], "tuning seeds only"),
                              ((8840013, 1234567, 7654321), [], "already used")):
        assert E.main(base + ["--seeds", *map(str, seeds), *extra]) == 2
        err = capsys.readouterr().err
        assert "DataError" in err and msg in err, err
    assert E.main(["final", "--out", str(tmp_path / "o"), "--main-src", str(tmp_path / "a"), "--new-src", str(tmp_path / "a"), "--rehearsal", "--seeds", "777", "778", "246801"]) == 2
    assert "same folder" in capsys.readouterr().err


def test_seeds_that_are_in_the_results_are_refused(monkeypatch, tmp_path, capsys):
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "x.json").write_text('{"seeds": [4242424, 5555555], "n": 42424242}')
    monkeypatch.setattr(E, "__file__", str(tmp_path / "eval_blur_kind.py"))
    assert E.seeds_in_results([4242424, 42424, 1234567]) == [4242424]
    assert E.main(["sum", "--out", str(tmp_path), "--seeds", "5555555", "--final", "--skip-fp", "--skip-time", "--skip-de"]) == 2
    assert "benchmarks/results" in capsys.readouterr().err


def test_c8_rms_limits_are_per_group_075_and_overall_05(tmp_path, capsys):
    """Main's line read has depth error -3.0 (rms 3.0); new 2.0 is under 0.75 x but over 0.5 x: the group passes, the total fails."""
    code, lines = _c8(tmp_path, capsys, **_line_to_iso(2.0))
    assert not any(line.startswith(f"C8 B5 | {B5}: 直線 → 等方 12 個の奥行きの rms") and "外れ" in line for line in lines)
    assert _c8_failed(lines, "C8 B5 | 全条件の全部") and code == 1


def test_final_makes_the_lock_only_for_the_time_passes_and_removes_it(tmp_path, monkeypatch):
    lock, seen = tmp_path / "LOCK", []

    def fake_run(tasks, jobs, lk):
        seen.extend((t[0].split()[0], lock.exists()) for t in tasks)
    monkeypatch.setattr(E, "run_tasks", fake_run)
    monkeypatch.setattr(E, "sum_cmd", lambda a: 0)
    a, b = tmp_path / "a", tmp_path / "b"
    assert E.main(["final", "--rehearsal", "--seeds", "777", "778", "246801", "--main-src", str(a), "--new-src", str(b), "--out", str(tmp_path / "o"), "--lock", str(lock)]) == 0
    assert all(held == (kind == "time") for kind, held in seen) and any(k == "time" for k, _ in seen) and not lock.exists()


# ---------------------------------------------------------------- #253 (--issue 253: judge253)
def _target(c):
    """The 'target' of #253: margin 1, background 0 or 110, a line of 4, 6 or 8 px."""
    return c.name in E.r_names(1.0, ("0", "110"), (4, 6, 8))


def _both253(out, new_fix=None, main_fix=None, seeds=SEEDS):
    """main reads the target conditions of R as isotropic (a bad pose), new as a line (a good pose); everything else is the same."""
    def main(s, c, seed, i, row):
        if s == "R" and _target(c):
            row = _row(s, c, seed, i, "iso", rot=3.0, z=2.0, cerr=1.0)
        return (main_fix or (lambda *a: a[-1]))(s, c, seed, i, row)

    def new(s, c, seed, i, row):
        row = _row(s, c, seed, i, _kinds(s), rot=0.2, z=0.0, cerr=0.1)
        return (new_fix or (lambda *a: a[-1]))(s, c, seed, i, row)
    for seed in seeds:
        _dump(out, "main", seed, _rows([seed], main))
        _dump(out, "new", seed, _rows([seed], new))


def _sum253(out, capsys, *extra, seeds=SEEDS):
    code = E.main(["sum", "--issue", "253", "--out", str(out), "--seeds", *map(str, seeds), "--skip-fp", "--skip-time", "--skip-de", *extra])
    return code, capsys.readouterr()


def _failed(o, start):
    return any(line.startswith(start) and "外れ" in line for line in o.out.splitlines())


def test_253_isotropic_to_line_passes_and_every_group_is_judged(tmp_path, capsys):
    _both253(tmp_path)
    code, o = _sum253(tmp_path, capsys)
    assert code == 0, o.out
    for cid in ("A1", "A2", "A3", "A4", "A5", "A6", "B1", "B2", "B3", "B4", "B5", "K1", "K2", "K3", "K4", "G1", "N1", "N2", "S1"):
        assert f"\n{cid} | " in o.out, cid
    assert "iso→line" in o.out


def test_253_still_isotropic_fails_a(tmp_path, capsys):
    def keep(s, c, seed, i, row):
        return _row(s, c, seed, i, "iso", rot=3.0, z=2.0, cerr=1.0) if s == "R" and _target(c) else row
    _both253(tmp_path, new_fix=keep)
    code, o = _sum253(tmp_path, capsys)
    assert code == 1 and _failed(o, "A1 | ") and _failed(o, "A3 | ")


def test_253_line_to_isotropic_fails_k4(tmp_path, capsys):
    def turn(s, c, seed, i, row):
        return _row(s, c, seed, i, "iso") if s == "R" and not _target(c) else row
    _both253(tmp_path, new_fix=turn)
    code, o = _sum253(tmp_path, capsys)
    assert code == 1 and _failed(o, "K4 | ")


def test_253_isotropic_read_with_other_corners_fails_k2(tmp_path, capsys):
    def move(s, c, seed, i, row):
        if s == "N" and i == 0 and seed == SEEDS[0]:
            row["dets"] = [(row["dets"][0][0], "iso", row["dets"][0][2] + 0.01)]
        return row
    _both253(tmp_path, new_fix=move)
    code, o = _sum253(tmp_path, capsys)
    assert code == 1 and _failed(o, "K2 | 等方 → 等方")


def test_253_a_line_that_moves_more_than_a_pixel_fails_k3(tmp_path, capsys):
    def move(s, c, seed, i, row):
        if s == "R" and not _target(c) and i == 0 and seed == SEEDS[0]:
            row["dets"] = [(row["dets"][0][0], "line", row["dets"][0][2] + 1.5)]
        return row
    _both253(tmp_path, new_fix=move)
    code, o = _sum253(tmp_path, capsys)
    assert code == 1 and _failed(o, "K3 | 直線 → 直線の四隅")


def test_253_ordinary_tags_read_as_lines_are_limited(tmp_path, capsys):
    def lines(s, c, seed, i, row):
        return _row(s, c, seed, i, "line") if s == "N" and i < 3 else row
    _both253(tmp_path, new_fix=lines)
    code, o = _sum253(tmp_path, capsys)
    assert code == 1 and _failed(o, "N1 | N ("), o.out


def test_253_more_motion_searches_than_twice_fail_s1(tmp_path, capsys):
    def calls(s, c, seed, i, row):
        if s == "N":
            row["calls"] = (3, 3)
        return row
    _both253(tmp_path, new_fix=calls)
    code, o = _sum253(tmp_path, capsys)
    assert code == 1 and _failed(o, "S1 | N:")


def test_253_time_has_the_two_new_conditions(tmp_path, capsys):
    assert [n for n, *_ in E.TIME_CONDS][-2:] == ["tline_m1", "tn30"] and len(E.TIME_CONDS) == 9
    _both253(tmp_path)
    _time_files(tmp_path)
    args = ["sum", "--issue", "253", "--out", str(tmp_path), "--seeds", *map(str, SEEDS), "--skip-fp", "--skip-de"]
    code, o = E.main(args), capsys.readouterr()
    assert code == 0 and "T | tline_m1" in o.out and "T | tn30" in o.out, o.out
    for name, extra, ok in (("tline_m1", 2.0, True), ("tline_m1", 3.0, False), ("tn30", 0.5, True), ("tn30", 1.0, False)):
        for f in pathlib.Path(tmp_path).glob("blurkind_time_new_*.pkl"):
            d = pickle.load(open(f, "rb"))
            d["ms"][name] = [2.0 + extra] * E.TIME_PER
            pickle.dump(d, open(f, "wb"))
        code, o = E.main(args), capsys.readouterr()
        assert (code == 0) == ok and _failed(o, f"T | {name}") == (not ok), (name, extra, o.out)
        _time_files(tmp_path)


def test_253_the_first_issue_still_reads_only_its_seven_time_conditions(tmp_path, capsys):
    _both(tmp_path)
    _time_files(tmp_path)
    code, o = (E.main(["sum", "--out", str(tmp_path), "--seeds", *map(str, SEEDS), "--skip-fp", "--skip-de"]), capsys.readouterr())
    assert code == 0 and "tline_m1" not in o.out and "tn30" not in o.out


def test_253_dark_edge_rows(tmp_path, capsys):
    args = ["sum", "--issue", "253", "--out", str(tmp_path), "--seeds", *map(str, SEEDS), "--skip-fp", "--skip-time"]
    _both253(tmp_path)

    def b9_line(c, seed, i, row):                      # the real straight blur: main reads it as isotropic, new as a line
        return _de_row(c, seed, i, "line", z=0.1, rot=0.2) if "B9" in c.groups else row

    def both(extra=None):
        def fix(c, seed, i, row):
            row = b9_line(c, seed, i, row)
            return extra(c, seed, i, row) if extra else row
        return fix
    _de_files(tmp_path, new_fix=both())
    code, o = E.main(args), capsys.readouterr()
    assert code == 0 and any(line.startswith("D2 | B9") for line in o.out.splitlines()) and any(line.startswith("D1 B5 | 別の ID") for line in o.out.splitlines()), o.out
    _de_files(tmp_path)                                  # nothing changed: B9 is not read as fewer isotropic tags
    code, o = E.main(args), capsys.readouterr()
    assert code == 1 and _failed(o, "D2 | B9: 等方"), o.out

    def to_line(c, seed, i, row):
        return _de_row(c, seed, i, "line", z=0.1, rot=0.2) if c.name == B5 and i < 5 else row
    _de_files(tmp_path, new_fix=both(to_line))
    code, o = E.main(args), capsys.readouterr()
    assert code == 0 and "等方 → 直線に変わった検出" in o.out, o.out

    def move(c, seed, i, row):
        if c.name == B5 and i == 0:
            row["dets"] = [(row["dets"][0][0], "iso", row["dets"][0][2] + 0.01, row["dets"][0][3])]
        return row
    _de_files(tmp_path, new_fix=both(move))
    code, o = E.main(args), capsys.readouterr()
    assert code == 1 and _failed(o, "D1 B5 | main が等方"), o.out


def test_253_the_label_is_told_by_motion_from_dark(monkeypatch, tmp_path, capsys):
    """For #253 main also has `_gate_line`: the tree with `MOTION_FROM_DARK` is new (this repository's is)."""
    assert hasattr(E.st, "MOTION_FROM_DARK")
    assert E.main(["tree", "--issue", "253", "--label", "main", "--out", str(tmp_path)]) == 2
    assert "does not match the tree" in capsys.readouterr().err
    assert E.main(["tree", "--issue", "253", "--label", "new", "--out", str(tmp_path)]) == 0
    monkeypatch.delattr(E.st, "MOTION_FROM_DARK")
    assert E.main(["tree", "--issue", "253", "--label", "main", "--out", str(tmp_path)]) == 0
    capsys.readouterr()


def test_the_one_command_check_plans_every_stage_and_keeps_the_limits(tmp_path, capsys):
    """#253: 最終確認を 1 つの命令で流す（check_line_blur.py）。段の順番、同時 3 本まで、時間の前に単独を待つこと、調整用でない乱数のときの許可を確かめる。"""
    import check_line_blur as C
    base = ["--main-src", str(tmp_path / "m"), "--new-src", str(tmp_path / "n"), "--out", str(tmp_path / "o"), "--pose-seeds", "1", "2", "3", "4", "5",
            "--bend-seeds", "1", "2", "3", "--blur-seeds", "6", "7", "8", "9", "10", "--dry"]
    assert C.main(base + ["--rehearsal", "--lock", "L"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert [ln.split("]")[0] for ln in lines] == ["[pose_cov 回す", "[pose_cov 回す（曲がった紙）", "[pose_cov 判定", "[blur-kind と時間"]
    assert "--what single occ layout line layoutbg dark tgt shade" in lines[0] and "--jobs 3" in lines[0] and "--allow-seed" not in lines[0]
    assert "--what bend" in lines[1] and "--seeds 1 2 3" in lines[1]
    assert "--kind-changes" in lines[2] and "--bend-seeds 1 2 3" in lines[2] and "--tuning" not in lines[2]
    assert "--wait-alone" in lines[3] and "--lock L" in lines[3] and "--rehearsal" in lines[3] and "--issue 253" in lines[3] and "--seeds 6 7 8 9 10" in lines[3]
    assert C.main(base) == 0                                                         # 調整用でない乱数: 許可を付ける
    lines = capsys.readouterr().out.strip().splitlines()
    assert "--allow-seed" in lines[0] and "--allow-seed" in lines[1] and "--rehearsal" not in lines[3]
    with pytest.raises(SystemExit):
        C.main(base[:-1] + ["--pose-seeds", "1", "2"])                                # 乱数は 5 つ
    (tmp_path / "o").mkdir()
    (tmp_path / "o" / "old.txt").write_text("x")
    with pytest.raises(SystemExit):
        C.main(base)                                                                  # 前の結果の入った dir は使わない


def test_wait_alone_waits_for_other_python_processes(monkeypatch):
    calls = iter([["python other.py"], ["python other.py"], [], [], [], [], [], [], []])
    monkeypatch.setattr(E, "other_python", lambda: next(calls))
    monkeypatch.setattr(E.time, "sleep", lambda s: None)
    E.wait_alone(quiet=3)
    assert next(calls, None) == []                                                   # 2 回待って、静かな 3 回で出た（残りは 4 つ）


# ---------------------------------------------------------------- #263: isotropic or line -> saddle (K5, D1 B5), hamming (K6)
def _failed_ids(o):
    return sorted({line.split(" | ")[0] for line in o.out.splitlines() if " | " in line and line.rstrip().split(" | ")[-2:-1] == ["外れ"]})


def _with(row, kind=None, ham=None, extra=()):
    """The one detection of `row` with another kind and/or hamming; `extra` dets are added (new tree: a det main did not read)."""
    fp, k, cs = row["dets"][0]
    fp = (fp[0], fp[1] if ham is None else ham) + tuple(fp[2:])
    row["dets"] = [(fp, k if kind is None else kind, cs)] + list(extra)
    return row


def _gained(tid, ham):
    fp = (tid, ham, 0.99, 0.99, (1.0, 0.0, 0.0), 0.99)
    return (fp, "iso", CORNERS + 5.0)


def _first(s, c, seed, i, name):
    return s == name and i == 0 and seed == SEEDS[0] and c.name == E.conds_of(s)[0].name


def test_263_the_good_data_has_k5_k6_and_passes(tmp_path, capsys):
    _both253(tmp_path)
    code, o = _sum253(tmp_path, capsys)
    assert code == 0 and "\nK5 | " in o.out and "\nK6 | " in o.out and _failed_ids(o) == [], o.out


def test_263_k5_an_isotropic_read_that_becomes_a_saddle_point_fails(tmp_path, capsys):
    def to_saddle(s, c, seed, i, row):
        return _row(s, c, seed, i, "saddle") if _first(s, c, seed, i, "N") else row
    _both253(tmp_path, new_fix=to_saddle)
    code, o = _sum253(tmp_path, capsys)
    assert code == 1 and _failed_ids(o) == ["K5"], o.out


def test_263_k5_a_line_read_that_becomes_a_saddle_point_fails(tmp_path, capsys):
    def to_saddle(s, c, seed, i, row):
        return _row(s, c, seed, i, "saddle") if s == "R" and not _target(c) and i == 0 and seed == SEEDS[0] else row
    _both253(tmp_path, new_fix=to_saddle)
    code, o = _sum253(tmp_path, capsys)
    assert "K5" in _failed_ids(o) and code == 1, o.out


def test_263_k5_needs_isotropic_or_line_reads_to_compare(tmp_path, capsys):
    def none(s, c, seed, i, row):
        row["dets"], row["tag"] = [], None
        return row
    _both253(tmp_path, new_fix=none, main_fix=none)
    code, o = _sum253(tmp_path, capsys)
    assert "K5" in _failed_ids(o) and "K6" in _failed_ids(o), o.out


def test_263_k6_a_tag_that_needs_a_correction_it_did_not_need_fails(tmp_path, capsys):
    """hamming 0 -> 1 (the kind changes too, so K2 and K3 do not see it) loses the tag for a user who allows no correction."""
    def ham1(s, c, seed, i, row):
        return _with(_row(s, c, seed, i, "line"), ham=1) if _first(s, c, seed, i, "G") else row
    _both253(tmp_path, new_fix=ham1)
    code, o = _sum253(tmp_path, capsys)
    assert code == 1 and _failed_ids(o) == ["K6"], o.out
    assert "h0 失う 1 得る 0" in o.out


def test_263_k6_passes_when_the_same_user_gets_a_tag_main_did_not_read(tmp_path, capsys):
    """得るのは、main がその場面で読んでいない見せたタグだけ（別の場面で main が ID 3 を読めなかった）。"""
    def lose(s, c, seed, i, row):
        return _with(_row(s, c, seed, i, "line"), ham=1) if _first(s, c, seed, i, "G") else row

    def main_misses(s, c, seed, i, row):
        if s == "G" and c.name == E.conds_of(s)[0].name and seed == SEEDS[0] and i == 1:
            row["dets"], row["tag"] = [], None
        return row
    _both253(tmp_path, new_fix=lose, main_fix=main_misses)
    code, o = _sum253(tmp_path, capsys)
    assert code == 0 and "h0 失う 1 得る 1、h1 失う 0 得る 1" in o.out, o.out


def test_263_k6_a_second_detection_of_an_id_main_reads_does_not_pay_for_a_loss(tmp_path, capsys):
    """レビュー: main も ID 3 を読んでいる場面に ID 3 をもう 1 つ足しても、失う 1 件は打ち消せない（2 重検出は得るに数えない）。"""
    def lose_and_double(s, c, seed, i, row):
        if _first(s, c, seed, i, "G"):
            return _with(_row(s, c, seed, i, "line"), ham=1, extra=[_gained(3, 0)])
        return row
    _both253(tmp_path, new_fix=lose_and_double)
    code, o = _sum253(tmp_path, capsys)
    assert code == 1 and "K6" in _failed_ids(o) and "h0 失う 1 得る 0" in o.out, o.out


def test_263_k6_counts_the_larger_hamming_when_an_id_is_gained_twice(tmp_path, capsys):
    def lose(s, c, seed, i, row):
        if _first(s, c, seed, i, "G"):
            return _with(_row(s, c, seed, i, "line"), ham=1)
        if s == "G" and c.name == E.conds_of(s)[0].name and seed == SEEDS[0] and i == 1:
            row["dets"] = [row["dets"][0], _gained(3, 1)]                             # 同じ ID の 2 つ（hamming 0 と 1）。main はこの場面で何も読まない
        return row

    def main_misses(s, c, seed, i, row):
        if s == "G" and c.name == E.conds_of(s)[0].name and seed == SEEDS[0] and i == 1:
            row["dets"], row["tag"] = [], None
        return row
    _both253(tmp_path, new_fix=lose, main_fix=main_misses)
    code, o = _sum253(tmp_path, capsys)
    assert code == 1 and "K6" in _failed_ids(o) and "h0 失う 1 得る 0、h1 失う 0 得る 1" in o.out, o.out


def test_263_k6_counts_the_dark_edge_pairs_too(tmp_path, capsys):
    """暗い縁の場面で 0 → 1 になると K6 が落ちる（ham_balance から暗い縁を外すと、この対照は通ってしまう）。"""
    args = ["sum", "--issue", "253", "--out", str(tmp_path), "--seeds", *map(str, SEEDS), "--skip-fp", "--skip-time"]
    _both253(tmp_path)

    def ham1(c, seed, i, row):
        if "B9" in c.groups:
            row = _de_row(c, seed, i, "line", z=0.1, rot=0.2)
        if c.name == E.ev.CONDS[0].name and seed == SEEDS[0] and i == 0:
            fp, k, *rest = row["dets"][0]
            row["dets"] = [((fp[0], 1) + tuple(fp[2:]), k, *rest)]
        return row
    _de_files(tmp_path, new_fix=ham1)
    code, o = E.main(args), capsys.readouterr()
    k6 = [ln for ln in o.out.splitlines() if ln.startswith("K6 | ") and "(参考)" not in ln]
    assert code == 1 and len(k6) == 1 and "暗い縁を含む" in k6[0] and "h0 失う 1 得る 0" in k6[0] and "外れ" in k6[0], o.out
    assert any("(参考) 失う: de " in ln for ln in o.out.splitlines())


def test_263_k6_counts_only_the_shown_tag_as_gained_and_h1_too(tmp_path, capsys):
    def ham1(s, c, seed, i, row):
        if _first(s, c, seed, i, "G"):
            return _with(_row(s, c, seed, i, "line"), ham=1, extra=[_gained(4, 0)])       # another id: not counted
        return row
    _both253(tmp_path, new_fix=ham1)
    code, o = _sum253(tmp_path, capsys)
    assert code == 1 and "K6" in _failed_ids(o), o.out

    def ham2(s, c, seed, i, row):
        return _with(_row(s, c, seed, i, "line"), ham=2) if _first(s, c, seed, i, "G") else row
    _both253(tmp_path, main_fix=lambda s, c, seed, i, row: _with(row, ham=1) if _first(s, c, seed, i, "G") else row, new_fix=ham2)
    code, o = _sum253(tmp_path, capsys)
    assert code == 1 and "K6" in _failed_ids(o) and "h1 失う 1 得る 0" in o.out, o.out


def test_263_dark_edge_isotropic_to_saddle_fails_d1_b5_and_the_line_report_stays(tmp_path, capsys):
    args = ["sum", "--issue", "253", "--out", str(tmp_path), "--seeds", *map(str, SEEDS), "--skip-fp", "--skip-time"]
    _both253(tmp_path)

    def b9_line(c, seed, i, row):
        return _de_row(c, seed, i, "line", z=0.1, rot=0.2) if "B9" in c.groups else row

    def to_saddle(c, seed, i, row):
        row = b9_line(c, seed, i, row)
        return _de_row(c, seed, i, "saddle") if c.name == B5 and i < 2 else row
    _de_files(tmp_path, new_fix=to_saddle)
    code, o = E.main(args), capsys.readouterr()
    lines = o.out.splitlines()
    assert code == 1 and _failed(o, "D1 B5 | main が等方・直線と読み新がサドル点"), o.out
    assert any(line.startswith("D1 B5 | 等方 → 直線に変わった検出") for line in lines)        # the report row is still there

    def keep(c, seed, i, row):
        return b9_line(c, seed, i, row)
    _de_files(tmp_path, new_fix=keep)
    code, o = E.main(args), capsys.readouterr()
    assert not _failed(o, "D1 B5 | main が等方・直線と読み新がサドル点") and any(line.startswith("D1 B5 | main が等方・直線と読み新がサドル点") for line in o.out.splitlines()), o.out


def test_the_tree_is_still_told_apart_while_gen_counts_the_calls(monkeypatch):
    """`gen` replaces `st._dense` (`Calls`) before it stamps its data: the stamp must look at the function as imported."""
    def old_dense(g, sigma):
        return g.dark_on(sigma)

    monkeypatch.setattr(E, "ISSUE", 262)
    monkeypatch.setattr(E, "_DENSE", old_dense)
    monkeypatch.setattr(E.st, "_dense", E.st._dense)                                    # put back after the test
    monkeypatch.setattr(E.st._Model, "motion_search", E.st._Model.motion_search)
    E.Calls()
    assert not E.stamp()["fixed"]
