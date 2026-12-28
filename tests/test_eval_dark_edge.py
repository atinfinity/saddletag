"""benchmarks/eval_dark_edge.py: the judgement must never pass on missing, thin or mixed-up data. All data here is made by hand."""
import importlib.util
import pathlib
import pickle

import numpy as np
import pytest

_B = pathlib.Path(__file__).resolve().parents[1] / "benchmarks"
_spec = importlib.util.spec_from_file_location("eval_dark_edge", _B / "eval_dark_edge.py")
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)

SEEDS = E.TUNING_SEEDS[:2]
PER = 6      # scenes per condition: enough for the file logic (B9 wants 10 tags over two seeds), small enough to be quick


def _row(c, seed, i, zerr=0.0, move=0.2, kind="iso"):
    corners = np.array([[0.0, 0], [10, 0], [10, 10], [0, 10]])
    return dict(cond=c.name, seed=seed, i=i, tid=3, h=f"{c.name}-{seed}-{i}",
                gt=corners, dets=[((3, 0, 1.0, 0.1, (1.0, 0.0), 0.0), kind, corners, corners + 1)], tag=(kind, zerr, 0.5, 0.05)), move


def _rows(seeds, label, per=PER, zerr=0.0, move=0.2, kind="iso", conds=None):
    rows = []
    for s in seeds:
        for c in (conds or E.CONDS):
            for i in range(per):
                r, mv = _row(c, s, i, zerr, move, kind)
                if label == "new":
                    cs = r["dets"][0][2] + mv
                    r["dets"] = [(r["dets"][0][0], kind, cs, r["dets"][0][3] + mv)]
                rows.append(r)
    return rows


def _dump(out, label, seed, rows, src=None, name=None):
    pickle.dump(dict(label=label, seed=seed, src=src or f"/{label}/saddletag/__init__.py", hash=f"hash-{label}", dark=label == "new", n_per=None, rows=[r for r in rows if r["seed"] == seed]),
                open(pathlib.Path(out) / (name or f"dark_{label}_{seed}_p0of1.pkl"), "wb"))


def _times(out, passes=3, new_extra=(0.0, 0.0, 0.0, 0.0), dense_saddle=0, seed=None, srcs=("/main/x", "/new/x"), alternate=True):
    for lab, src in zip(("main", "new"), srcs):
        for p in range(passes):
            ms, dense = {}, {}
            for (name, *_), ex in zip(E.TIME_CONDS, new_extra if lab == "new" else (0.0,) * 4):
                base = 1.0 if name == "tsaddle" else 2.0
                ms[name] = [base + ex] * E.TIME_PER if name != "tsaddle" else [base * (1 + ex)] * E.TIME_PER
                dense[name] = dense_saddle if name == "tsaddle" else E.TIME_PER
            ms["tbend"], dense["tbend"] = [3.0] * E.TIME_PER, 5
            pickle.dump(dict(label=lab, seed=seed or SEEDS[0], src=src, hash=f"hash-{lab}", dark=lab == "new", started=p * 10.0 + (lab == "new" if alternate else 100.0 * (lab == "new")),
                             pass_id=p, ms=ms, dense=dense), open(pathlib.Path(out) / f"dark_time_{lab}_{p}.pkl", "wb"))


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    """A directory with good data of SEEDS; copied per test."""
    d = tmp_path_factory.mktemp("good")
    for s in SEEDS:
        _dump(d, "main", s, _rows([s], "main"))
        _dump(d, "new", s, _rows([s], "new"))
    _times(d)
    return d


@pytest.fixture
def out(good, tmp_path):
    for f in good.iterdir():
        (tmp_path / f.name).write_bytes(f.read_bytes())
    return tmp_path


def _sum(out, *more, seeds=SEEDS, skip_time=False):
    a = ["sum", "--out", str(out), "--seeds", *map(str, seeds), *more]
    return E.main(a + (["--skip-time"] if skip_time else []))


def _rewrite(out, label, seed, fn):
    f = next(pathlib.Path(out).glob(f"dark_{label}_{seed}_*.pkl"))
    d = pickle.load(open(f, "rb"))
    fn(d)
    pickle.dump(d, open(f, "wb"))


# ---- the pass / fail --------------------------------------------------------------------------------------------

def test_good_data_passes(out):
    assert _sum(out) == 0


def test_a_bias_over_the_limit_fails(out):
    def worse(d):
        for r in d["rows"]:
            if r["cond"].startswith("m1_50px_b0.6_bg0"):
                r["tag"] = ("iso", 0.5, 0.5, 0.05)
    _rewrite(out, "new", SEEDS[0], worse)
    _rewrite(out, "new", SEEDS[1], worse)
    assert _sum(out) == 1


def test_a_big_corner_move_is_only_reported_with_the_errors(out, capsys):
    def far(d):
        r = d["rows"][0]
        f, k, c, s_ = r["dets"][0]
        r["dets"][0] = (f, k, c + 0.9, s_)
    _rewrite(out, "new", SEEDS[0], far)
    assert _sum(out) == 0
    t = capsys.readouterr().out
    assert "B6 参考" in t and "正解との誤差 0.000 -> " in t


def _worse(out, share, by=0.3, conds=("m1_50px_b0.6_bg0",)):
    """In each condition of `conds`, `share` of the tags (of both seeds) get a corner error `by` px larger."""
    for seed in SEEDS:
        def w(d):
            rs = [r for r in d["rows"] if r["cond"] in conds and r["tag"]]
            for r in rs[:int(round(share * len(rs)))]:
                r["tag"] = (r["tag"][0], r["tag"][1], r["tag"][2], r["tag"][3] + by)
        _rewrite(out, "new", seed, w)


def test_a_few_tags_much_worse_in_the_corners_is_allowed_to_one_percent_rounded_up(out):
    n = 2 * PER                      # tags of this condition
    _worse(out, 1 / n)               # one tag: ceil(1% of 12) = 1
    assert _sum(out) == 0


def test_two_tags_much_worse_in_the_corners_fail(out, capsys):
    _worse(out, 2 / (2 * PER))
    assert _sum(out) == 1
    assert "B10" in capsys.readouterr().out


def test_a_worse_90th_percentile_of_the_corner_error_fails(out):
    def w(d):
        for r in d["rows"]:
            if r["cond"] == "m1_50px_b0.6_bg0":
                r["tag"] = (r["tag"][0], r["tag"][1], r["tag"][2], r["tag"][3] + 0.05)      # under 0.1 px each, but over +0.02 at the 90% point
    for seed in SEEDS:
        _rewrite(out, "new", seed, w)
    assert _sum(out) == 1


def test_b10_with_few_tags_shows_the_numbers_and_does_not_judge(out, capsys):
    def few(d):
        for r in d["rows"]:
            if r["cond"] == "m1_50px_b0.6_bg0":
                r["tag"] = ("iso", 0.0, 0.5, 0.05 + (5.0 if r["i"] == 0 else 0.0)) if r["i"] < 2 else None
    for lab in ("main", "new"):
        for seed in SEEDS:
            _rewrite(out, lab, seed, few)
    _worse(out, 0.5, by=3.0)
    code = _sum(out, skip_time=True)
    t = capsys.readouterr().out
    line = next(x for x in t.splitlines() if x.startswith("| B10 | m1_50px_b0.6_bg0 |"))
    assert code == 0 and "参考" in line and "n 4" in line and "悪化 2 個" in line


def test_old_data_without_the_true_corners_is_refused(out):
    _rewrite(out, "main", SEEDS[0], lambda d: d["rows"][0].pop("gt"))
    assert _sum(out) == 2


def test_a_saddle_move_alone_is_only_reported(out, capsys):
    def far(d):
        r = d["rows"][0]
        f, k, c, s = r["dets"][0]
        r["dets"][0] = (f, k, c, s + 0.9)
    _rewrite(out, "new", SEEDS[0], far)
    assert _sum(out) == 0
    assert "鞍点は最大 1.10" in capsys.readouterr().out


def test_a_different_detection_fails(out):
    def other(d):
        r = d["rows"][0]
        f, k, c, s = r["dets"][0]
        r["dets"][0] = ((f[0], f[1], f[2] + 1e-9) + f[3:], k, c, s)
    _rewrite(out, "new", SEEDS[0], other)
    assert _sum(out) == 1


def test_a_changed_non_dense_corner_fails(out):
    def sad(d):
        for r in d["rows"][:3]:
            r["dets"] = [(f, "saddle", c, s) for f, k, c, s in r["dets"]]
    _rewrite(out, "main", SEEDS[0], sad)
    _rewrite(out, "new", SEEDS[0], sad)          # both saddle-only, but new moved its corners by 0.2
    assert _sum(out) == 1


def test_too_slow_fails(out):
    for f in out.glob("dark_time_*"):
        f.unlink()
    _times(out, new_extra=(1.0, 0.0, 0.0, 0.0))
    assert _sum(out) == 1


def test_the_saddle_only_image_is_checked_to_be_saddle_only(out):
    for f in out.glob("dark_time_*"):
        f.unlink()
    _times(out, dense_saddle=1)
    assert _sum(out) == 2


# ---- data that must not be judged -------------------------------------------------------------------------------

def test_empty_directory(tmp_path):
    assert _sum(tmp_path) == 2


def test_a_missing_seed(out):
    for f in out.glob(f"dark_new_{SEEDS[1]}_*"):
        f.unlink()
    assert _sum(out) == 2


def test_a_seed_not_asked_for_is_an_error_without_final(out):
    assert _sum(out, seeds=(8850017,)) == 2
    assert _sum(out, seeds=(1,)) == 2


def test_a_scene_in_two_files(out):
    d = pickle.load(open(next(out.glob(f"dark_main_{SEEDS[0]}_*")), "rb"))
    pickle.dump(d, open(out / f"dark_main_{SEEDS[0]}_again.pkl", "wb"))
    assert _sum(out) == 2


def test_the_same_tree_for_both(out):
    _rewrite(out, "new", SEEDS[0], lambda d: d.update(src="/main/saddletag/__init__.py"))
    _rewrite(out, "new", SEEDS[1], lambda d: d.update(src="/main/saddletag/__init__.py"))
    assert _sum(out) == 2


def test_two_trees_in_one_side(out):
    _rewrite(out, "new", SEEDS[1], lambda d: d.update(src="/other/saddletag/__init__.py"))
    assert _sum(out) == 2


def test_not_the_same_image(out):
    def h(d):
        d["rows"][5]["h"] = "x"
    _rewrite(out, "new", SEEDS[0], h)
    assert _sum(out) == 2


def test_not_the_same_scenes(out):
    _rewrite(out, "new", SEEDS[0], lambda d: d.update(rows=d["rows"][:-1]))
    assert _sum(out) == 2


def test_a_condition_missing_for_a_seed(out):
    name = E.CONDS[3].name
    for lab in ("main", "new"):
        _rewrite(out, lab, SEEDS[0], lambda d: d.update(rows=[r for r in d["rows"] if r["cond"] != name]))
    assert _sum(out) == 2


def test_a_hole_in_the_image_numbers(out):
    for lab in ("main", "new"):
        _rewrite(out, lab, SEEDS[0], lambda d: d.update(rows=[r for r in d["rows"] if not (r["cond"] == E.CONDS[0].name and r["i"] == 0)]))
    assert _sum(out) == 2


def test_a_file_with_the_wrong_label_or_seed(out):
    _rewrite(out, "new", SEEDS[0], lambda d: d.update(label="main"))
    assert _sum(out) == 2


def test_no_isotropic_tag_where_one_is_needed(out):
    for lab in ("main", "new"):
        for s in SEEDS:
            _rewrite(out, lab, s, lambda d: [r.update(tag=("saddle", 0.0, 0.5)) if r["cond"] == "m1_50px_b0.6_bg0" else None for r in d["rows"]])
            _rewrite(out, lab, s, lambda d: [r.update(dets=[(f, "saddle", c, s_) for f, k, c, s_ in r["dets"]]) if r["cond"] == "m1_50px_b0.6_bg0" else None for r in d["rows"]])
    assert _sum(out) == 2


def test_every_tag_missing(out):
    for lab in ("main", "new"):
        for s in SEEDS:
            _rewrite(out, lab, s, lambda d: [r.update(tag=None) for r in d["rows"]])
    assert _sum(out) == 2


def test_nothing_to_judge_in_b5_and_b9(out):
    for lab in ("main", "new"):
        for s in SEEDS:
            _rewrite(out, lab, s, lambda d: [r.update(tag=("line", 0.0, 0.5)) if "B5" in E.BY_NAME[r["cond"]].groups or "B9" in E.BY_NAME[r["cond"]].groups else None for r in d["rows"]])
    # the B1-B4 conditions are the B5 ones: the first error to come is a missing isotropic tag
    assert _sum(out) == 2


def test_b9_with_few_tags_is_not_judged(out):
    def few(d):
        for r in d["rows"]:
            if "B9" in E.BY_NAME[r["cond"]].groups and r["i"] > 0:
                r["tag"] = ("line", 0.0, 0.5)
    _rewrite(out, "main", SEEDS[0], few)
    _rewrite(out, "new", SEEDS[0], few)
    _rewrite(out, "main", SEEDS[1], few)
    _rewrite(out, "new", SEEDS[1], few)
    assert _sum(out) == 2      # nothing in B9 left to judge: never a pass


def test_missing_or_thin_time_data(out):
    for f in sorted(out.glob("dark_time_new_*"))[1:]:
        f.unlink()
    assert _sum(out) == 2
    for f in out.glob("dark_time_*"):
        f.unlink()
    assert _sum(out) == 2
    assert _sum(out, skip_time=True) == 0


def test_time_files_of_the_same_tree(out):
    for f in out.glob("dark_time_new_*"):
        d = pickle.load(open(f, "rb"))
        d["src"] = "/main/x"
        pickle.dump(d, open(f, "wb"))
    assert _sum(out) == 2


# ---- --final: hand-made data only -------------------------------------------------------------------------------

def _full(d, drop=0):
    """Hand-made data of the three final seeds with every scene of every condition (drop: scenes left out of each)."""
    for s in E.FINAL_SEEDS:
        for lab in ("main", "new"):
            _dump(d, lab, s, [r for c in E.CONDS for r in _rows([s], lab, per=c.n - drop, conds=[c])])
    return d


@pytest.fixture(scope="module")
def final_dir(tmp_path_factory):
    d = _full(tmp_path_factory.mktemp("final"))
    _times(d, seed=E.FINAL_SEEDS[0])
    return d


def _fcopy(final_dir, tmp_path):
    for f in final_dir.iterdir():
        (tmp_path / f.name).write_bytes(f.read_bytes())
    return tmp_path


def test_final_seeds_need_final_flag(final_dir):
    assert _sum(final_dir, seeds=E.FINAL_SEEDS) == 2


def test_final_needs_every_scene_of_every_condition(tmp_path):
    _full(tmp_path, drop=1)
    _times(tmp_path, seed=E.FINAL_SEEDS[0])
    assert _sum(tmp_path, "--final", seeds=E.FINAL_SEEDS) == 2
    assert _sum(tmp_path, seeds=E.FINAL_SEEDS) == 2           # and without the flag the seeds are refused


def test_final_needs_the_three_seeds(tmp_path):
    assert _sum(tmp_path, "--final", seeds=E.FINAL_SEEDS[:2]) == 2
    assert _sum(tmp_path, "--final", seeds=E.TUNING_SEEDS) == 2


def test_final_does_not_take_skip_time(final_dir, tmp_path):
    assert _sum(_fcopy(final_dir, tmp_path), "--final", seeds=E.FINAL_SEEDS, skip_time=True) == 2


def test_final_with_all_data_can_pass(final_dir, tmp_path):
    assert _sum(_fcopy(final_dir, tmp_path), "--final", seeds=E.FINAL_SEEDS) == 0


def test_no_dense_isotropic_detection_to_compare_in_b6(out):
    for lab in ("main", "new"):
        for s in SEEDS:
            _rewrite(out, lab, s, lambda d: [r.update(dets=[(f, "line", c, s_) for f, k, c, s_ in r["dets"]]) for r in d["rows"]])
    assert _sum(out) == 2


def test_gen_refuses_a_non_tuning_seed_without_final(tmp_path):
    assert E.main(["gen", "--label", "main", "--seeds", "8850017", "--out", str(tmp_path), "--cond", E.CONDS[0].name, "--per", "1"]) == 2
    assert not list(tmp_path.iterdir())


def test_gen_and_time_refuse_a_split_that_selects_nothing(tmp_path):
    assert E.main(["gen", "--label", "main", "--seeds", "777", "--out", str(tmp_path), "--cond", "nope"]) == 2
    assert E.main(["gen", "--label", "main", "--seeds", "777", "--out", str(tmp_path), "--part", "3/2"]) == 2


def _rewrite_all(out, label, f):
    for seed in SEEDS:
        _rewrite(out, label, seed, f)


def test_swapped_labels_are_refused(out):
    _rewrite_all(out, "main", lambda d: d.update(dark=True))
    _rewrite_all(out, "new", lambda d: d.update(dark=False))
    assert _sum(out, skip_time=True) == 2


def test_two_trees_with_the_same_content_are_refused(out):
    _rewrite_all(out, "new", lambda d: d.update(hash="hash-main"))
    assert _sum(out, skip_time=True) == 2


def test_data_without_a_stamp_is_refused(out):
    _rewrite_all(out, "new", lambda d: d.pop("hash"))
    assert _sum(out, skip_time=True) == 2


def _retime(out, f):
    for fn in out.glob("dark_time_*"):
        d = pickle.load(open(fn, "rb"))
        f(d)
        pickle.dump(d, open(fn, "wb"))


def test_time_files_with_swapped_labels_are_refused(out):
    _retime(out, lambda d: d.update(dark=d["label"] == "main"))
    assert _sum(out) == 2


def test_passes_not_run_alternately_are_refused(out):
    for f in out.glob("dark_time_*"):
        f.unlink()
    _times(out, alternate=False)
    assert _sum(out) == 2


def test_time_files_without_the_start_are_refused(out):
    _retime(out, lambda d: d.pop("started"))
    assert _sum(out) == 2


# ---- B11: the rotation error of small tags (median, and how many are over 5 degrees) ---------------------------------

_B11 = [c.name for c in E.CONDS if "B11" in c.groups]


def _b11_tags(out, label, rots):
    """Give the tags of the first B11 condition the rotation errors `rots` (one per scene, same for both seeds)."""
    def f(d):
        for r in d["rows"]:
            if r["cond"] == _B11[0] and r["i"] < len(rots):
                r["tag"] = ("iso", 0.0, rots[r["i"]], 0.05)
    _rewrite_all(out, label, f)


def _line(out, capsys):
    code = _sum(out, skip_time=True)
    t = capsys.readouterr().out
    return code, next(x for x in t.splitlines() if x.startswith(f"| B11 | {_B11[0]} |"))


def test_b11_has_the_small_tag_conditions_with_many_images():
    assert len(_B11) == 5 and all(E.BY_NAME[n].n == E.B11_N and E.BY_NAME[n].margin == 1.0 and E.BY_NAME[n].bg == "110" for n in _B11)
    assert {(E.BY_NAME[n].px, E.BY_NAME[n].blur) for n in _B11} == {(20, 0.6), (20, 1.0), (30, 0.6), (30, 1.0), (30, 1.5)}


def test_b11_passes_when_the_rotation_is_as_good(out, capsys):
    _b11_tags(out, "main", [0.5, 0.5, 0.5, 0.5, 9.0, 0.5])
    _b11_tags(out, "new", [0.5, 0.5, 0.5, 0.5, 9.0, 0.5])
    code, line = _line(out, capsys)
    assert code == 0 and "合格" in line and "5° 超 2" in line


def test_b11_fails_when_the_median_is_worse(out, capsys):
    _b11_tags(out, "main", [0.5] * 6)
    _b11_tags(out, "new", [0.6] * 6)
    code, line = _line(out, capsys)
    assert code == 1 and "不合格" in line


def test_b11_allows_a_median_a_little_worse(out, capsys):
    _b11_tags(out, "main", [0.5] * 6)
    _b11_tags(out, "new", [0.52] * 6)
    assert _line(out, capsys)[0] == 0


def test_b11_fails_when_more_tags_are_over_5_degrees(out, capsys):
    _b11_tags(out, "main", [0.5] * 6)
    _b11_tags(out, "new", [0.5, 0.5, 0.5, 9.0, 9.0, 9.0])      # 6 of them in the two seeds; the limit is 0 * 1.1 + 2
    code, line = _line(out, capsys)
    assert code == 1 and "不合格" in line


def test_b11_allows_a_few_more_over_5_degrees(out, capsys):
    _b11_tags(out, "main", [0.5] * 6)
    _b11_tags(out, "new", [0.5, 0.5, 0.5, 0.5, 0.5, 9.0])      # 2 in the two seeds: one more per seed is allowed
    assert _line(out, capsys)[0] == 0


def test_b11_with_few_isotropic_tags_is_not_judged(out, capsys):
    _b11_tags(out, "main", [0.5] * 6)
    _b11_tags(out, "new", [0.5] * 6)
    _rewrite_all(out, "new", lambda d: [r.update(tag=None) for r in d["rows"] if r["cond"] == _B11[0] and r["i"] > 1])
    code, line = _line(out, capsys)
    assert code == 0 and "参考" in line


def test_b11_nothing_to_judge_is_never_a_pass(out):
    for lab in ("main", "new"):
        _rewrite_all(out, lab, lambda d: [r.update(tag=("line", 0.0, 0.5, 0.05)) for r in d["rows"] if "B11" in E.BY_NAME[r["cond"]].groups])
    assert _sum(out, skip_time=True) == 2


def test_the_rotation_of_b1_to_b5_is_shown_as_a_reference(out, capsys):
    assert _sum(out, skip_time=True) == 0
    t = capsys.readouterr().out
    lines = [x for x in t.splitlines() if x.startswith("| 回転 |")]
    assert len(lines) == sum(1 for c in E.CONDS if set(c.groups) & {"B1", "B2", "B3", "B4", "B5"}) and all("参考" in x and "p90" in x for x in lines)


# ---- line_moves (#253) ------------------------------------------------------------------------------------------

def _keyed(rows):
    return {(r["cond"], r["seed"], r["i"]): r for r in rows}


def test_line_moves_allows_a_small_corner_move_of_a_line_read_only_when_asked():
    c = E.CONDS[:1]
    Rm = _keyed(_rows(SEEDS[:1], "main", per=3, kind="line", conds=c))
    small = _keyed(_rows(SEEDS[:1], "new", per=3, kind="line", conds=c, move=0.5))
    big = _keyed(_rows(SEEDS[:1], "new", per=3, kind="line", conds=c, move=1.5))
    assert E.b6(Rm, small)[0], "by default a line read must not move"
    assert not E.b6(Rm, small, line_moves=True)[0]
    assert E.b6(Rm, big, line_moves=True)[0]
    assert E.b6(Rm, Rm, line_moves=True)[0] == []


def test_line_moves_lets_an_isotropic_read_turn_into_a_line_and_a_line_keeps_its_fingerprint(out):
    assert _sum(out, "--line-moves") == 0
    c = E.CONDS[:1]
    Rm = _keyed(_rows(SEEDS[:1], "main", per=3, conds=c))
    to_line = _keyed(_rows(SEEDS[:1], "new", per=3, kind="line", conds=c))
    for r in to_line.values():
        r["dets"] = [((3, 0, 1.0, 0.1, (1.0, 8.0, 0.0), 0.0),) + tuple(r["dets"][0][1:])]
    assert E.b6(Rm, to_line)[0], "by default a different fingerprint fails"
    assert E.b6(Rm, to_line, line_moves=True)[0] == []
    L = _keyed(_rows(SEEDS[:1], "main", per=3, kind="line", conds=c))
    for r in to_line.values():
        r["dets"] = [((3, 0, 1.0, 0.1, (1.0, 9.0), 0.0),) + tuple(r["dets"][0][1:])]
    assert E.b6(L, to_line, line_moves=True)[0], "a line read of main must stay a line with the same fingerprint"


# ---- #263: B4 and the isotropic -> saddle move -----------------------------------------------------------------

B4_COND = "m1_20px_b1_bg110"


def _b4_row(R, cond):
    return [r for r in R if r[0] == "B4" and r[1] == cond][0]


def _b4(main_mean, new_mean):
    """B4 of one condition. Both trees get the same spread (the same 90th percentile) and the given mean."""
    Rm, Rn = _keyed(_rows(SEEDS, "main")), _keyed(_rows(SEEDS, "new"))
    for R, mean in ((Rm, main_mean), (Rn, new_mean)):
        ks = sorted(k for k in R if k[0] == B4_COND)
        a = (len(ks) * mean - 6.0) / (len(ks) - 3)               # the last three are 2.0 (so the 90th percentile is 2.0 in both), the others a
        for j, k in enumerate(ks):
            z = 2.0 if j >= len(ks) - 3 else a
            R[k]["tag"] = ("iso", z, 0.5, 0.05)
    rows, _, _ = E.judge(Rm, Rn)
    return _b4_row(rows, B4_COND)


def test_b4_passes_when_new_is_main_even_over_the_old_absolute_limit():
    """#263: main = new = +0.256 passes (the old limit 0.25 was crossed by chance and not by the change)."""
    r = _b4(0.256, 0.256)
    assert r[5] and "+0.256" in r[2] and "+0.256" in r[3]
    assert _b4(0.37, 0.37)[5]           # 0.03 under the cap


def test_b4_fails_when_new_is_more_biased_than_main_allows():
    assert not _b4(0.10, 0.30)[5]            # from a small bias to a large one
    assert not _b4(0.26, 0.32)[5]            # over main's own mean plus 0.03
    assert _b4(0.30, 0.31)[5]                # a little more than main is allowed
    assert not _b4(0.45, 0.46)[5]            # the cap 0.40: main's own bias is no excuse above it
    assert E.CRIT["B4_cap"] == 0.40 and E.CRIT["B4_mean"] == 0.25 and E.CRIT["B5_mean_add"] == 0.03


def test_b4_still_fails_on_a_worse_90th_percentile():
    Rm, Rn = _keyed(_rows(SEEDS, "main")), _keyed(_rows(SEEDS, "new"))
    for k in Rn:
        if k[0] == B4_COND:
            Rn[k]["tag"] = ("iso", 0.0, 0.5, 0.05)
            Rm[k]["tag"] = ("iso", 0.0, 0.5, 0.05)
    ks = sorted(k for k in Rn if k[0] == B4_COND)
    for k in ks[:2]:                                    # 2 of 12 big errors: the mean (+0.167) is inside the limit (0.28), only the 90th percentile is worse
        Rn[k]["tag"] = ("iso", 1.0, 0.5, 0.05)
    row = _b4_row(E.judge(Rm, Rn)[0], B4_COND)
    assert "+0.167" in row[3] and "p90 0.000" in row[2] and not row[3].endswith("p90 0.000 (n 12)")
    assert not row[5]


def test_line_moves_counts_an_isotropic_read_that_became_a_saddle_point():
    """#263: 等方 → サドル点は動きではなく、密な読みを失うこと。等方 → 直線は今までどおり許す。"""
    c = E.CONDS[:1]
    Rm = _keyed(_rows(SEEDS[:1], "main", per=3, conds=c))
    to_saddle = _keyed(_rows(SEEDS[:1], "new", per=3, kind="saddle", conds=c))
    bad = E.b6(Rm, to_saddle, line_moves=True)[0]
    assert len(bad) == 3 and all(b[1] == "iso to saddle" for b in bad)
    to_line = _keyed(_rows(SEEDS[:1], "new", per=3, kind="line", conds=c))
    for r in to_line.values():
        r["dets"] = [((3, 0, 1.0, 0.1, (1.0, 8.0, 0.0), 0.0),) + tuple(r["dets"][0][1:])]
    assert E.b6(Rm, to_line, line_moves=True)[0] == []
