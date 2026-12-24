"""benchmarks/eval_multi.py: the criteria tables of the comparison with the previous tree's `far_tags=True` (#199, #201).
Only the numbers are checked here (the tables themselves need a full run of the tool)."""
import importlib.util
import pathlib

_spec = importlib.util.spec_from_file_location(
    "eval_multi", pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "eval_multi.py")
em = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(em)


def test_crit_199_unchanged():
    c = em.CRITS["199"]
    assert c["effect"] == {"720_0_sharp": 9.0, "720_45_sharp": 8.0, "720_60_sharp": 6.0, "720_0_blur": 4.0, "720_0_noise": 9.0,
                           "1080_0_sharp": 4.5, "1080_45_blur": 3.0}
    assert c["effect_far"] == 87.0
    assert c["vgain"] == {("busy", "sharp"): 8.0}
    assert not c["ordered"] and not c["need_full"]


def test_crit_201_numbers():
    c = em.CRITS["201"]
    assert c["effect"] == {"720_0_sharp": 3.0, "720_45_sharp": 7.0, "720_60_sharp": 5.0, "720_0_blur": 6.0, "720_0_noise": 4.0,
                           "1080_0_sharp": 4.5, "1080_45_blur": 3.0}
    assert c["effect_far"] == 97.0
    assert c["vgain"] == {("busy", "blur"): 10.0, ("busy", "sharp"): 3.0, ("busy", "noise"): 3.0}
    assert c["ordered"] and c["need_full"]
    assert set(c["effect"]) == set(em.CONDS)
    assert em.FULL_MAX == 1.10
