import importlib.util
from pathlib import Path

import cv2
import numpy as np


def _load():
    path = Path(__file__).resolve().parents[1] / "scripts" / "make_hard_cases_figure.py"
    spec = importlib.util.spec_from_file_location("make_hard_cases_figure", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_hard_cases_figure(tmp_path):
    mod = _load()
    out = tmp_path / "fig.png"
    _, stats = mod.main(out)
    assert len(stats) == 10
    for name, v in stats.items():
        assert v[2], f"{name}: first image not detected"
        if name == "2.5 m":
            assert v[0] >= 10 and v[3] >= 18
        elif name == "disk defocus r=1.0":           # 16/20 (0/20 before #145)
            assert v[0] >= 14
        elif name == "edge 10%, occluded=True":      # 17/20, default detect() 1/20
            assert v[0] >= 15 and v[3] <= 5
        elif name == "motion 24, strong_blur":       # 18/20, default detect() 13/20
            assert v[0] >= 16 and v[3] < v[0]
        else:
            assert v[0] >= 18, f"{name}: {v[0]}/{v[1]}"
    assert cv2.imread(str(out)).shape == (2 * mod.TILE, 5 * mod.TILE, 3)


def test_judge_rejects_shifted_corners():
    mod = _load()
    rng = np.random.default_rng(1)
    bg = mod.rd.background(mod.W, mod.H, rng)
    img, tid, Hc = mod.make_image(bg, rng, {})
    assert mod.judge(img, tid, Hc)[0]
    shifted = Hc.copy()
    shifted[:2, 2] += 10 * shifted[2, 2]     # translates the true corners by 10 px
    assert not mod.judge(img, tid, shifted)[0]
