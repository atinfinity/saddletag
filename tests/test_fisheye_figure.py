import importlib.util
from pathlib import Path

import cv2


def _load():
    path = Path(__file__).resolve().parents[1] / "scripts" / "make_fisheye_figure.py"
    spec = importlib.util.spec_from_file_location("make_fisheye_figure", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_fisheye_figure(tmp_path):
    mod = _load()
    out = tmp_path / "fig.png"
    _, summary, first = mod.main(out, n=2)
    n_tags = len(mod.CENTRES)
    assert cv2.imread(str(out)).shape == (2 * round(mod.H * mod.SCALE), 2 * round(mod.W * mod.SCALE), 3)
    for fov, (stats, per_band) in summary.items():
        for key in ("none", "lens"):
            right, total, off, wrong = stats[key]
            assert total == 2 * n_tags
            assert sum(v[0] for v in per_band[key].values()) == right
            assert sum(v[1] for v in per_band[key].values()) == total
            assert per_band[key]["centre"] == [2, 2]
            assert wrong == 0
            assert first[(fov, key)][1] == n_tags


def test_judge_separates_off_and_wrong_ids():
    mod = _load()
    model = mod.fisheye_model(150)
    img, tags = mod.make_scene(model, 0)
    dets = mod.st.detect(img, work_size=640, lens=mod.sl.Fisheye(model.K))
    res, off, wrong = mod.judge(dets, tags)
    assert all(d is not None for d in res) and not off and not wrong
    # shift the true points by 10 px: the right IDs are now "off", none is a wrong ID
    shifted = [(tid, (lambda m, p=proj: p(m) + 10.0)) for tid, proj in tags]
    res, off, wrong = mod.judge(dets, shifted)
    assert all(d is None for d in res) and len(off) == len(tags) and not wrong
    # an ID that is not in the image is a wrong ID
    res, off, wrong = mod.judge(dets, tags[1:])
    assert len(wrong) == 1 and not off
