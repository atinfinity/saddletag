import importlib.util
from pathlib import Path

import cv2

import saddletag as st


def _load():
    path = Path(__file__).resolve().parents[1] / "scripts" / "make_marker_figures.py"
    spec = importlib.util.spec_from_file_location("make_marker_figures", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_marker_figures(tmp_path):
    mod = _load()
    a, sh, s = mod.main(tmp_path)
    assert cv2.imread(str(tmp_path / "marker_anatomy.png")).shape == a.shape
    assert cv2.imread(str(tmp_path / "marker_sheet.png")).shape == sh.shape == (round(297 * 3), round(210 * 3), 3)
    gray = cv2.cvtColor(sh, cv2.COLOR_BGR2GRAY)
    assert sorted(d.id for d in st.detect(gray)) == list(range(12))
    assert len(s.pages) == 1
