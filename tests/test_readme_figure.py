import importlib.util
from pathlib import Path

import cv2


def test_readme_figure_script(tmp_path):
    path = Path(__file__).resolve().parents[1] / "scripts" / "make_readme_figure.py"
    spec = importlib.util.spec_from_file_location("make_readme_figure", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "fig.png"
    mod.main(out)          # exits with SystemExit unless the detected IDs == {0, 7, 21}
    img = cv2.imread(str(out))
    assert img.shape == (720, 1280, 3)
