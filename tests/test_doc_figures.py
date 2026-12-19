import importlib.util
from pathlib import Path

import cv2


def _load():
    path = Path(__file__).resolve().parents[1] / "scripts" / "make_doc_figures.py"
    spec = importlib.util.spec_from_file_location("make_doc_figures", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_doc_figures(tmp_path):
    mod = _load()
    only = ["algo_marker_structure", "decode", "failures"]
    stats = mod.main(tmp_path, only=only, n=2)
    assert sorted(stats) == sorted(only)
    for name, (path, shape, _) in stats.items():
        img = cv2.imread(str(path))
        assert img is not None and img.shape == shape
        assert path.stat().st_size < 200 * 1024
    assert stats["algo_marker_structure"][2]["saddles"] == 28          # ID 0
    dec = stats["decode"][2]
    assert dec["id"] == dec["true"] and dec["erased"] >= 1          # the grey box erases blocks, still decoded
    for count, n, _ in stats["failures"][2].values():
        assert 0 <= count <= n
