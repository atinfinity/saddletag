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
    """All 15 figures are drawn (failure, defocus and uneven figures with 2 images per condition) and stay small."""
    mod = _load()
    stats = mod.main(tmp_path, n=2)
    assert sorted(stats) == sorted(mod.FIGURES) and len(stats) == 15
    for name, (path, shape, _) in stats.items():
        img = cv2.imread(str(path))
        assert img is not None and img.shape == shape, name
        assert path.stat().st_size < 200_000, name
    s = {k: v[2] for k, v in stats.items()}
    assert s["algo_marker_structure"]["saddles"] == 28                   # ID 0
    assert s["decode"]["id"] == s["decode"]["true"] and s["decode"]["erased"] >= 1
    assert s["candidates"]["tags"] == 3
    assert s["blurdec"]["got"] == s["blurdec"]["tid"]
    assert s["kcheck"]["got"] != s["kcheck"]["tid"] and s["kcheck"]["ok"] and not s["kcheck"]["got_ok"]
    assert s["saddle_window"]["meas_med"] < s["saddle_window"]["pred_med"]
    assert s["dense_fit"]["rms1"] < s["dense_fit"]["rms0"]
    assert s["lens_view"]["found"] == 1
    assert s["getting_started"]["frames"] == 30
    for key in ("failures", "defocus", "uneven"):
        for count, n, _ in s[key].values():
            assert 0 <= count <= n
    assert len(s["defocus"]) == 8 and len(s["uneven"]) == 8      # 4 conditions x (SaddleTag, ArUco)
