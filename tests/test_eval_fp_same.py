"""eval_fp_same.py の比べ方（画像ごとの検出の一致）。"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "benchmarks"))

import eval_fp_same as fp  # noqa: E402


def test_diff_rows_counts_images_whose_detections_differ():
    a = [["x 0", []], ["x 1", [[1, 0, [0.0] * 8]]]]
    assert fp.diff_rows(a, [list(r) for r in a])[:2] == (2, 0)
    b = [["x 0", []], ["x 1", [[1, 0, [0.0] * 7 + [0.01]]]]]
    n, nb, bad = fp.diff_rows(a, b)
    assert (n, nb, bad) == (2, 1, ["x 1"])
    assert fp.diff_rows(a, a[:1])[1] == 1              # 画像の欠けは違いと数える
    assert fp.diff_rows([], [])[0] == 0                # 0 枚は main()/cmd_diff が不合格にする


def test_rec_rounds_corners_to_hundredth_px():
    import numpy as np
    d = type("D", (), dict(id=3, hamming=1, corners=np.array([[0.001, 1.004], [2.006, 3.0]])))()
    assert fp._rec([d]) == [[3, 1, [0.0, 1.0, 2.01, 3.0]]]
