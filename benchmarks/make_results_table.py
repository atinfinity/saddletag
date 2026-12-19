"""docs/user/evaluation.md「並進誤差」の表（乱数シード 1）を results/results.json と results_robust.json から出す。

usage: python benchmarks/make_results_table.py
直線ブレの行だけは別スクリプト（eval_survey.py robust、乱数シード 21）の results_robust.json の値。
"""
import json
from pathlib import Path

from make_bg_table import fmt

R = Path(__file__).resolve().parent / "results"
ROWS = [  # (label, sweep, key, value)
    ("距離 0.75 m", "distance", "dist", 0.75),
    ("距離 2.5 m", "distance", "dist", 2.5),
    ("ガウスぼけ σ=3 px（距離 0.75 m）", "blur", "blur", 3.0),
    ("直線ブレ 12 px（距離 0.75 m）", None, None, None),
    ("白飛び ゲイン 1.7 倍（距離 0.75 m、ぼけ σ=1.0 px）", "gain", "gain", 1.7),
]
COLS = [("SaddleTag", "SaddleTag"), ("AprilTag", "AprilTag 3"), ("ArUco", "ArUco")]


def cells(res, robust):
    """表の各行を {label: [SaddleTag, AprilTag, ArUco の並進誤差（丸め前）]} で返す。"""
    out = {}
    for label, sweep, key, val in ROWS:
        if sweep is None:
            res_row = [c for c in robust["motion_px"] if c["cond"]["motion"] == 12][0]["res"]
        else:
            res_row = [c for c in res[sweep] if c["cond"][key] == val][0]["res"]
        out[label] = [res_row[m]["t_med"] for m, _ in COLS]
    return out


def table(res, robust):
    out = ["| 条件 | " + " | ".join(c[1] for c in COLS) + " |", "|---|" + "---|" * len(COLS)]
    for label, vals in cells(res, robust).items():
        out.append(f"| {label} | " + " | ".join(fmt(v) for v in vals) + " |")
    return "\n".join(out)


if __name__ == "__main__":
    print(table(json.load(open(R / "results.json")), json.load(open(R / "results_robust.json"))))
