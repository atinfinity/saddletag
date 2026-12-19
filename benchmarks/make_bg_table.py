"""Print the README tables (min-max over backgrounds) from results_bg*.json made by bench.py --bg-seeds.

usage: python benchmarks/make_bg_table.py [results_bg_a.json results_bg_b.json ...]
"""
import json, sys
from pathlib import Path

R = Path(__file__).resolve().parent / "results"
ROWS = [  # (label, sweep, key, value)
    ("距離 0.75 m", "distance", "dist", 0.75),
    ("距離 2.5 m", "distance", "dist", 2.5),
    ("ガウスぼけ σ=3 px（距離 0.75 m）", "blur", "blur", 3.0),
    ("白飛び ゲイン 1.7 倍（距離 0.75 m、ぼけ σ=1.0 px）", "gain", "gain", 1.7),
]
COLS = [("SaddleTag", "SaddleTag"), ("AprilTag", "AprilTag 3"), ("ArUco", "ArUco")]

def fmt(x):  # 1 未満は小数 2 桁、1 以上は有効数字 2 桁（README の丸め）
    return f"{x:.2f}" if x < 1 else f"{float(f'{x:.2g}'):g}"

def load(paths):
    per = {}
    for p in paths:
        per.update(json.load(open(p))["per_seed"])
    return dict(sorted(per.items(), key=lambda kv: int(kv[0])))

def cell(per, sweep, key, val, m, field, f):
    xs = []
    for r in per.values():
        e = [c for c in r[sweep] if c["cond"][key] == val][0]["res"][m]
        xs.append(e.get(field))
    xs = [x for x in xs if x is not None]
    lo, hi = min(xs), max(xs)
    return f(lo) if lo == hi else f"{f(lo)}〜{f(hi)}"

def table(per, field, f):
    out = ["| 条件 | " + " | ".join(c[1] for c in COLS) + " |", "|---|" + "---|" * len(COLS)]
    for label, sweep, key, val in ROWS:
        out.append(f"| {label} | " + " | ".join(cell(per, sweep, key, val, m, field, f) for m, _ in COLS) + " |")
    return "\n".join(out)

if __name__ == "__main__":
    paths = sys.argv[1:] or sorted(R.glob("results_bg*.json"))
    per = load(paths)
    print("背景の乱数シード:", ", ".join(per), "\n")
    print("並進誤差（mm、各背景での中央値の最小〜最大）\n"); print(table(per, "t_med", fmt)); print()
    print("検出率（%、各背景での値の最小〜最大）\n")
    print(table(per, "rate", lambda x: str(round(x * 100))))
