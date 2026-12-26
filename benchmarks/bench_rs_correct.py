"""Tracker(rolling_shutter=...) の時間 (#223、受け入れ基準 A9)。

測るもの（1 台・1 回の目安。別の仕事が動いていない時間に走らせる）:
  1. 補正の計算（`_rs_corrected`）: 1 タグ 1 フレームあたりの中央値 [ms]。目標 0.05 ms 以下。
  2. `Tracker.update()` + `pose()` の 1 フレームの平均 [ms]: `rolling_shutter=None`、`1.0`。
     目標: 1.0 は None に対して +5% 以内。None が main と同じ（±2% の測定のゆれ）なのは、`PYTHONPATH` を変えて同じ
     スクリプトを main の `src` でも走らせて比べる（main には `rolling_shutter` がないので、その行は飛ばす）。
画像は横に動く 160 px のタグの 1280 x 720 の列を 1 回だけ描いて使い回す（描画の時間は入らない）。

  PYTHONPATH=src python benchmarks/bench_rs_correct.py [--frames 40] [--repeat 5]
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_rs_correct as er  # noqa: E402

st = er.st


def sequence(frames, seed=905):
    sc, ids = er.rs.make_scene(seed, 160, 0, 0)
    tid = ids["SaddleTag"]
    mod = er.ed.modules_of("SaddleTag", tid)
    rng = np.random.default_rng(seed)
    S = er.Scene(sc, "h18", 0.0)                      # ゆっくり動く（タグが画像の外へ出ない）
    f0 = -(frames // 2)
    imgs = [er.rs.noisy(S.render(mod, f0 + k), er.SIGMA, int(rng.integers(1, 2 ** 31 - 1))) for k in range(frames)]
    return imgs, sc["K"], tid


def per_frame(imgs, K, **kw):
    tr = st.Tracker(K=K, size=er.SIZE, **kw)
    t = []
    for img in imgs:
        t0 = time.perf_counter()
        ds = tr.update(img)
        for d in ds:
            tr.pose(d)
        t.append(time.perf_counter() - t0)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--repeat", type=int, default=5)
    a = ap.parse_args()
    imgs, K, tid = sequence(a.frames)
    print("saddletag from", st.__file__)
    has = hasattr(st, "_rs_corrected")
    rows = {"None": {}}
    if has:
        rows["1.0"] = dict(rolling_shutter=1.0)
    res = {k: [] for k in rows}
    for _ in range(a.repeat):                          # 交互に走らせて、ゆれを両方に均す
        for k, kw in rows.items():
            res[k].append(statistics.mean(per_frame(imgs, K, **kw)[3:]) * 1e3)
    for k, v in res.items():
        print(f"rolling_shutter={k}: update + pose の平均 {statistics.mean(v):.3f} ms/フレーム（{a.repeat} 回の最小 {min(v):.3f}、最大 {max(v):.3f}）")
    if has:
        print(f"1.0 / None = {statistics.mean(res['1.0']) / statistics.mean(res['None']):.3f}")
        tr = st.Tracker(K=K, size=er.SIZE)
        ds = [next(d for d in tr.update(img) if d.id == tid) for img in imgs[:6]]
        hist = [(ds[-2].H, 1.0), (ds[-3].H, 1.0)]
        t = []
        for _ in range(2000):
            t0 = time.perf_counter()
            st._rs_corrected(ds[-1], hist, 1.0, 720)
            t.append(time.perf_counter() - t0)
        print(f"補正の計算: 中央値 {statistics.median(t) * 1e3:.4f} ms（1 タグ・1 フレーム、目標 0.05 ms 以下）")


if __name__ == "__main__":
    main()
