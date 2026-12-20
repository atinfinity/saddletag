"""作業画像の大きさ(work_size)の比較(#108): 1920x1080、小さいタグ(38 mm)、強い傾き、液晶の斜めコントラスト低下。

比べるもの: 既定(None = 自動)、640、800、960、1920。各条件 100 枚、単一スレッド。
出力: 検出率(正しい ID が見つかった割合)、誤 ID(タグの上で別の ID を返した枚数)、誤検出(タグの外で何かを返した枚数)、
検出時間の中央値(ms)。さらに 1280x720・2560x1440・3840x2160 では時間だけを測る。結果は results/worksize.json。

使い方: uv run --group bench python benchmarks/bench_worksize.py [枚数]
"""
import json, sys, time
from pathlib import Path
import numpy as np, cv2
import saddletag as st
from saddletag import render as rd
from env_info import env_info

RESULTS = Path(__file__).resolve().parent / "results"
cv2.setNumThreads(1)
W, H, F = 1920, 1080, 1421.0
K = np.array([[F, 0, 963.97], [0, F, 552.19], [0, 0, 1]])
SIZE = 0.038
N = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 100
SETTINGS = {"auto": None, "640": 640, "800": 800, "960": 960, "1920": 1920}
DISTS, TILTS, PHOTOS = (0.5, 1.0, 1.5), (0, 40, 60, 70), ("ideal", "lcd")


def contrast(tilt):          # 想定する IPS 液晶の斜めコントラスト低下: 0° で 1、60° で約 0.72、80° で 0.5
    return 1 - 0.5 * (tilt / 80) ** 2


def render(mods, R, t, bg, rng, blur, photo, tilt, Kc=K):
    white, black = 215, 30
    if photo == "lcd":
        d = contrast(tilt); span = white - black
        black, white = int(30 + (1 - d) * 0.7 * span), int(215 - (1 - d) * 0.3 * span)
    img, Hc = rd.render(mods, SIZE, Kc, R, t, bg, rng, blur, 0.0, 1.0, white=white, black=black)
    img = np.clip(img + rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8)
    return img, Hc


def trial(rng, bg, dist, tilt, blur, photo):
    R, t = rd.pose_from(dist, tilt, rng.uniform(0, 360), rng.uniform(0, 360),
                        (rng.uniform(-.2, .2) * dist, rng.uniform(-.1, .1) * dist))
    sid = int(rng.integers(0, len(st.CODES)))
    img, Hc = render(st.module_matrix(sid), R, t, bg, rng, blur, photo, tilt)
    quad = cv2.perspectiveTransform(np.float64([[[0, 0], [st.M, 0], [st.M, st.M], [0, st.M]]]), Hc)[0].astype(np.float32)
    out = {}
    for name, ws in SETTINGS.items():
        t0 = time.perf_counter(); ds = st.detect(img, work_size=ws); ms = (time.perf_counter() - t0) * 1000
        on = [d for d in ds if cv2.pointPolygonTest(quad, tuple(map(float, d.corners.mean(0))), False) >= 0]
        out[name] = dict(ok=any(d.id == sid for d in ds), wrong=any(d.id != sid for d in on),
                         false=any(d not in on for d in ds), ms=ms)
    return out


def speed(w, h, rng, n=10):
    """時間だけ: 1 枚 n 回測った最小の、n 枚の中央値(ms)。タグ 1 枚、距離 0.5〜1.0 m、傾き 0〜45°。"""
    Kc = np.array([[F * w / W, 0, w / 2 - .5], [0, F * w / W, h / 2 - .5], [0, 0, 1]])
    bg = rd.background(w, h, rng)
    frames = []
    for _ in range(n):
        R, t = rd.pose_from(rng.uniform(0.5, 1.0), rng.uniform(0, 45), rng.uniform(0, 360), rng.uniform(0, 360))
        frames.append(rd.render(st.module_matrix(5), SIZE, Kc, R, t, bg, rng)[0])
    res = {"auto_work_size": st.auto_work_size(h, w)}
    for name, ws in SETTINGS.items():
        best = []
        for f in frames:
            ts = []
            for _ in range(5):
                t0 = time.perf_counter(); st.detect(f, work_size=ws); ts.append(time.perf_counter() - t0)
            best.append(min(ts))
        res[name] = float(np.median(best) * 1000)
    return res


def main():
    rng = np.random.default_rng(11); cv2.setRNGSeed(11)
    bg = rd.background(W, H, rng)
    rows = []
    for photo in PHOTOS:
        for dist in DISTS:
            for tilt in TILTS:
                tr = [trial(rng, bg, dist, tilt, 0.7, photo) for _ in range(N)]
                res = {n: dict(rate=float(np.mean([r[n]["ok"] for r in tr])),
                               wrong=int(sum(r[n]["wrong"] for r in tr)), false=int(sum(r[n]["false"] for r in tr)),
                               ms=float(np.median([r[n]["ms"] for r in tr]))) for n in SETTINGS}
                rows.append(dict(photo=photo, dist=dist, tilt=tilt, res=res))
                print(photo, dist, tilt, {n: (round(v["rate"], 2), v["wrong"], v["false"], round(v["ms"], 1))
                                          for n, v in res.items()}, flush=True)
    sp = {}
    for (w, h) in ((1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)):
        sp[f"{w}x{h}"] = speed(w, h, rng)
        print(w, h, sp[f"{w}x{h}"], flush=True)
    json.dump({"env": env_info(), "N": N, "settings": SETTINGS, "rows": rows, "speed": sp},
              open(RESULTS / "worksize.json", "w"), indent=1)


def main_speed():
    """`bench_worksize.py speed`: 時間の表だけを測り直して results/worksize.json の speed を置き換える。"""
    rng = np.random.default_rng(11); cv2.setRNGSeed(11)
    path = RESULTS / "worksize.json"
    out = json.load(open(path))
    for (w, h) in ((1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)):
        out["speed"][f"{w}x{h}"] = speed(w, h, rng)
        print(w, h, out["speed"][f"{w}x{h}"], flush=True)
    out["speed_env"] = env_info()
    json.dump(out, open(path, "w"), indent=1)


def main_cell():
    """`bench_worksize.py cell`: 1.0 m・60° だけを 500 枚（乱数 108）で測り直し、worksize.json の cell_1m60 に置く。"""
    global SETTINGS
    SETTINGS = {"auto": None, "640": 640, "800": 800}
    rng = np.random.default_rng(108); cv2.setRNGSeed(108)
    bg = rd.background(W, H, rng)
    path = RESULTS / "worksize.json"
    out = json.load(open(path))
    cell = {}
    for photo in PHOTOS:
        tr = [trial(rng, bg, 1.0, 60, 0.7, photo) for _ in range(500)]
        cell[photo] = {n: dict(rate=float(np.mean([r[n]["ok"] for r in tr])), wrong=int(sum(r[n]["wrong"] for r in tr)),
                               false=int(sum(r[n]["false"] for r in tr))) for n in SETTINGS}
        print(photo, cell[photo], flush=True)
    out["cell_1m60"] = dict(N=500, seed=108, res=cell)
    json.dump(out, open(path, "w"), indent=1)


if __name__ == "__main__":
    {"speed": main_speed, "cell": main_cell}.get(sys.argv[1] if sys.argv[1:] else "", main)()
    sys.stdout.flush()
