"""校正ファイル（JSON）の読み書き。`fieldtest/calibrate.py` が書き、撮影と集計の道具が読む。

形式:
    {"model": "brown" | "fisheye", "K": 3x3, "dist": [...], "size": [w, h], "rms": 数値, "n_images": 数値}

- `model`: "brown" は `cv2.calibrateCamera` の歪み係数（k1, k2, p1, p2, k3 ...）、
  "fisheye" は `cv2.fisheye.calibrate` の 4 係数（k1..k4）。
- `size`: 校正に使った画像の大きさ（幅, 高さ）。別の解像度の画像には K をそのまま使えない。
- `rms`: 再投影誤差の RMS（px）。`n_images`: 校正に使った画像の枚数。
"""
import json
from pathlib import Path

import numpy as np

MODELS = ("brown", "fisheye")
_BROWN_LEN = (4, 5, 8, 12, 14)


def _check(model, K, dist, size):
    if model not in MODELS:
        raise ValueError(f"model は {MODELS} のどれか: {model!r}")
    if K.shape != (3, 3) or not np.isfinite(K).all():
        raise ValueError(f"K は有限の 3x3: {K.shape}")
    n = dist.size
    if model == "fisheye" and n != 4:
        raise ValueError(f"fisheye の dist は 4 個: {n}")
    if model == "brown" and n not in _BROWN_LEN:
        raise ValueError(f"brown の dist は {_BROWN_LEN} 個のどれか: {n}")
    if len(size) != 2 or min(size) <= 0:
        raise ValueError(f"size は [w, h]: {size}")


def save_calib(path, model, K, dist, size, rms, n_images):
    """校正ファイルを書く。K は 3x3、dist は係数の列、size は (w, h)。"""
    K = np.asarray(K, float).reshape(3, 3)
    dist = np.asarray(dist, float).ravel()
    size = [int(v) for v in size]
    _check(model, K, dist, size)
    data = {"model": model, "K": K.tolist(), "dist": dist.tolist(), "size": size,
            "rms": float(rms), "n_images": int(n_images)}
    Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def load_calib(path):
    """校正ファイルを読む。K は (3, 3)、dist は (n,) の numpy 配列、size は (w, h) のタプルで返す。"""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {"model": d["model"], "K": np.asarray(d["K"], float).reshape(3, 3),
           "dist": np.asarray(d["dist"], float).ravel(), "size": tuple(int(v) for v in d["size"]),
           "rms": float(d["rms"]), "n_images": int(d["n_images"])}
    _check(out["model"], out["K"], out["dist"], out["size"])
    return out
