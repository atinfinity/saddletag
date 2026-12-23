"""bench_distortion.py / bench_shake.py が共有する検出・採点・集計(3 手法: SaddleTag 既定、AprilTag 3、ArUco)。

採点の規約は `bench.py` と同じ: ArUco と AprilTag は 4 隅の巡回順を真値に最も近く選ぶ(比較対象に有利)。
SaddleTag は内部のサドル点で姿勢を求める。どの手法も検出に成功したフレームだけの値を集計する。
"""
import os
import time
import numpy as np
import cv2
import saddletag as st
import bench as B

METHODS = ("SaddleTag", "AprilTag", "ArUco")
LENS = "SaddleTag+lens"       # bench_distortion.py --lens: SaddleTag with detect(..., lens=) on the SaddleTag image
CORNERS8 = np.float64([[0, 0], [8, 0], [8, 8], [0, 8]])
B.APRIL_OFF = np.array([0.5, 0.5])        # AprilTag の画素中心の取り方(bench.py で測った値、eval_survey.py と同じ)


def wait_for_file_gone(path=None):
    """環境変数 BENCH_WAIT_FILE のファイルがある間は待つ(ほかの測定と同時に回さないため)。"""
    path = path or os.environ.get("BENCH_WAIT_FILE")
    while path and os.path.exists(path):
        time.sleep(10)


def pose_from_points(obj, pts, K, dist):
    p = np.ascontiguousarray(pts, np.float64).reshape(-1, 1, 2)
    ok, r, t = cv2.solvePnP(obj, p, K, dist, flags=cv2.SOLVEPNP_IPPE)
    return cv2.solvePnPRefineLM(obj, p, K, dist, r, t)


def _score(r, t, R_true, t_true):
    Re, _ = cv2.Rodrigues(r)
    ang = np.degrees(np.arccos(np.clip((np.trace(Re.T @ R_true) - 1) / 2, -1, 1)))
    t = np.asarray(t, float).ravel()
    return (float(np.linalg.norm(t - t_true) * 1000), float((t[2] / t_true[2] - 1) * 100), float(ang))


def detect_and_score(method, img, tid, gt_fn, rectify, K, size, R_true, t_true, lens=None):
    """1 手法 1 枚の結果。戻り値: dict(ok, wrong, px, t_mm, z_pct, rot, fit, ms)。
    gt_fn: モジュール座標(N, 2) → 歪み・ブレを含む真値の画素座標。rectify: 画素の点 → (姿勢推定に渡す点, dist)。
    lens: method が LENS のとき detect に渡すレンズモデル。ms は SaddleTag の検出時間(集計は LENS があるときだけ)。"""
    out = dict(ok=False, wrong=False, px=None, t_mm=None, z_pct=None, rot=None, fit=None, ms=None)
    if method in ("SaddleTag", LENS):
        t0 = time.perf_counter()
        ds = st.detect(img, work_size=640, lens=lens if method == LENS else None)
        out["ms"] = (time.perf_counter() - t0) * 1000
        out["wrong"] = any(d.id != tid for d in ds)
        good = [d for d in ds if d.id == tid]
        if not good:
            return out
        d = good[0]
        out["ok"] = True
        out["fit"] = d.fit is not None
        gt = gt_fn(d.obj_modules)
        out["px"] = float(np.linalg.norm(gt - d.saddles, axis=1).mean())
        obj = np.c_[(d.obj_modules - st.M / 2.0) * (size / st.M), np.zeros(len(d.obj_modules))]
        pts, dist = rectify(d.saddles)
        if np.array_equal(pts, d.saddles):      # 点を変えずに dist を渡すだけなら Detection.pose() を通す（#190）
            r, t = d.pose(K, dist, size)
        else:                                   # 魚眼など、歪みを取った点を渡す場合は、点が変わるので今のまま
            r, t = pose_from_points(obj, pts, K, dist)
    else:
        if method == "ArUco":
            cs, ids, _ = B.ARUCO.detectMarkers(img)
            ids = [] if ids is None else list(ids.ravel())
            out["wrong"] = any(i != tid for i in ids)
            if tid not in ids:
                return out
            c = cs[ids.index(tid)].reshape(4, 2).astype(np.float64)
        else:
            ds = [x for x in B.APRIL.detect(img) if x.hamming <= 1]
            out["wrong"] = any(x.tag_id != tid for x in ds)
            good = [x for x in ds if x.tag_id == tid]
            if not good:
                return out
            c = np.asarray(good[0].corners, float) - B.APRIL_OFF
        out["ok"] = True
        gt = gt_fn(CORNERS8)
        c = B.match(c, gt)
        out["px"] = float(np.linalg.norm(gt - c, axis=1).mean())
        pts, dist = rectify(c)
        r, t = pose_from_points(B.SQ(size), pts, K, dist)
    out["t_mm"], out["z_pct"], out["rot"] = _score(r, t, R_true, t_true)
    return out


def summarize(rows, methods=METHODS):
    """rows: [{method: detect_and_score の結果}, ...] → 手法ごとの集計。methods に LENS があるときは
    SaddleTag の 2 列に検出時間の中央値 ms_med も足す(ないときの出力は変えない)。"""
    s = {}
    for m in methods:
        rs = [r[m] for r in rows]
        ok = [r for r in rs if r["ok"]]
        e = {"n": len(rs), "ok": len(ok), "rate": len(ok) / len(rs), "wrong": sum(r["wrong"] for r in rs)}
        if ok:
            a = lambda k: np.array([r[k] for r in ok], float)       # noqa: E731
            e.update(px_med=float(np.median(a("px"))),
                     t_med=float(np.median(a("t_mm"))), t_p95=float(np.percentile(a("t_mm"), 95)),
                     z_med=float(np.median(a("z_pct"))), z_abs_med=float(np.median(np.abs(a("z_pct")))),
                     r_med=float(np.median(a("rot"))), r_p95=float(np.percentile(a("rot"), 95)),
                     r_gt5=float(np.mean(a("rot") > 5.0)))
        if m in ("SaddleTag", LENS) and ok:
            e["fit_frac"] = float(np.mean([bool(r["fit"]) for r in ok]))
        if m in ("SaddleTag", LENS) and LENS in methods:
            e["ms_med"] = float(np.median([r["ms"] for r in rs]))
        s[m] = e
    return s
