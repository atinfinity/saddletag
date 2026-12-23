"""カメラ内部の処理の評価（動画: H.264）(#180)。条件と判定の規則は #180 のコメント。

動く合成タグの動画（動きに合ったブレ + ノイズ）を ffmpeg の libx264 で圧縮して復号し、圧縮なしの同じフレーム列を基準に、
1 フレームずつの `detect` と `Tracker`（既定、動画ごとに新規）を比べる。ArUco / AprilTag は基準、CRF 23 / 28 / 35、固定ビットレートだけ測る。
画素形式は入出力とも gray（yuv420p は limited range に変換され、可逆でも 1 ずれる）。

  uv run --group bench benchmarks/eval_camera_video.py checks --out OUT.jsonl                # 可逆の往復、yuvj420p との差、AprilTag の補正
  uv run --group bench benchmarks/eval_camera_video.py run   --out OUT.jsonl [--n 12] [--seed 1234] [--cells S,速さ,σ ...]
  uv run --group bench benchmarks/eval_camera_video.py table OUT.jsonl [--retest RETEST.jsonl] [--write]
  uv run --group bench benchmarks/eval_camera_video.py lag   [--cell 32,3.25,8] [--seed 1234]   # 固定 @35 で、復号画像が前のフレームのままの場所

`run` は何度でも再開できる（OUT.jsonl に終わった場面を足していく）。--budget 秒を過ぎたら新しい場面を始めない。
--root に SPEED_LOCK と HEAVY/ のある場所を渡すと、SPEED_LOCK がある間は待ち、動いている間は HEAVY/<tag> を置く。
判定の規則（L1〜L3、W1〜W5）は `table` が測定の結果から計算する（結果を見て動かさない）。追試は --seed 4321 で当たったセルだけ測る。
"""
import argparse
import itertools
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

import saddletag as st

cv2.setNumThreads(1)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RESULTS = HERE / "results"
import eval_defocus as ed  # noqa: E402  (render / modules_of / detectors / n_ids)
import synth_shake as ss  # noqa: E402  (make_psf)

FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
FFPROBE = shutil.which("ffprobe") or "/opt/homebrew/bin/ffprobe"

W, H = 1280, 720
FPS = 30
N_FRAMES = 90
GOP = 30
SIZES = (32, 48, 80)                  # タグの一辺 [px]
SPEEDS = (0.0, 3.25, 11.75)           # 中心の速さ [px/フレーム]（ブレの長さ = 速さ / 2、露光 1/60 秒）
NOISES = (2.0, 8.0)
TILT_MAX = 50.0
DIR_MAX = 15.0                        # 動く向きは水平から ±この角度 [度]
SEED = 1234
RETEST_SEED = 4321
METHODS = ("SaddleTag", "ArUco", "AprilTag")
BASE = ["-c:v", "libx264", "-pix_fmt", "gray", "-g", str(GOP), "-x264-params", f"keyint={GOP}:min-keyint={GOP}:scenecut=0"]
VFAST = ["-preset", "veryfast", "-bf", "0"]
MEDIUM_B = ["-preset", "medium", "-bf", "3"]
# 条件の表。args は ffmpeg の出力側の引数、group: base 基準 / real 現実の範囲 / ref 参考値、other: ArUco と AprilTag も測る
CONDS = {
    "raw": dict(args=None, group="base", other=True),
    "crf18": dict(args=VFAST + ["-crf", "18"], group="real", other=False),
    "crf23": dict(args=VFAST + ["-crf", "23"], group="real", other=True),
    "crf28": dict(args=VFAST + ["-crf", "28"], group="real", other=True),
    "crf35": dict(args=VFAST + ["-crf", "35"], group="real", other=True),
    "crf40": dict(args=VFAST + ["-crf", "40"], group="ref", other=False),
    "fix28": dict(args=VFAST, rate_of="crf28", group="real", other=True),     # CRF 28 のファイルの平均ビットレートを VBV で固定
    "fix35": dict(args=VFAST, rate_of="crf35", group="real", other=True),
    "b28": dict(args=MEDIUM_B + ["-crf", "28"], group="real", other=False),
    "b35": dict(args=MEDIUM_B + ["-crf", "35"], group="real", other=False),
}
REAL = [c for c, d in CONDS.items() if d["group"] == "real"]
MODES = ("detect", "tracker")
TAGLESS = (0, 0.0)                    # セルの (一辺, 速さ) の目印（タグなし）


# ---------------------------------------------------------------- 合成の動画
class Video:
    """1 本の動画の場面。位置・向き・傾き・背景・ID は圧縮の条件にも手法にもよらない（ID だけ手法ごとに別）。

    S=0 はタグなし。tilt を渡すとその傾きにする（補正用）。"""

    def __init__(self, S, speed, noise, i, method="SaddleTag", seed=SEED, tilt=None, w=W, h=H, nframes=N_FRAMES):
        self.W, self.H, self.S, self.speed, self.noise, self.i, self.method, self.seed = w, h, S, speed, noise, i, method, seed
        self.F = 920.0 * w / 1280
        self.K = np.array([[self.F, 0, w / 2 - 0.5], [0, self.F, h / 2 - 0.5], [0, 0, 1]])
        r = np.random.default_rng(np.random.SeedSequence([seed, S, int(speed * 100), i]))
        if S == 0:
            self.bg = ed.rd.background(w, h, r)
            self.tid = None
            self.noise_ss = np.random.SeedSequence([seed + 1, S, int(noise), i])
            return
        self.dist = self.F * ed.SIZE / S
        self.m = 0.75 * S + 12
        self.tilt = float(r.uniform(0, TILT_MAX)) if tilt is None else float(tilt)
        if tilt is not None:
            r.uniform(0, TILT_MAX)                                  # 乱数の消費を同じにする
        self.azim, self.roll = float(r.uniform(0, 360)), float(r.uniform(0, 360))
        ang = np.deg2rad(r.uniform(-DIR_MAX, DIR_MAX)) + (np.pi if r.random() < 0.5 else 0.0)
        self.u = np.array([np.cos(ang), np.sin(ang)])
        self.v = speed * self.u
        d = self.v * (nframes - 1)
        lo = np.array([self.m - min(0.0, d[0]), self.m - min(0.0, d[1])])
        hi = np.array([w - self.m - max(0.0, d[0]), h - self.m - max(0.0, d[1])])
        self.c0 = np.array([r.uniform(lo[0], hi[0]), r.uniform(lo[1], hi[1])])
        self.bg = ed.rd.background(w, h, r)
        self.ids = {m: int(r.integers(0, ed.n_ids(m))) for m in METHODS}
        self.tid = self.ids[method]
        self.modules = ed.modules_of(method, self.tid)
        self.psf = ss.make_psf("line", speed * 0.5, np.random.default_rng(0), angle=float(np.arctan2(self.u[1], self.u[0])))[0] \
            if speed > 0 else None
        self.noise_ss = np.random.SeedSequence([seed + 1, S, int(speed * 100), int(noise), i])

    def center(self, k):
        return self.c0 + self.v * k

    def pose(self, k):
        c = self.center(k)
        off = ((c[0] - (self.W / 2 - 0.5)) * self.dist / self.F, (c[1] - (self.H / 2 - 0.5)) * self.dist / self.F)
        return ed.rd.pose_from(self.dist, self.tilt, self.azim, self.roll, off)

    def corners(self, k):
        """k 番目のフレーム（露光の中心）のタグの外枠の 4 隅（モジュール座標 (0,0),(k,0),(k,k),(0,k) の像、detect と同じ順）"""
        R, tv = self.pose(k)
        h = 0.5 * ed.SIZE
        P = np.array([[-h, -h, 0], [h, -h, 0], [h, h, 0], [-h, h, 0]], float)
        Q = (self.K @ (R @ P.T + tv[:, None])).T
        return Q[:, :2] / Q[:, 2:3]

    def frame(self, k, rng):
        """基準のフレーム: 描画（基本ぼけ 0.7 込み）→ 画像全体に動き方向の直線 PSF → フレームごとに別のノイズ → uint8"""
        if self.S == 0:
            img = cv2.GaussianBlur(self.bg.astype(np.float32), (0, 0), ed.BASE_SIGMA)
        else:
            R, tv = self.pose(k)
            img = ed.render(self.modules, self.S, self.K, R, tv, self.bg, ("gauss", 0.0))
            if self.psf is not None:
                img = cv2.filter2D(img, -1, self.psf.astype(np.float32), borderType=cv2.BORDER_REPLICATE)
        if self.noise > 0:
            img = img + rng.normal(0.0, self.noise, img.shape).astype(np.float32)
        return np.clip(np.rint(img), 0, 255).astype(np.uint8)

    def frames(self, n=N_FRAMES):
        rng = np.random.default_rng(self.noise_ss)
        fr = np.stack([self.frame(k, rng) for k in range(n)])
        if self.S == 0:
            return fr, None
        return fr, np.stack([self.corners(k) for k in range(n)])


# ---------------------------------------------------------------- ffmpeg
def have_ffmpeg():
    try:
        out = subprocess.run([FFMPEG, "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    except OSError:
        return False
    return "libx264" in out


def ffmpeg_version():
    out = subprocess.run([FFMPEG, "-version"], capture_output=True, text=True).stdout.splitlines()
    return out[0].split(" Copyright")[0] if out else None


def encode(frames, args, path, pix_in="gray", base=BASE):
    n, h, w = frames.shape
    cmd = [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", pix_in, "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-an",
           "-threads", "1"] + base + args + [str(path)]
    p = subprocess.run(cmd, input=np.ascontiguousarray(frames, np.uint8).tobytes(), capture_output=True)
    if p.returncode:
        raise RuntimeError(p.stderr.decode()[-500:])


def decode(path, w, h, n):
    """mkv → (n, h, w) uint8 グレー。フレーム数が n でなければ例外。"""
    p = subprocess.run([FFMPEG, "-v", "error", "-threads", "1", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "gray",
                        "-fps_mode", "passthrough", "-"], capture_output=True)
    if p.returncode:
        raise RuntimeError(p.stderr.decode()[-500:])
    a = np.frombuffer(p.stdout, np.uint8)
    if a.size != n * w * h:
        raise RuntimeError(f"decoded {a.size / (w * h):.2f} frames, expected {n}")
    return a.reshape(n, h, w)


def frame_types(path):
    """表示順のフレームの種類（I / P / B）の文字列（ffprobe、行末のコンマに注意して先頭 1 文字）"""
    p = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v", "-show_entries", "frame=pts_time,pict_type",
                        "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    rows = [l.split(",") for l in p.stdout.split() if "," in l]
    rows.sort(key=lambda r: float(r[0]))
    return "".join(r[1][0] for r in rows)


def x264_version(path):
    m = re.search(rb"x264 - core (\d+) (r\d+ \w+)?", Path(path).read_bytes()[:8192])
    return None if not m else f"core {m.group(1).decode()} {(m.group(2) or b'').decode()}".strip()


def roundtrip(frames, args, workdir, rate=None):
    """圧縮して復号。戻り値: (復号したフレーム, 情報)。rate: 固定ビットレート [bit/s]（VBV）。"""
    n, h, w = frames.shape
    path = Path(workdir) / "v.mkv"
    a = list(args)
    if rate is not None:
        a += ["-b:v", str(int(rate)), "-maxrate", str(int(rate)), "-bufsize", str(int(rate))]
    encode(frames, a, path)
    dec = decode(path, w, h, n)
    size = path.stat().st_size
    info = dict(bytes=size, kbps=size * 8 / (n / FPS) / 1000, types=frame_types(path), x264=x264_version(path))
    path.unlink()
    return dec, info


def psnr(a, b):
    mse = float(((a.astype(np.float64) - b) ** 2).mean())
    return float(10 * np.log10(255 ** 2 / mse)) if mse > 0 else None


# ---------------------------------------------------------------- 検出と採点
_APRIL_OFF = {}


def detect_corners(method, img, april_off=None):
    """[(id, corners 4x2)]。AprilTag は hamming ≤ 1、画素中心のずれ april_off を引く。"""
    if method == "SaddleTag":
        return [(int(d.id), np.asarray(d.corners, float)) for d in st.detect(img)]
    ds = ed.detectors()
    out = []
    if method == "ArUco":
        cs, ids, _ = ds["aruco"].detectMarkers(img)
        if ids is not None:
            out = [(int(i), c.reshape(4, 2).astype(float)) for c, i in zip(cs, ids.ravel())]
    else:
        off = np.zeros(2) if april_off is None else np.asarray(april_off)
        out = [(int(d.tag_id), np.asarray(d.corners, float) - off) for d in ds["april"].detect(img) if d.hamming <= 1]
    return out


def match_corners(c, gt):
    """巡回順（逆回りも）を、真値に最も近く選んだ 4 隅（bench.match と同じ）"""
    c = np.asarray(c, float)
    return min((np.roll(x, k, 0) for x in (c, c[::-1]) for k in range(4)), key=lambda x: np.linalg.norm(x - gt, axis=1).mean())


def corner_error(c, gt):
    """1 枚の 4 隅の最大の距離 [px]（並びは巡回で合わせる）"""
    return float(np.linalg.norm(match_corners(c, gt) - gt, axis=1).max())


def classify_frame(dets, tid, gt, S):
    """dets: [(id, corners)]。ok: 正しい ID で中心が真の中心から 0.3 辺未満。wrong: 0.5 辺未満の ok でない検出。far: それ以外。
    gt が None（タグなし）なら全部 far。err: ok の検出のうち最小の 4 隅の最大距離。"""
    ok, wrong, far, err = False, 0, 0, None
    for did, c in dets:
        if gt is None:
            far += 1
            continue
        dist = float(np.linalg.norm(np.asarray(c).mean(0) - gt.mean(0)))
        if did == tid and dist < 0.3 * S:
            ok = True
            e = corner_error(c, gt)
            err = e if err is None else min(err, e)
        elif dist < 0.5 * S:
            wrong += 1
        else:
            far += 1
    return dict(ok=ok, wrong=wrong, far=far, err=err)


def score_sequence(frames, v, truth, method, mode, april_off=None):
    """全フレームを detect か Tracker（既定、新規）に通した採点（フレームごとのリスト）と Tracker の full_frames"""
    trk = st.Tracker() if mode == "tracker" else None
    res = []
    for k, f in enumerate(frames):
        if trk is not None:
            dets = [(int(d.id), np.asarray(d.corners, float)) for d in trk.update(f)]
        else:
            dets = detect_corners(method, f, april_off)
        res.append(classify_frame(dets, v.tid, None if truth is None else truth[k], v.S))
    return pack(res), (trk.full_frames if trk is not None else None)


def pack(res):
    return dict(ok=[int(r["ok"]) for r in res], wrong=[r["wrong"] for r in res], far=[r["far"] for r in res],
                err=[None if r["err"] is None else round(r["err"], 3) for r in res])


def calibrate(n=30):
    """基準の画像（160 px、傾き 0、ノイズ σ=2、静止、先頭 n 枚）で、AprilTag の画素中心のずれを 0.5 px 単位で求める。
    SaddleTag の 4 隅の最大距離の中央値も返す（0.5 px を超えたら真値の定義が違う）。"""
    if "cal" in _APRIL_OFF:
        return _APRIL_OFF["cal"]
    offs, sad = [], []
    for i in range(n):
        va = Video(160, 0.0, 2.0, i, "AprilTag", tilt=0.0)
        fr, truth = va.frames(1)
        img, truth = fr[0], truth[0]
        ds = [c for did, c in detect_corners("AprilTag", img) if did == va.tid]
        if ds:
            offs.append((match_corners(ds[0], truth) - truth).mean(0))
        vs = Video(160, 0.0, 2.0, i, "SaddleTag", tilt=0.0)
        fr, truth = vs.frames(1)
        img, truth = fr[0], truth[0]
        ds = [c for did, c in detect_corners("SaddleTag", img) if did == vs.tid]
        if ds:
            sad.append(corner_error(ds[0], truth))
    raw = np.mean(offs, 0)
    out = dict(april_off=(np.round(raw * 2) / 2).tolist(), april_off_raw=raw.tolist(), n_april=len(offs), n_saddle=len(sad),
               saddle_med=float(np.median(sad)) if sad else None)
    _APRIL_OFF["cal"] = out
    return out


# ---------------------------------------------------------------- 1 場面
def run_scene(task):
    """task = (S, speed, noise, i, seed, conds, n[, 手法])。戻り値: 行（手法 x 条件ごと）"""
    S, speed, noise, i, seed, conds, n = task[:7]
    methods = task[7] if len(task) > 7 else METHODS
    cal = calibrate()
    if cal["saddle_med"] is None or cal["saddle_med"] > 0.5:
        raise RuntimeError(f"ground-truth corners are off: SaddleTag median {cal['saddle_med']} px at 160 px (> 0.5)")
    t0 = time.time()
    rows = []
    with tempfile.TemporaryDirectory(prefix="evcv_") as wd:
        for method in methods:
            want = [c for c in conds if method == "SaddleTag" or CONDS[c]["other"]]
            if not want:
                continue
            v = Video(S, speed, noise, i, method, seed)
            frames, truth = v.frames(n)
            rate_src = {}
            order = [c for c in want if "rate_of" not in CONDS[c]]
            for c in want:                                     # 固定ビットレートの元の CRF のファイルを先に作る
                src = CONDS[c].get("rate_of")
                if src and src not in order:
                    order.append(src)
            order += [c for c in want if "rate_of" in CONDS[c]]
            for c in order:
                spec = CONDS[c]
                row = dict(cell=[S, speed, noise], i=i, seed=seed, cond=c, method=method, n=n, tid=v.tid, kbps=None, types="-" * n,
                           x264=None, ffmpeg=None, psnr=None, april_off=cal["april_off"])
                if spec["args"] is None:
                    dec = frames
                else:
                    rate = rate_src.get(spec["rate_of"]) if "rate_of" in spec else None
                    dec, info = roundtrip(frames, spec["args"], wd, rate)
                    row.update(info, ffmpeg=ffmpeg_version(), psnr=psnr(frames, dec))
                    rate_src[c] = info["kbps"] * 1000
                    row["rate_target"] = rate
                if c not in want:
                    continue
                assert len(dec) == n
                row["r"], row["full_frames"] = {}, None
                for mode in (MODES if method == "SaddleTag" else ("detect",)):
                    row["r"][mode], ff = score_sequence(dec, v, truth, method, mode, cal["april_off"])
                    if ff is not None:
                        row["full_frames"] = ff
                rows.append(row)
    for r in rows:
        r["sec"] = time.time() - t0
    return rows


def cmd_checks(a):
    """先に 1 回だけ: (1) -qp 0 の往復が完全一致か。(2) yuvj420p（色差 128）の CRF 28 と gray の輝度の差。(3) AprilTag の補正と SaddleTag の確認。"""
    v = Video(48, 3.25, 2.0, 0)
    fr, _ = v.frames(N_FRAMES)
    out = dict(kind="check", ffmpeg=ffmpeg_version())
    with tempfile.TemporaryDirectory(prefix="evcv_") as wd:
        dec, info = roundtrip(fr, ["-qp", "0"] + VFAST, wd)
        out["lossless_gray"] = dict(exact=bool(np.array_equal(dec, fr)), maxabs=int(np.abs(dec.astype(int) - fr).max()), n=len(dec))
        d_gray, _ = roundtrip(fr, VFAST + ["-crf", "28"], wd)
        path = Path(wd) / "j.mkv"
        base = [b if b != "gray" else "yuvj420p" for b in BASE]
        encode(fr, VFAST + ["-crf", "28"], path, base=base)
        d_j = decode(path, W, H, N_FRAMES)
        d = np.abs(d_j.astype(int) - d_gray.astype(int))
        out["yuvj420p_vs_gray_crf28"] = dict(mean=float(d.mean()), max=int(d.max()))
    out["calibration"] = calibrate()
    with open(a.out, "a") as f:
        f.write(json.dumps(out) + "\n")
    print(json.dumps(out, indent=1))


# ---------------------------------------------------------------- 実行
def parse_cells(spec):
    out = []
    for s in spec:
        S, sp, nz = s.split(",")
        out.append((int(S), float(sp), float(nz)))
    return out


def all_cells():
    return [(S, sp, nz) for S, sp, nz in itertools.product(SIZES, SPEEDS, NOISES)]


def cmd_run(a):
    import multiprocessing as mp
    import os
    out = Path(a.out)
    root = Path(a.root) if a.root else Path("/nonexistent")
    lock, heavy = root / "SPEED_LOCK", root / "HEAVY" / a.tag
    conds = a.cond or list(CONDS)
    cells = parse_cells(a.cells) if a.cells else all_cells() + [(0, 0.0, nz) for nz in NOISES]
    done = set()
    if out.exists():
        for l in open(out):
            j = json.loads(l)
            if j.get("kind") != "check":
                done.add((tuple(j["cell"]), j["i"], j["seed"], j["cond"], j["method"]))
    tasks = []
    for cell in cells:
        for i in range(a.tagless if cell[0] == 0 else a.n):
            left = [c for c in conds if any((cell, i, a.seed, c, m) not in done for m in METHODS
                                            if (m == "SaddleTag" or CONDS[c]["other"]))]
            if left:
                need = [m for m in METHODS if any((cell, i, a.seed, c, m) not in done for c in left
                                                  if m == "SaddleTag" or CONDS[c]["other"])]
                tasks.append((cell[0], cell[1], cell[2], i, a.seed, left, a.frames, need))
    print(f"{len(tasks)} scenes left", flush=True)
    if not tasks:
        return
    while lock.exists():
        print("SPEED_LOCK present, waiting", flush=True)
        time.sleep(30)
    if a.root:
        heavy.parent.mkdir(exist_ok=True)
        heavy.write_text(str(os.getpid()))
    t0 = time.time()
    try:
        with mp.get_context("spawn").Pool(a.workers) as pool, open(out, "a") as f:
            it = iter(tasks)
            pending = []

            def feed():
                while len(pending) < a.workers and time.time() - t0 < a.budget and not lock.exists():
                    t = next(it, None)
                    if t is None:
                        return
                    pending.append(pool.apply_async(run_scene, (t,)))

            feed()
            while pending:
                time.sleep(0.5)
                for p in [p for p in pending if p.ready()]:
                    pending.remove(p)
                    rs = p.get()
                    for r in rs:
                        if (tuple(r["cell"]), r["i"], r["seed"], r["cond"], r["method"]) not in done:
                            f.write(json.dumps(r) + "\n")
                    f.flush()
                    print(rs[0]["cell"], rs[0]["i"], f"{rs[0]['sec']:.0f}s", flush=True)
                feed()
    finally:
        heavy.unlink(missing_ok=True)
    print(f"stopped after {time.time() - t0:.0f}s", flush=True)


# ---------------------------------------------------------------- 集計と判定（規則は #180 のコメント）
L1_DROP = 0.10          # 検出率の低下（ポイント）
L1_VIDEOS = 4           # 12 本のうち、本ごとの低下が L1_DROP 以上の本数
L2_MIN_N = 50
L2_PX, L2_FRAC = 0.5, 0.01
L3_PX, L3_FRAC, L3_RATE = 5.0, 0.05, 0.02
MIN_BASE_RATE = 0.8
W1_GAP = 0.10
W5_GAP = 0.05
EPS = 1e-9               # 「以上」の境界で、割り算の丸めで外れないように
W4_MIN = 2


def lost_runs(ok):
    runs, c = [], 0
    for x in ok:
        if x:
            if c:
                runs.append(c)
            c = 0
        else:
            c += 1
    if c:
        runs.append(c)
    return runs


def load(path):
    return [json.loads(l) for l in open(path)]


def cube(rows):
    """{(cell, cond, method, mode): dict(ok, wrong, far, err (V x F、err は nan で欠測), types, kbps, ...)}。動画は i の順"""
    g = {}
    for r in rows:
        if r.get("kind") == "check":
            continue
        for mode, x in r["r"].items():
            e = g.setdefault((tuple(r["cell"]), r["cond"], r["method"], mode), {})
            e[r["i"]] = (x, r)
    out = {}
    for k, vids in g.items():
        idx = sorted(vids)
        xs = [vids[i][0] for i in idx]
        rs = [vids[i][1] for i in idx]
        out[k] = dict(idx=idx, ok=np.array([x["ok"] for x in xs], bool), wrong=np.array([x["wrong"] for x in xs]),
                      far=np.array([x["far"] for x in xs]),
                      err=np.array([[np.nan if e is None else e for e in x["err"]] for x in xs]),
                      types=[r["types"] for r in rs], kbps=[r["kbps"] for r in rs], psnr=[r["psnr"] for r in rs],
                      full=[r.get("full_frames") for r in rs])
    return out


def compare(cur, base, S):
    """同じ場面（同じ i）の処理後 cur と基準 base の比較（cube の値）。判定は基準の検出率 80% 以上だけ。"""
    idx = sorted(set(cur["idx"]) & set(base["idx"]))
    cu = [cur["idx"].index(i) for i in idx]
    ba = [base["idx"].index(i) for i in idx]
    co, bo = cur["ok"][cu], base["ok"][ba]
    ce, be = cur["err"][cu], base["err"][ba]
    n = co.size
    rate, brate = float(co.mean()), float(bo.mean())
    drops = bo.mean(1) - co.mean(1)
    com = co & bo
    nc = int(com.sum())
    cc, bc = ce[com], be[com]
    big = (bc <= L3_PX) & (cc > L3_PX) | (bc <= L3_FRAC * S) & (cc > L3_FRAC * S)
    new_wrong = int(((cur["wrong"][cu] > 0) & (base["wrong"][ba] == 0)).sum())
    new_far = int(((cur["far"][cu] > 0) & (base["far"][ba] == 0)).sum())
    judged = brate >= MIN_BASE_RATE
    out = dict(videos=len(idx), n=n, rate=rate, base_rate=brate, judged=judged,
               videos_dropped=int((drops >= L1_DROP - EPS).sum()), common_n=nc,
               med=float(np.median(cc)) if nc else None, base_med=float(np.median(bc)) if nc else None,
               p95=float(np.percentile(cc, 95)) if nc else None, gt5=int((cc > 5).sum()), big=int(big.sum()),
               big_frac=float(big.mean()) if nc else None, new_wrong=new_wrong, new_far=new_far,
               wrong_total=int((cur["wrong"][cu] > 0).sum()), far_total=int((cur["far"][cu] > 0).sum()),
               lost_max=max((max(lost_runs(r), default=0) for r in co), default=0))
    out["L1"] = judged and (brate - rate >= L1_DROP - EPS) and out["videos_dropped"] >= L1_VIDEOS
    out["L2"] = (judged and nc >= L2_MIN_N and out["med"] - out["base_med"] >= max(L2_PX, L2_FRAC * S) - EPS)
    out["L3"] = judged and nc > 0 and out["big_frac"] >= L3_RATE - EPS
    ty = {}
    for k, i in enumerate(cur["idx"]):
        if i not in idx:
            continue
        for j, t in enumerate(cur["types"][k]):
            d = ty.setdefault(t, [0, 0])
            d[0] += 1
            d[1] += int(cur["ok"][k][j])
    out["by_type"] = {t: dict(n=d[0], rate=d[1] / d[0]) for t, d in sorted(ty.items())}
    return out


def judge(rows):
    """全セルの比較と、L / W の当たり。戻り値: (セルごとの結果のリスト, hits{規則: 当たりの印の集合}, 注記)"""
    cb = cube(rows)
    cells = sorted({k[0] for k in cb})
    results, hits = [], {f"W{i}": set() for i in range(1, 6)}
    by = {}
    for (cell, cond, method, mode), cur in cb.items():
        base = cb.get((cell, "raw", method, mode))
        if base is None:
            continue
        by[(cell, cond, method, mode)] = compare(cur, base, cell[0]) if cell[0] else compare(cur, base, 1)
    for (cell, cond, method, mode), c in sorted(by.items()):
        cur = cb[(cell, cond, method, mode)]
        kb = [x for x in cur["kbps"] if x is not None]
        pn = [x for x in cur["psnr"] if x is not None]
        results.append(dict(cell=list(cell), cond=cond, group=CONDS[cond]["group"], method=method, mode=mode,
                            kbps=float(np.mean(kb)) if kb else None, psnr=float(np.mean(pn)) if pn else None,
                            full_frames=float(np.mean([x for x in cur["full"] if x is not None])) if any(x is not None for x in cur["full"]) else None,
                            **c))
    for cell in cells:
        if cell[0] == 0:
            continue
        for cond in REAL:
            sd, sr = by.get((cell, cond, "SaddleTag", "detect")), by.get((cell, cond, "SaddleTag", "tracker"))
            if not sd:
                continue
            others = [by.get((cell, cond, m, "detect")) for m in ("ArUco", "AprilTag")]
            others = [o for o in others if o]
            if sd["new_wrong"] >= 1:
                hits["W3"].add((cell, cond))
            if sd["L1"] and others and max(o["rate"] for o in others) - sd["rate"] >= W1_GAP - EPS:
                hits["W1"].add((cell, cond))
            good = [o for o in others if o["common_n"] >= L2_MIN_N]
            if good and sd["L2"] and sd["med"] > min(o["med"] for o in good):
                hits["W2"].add((cell, cond, "L2"))
            if good and sd["L3"] and sd["big_frac"] > min(o["big_frac"] for o in good):
                hits["W2"].add((cell, cond, "L3"))
            if sr:
                dr = sd["rate"]
                if (sr["L1"] and dr - sr["rate"] >= W5_GAP - EPS) or sr["new_wrong"] >= 1 or sr["L3"]:
                    hits["W5"].add((cell, cond))
    for cond in REAL:                                                       # タグなし: 条件ごとに、ノイズをまとめて
        tot = {mode: 0 for mode in MODES}
        for nz in NOISES:
            for mode in MODES:
                c = by.get(((0, 0.0, nz), cond, "SaddleTag", mode))
                if c:
                    tot[mode] += c["new_far"]
        if tot["detect"] >= W4_MIN:
            hits["W4"].add((cond,))
    note = dict(W4_by_cond={c: {m: sum(by[((0, 0.0, nz), c, "SaddleTag", m)]["new_far"] for nz in NOISES
                                       if ((0, 0.0, nz), c, "SaddleTag", m) in by) for m in MODES} for c in REAL})
    return results, hits, note


def nearest_frame(dec, frames, truth, k, S):
    """復号した k 番目の画像のタグの周りが、圧縮前のどのフレーム（k-3 〜 k+1）に最も近いか。k より小さければ画像が古い。"""
    c, r = truth[k].mean(0), 0.75 * S
    x0, y0 = np.maximum((c - r).astype(int), 0)
    x1, y1 = (c + r).astype(int)
    d = dec[y0:y1, x0:x1].astype(float)
    return min(range(max(0, k - 3), min(len(frames), k + 2)), key=lambda j: np.mean((d - frames[j][y0:y1, x0:x1]) ** 2))


def cmd_lag(a):
    """復号した画像そのものが前のフレームのままになっている場所を数える（四隅の大外れの原因の確認）"""
    from concurrent.futures import ThreadPoolExecutor
    cell = parse_cells([a.cell])[0]

    def one(i):
        v = Video(*cell, i, "SaddleTag", a.seed)
        frames, truth = v.frames()
        with tempfile.TemporaryDirectory(prefix="evcv_") as wd:
            _, info = roundtrip(frames, CONDS["crf35"]["args"], wd)
            dec, _ = roundtrip(frames, CONDS["fix35"]["args"], wd, info["kbps"] * 1000)
        return [k for k in range(1, len(dec)) if nearest_frame(dec[k], frames, truth, k, cell[0]) < k]

    with ThreadPoolExecutor(a.workers) as p:
        late = list(p.map(one, range(a.n)))
    for i, ks in enumerate(late):
        print(f"video {i}: stale frames {ks}")
    print(f"frame 1 is stale in {sum(1 in ks for ks in late)} of {a.n} videos; stale frames in total {sum(map(len, late))}")


def cmd_table(a):
    rows = load(a.path)
    results, hits, note = judge(rows)
    re_results, retest = judge(load(a.retest))[:2] if a.retest else (None, None)
    conf = {k: (v & retest[k] if retest is not None else None) for k, v in hits.items()}
    checks = [r for r in rows if r.get("kind") == "check"]
    L = lambda c: "".join(n for n, f in (("1", c["L1"]), ("2", c["L2"]), ("3", c["L3"])) if f) or "-"  # noqa: E731
    f = lambda v: "-" if v is None else f"{v:.2f}"  # noqa: E731
    print("セル(一辺,速さ,σ) 条件 手法 モード | 本 | 検出% (基準%) | 共通n | ずれmed(基準) | 大外れ% | 別ID新 | 遠方新 | 最長見失い | L")
    for r in results:
        if r["cond"] == "raw":
            continue
        print(f"{tuple(r['cell'])} {r['cond']} {r['method']} {r['mode']} | {r['videos']} | {100 * r['rate']:.1f} ({100 * r['base_rate']:.1f})"
              f" | {r['common_n']} | {f(r['med'])} ({f(r['base_med'])}) | {f(None if r['big_frac'] is None else 100 * r['big_frac'])}"
              f" | {r['new_wrong']} | {r['new_far']} | {r['lost_max']} | {L(r) if r['judged'] else '未判定'}")
    for k, v in sorted(hits.items()):
        print(k, "当たり", len(v), sorted(v, key=str), "追試で確定:" if retest is not None else "", None if retest is None else sorted(conf[k], key=str))
    print("W4 条件ごと（タグなし、基準 0 → 処理後 1 以上のフレーム数、ノイズ合計）:", note["W4_by_cond"])
    cells = sorted({tuple(r["cell"]) for r in results})
    hitcells = sorted({x[0] for v in hits.values() for x in v if isinstance(x[0], tuple)})
    print("追試のセル:", " ".join(f"{c[0]},{c[1]:g},{c[2]:g}" for c in hitcells) or "なし")
    if a.write:
        from env_info import env_info
        RESULTS.mkdir(exist_ok=True)
        jp = RESULTS / "camera_video.json"
        ser = lambda s: sorted((list(x[0]) if isinstance(x[0], tuple) else x[0],) + tuple(x[1:]) for x in s)  # noqa: E731
        json.dump(dict(env=env_info(), ffmpeg=next((r["ffmpeg"] for r in rows if r.get("ffmpeg")), None),
                       x264=next((r["x264"] for r in rows if r.get("x264")), None), checks=checks,
                       setup=dict(W=W, H=H, fps=FPS, frames=N_FRAMES, gop=GOP, tilt_max=TILT_MAX, dir_max=DIR_MAX, seed=SEED,
                                  retest_seed=RETEST_SEED, base_args=BASE, conds={c: dict(group=d["group"], args=d["args"],
                                  other=d["other"], rate_of=d.get("rate_of")) for c, d in CONDS.items()},
                                  rules=dict(L1_DROP=L1_DROP, L1_VIDEOS=L1_VIDEOS, L2_MIN_N=L2_MIN_N, L2_PX=L2_PX, L2_FRAC=L2_FRAC,
                                             L3_PX=L3_PX, L3_FRAC=L3_FRAC, L3_RATE=L3_RATE, MIN_BASE_RATE=MIN_BASE_RATE,
                                             W1_GAP=W1_GAP, W5_GAP=W5_GAP, W4_MIN=W4_MIN)),
                       cells=results, retest_cells=re_results, hits={k: [list(map(str, x)) for x in ser(v)] for k, v in hits.items()},
                       confirmed=None if retest is None else {k: [list(map(str, x)) for x in ser(v)] for k, v in conf.items()},
                       w4_by_cond=note["W4_by_cond"], n_cells=len(cells)),
                  open(jp, "w"), indent=1, ensure_ascii=False)
        print("wrote", jp)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("checks")
    c.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--n", type=int, default=12, help="1 セルの動画の本数")
    r.add_argument("--tagless", type=int, default=6, help="タグなしの動画の本数（ノイズごと）")
    r.add_argument("--frames", type=int, default=N_FRAMES)
    r.add_argument("--seed", type=int, default=SEED, help=f"場面の seed（追試は {RETEST_SEED}）")
    r.add_argument("--cells", nargs="*", help="セル S,速さ,σ（タグなしは 0,0,σ）。既定は全セル")
    r.add_argument("--cond", nargs="*", help=f"条件（既定: 全部 {list(CONDS)}）")
    r.add_argument("--workers", type=int, default=3)
    r.add_argument("--budget", type=float, default=55)
    r.add_argument("--root", default="")
    r.add_argument("--tag", default="180b")
    t = sub.add_parser("table")
    t.add_argument("path")
    t.add_argument("--retest", help="追試の JSONL（当たったセルだけ）")
    t.add_argument("--write", action="store_true", help="benchmarks/results/camera_video.json に書く")
    g = sub.add_parser("lag")
    g.add_argument("--cell", default="32,3.25,8")
    g.add_argument("--n", type=int, default=12)
    g.add_argument("--seed", type=int, default=SEED)
    g.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    if a.cmd == "run":
        bad = [x for x in (a.cond or []) if x not in CONDS]
        if bad:
            ap.error(f"unknown condition {bad}")
        if a.cond and "raw" not in a.cond:
            a.cond = ["raw"] + a.cond            # 基準は常に一緒に測る
        a.workers = min(a.workers, 3)
    {"checks": cmd_checks, "run": cmd_run, "table": cmd_table, "lag": cmd_lag}[a.cmd](a)


if __name__ == "__main__":
    main()
