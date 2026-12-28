"""#253 の最終確認（と予行）を 1 つの命令で流す。
  python benchmarks/check_line_blur.py --main-src <main の src> --main-rev origin/main --out <空の dir> \\
      --pose-seeds S1..S5 --bend-seeds B1 B2 B3 --blur-seeds T1..T5 [--rehearsal] [--lock <SPEED_LOCK>] [--dry]
順番（同時に回すのは 3 本まで。段は 1 つずつ）:
  1. pose_cov: single・occ・layout・line・layoutbg・dark・tgt・shade を pose-seeds で、bend を bend-seeds で、main と新しい src の両方で回す（eval_pose_cov.py batch）
  2. pose_cov の判定（eval_pose_cov.py cmp --kind-changes --bend）。tgt・shade の判定（TG・SH）、指紋が違う場面の内訳（KX）を含む
  3. blur-kind（eval_blur_kind.py final --issue 253）: 生成と判定、最後に時間。時間の前に ps で他の python が動いていないことを待ち、SPEED_LOCK を置いて単独で測る
--rehearsal: 調整用の乱数（TUNING）だけを許す。外すと、使っていない乱数だけを許し、--allow-seed・--final を付ける。
#263: 判定の中身（KX・KH・B2・B3・K5・K6・D1 B4・B5）を直した。#253 の最終確認は 4 項目が不合格で、例外としてマージした（記録はそのまま）。命令は変えない。
終了コード 0 は、判定の全部が合格。段ごとの出力は <out>/ に残す。"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
POSE_WHAT = ("single", "occ", "layout", "line", "layoutbg", "dark", "tgt", "shade")


def plan(a, expand=False):
    """段ごとのコマンド [(名前, argv, 出力ファイル)]。expand: 判定の入力に、回し終えた jsonl を並べる（回す前は <dir>/*.jsonl と書くだけ）。"""
    out = Path(a.out)
    pose = out / "pose"
    py, ev, bk = sys.executable, str(HERE / "eval_pose_cov.py"), str(HERE / "eval_blur_kind.py")
    seeds = [str(s) for s in a.pose_seeds]
    bend = [str(s) for s in a.bend_seeds]
    allow = [] if a.rehearsal else ["--allow-seed"]
    common = ["--outdir", str(pose), "--main-src", a.main_src] + (["--main-rev", a.main_rev] if a.main_rev else []) + ["--jobs", "3"] + allow
    stages = [
        ("pose_cov 回す", [py, ev, "batch", *common, "--seeds", *seeds, "--what", *POSE_WHAT], out / "pose_batch.txt"),
        ("pose_cov 回す（曲がった紙）", [py, ev, "batch", *common, "--seeds", *bend, "--what", "bend"], out / "bend_batch.txt"),
        ("pose_cov 判定", [py, ev, "cmp", *([str(f) for f in sorted(pose.glob("*.jsonl"))] if expand else [str(pose / "*.jsonl")]), "--kind-changes", "--bend", str(pose), "--bend-seeds", *bend], out / "pose_cmp.txt"),
        ("blur-kind と時間", [py, bk, "final", "--issue", "253", "--main-src", a.main_src, "--new-src", a.new_src, "--seeds", *[str(s) for s in a.blur_seeds],
                           "--out", str(out / "blur"), "--jobs", "3", "--wait-alone"] + (["--lock", a.lock] if a.lock else []) + (["--rehearsal"] if a.rehearsal else []), out / "blur_final.txt"),
    ]
    return stages


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--main-src", required=True, help="main（変更前）の saddletag/ を含む dir")
    ap.add_argument("--main-rev", default="", help="main-src の内容がこの git の版と同じことを確かめる")
    ap.add_argument("--new-src", default=str(REPO / "src"), help="直した版の src（既定: この repo の src）")
    ap.add_argument("--out", required=True, help="出力の dir（空か、まだない）")
    ap.add_argument("--pose-seeds", type=int, nargs=5, required=True, help="pose_cov・tgt・shade の乱数 5 つ")
    ap.add_argument("--bend-seeds", type=int, nargs="+", required=True, help="曲がった紙の乱数")
    ap.add_argument("--blur-seeds", type=int, nargs=5, required=True, help="blur-kind の乱数 5 つ")
    ap.add_argument("--rehearsal", action="store_true", help="調整用の乱数だけ")
    ap.add_argument("--lock", default="", help="SPEED_LOCK のファイル（時間を測る間だけ置く。ほかの段もこれがあれば待つ）")
    ap.add_argument("--dry", action="store_true", help="コマンドを出すだけ")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} は空でない（前の結果を混ぜない）")
    if Path(a.new_src).resolve() == Path(a.main_src).resolve():
        sys.exit("--main-src と --new-src が同じ")
    stages = plan(a)
    if a.dry:
        for name, cmd, f in stages:
            print(f"[{name}] PYTHONPATH={a.new_src}:{HERE}", " ".join(cmd), "->", f)
        return 0
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=f"{a.new_src}{os.pathsep}{HERE}")
    if a.lock:
        env["SPEED_LOCK"] = a.lock
    t0, rc, took = time.time(), {}, {}
    for name, cmd, f in stages:
        if name == "pose_cov 判定":                          # 回した後の jsonl を数え直す
            cmd = plan(a, True)[2][1]
        t = time.time()
        with open(f, "w") as fh:
            p = subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, text=True)
        rc[name], took[name] = p.returncode, time.time() - t
        print(f"[{p.returncode}] {name}: {took[name] / 60:.1f} 分 -> {f}", flush=True)
        if p.returncode and "判定" not in name and "blur-kind" not in name:
            break                                            # 回す段の失敗は、判定に進まない
    print(f"\n全体 {(time.time() - t0) / 60:.1f} 分")
    for name, code in rc.items():
        print(f"  {name}: {'合格' if code == 0 else '不合格または失敗（終了コード ' + str(code) + '）'}")
    return 0 if len(rc) == len(stages) and not any(rc.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
