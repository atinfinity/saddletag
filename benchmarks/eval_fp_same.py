"""#256 の F1: 誤検出用の画像（偽物のタグ・鏡像・タグのない画像）で、main と新の detect の結果が 1 件も変わらないことを調べる。

  gen  --out X.json [--seed 777] [--n 60] [--mirror-n 30] [--shake-n 250] [--uneven-n 60]
       今の src で次の画像を作り、画像ごとの検出（ID・hamming・四隅を 0.01 px に丸めたもの）を書く。
       blurkind: eval_blur_kind.py の偽物（fp_image）と鏡像（mirror_image）。shake: bench_shake_fakes.py の画像（偽物 4 種 x n 枚 x ブレ 4 種）。
       uneven: eval_uneven.py のタグのない画像（NNONE 枚 x 4 設定）。
  scenes: eval_pose_cov のタグのある場面（single・tgt・shade・occs・occ。検出がある画像）。
  diff A.json B.json
       2 つの結果で検出が違う画像を数える。誤検出用の画像（scene 以外）は 0 件でなければ不合格、画像が 0 枚も不合格。scene は報告だけ。

main の src と新の src は、PYTHONPATH を替えて別々に gen する。
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import cv2  # noqa: E402
import numpy as np  # noqa: E402

import saddletag as st  # noqa: E402

cv2.setNumThreads(1)


def _rec(ds):
    return [[int(d.id), int(d.hamming), [round(float(v), 2) for v in np.ravel(d.corners)]] for d in ds]


class _Tap:
    """st.detect を包んで、呼ばれるたびの検出を記録する。"""

    def __init__(self):
        self.calls = []
        self.real = st.detect

    def __enter__(self):
        def wrapped(*a, **k):
            ds = self.real(*a, **k)
            self.calls.append(_rec(ds))
            return ds
        st.detect = wrapped
        return self

    def __exit__(self, *e):
        st.detect = self.real


def gen_blurkind(seed, n, mirror_n):
    import eval_blur_kind as bk
    ev, real, fake, out = bk.ev, bk.ev.tag_tex, [None], []

    def tex(tid, margin):
        t = np.kron(np.pad(fake[0], 4, constant_values=1), np.ones((ev.PPM, ev.PPM), np.uint8)).astype(np.float32) * 255
        c = int(round((4 - margin) * ev.PPM))
        return t[c:len(t) - c, c:len(t) - c]
    for j in range(n + mirror_n):
        if j < n:
            ev.tag_tex = tex
            try:
                _, img = bk.fp_image(seed, j, fake)
            finally:
                ev.tag_tex = real
        else:
            img = bk.mirror_image(seed, j - n)
        out.append([f"blurkind {seed} {j}", _rec(st.detect(img))])
    return out


def gen_shake(n):
    import bench_shake_fakes as bs
    with _Tap() as tap:
        bs.run_seed(1, n)
    return [[f"shake {i}", c] for i, c in enumerate(tap.calls)]


def gen_uneven(n):
    import eval_uneven as un
    from saddletag import render as rd
    out = []
    for i in range(n):
        rng = np.random.default_rng(5000 + i)
        bgi = rd.background(un.W, un.H, rng)
        img = np.clip(bgi + rng.normal(0, 2.0, bgi.shape), 0, 255).astype(np.uint8)
        for k, w, tl in un.RUNS:
            out.append([f"uneven {i} {k}", _rec(st.detect(img, work_size=w, tilted=tl))])
    return out


def gen_scenes(seed, n):
    """タグのある場面（eval_pose_cov の single・tgt・shade・occs・occ）。検出がある画像でも detect の結果が変わらないことを見る。"""
    import eval_pose_cov as pc
    out = []
    for what in ("single", "tgt", "shade", "occs", "occ"):
        for i in range(n):
            cv2.setRNGSeed((seed * 100003 + i) % 2147483647)
            img = pc.single_scene(seed, i, what)[0]
            out.append([f"scene {what} {seed} {i}", _rec(st.detect(img))])
    return out


def cmd_gen(a):
    rows = gen_blurkind(a.seed, a.n, a.mirror_n) + gen_shake(a.shake_n) + gen_uneven(a.uneven_n) + gen_scenes(a.seed, a.scenes_n)
    import eval_pose_cov as pc
    src = Path(st.__file__).resolve().parent
    json.dump(dict(src=str(src), src_hash=pc._hash_files(pc._tree_files(src.parent)), tool_hash=pc._tool_hash(), rows=rows), open(a.out, "w"))
    print(f"{len(rows)} 枚 / 検出あり {sum(bool(r[1]) for r in rows)} 枚 -> {a.out}")


def diff_rows(A, B):
    """(比べた枚数, 違う枚数, 違うものの名前)。名前や枚数が合わなければ違うと数える。"""
    da, db = {r[0]: r[1] for r in A}, {r[0]: r[1] for r in B}
    names = sorted(set(da) | set(db))
    bad = [k for k in names if da.get(k) != db.get(k)]
    return len(names), len(bad), bad


def _die(msg):
    """F1 を判定できない（取り違え・古い形）は終了コード 2。F1 の不合格（検出が違う）は 1。"""
    print(msg, file=sys.stderr)
    sys.exit(2)


def cmd_diff(a):
    """F1 は誤検出用の画像（scene 以外）で検出が 1 枚も違わないこと。scene（タグのある場面）は報告だけ（対象の検出は変わってよく、pose_cov の評価の E0 が見る）。"""
    JA, JB = json.load(open(a.a)), json.load(open(a.b))
    if not (JA.get("src_hash") and JB.get("src_hash") and JA.get("tool_hash")):
        _die("F1: gen の出力に src・道具の指紋がない（古い形。流し直す）")
    if JA["tool_hash"] != JB["tool_hash"]:
        _die("F1: main と新で道具の指紋が違う")
    if a.main_hash and a.new_hash and (JA["src_hash"], JB["src_hash"]) != (a.main_hash, a.new_hash):
        _die(f"F1: 測った src の指紋 {JA['src_hash']}/{JB['src_hash']} が、run の {a.main_hash}/{a.new_hash} と違う（古い結果か取り違え）")
    if JA["src_hash"] == JB["src_hash"]:
        _die("F1: main と新の src の内容が同じ（取り違えの疑い）")
    A, B = JA["rows"], JB["rows"]
    keep = lambda R, sc: [r for r in R if r[0].startswith("scene") == sc]
    n, nb, bad = diff_rows(keep(A, False), keep(B, False))
    ns, nsb, sbad = diff_rows(keep(A, True), keep(B, True))
    det = lambda R: sum(bool(r[1]) for r in R)
    print(f"F1: 誤検出用の画像 {n} 枚（検出あり main {det(keep(A, False))} / 新 {det(keep(B, False))}）、検出が違う画像 {nb} 枚、{'合格' if nb == 0 and n > 0 else '不合格'}")
    print(f"報告: タグのある場面 {ns} 枚（検出あり main {det(keep(A, True))} / 新 {det(keep(B, True))}）、検出が違う画像 {nsb} 枚")
    for k in (bad + sbad)[:30]:
        print("  ", k)
    sys.exit(0 if nb == 0 and n > 0 else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("gen")
    g.add_argument("--out", required=True)
    g.add_argument("--seed", type=int, default=777)
    g.add_argument("--n", type=int, default=60)
    g.add_argument("--mirror-n", type=int, default=30)
    g.add_argument("--shake-n", type=int, default=250)
    g.add_argument("--uneven-n", type=int, default=60)
    g.add_argument("--scenes-n", type=int, default=200, help="タグのある場面の数（single・tgt・shade・occs・occ それぞれ）")
    d = sp.add_parser("diff")
    d.add_argument("a")
    d.add_argument("b")
    d.add_argument("--main-hash", default="", help="main の src の指紋（run の meta の main_hash）。あれば F1 の gen がその src のものか確かめる")
    d.add_argument("--new-hash", default="", help="新しい src の指紋（run の meta の new_hash）")
    a = ap.parse_args()
    {"gen": cmd_gen, "diff": cmd_diff}[a.cmd](a)


if __name__ == "__main__":
    main()
