"""チェッカーボードの画像でカメラを校正し、校正ファイル（JSON、形式は calib.py）を書く。

    uv run python fieldtest/calibrate.py calib_imgs/ --board 9x6 --square-mm 25 -o calib.json
    uv run python fieldtest/calibrate.py calib_imgs/ --model fisheye --square-mm 25 -o calib.json
    uv run python fieldtest/calibrate.py --camera 0 --save-dir calib_imgs --square-mm 25 -o calib.json

- `--board` は内側の交点の数（横x縦）。マス目の数ではない（9x6 の交点なら 10x7 マス）。
- `--model brown` は `cv2.calibrateCamera`（k1, k2, p1, p2, k3）、`--model fisheye` は `cv2.fisheye.calibrate`（k1..k4）。
- `--camera N` はカメラ N の映像を出し、スペースで 1 枚撮る。q か Esc で撮影を終えて校正する。
  プレビューは縮小画像で軽く探して交点を重ねるだけで、撮る瞬間に元の解像度で探し直して詰める（見つからなければ撮らない）。
  撮った画像は `--save-dir` に保存するので、あとでフォルダを指定してやり直せる。
- 再投影誤差（RMS）、使った枚数、画像ごとの誤差を表示する。`--max-err` を付けると、それより誤差の大きい画像を
  外して 1 回だけ校正し直す。
"""
import argparse
import math
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calib import save_calib  # noqa: E402

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
_SUBPIX = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 40, 1e-3)
PREVIEW_SIDE = 640      # プレビューで探す縮小画像の長い辺（px）
_PREVIEW_FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK


def parse_board(text):
    """'9x6' → (9, 6)。内側の交点の数（横, 縦）。"""
    try:
        c, r = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"横x縦 の形で: {text!r}") from None
    if c < 2 or r < 2:
        raise argparse.ArgumentTypeError(f"交点は 2 以上: {text!r}")
    return c, r


def positive_float(text):
    """0 より大きい有限の数。"""
    try:
        v = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"数を指定してください: {text!r}") from None
    if not math.isfinite(v) or v <= 0:
        raise argparse.ArgumentTypeError(f"0 より大きい数を指定してください: {text!r}")
    return v


def positive_int(text):
    """1 以上の整数。"""
    try:
        v = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"整数を指定してください: {text!r}") from None
    if v < 1:
        raise argparse.ArgumentTypeError(f"1 以上の整数を指定してください: {text!r}")
    return v


def board_points(pattern, square):
    """ボード上の交点の座標（z = 0、単位は square と同じ）。並びは OpenCV の検出結果と同じ。"""
    c, r = pattern
    obj = np.zeros((c * r, 3), np.float64)
    obj[:, :2] = np.mgrid[0:c, 0:r].T.reshape(-1, 2) * square
    return obj


def _subpix_win(c, pattern):
    """cornerSubPix の窓の半径。隣の交点までの最短距離の 3 割ほど（2〜5 画素）にして、隣のマスに掛からないようにする。"""
    g = c.reshape(pattern[1], pattern[0], 2)
    d = min(np.linalg.norm(np.diff(g, axis=0), axis=2).min(), np.linalg.norm(np.diff(g, axis=1), axis=2).min())
    w = int(np.clip(d * 0.3, 2, 5))
    return (w, w)


def find_corners(gray, pattern):
    """交点を探す。見つかれば (N, 2) の画素座標、だめなら None。

    findChessboardCornersSB で探し（見つからなければ findChessboardCorners）、cornerSubPix で詰める。
    合成画像では、SB の座標だけだと歪みの強いところで焦点距離が 0.3 % ほど大きく出たが、cornerSubPix を
    足すと真値に近づいた（tests/test_fieldtest_calib.py）。
    """
    ok, c = cv2.findChessboardCornersSB(gray, pattern, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if not ok:
        ok, c = cv2.findChessboardCorners(gray, pattern, flags=cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not ok:
            return None
    c = cv2.cornerSubPix(gray, c.astype(np.float32), _subpix_win(c, pattern), (-1, -1), _SUBPIX)
    return c.reshape(-1, 2).astype(np.float64)


def find_corners_preview(gray, pattern, max_side=PREVIEW_SIDE):
    """プレビュー用の軽い探索。長い辺を max_side 画素に縮めて、FAST_CHECK 付きの findChessboardCorners で探す。
    見つかれば元の画像の画素座標の (N, 2)（表示用で精度は粗い）、だめなら None。

    ボードの無い 1280x720 では find_corners が 1 フレーム 0.2〜0.3 秒かかり、プレビューが 4 fps ほどに落ちた。
    撮る画像の交点は、撮る瞬間に find_corners で元の解像度から探し直す。
    """
    s = min(1.0, max_side / max(gray.shape[:2]))
    small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else gray
    ok, c = cv2.findChessboardCorners(small, pattern, flags=_PREVIEW_FLAGS)
    if not ok:
        return None
    return (c.reshape(-1, 2).astype(np.float64) + 0.5) / s - 0.5


class CalibrationError(RuntimeError):
    """校正の計算が失敗した（OpenCV が cv2.error を投げた）。"""


_HINTS = {
    "fisheye": ("- 傾けた画像（上下左右に 20〜40°）や、画面の端と隅にボードが写った画像を足して撮り直す\n"
                "- ぶれた画像や交点の取り違えがないか確かめ、画像ごとの誤差が大きいものを外す\n"
                "- 画角が 120° ほどまでなら --model brown を試す"),
    "brown": ("- 傾けた画像や、画面の端と隅にボードが写った画像を足して撮り直す\n"
              "- 画角がおよそ 120° を超えるなら --model fisheye を試す"),
}


def calibrate(objs, pts, size, model="brown"):
    """校正する。戻り値は {"K", "dist", "rms", "errors"}。errors は画像ごとの再投影誤差（RMS、px）。

    OpenCV の計算が失敗したら（条件の悪い画像の組で cv2.fisheye.calibrate がよく失敗する）CalibrationError。
    """
    try:
        return _calibrate(objs, pts, size, model)
    except cv2.error as e:
        detail = " ".join(re.sub(r"^\s*> ?", "", e.err or str(e), flags=re.M).split())
        raise CalibrationError(f"{model} の校正に失敗しました（{len(pts)} 枚）。次を試してください:\n{_HINTS[model]}\n"
                               f"（OpenCV: {detail}）") from e


def _calibrate(objs, pts, size, model):
    if model == "brown":
        rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
            [o.astype(np.float32) for o in objs], [p.astype(np.float32) for p in pts], size, None, None)
        proj = [cv2.projectPoints(o, rv, tv, K, dist)[0] for o, rv, tv in zip(objs, rvecs, tvecs)]
    elif model == "fisheye":
        flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
        crit = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 200, 1e-9)
        rms, K, dist, rvecs, tvecs = cv2.fisheye.calibrate(
            [o.reshape(-1, 1, 3) for o in objs], [p.reshape(-1, 1, 2) for p in pts], size,
            np.zeros((3, 3)), np.zeros((4, 1)), flags=flags, criteria=crit)
        proj = [cv2.fisheye.projectPoints(o.reshape(-1, 1, 3), rv, tv, K, dist)[0]
                for o, rv, tv in zip(objs, rvecs, tvecs)]
    else:
        raise ValueError(f"model は brown か fisheye: {model!r}")
    errors = [float(np.sqrt(np.mean(np.sum((q.reshape(-1, 2) - p) ** 2, axis=1)))) for q, p in zip(proj, pts)]
    return {"K": K, "dist": np.asarray(dist).ravel(), "rms": float(rms), "errors": errors}


def load_folder(folder, pattern):
    """フォルダの画像から交点を探す。戻り値は (名前, 交点) のリストと画像の大きさ (w, h)。"""
    if not Path(folder).is_dir():
        raise SystemExit(f"フォルダがありません: {folder}")
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in EXTS)
    if not files:
        raise SystemExit(f"画像がありません: {folder}")
    found, size = [], None
    for p in files:
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if g is None:
            print(f"  読めない: {p.name}")
            continue
        s = (g.shape[1], g.shape[0])
        if size is None:
            size = s
        elif s != size:
            print(f"  大きさが違うので外す: {p.name} {s[0]}x{s[1]}（先頭は {size[0]}x{size[1]}）")
            continue
        c = find_corners(g, pattern)
        if c is None:
            print(f"  ボードが見つからない: {p.name}")
            continue
        found.append((p.name, c))
    return found, size


def capture(cam, pattern, save_dir):
    """カメラから撮る。スペースで 1 枚（元の解像度でボードが見つかったときだけ）、q か Esc で終わる。"""
    cap = cv2.VideoCapture(cam)
    if not cap.isOpened():
        raise SystemExit(f"カメラ {cam} を開けません")
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    found, size, stamp = [], None, time.strftime("%Y%m%d-%H%M%S")
    win = "calibrate: space = 撮る, q = 終わる"
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            c = find_corners_preview(g, pattern)
            view = frame.copy()
            if c is not None:
                cv2.drawChessboardCorners(view, pattern, c.astype(np.float32).reshape(-1, 1, 2), True)
            cv2.putText(view, f"{len(found)} shots" + ("" if c is not None else "  (no board)"), (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            cv2.imshow(win, view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                c = find_corners(g, pattern)
                if c is None:
                    print("  ボードが見つからないので撮りません（交点がすべて写っているか、ぶれていないか確かめてください）")
                    continue
                name = f"calib_{stamp}_{len(found):03d}.png"
                cv2.imwrite(str(save_dir / name), frame)
                found.append((name, c))
                size = (g.shape[1], g.shape[0])
                print(f"  撮った: {save_dir / name}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return found, size


def print_result(names, res, model, size):
    print(f"モデル: {model}  画像の大きさ: {size[0]}x{size[1]}")
    print(f"使った枚数: {len(names)}  再投影誤差 RMS: {res['rms']:.3f} px")
    print("画像ごとの誤差（RMS px）:")
    for name, e in sorted(zip(names, res["errors"]), key=lambda x: -x[1]):
        print(f"  {e:7.3f}  {name}")
    K = res["K"]
    print(f"fx={K[0, 0]:.2f} fy={K[1, 1]:.2f} cx={K[0, 2]:.2f} cy={K[1, 2]:.2f}")
    print("dist=" + " ".join(f"{v:.5f}" for v in res["dist"]))


def _parser():
    p = argparse.ArgumentParser(description="チェッカーボードの画像でカメラを校正し、校正ファイル（JSON）を書く")
    p.add_argument("folder", nargs="?", help="チェッカーボードを撮った画像のフォルダ（--camera のときは不要）")
    p.add_argument("--camera", type=int, help="このカメラ番号から撮る（OpenCV の VideoCapture）")
    p.add_argument("--save-dir", default="calib_images", help="--camera で撮った画像の保存先（既定: calib_images）")
    p.add_argument("--board", type=parse_board, default=(9, 6), help="内側の交点の数 横x縦（既定: 9x6）")
    p.add_argument("--square-mm", type=positive_float, required=True, help="1 マスの実寸（mm）。印刷やタブレットで測った値")
    p.add_argument("--model", choices=["brown", "fisheye"], default="brown", help="歪みのモデル（既定: brown）")
    p.add_argument("--max-err", type=positive_float, help="画像ごとの誤差がこれ（px）を超える画像を外して校正し直す")
    p.add_argument("--min-images", type=positive_int, default=8, help="これより少ないと校正しない（既定: 8）")
    p.add_argument("-o", "--out", default="calib.json", help="校正ファイルの出力先（既定: calib.json）")
    return p


def main(argv=None):
    try:
        return _main(argv)
    except CalibrationError as e:
        raise SystemExit(str(e)) from None


def _main(argv):
    a = _parser().parse_args(argv)
    if (a.folder is None) == (a.camera is None):
        _parser().error("画像のフォルダか --camera のどちらか 1 つを指定してください")
    if a.camera is not None:
        found, size = capture(a.camera, a.board, a.save_dir)
    else:
        found, size = load_folder(a.folder, a.board)
    if len(found) < a.min_images:
        raise SystemExit(f"ボードが見つかった画像が {len(found)} 枚で、{a.min_images} 枚に足りません")
    obj = board_points(a.board, a.square_mm)
    names = [n for n, _ in found]
    pts = [c for _, c in found]
    res = calibrate([obj] * len(pts), pts, size, a.model)
    if a.max_err is not None:
        keep = [i for i, e in enumerate(res["errors"]) if e <= a.max_err]
        if len(keep) < len(pts):
            print(f"誤差が {a.max_err} px を超える {len(pts) - len(keep)} 枚を外して校正し直します")
            if len(keep) < a.min_images:
                raise SystemExit(f"残りが {len(keep)} 枚で、{a.min_images} 枚に足りません")
            names = [names[i] for i in keep]
            pts = [pts[i] for i in keep]
            res = calibrate([obj] * len(pts), pts, size, a.model)
    print_result(names, res, a.model, size)
    save_calib(a.out, a.model, res["K"], res["dist"], size, res["rms"], len(pts))
    print(f"書いた: {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
