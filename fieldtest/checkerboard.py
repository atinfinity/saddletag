"""校正用のチェッカーボードを作る。印刷用の PDF（A4、ベクタ）か PNG（解像度を指定）。

    uv run python fieldtest/checkerboard.py --board 9x6 --square-mm 25 -o board.pdf
    uv run python fieldtest/checkerboard.py --board 9x6 --square-mm 25 --dpi 300 -o board.png

- `--board` は内側の交点の数（calibrate.py と同じ）。マスは (横+1)x(縦+1) 個。
- PDF は 1 マスの実寸どおりに描き、下に 100 mm の目盛りと寸法を書く。印刷は「実際のサイズ」（拡大縮小なし）で。
  印刷したらマスを定規で測り、その値を calibrate.py の `--square-mm` に渡す。
- PNG は周りに 1 マス分の白を付け、解像度（dpi）を画像に書き込む。
- タブレットに表示するときは、docs/display/ の表示ページの「チェッカー」を使う。
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrate import parse_board, positive_float, positive_int  # noqa: E402

PT = 72.0 / 25.4      # PDF の 1 mm
A4 = (210.0, 297.0)
MARGIN = 8.0       # 用紙の端からの余白（mm）。多くのプリンタの印刷できない範囲より広い


def board_image(pattern, px_per_square, margin=1):
    """白黒のボード（uint8、白 255）。左上のマスは黒。周りに margin マス分の白。"""
    c, r = pattern[0] + 1, pattern[1] + 1
    cells = (np.indices((r, c)).sum(0) % 2).astype(np.uint8) * 255
    cells = np.pad(cells, margin, constant_values=255)
    return np.kron(cells, np.ones((px_per_square, px_per_square), np.uint8))


def _f(v):
    return f"{v:.3f}".rstrip("0").rstrip(".") or "0"


def board_pdf(pattern, square_mm, scale_mm=100.0):
    """A4 の 1 ページの PDF（bytes）。ボードが縦に入らなければ横向き。入らなければ ValueError。"""
    c, r = pattern[0] + 1, pattern[1] + 1
    bw, bh = c * square_mm, r * square_mm
    footer = 12.0      # 目盛りと寸法の文字
    pw, ph = A4
    if bw > pw - 2 * MARGIN or bh > ph - 2 * MARGIN - footer:
        pw, ph = ph, pw
    if bw > pw - 2 * MARGIN or bh > ph - 2 * MARGIN - footer:
        raise ValueError(f"A4 に入りません（ボード {bw:g}x{bh:g} mm）。--square-mm を小さくしてください")
    x0, y0 = (pw - bw) / 2, (ph - footer - bh) / 2      # 左上（mm、y は下向き）
    ops = ["0 g"]
    for i in range(r):
        for j in range(c):
            if (i + j) % 2 == 0:
                x, y = x0 + j * square_mm, y0 + i * square_mm
                ops.append(f"{_f(x * PT)} {_f((ph - y - square_mm) * PT)} {_f(square_mm * PT)} {_f(square_mm * PT)} re")
    ops.append("f")
    scale = min(scale_mm, pw - 2 * MARGIN)
    by = y0 + bh + 4
    ops.append(f"{_f(x0 * PT)} {_f((ph - by - 2) * PT)} {_f(scale * PT)} {_f(2 * PT)} re f")
    label = (f"checkerboard {pattern[0]}x{pattern[1]} inner corners, square {square_mm:g} mm. "
             f"Bar = {scale:g} mm. Print at 100% (actual size).")
    ops.append(f"BT /F1 {_f(3 * PT)} Tf {_f(x0 * PT)} {_f((ph - by - 7) * PT)} Td ({label}) Tj ET")
    data = "\n".join(ops).encode("latin-1")
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [4 0 R] /Count 1 >>",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
            (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {_f(pw * PT)} {_f(ph * PT)}] "
             f"/Resources << /Font << /F1 3 0 R >> >> /Contents 5 0 R >>").encode(),
            f"<< /Length {len(data)} >>\nstream\n".encode() + data + b"\nendstream"]
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offs = []
    for k, o in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{k} 0 obj\n".encode() + o + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offs)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def main(argv=None):
    p = argparse.ArgumentParser(description="校正用のチェッカーボード（PDF か PNG）を作る")
    p.add_argument("--board", type=parse_board, default=(9, 6), help="内側の交点の数 横x縦（既定: 9x6）")
    p.add_argument("--square-mm", type=positive_float, default=25.0, help="1 マスの実寸 mm（既定: 25）")
    p.add_argument("--dpi", type=positive_int, default=300, help="PNG の解像度（既定: 300）")
    p.add_argument("-o", "--out", default="checkerboard.pdf", help="出力（.pdf か .png、既定: checkerboard.pdf）")
    a = p.parse_args(argv)
    out = Path(a.out)
    if out.suffix.lower() == ".pdf":
        try:
            out.write_bytes(board_pdf(a.board, a.square_mm))
        except ValueError as e:
            p.error(str(e))
    elif out.suffix.lower() == ".png":
        from PIL import Image
        px = max(1, round(a.square_mm / 25.4 * a.dpi))
        Image.fromarray(board_image(a.board, px)).save(out, dpi=(a.dpi, a.dpi))
        if abs(px - a.square_mm / 25.4 * a.dpi) > 1e-6:
            print(f"注意: 1 マスを {px} 画素に丸めたので、{a.dpi} dpi での実寸は {px / a.dpi * 25.4:.2f} mm です")
    else:
        p.error("出力は .pdf か .png")
    print(f"書いた: {out}（交点 {a.board[0]}x{a.board[1]}、1 マス {a.square_mm:g} mm）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
