"""Command line.

    saddletag [image ...]        prints the dictionary summary and the tags found in each image
    saddletag gen IDS -o OUT     makes markers (SVG / PNG / printable PDF sheet), see saddletag.gen
"""
import sys

import cv2

from . import CODES, MIN_DIST, M, N, detect


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "gen":           # a file literally named "gen" can be given as ./gen
        from . import gen
        return gen.main(argv[1:])
    print(f"SaddleTag: {N}x{N} blocks, {M}x{M} modules, {len(CODES)} ids, min Hamming distance {MIN_DIST}")
    for path in argv:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"cannot read {path}", file=sys.stderr)
            return 1
        for d in detect(img):
            print(d.id, d.corners.round(2).tolist())
    return 0


if __name__ == "__main__":
    sys.exit(main())
