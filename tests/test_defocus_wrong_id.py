"""#113: a disc-shaped defocus (aperture blur, radius ~1 module) flips the bits of blocks whose neighbours hold the same
bit (the checkerboard of equal bits falls beyond the first zero of the disc's transfer function). The frame stays clean
and the flipped word is within 2 bits of ANOTHER ID, so detect() used to return that ID. The decoded ID must now also be
the best of all IDs under blur-kernel templates (_kernel_check)."""
import importlib.util
import pathlib

import cv2
import numpy as np
import pytest

import saddletag as st

P = 16        # pixels per module of the ideal front view

_spec = importlib.util.spec_from_file_location(
    "eval_defocus", pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "eval_defocus.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)


def _modq(tid, kind, r):
    """The 12 x 12 sampled modules of an ideal front view (noise free), blurred by a disc / Gaussian of radius r modules."""
    m = np.pad(st.module_matrix(tid), 1, constant_values=1).astype(np.float32)
    img = np.kron(m, np.ones((P, P), np.float32))
    if kind == "disk":
        img = cv2.filter2D(img, -1, ev.disk(r * P), borderType=cv2.BORDER_REPLICATE)
    elif r > 0:
        img = cv2.GaussianBlur(img, (0, 0), r * P)
    return img.reshape(12, P, 12, P)[:, P // 4:P - P // 4, :, P // 4:P - P // 4].mean((1, 3))


def _decoded(modq):
    inner = modq[2:-2, 2:-2].reshape(4, 2, 4, 2)
    v = (inner[:, 0, :, 0] + inner[:, 1, :, 1] - inner[:, 0, :, 1] - inner[:, 1, :, 0]) * 0.5
    return int(st._LUT_ID[int(st._to_word(v > 0))])


# disc r = 1.0 module: the frame check passes, the word is read as another ID (hamming 2)
@pytest.mark.parametrize("tid,other", [(24, 6), (3, 30), (18, 22), (20, 11), (28, 0)])
def test_disk_flip_is_rejected(tid, other):
    modq = _modq(tid, "disk", 1.0)
    assert _decoded(modq) == other          # the premise: this is what the bits say
    assert st._kernel_check(modq, tid)       # the true ID is still the best fit under the disc template
    assert not st._kernel_check(modq, other)


@pytest.mark.parametrize("kind,r", [("gauss", 0.0), ("gauss", 0.5), ("disk", 0.5), ("disk", 0.75)])
def test_true_id_passes(kind, r):
    for tid in range(len(st.CODES)):
        assert st._kernel_check(_modq(tid, kind, r), tid), (tid, kind, r)


def test_tables_do_not_change_blurdec():
    tb = st._blurdec_tables()
    assert tb["T"].shape == (36, 128, 64)
    k = st._kcheck_tables()
    assert k["T"].shape == (len(st._KCHECK_GAUSS) + len(st._KCHECK_DISK), 128, 64)


def _image(level, ri, size, tilt, i):
    """The same image as `benchmarks/eval_defocus.py run` (same seeds). Returns (image, true id)."""
    name, lens = [x for x in ev.LEVELS if x[0] == level][0]
    W, H = ev.RES[ri]
    r = np.random.default_rng(np.random.SeedSequence([1234, ri, size, tilt, i]))
    sc = ev.scene(r, W, H, size, tilt)
    ids = {m: int(r.integers(0, ev.n_ids(m))) for m in ev.METHODS}
    rn = np.random.default_rng(np.random.SeedSequence([5678, ev.crc(name), ri, size, tilt, i]))
    return ev.make_image(sc, st.module_matrix(ids["SaddleTag"]), lens, rn), ids["SaddleTag"], sc


# (level, resolution index, size px, tilt deg, image index) of benchmarks/eval_defocus.py. The commit before this fix
# returned another ID for these (24 -> 6, 30 -> 21, 28 -> 11), all 1280x720.
CASES_WRONG = [("disk r=0.95", 0, 80, 0, 53), ("disk r=0.95", 0, 160, 0, 6), ("disk r=0.9", 0, 160, 45, 7)]
# disc r=0.75 images that the commit before this fix detects with the right ID; they must still be detected
CASES_KEEP = [("disk r=0.75", 0, 80, 45, i) for i in (0, 1, 3, 4, 5)]


@pytest.mark.parametrize("case", CASES_WRONG)
def test_real_image_never_returns_another_id(case):
    img, tid, sc = _image(*case)
    near = [d for d in st.detect(img) if np.linalg.norm(d.corners.mean(0) - sc["center"]) < 0.5 * case[2]]
    assert all(d.id == tid for d in near)


def test_mild_disk_still_detected():
    n = 0
    for case in CASES_KEEP:
        img, tid, sc = _image(*case)
        n += any(d.id == tid for d in st.detect(img))
    assert n == len(CASES_KEEP)
