"""#145: strong disc defocus (radius about 1 module) flips bits, so the exact word is another ID or fails the template check
although the frame is fine. _diskdec reads the ID by the disc/Gaussian templates; detect() takes it only for a candidate
whose frame check passed, and only when the dense fit afterwards is very good. Synthetic images only."""
import cv2
import numpy as np
import pytest

import saddletag as st

P = 16        # pixels per module of the ideal front view


def _modq(tid, r):
    m = np.pad(st.module_matrix(tid), 1, constant_values=1).astype(np.float32)
    img = np.kron(m, np.ones((P, P), np.float32))
    n = int(np.ceil(r * P)) + 1
    ax = np.arange(-n * 8, n * 8 + 1) / 8
    yy, xx = np.meshgrid(ax, ax, indexing="ij")
    k = cv2.resize((xx ** 2 + yy ** 2 <= (r * P) ** 2).astype(np.float32), (2 * n + 1, 2 * n + 1), interpolation=cv2.INTER_AREA)
    img = cv2.filter2D(img, -1, k / k.sum(), borderType=cv2.BORDER_REPLICATE)
    return img.reshape(12, P, 12, P)[:, P // 4:P - P // 4, :, P // 4:P - P // 4].mean((1, 3))


@pytest.mark.parametrize("tid", [24, 3, 18, 20, 28])
def test_diskdec_reads_true_id(tid):
    got, k = st._diskdec(_modq(tid, 1.0))
    assert got == tid
    assert 0 <= k < 4


def test_diskdec_rejects_noise():
    rng = np.random.default_rng(0)
    for _ in range(50):
        assert st._diskdec(rng.uniform(30, 215, (12, 12)).astype(np.float32))[0] == -1


def test_diskdec_rejects_mixture_of_two_ids():
    a, b = _modq(5, 0.0), _modq(17, 0.0)
    assert st._diskdec((a + b) / 2)[0] == -1


def _image(tid, r, seed=0):
    rng = np.random.default_rng(seed)
    S = 120
    m = np.pad(st.module_matrix(tid), 1, constant_values=1).astype(np.float32)
    tag = np.kron(m, np.ones((S // 10, S // 10), np.float32)) * 185 + 30
    img = np.full((300, 300), 215, np.float32)
    h = tag.shape[0]
    img[90:90 + h, 90:90 + h] = tag
    n = int(np.ceil(r * S / 10)) + 1
    ax = np.arange(-n * 8, n * 8 + 1) / 8
    yy, xx = np.meshgrid(ax, ax, indexing="ij")
    k = cv2.resize((xx ** 2 + yy ** 2 <= (r * S / 10) ** 2).astype(np.float32), (2 * n + 1, 2 * n + 1), interpolation=cv2.INTER_AREA)
    img = cv2.filter2D(img, -1, k / k.sum(), borderType=cv2.BORDER_REPLICATE)
    img = cv2.GaussianBlur(img, (0, 0), 0.7) + rng.normal(0, 3, img.shape)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("tid", [24, 3, 18, 20, 28])
def test_detect_strong_disc_defocus(tid):
    ids = [d.id for d in st.detect(_image(tid, 1.0))]
    assert ids == [tid]


def test_detect_no_tag_stays_empty():
    assert st.detect(np.full((300, 300), 128, np.uint8)) == []


def _count_calls(monkeypatch):
    calls = []
    orig = st._diskdec
    monkeypatch.setattr(st, "_diskdec", lambda *a, **k: (calls.append(1), orig(*a, **k))[1])
    return calls


def test_detect_takes_diskdec_path(monkeypatch):
    calls = _count_calls(monkeypatch)
    [d] = st.detect(_image(24, 1.0))
    assert calls and d.hamming == 0 and d.score >= st._DISKDEC_MIN_SCORE
    [ref] = st.detect(_image(24, 0.0))            # the same tag, sharp: same corners in the same order (rotation k right)
    assert np.abs(d.corners - ref.corners).max() < 4.0


def test_low_score_is_dropped(monkeypatch):
    monkeypatch.setattr(st, "_DISKDEC_MIN_SCORE", 1.1)
    assert st.detect(_image(24, 1.0)) == []


def test_refine_false_does_not_reassign(monkeypatch):
    calls = _count_calls(monkeypatch)
    assert st.detect(_image(24, 1.0), refine=False) == []
    assert not calls


def test_weak_frame_does_not_reassign(monkeypatch):
    calls = _count_calls(monkeypatch)
    img = _image(24, 1.0)
    img[:, :] = np.where(img > 120, 90, img)         # no white quiet zone: the frame check fails
    st.detect(img)
    assert not calls

