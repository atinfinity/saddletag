import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image


def _load():
    path = Path(__file__).resolve().parents[1] / "scripts" / "make_readme_video.py"
    spec = importlib.util.spec_from_file_location("make_readme_video", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_readme_video_script(tmp_path):
    mod = _load()
    out = tmp_path / "v.gif"
    _, stats = mod.main(out)
    with Image.open(out) as im:
        assert im.n_frames == 60
        assert im.size == (960, 540)
        assert im.info["loop"] == 0
        for i in (0, 59):
            im.seek(i)
            assert im.info["duration"] == 50
    assert stats["bytes"] == out.stat().st_size < 2_500_000
    assert len(stats["ids"]) == 60
    assert all(s == {0, 3, 7, 12, 21} for s in stats["ids"])
    assert stats["full_frames"] == 3


def test_motion_is_periodic():
    mod = _load()
    for (_, a), (_, b) in zip(mod.poses(mod.N), mod.poses(0)):
        # azimuth and roll are angles: equal modulo 360 deg (one tag spins a full turn)
        assert np.allclose(a[:2], b[:2]) and np.allclose(a[4], b[4])
        assert np.allclose(np.sin(np.deg2rad(a[2:4])), np.sin(np.deg2rad(b[2:4])), atol=1e-9)
        assert np.allclose(np.cos(np.deg2rad(a[2:4])), np.cos(np.deg2rad(b[2:4])), atol=1e-9)


def test_display_frame_close_to_detector_input():
    mod = _load()
    bg = mod.rd.background(mod.W, mod.H, np.random.default_rng(mod.SEED))
    mod.cv2.setRNGSeed(mod.SEED)
    clean, noisy = mod.frame(0, bg)
    assert np.abs(noisy.astype(int) - clean.astype(int)).max() <= 6 * mod.NOISE


def test_tilt_swings_widely_but_stays_below_80():
    mod = _load()
    tilts = {tid: [] for tid, _ in mod.poses(0)}
    for i in range(mod.N):
        for tid, a in mod.poses(i):
            tilts[tid].append(a[1])
    for tid, v in tilts.items():
        assert 0 <= min(v) and max(v) <= 60
    far = [t for tid in (7, 3, 12) for t in tilts[tid][mod.N // 2 - 2: mod.N // 2 + 3]]
    assert min(far) >= 25                      # far tags keep a clear lean (small lean flips the pose estimate)
    for tid in (0, 21):                       # near tags lean through a wide range
        assert max(tilts[tid]) - min(tilts[tid]) >= 45


def test_far_tags_and_depth_swing():
    mod = _load()
    dists = {tid: [] for tid, _ in mod.poses(0)}
    for i in range(mod.N):
        for tid, a in mod.poses(i):
            dists[tid].append(a[0])
    # a tag that swings in depth from near to far, and tags that stay far away
    assert min(dists[mod.FAR_ID]) <= 0.85 and max(dists[mod.FAR_ID]) >= 2.25
    assert min(dists[3]) >= 1.5 and min(dists[12]) >= 1.85
    assert max(max(v) for v in dists.values()) <= 2.25 + 1e-9
    assert max(dists[0]) <= 1.15 and max(dists[21]) <= 1.15
