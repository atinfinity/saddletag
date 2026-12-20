"""#114: a thin line next to a tag gave a self-intersecting fitted quad; with no valid frame the blur search then picked
another ID whose model was flat (std 0), the correlation blew up and the detection passed. Two guards: the refitted quad
must be convex, and a blur model with no contrast scores 0."""
import importlib.util
import sys
import pathlib

import numpy as np
import pytest

import saddletag as st
from saddletag import render as rd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "benchmarks"))
_spec = importlib.util.spec_from_file_location(
    "eval_uneven", pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "eval_uneven.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)


@pytest.fixture(scope="module")
def image66():
    bg = rd.background(ev.W, ev.H, np.random.default_rng(ev.BG_SEED))
    imgs = list(ev.condition_images(bg, "ideal", 1.0, 75, 67))
    return imgs[66][0], imgs[66][1]


def test_only_the_true_id_is_returned(image66):
    sid, img = image66
    assert sid == 6
    ids = [int(d.id) for d in st.detect(img)]
    assert set(ids) <= {sid}, ids


def test_flat_model_scores_zero():
    m = st._Model.__new__(st._Model)
    m.mask = np.full((20, 20), 255, np.uint8)
    m.r0 = np.random.default_rng(0).normal(size=400).astype(np.float32)
    m.rn = float(np.sqrt(m.r0 @ m.r0))
    m.n = 400
    m._model = lambda sigma, L=None, theta=None: np.full((20, 20), 128, np.float32)
    assert m.score(1.0) == 0.0
