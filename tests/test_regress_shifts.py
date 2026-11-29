"""
evaluate_fev.regress_shifts: the covariates known in advance of a fev task read through
timessm.regress. A column that drives the series is found and applied over the horizon, an
idle one is left unused, and the result does not depend on how the rows are batched.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

timessm = pytest.importorskip("timessm")
import evaluate_fev as EF  # noqa: E402
from timessm.patched import PatchedSSM  # noqa: E402


def _model():
    torch.manual_seed(0)
    return PatchedSSM(input_length=256, patch=16, d_model=32, n_layers=2, d_state=4, n_heads=4,
                      causal=True, loops=2).eval()


def _series(rng, T, h, effect):
    pulses = (rng.random(T + h) < 0.08).astype(np.float64)
    idle = rng.normal(size=T + h)
    y = 10.0 + 0.3 * rng.normal(size=T) + effect * pulses[:T]
    return y.astype(np.float32), np.stack([pulses, idle], axis=1), pulses


def test_a_driving_column_is_found_whatever_the_batching():
    rng = np.random.default_rng(0)
    model, h = _model(), 24
    made = [_series(rng, T, h, effect) for T, effect in ((240, 6.0), (200, -6.0), (150, 0.0))]
    contexts, feats = [m[0] for m in made], [m[1] for m in made]
    feats.append(None)                                          # a series without covariates
    contexts.append(rng.normal(size=180).astype(np.float32))
    a, used_a = EF.regress_shifts(model, contexts, feats, h, 24.0, torch.device("cpu"), 64, flip=True)
    b, used_b = EF.regress_shifts(model, contexts, feats, h, 24.0, torch.device("cpu"), 3, flip=True)
    assert used_a == used_b == 2 and a[2] is None and a[3] is None
    for i, sign in ((0, 1.0), (1, -1.0)):
        np.testing.assert_allclose(a[i], b[i], rtol=1e-4, atol=1e-4)
        future = made[i][2][len(contexts[i]):]
        assert future.sum() > 0
        on, off = a[i][future > 0].mean(), a[i][future == 0].mean()
        assert sign * (on - off) > 3.0                           # most of the 6 units of the effect
