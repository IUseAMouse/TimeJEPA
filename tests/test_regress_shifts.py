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


def test_on_top_of_a_blank_graft_the_regression_is_the_regression_on_the_trunk():
    from timessm.conditioned import KNOWN, ConditionedSSM
    from timessm.patched import PAST_COVARIATE, TARGET
    torch.manual_seed(0)
    model = ConditionedSSM(input_length=256, patch=16, d_model=32, n_layers=2, d_state=4, n_heads=4,
                           causal=True, loops=2, sites=(0, 1), read_qk=16, read_v=16, d_code=8).eval()
    rng = np.random.default_rng(3)
    B, L, h = 3, 208, 24
    pulses = (rng.random((B, L + h)) < 0.08).astype(np.float32)
    y = 10.0 + 0.3 * rng.normal(size=(B, L)).astype(np.float32) + 6.0 * pulses[:, :L]
    other = rng.normal(size=(B, L + h)).astype(np.float32)
    x = torch.tensor(np.stack([y, pulses[:, :L], other[:, :L]], axis=1))
    fut = torch.tensor(np.stack([np.full((B, h), np.nan, np.float32), pulses[:, L:], other[:, L:]], axis=1))
    roles = torch.tensor([TARGET, KNOWN, PAST_COVARIATE])
    w = torch.ones(B)
    with torch.no_grad():
        plain = model.forecast(x[:, 0], n=h, w=w)["quantiles_denorm"].double()
        mirror = model.forecast(-x[:, 0], n=h, w=w)["quantiles_denorm"].double()
    quants = (0.5 * (plain - mirror.flip(-1))).numpy()[:, None]            # [B, 1, h, Q]
    stacked, used = EF.items_regress(model, x, fut, roles, w, h, quants, flip=True)
    feats = [np.concatenate([x[b, 1].numpy(), fut[b, 1].numpy()])[:, None].astype(np.float64) for b in range(B)]
    shifts, used_plain = EF.regress_shifts(model, [x[b, 0].numpy() for b in range(B)], feats, h, None,
                                           torch.device("cpu"), 64, flip=True)
    assert used == used_plain == B
    for b in range(B):
        np.testing.assert_allclose(stacked[b, 0] - quants[b, 0], np.repeat(shifts[b][:, None], 9, 1),
                                   rtol=1e-4, atol=1e-4)
    # Without a row given in advance nothing moves.
    none, zero = EF.items_regress(model, x, fut, torch.tensor([TARGET, PAST_COVARIATE, PAST_COVARIATE]),
                                  w, h, quants, flip=True)
    assert zero == 0 and np.array_equal(none, quants)
