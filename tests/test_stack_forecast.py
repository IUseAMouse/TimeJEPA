"""
stack_forecast gives the forecasts of the published inference stack: a model scored through
it (the GIFT split, the same accumulator) must get exactly the metrics evaluate_config gives,
without RateIN, with the flip, and with the whole stack; the mixture weights are those of
the harness; a history with nothing observed gets no forecast.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

LEVELS = [0.1 * j for j in range(1, 10)]
H, WINDOWS, M = 48, 2, 24
SEASON = 24.0
STACK = dict(ratein_mode="mix", ratein_pool=True, ratein_k_up=[2, 3, 4], ratein_min_bt=4,
             ratein_bt_windows=4)


class _Patching:
    stride, patch_size = 8, 16


class _Repeat:
    """Repeats the last 24 steps it is given, so it is right at the rate where a cycle is 24
    steps long, and shifts its forecast with w: a wrong rate or a wrong w changes the score."""
    input_length = 256
    handles_nan = True
    delta_range = (1.0 / 64.0, 8.0)

    def __init__(self):
        self.patching = _Patching()
        self.predictor = type("P", (), {"w_film": None})()

    def forecast(self, batch, n=None, w=None, **kw):
        from scipy.stats import norm
        x = (batch[..., 0] if batch.dim() == 3 else batch).cpu().numpy().astype(np.float64)
        med = np.stack([np.tile(row[-24:], n // 24 + 1)[:n] for row in x])
        if w is not None:
            med = med + 0.01 * torch.as_tensor(w).reshape(-1, 1).cpu().numpy()
        fan = med[:, :, None] + 0.2 * norm.ppf(np.asarray(LEVELS))[None, None, :]
        return {"forecast_denorm": torch.tensor(med, dtype=torch.float32).unsqueeze(-1),
                "quantiles_denorm": torch.tensor(fan, dtype=torch.float32),
                "quantile_levels": LEVELS}


def _series(n=6, length=1200):
    """Half the series have a cycle of 24 steps, half a cycle of 48: no single rate fits all."""
    rng = np.random.default_rng(5)
    t = np.arange(length)
    out = []
    for i in range(n):
        period = 24 if i % 2 else 48
        out.append((rng.uniform(5, 30) + rng.uniform(1, 4) * np.sin(2 * np.pi * t / period)
                    + rng.normal(scale=0.05, size=length)).astype(np.float32))
    return out


def _harness(series, **kw):
    import evaluate_gift as EG
    data = EG.gift.ConfigData(series, h=H, m=M, windows=WINDOWS)
    return EG.evaluate_config(_Repeat(), "stub/H/short", Path("."), torch.device("cpu"),
                              batch_size=8, data=data, **kw)


def _through_stack(series, flip, ratein, season=SEASON):
    import evaluate_gift as EG
    import stack_forecast as SF
    model, device = _Repeat(), torch.device("cpu")
    insts = list(EG.gift.iter_test_instances(series, H, WINDOWS))
    weights = None
    if ratein:
        pasts = [y[:len(y) - WINDOWS * H] for y in series]
        weights, _ = SF.mixture_weights(model, pasts, H, season, device, batch_size=8)
    fans = SF.forecast(model, [i.context for i in insts], H, season, weights, device,
                       batch_size=8, flip=flip)
    acc = EG.gift.MetricAccumulator()
    for inst, fan in zip(insts, fans):
        acc.add(inst.target, fan[:, 4], fan, EG.gift.seasonal_error(inst.context, M))
    return acc.result(), weights


@pytest.mark.parametrize("flip,ratein", [(False, False), (True, False), (True, True)],
                         ids=["plain", "flip", "stack"])
def test_same_metrics_as_the_harness(flip, ratein):
    series = _series()
    reference = _harness(series, tta_flip=flip, freq_season=SEASON, **(STACK if ratein else {}))
    ours, weights = _through_stack(series, flip, ratein)
    assert ours == reference["model"]
    if ratein:
        mix = reference["ratein"]["mix"]["weights"]
        assert {str(k): round(w, 4) for k, w in weights.items()} == mix
        assert any(k != 1 for k in weights)          # the cycles of 48 steps call for a pooled rate


def test_same_metrics_with_several_rates(monkeypatch):
    """A mixture of an upsampled, the native and a pooled rate, forced on both paths."""
    import evaluate_gift as EG
    forced = {0.5: 0.3, 1: 0.3, 2: 0.4}
    monkeypatch.setattr(EG, "_mix_weights", lambda ratios, **kw: dict(forced))
    series = _series()
    reference = _harness(series, tta_flip=True, freq_season=SEASON, **STACK)
    ours, weights = _through_stack(series, True, True)
    assert weights == forced and ours == reference["model"]


def test_without_a_declared_frequency():
    series = _series()
    reference = _harness(series, tta_flip=True, **STACK)
    ours, _ = _through_stack(series, True, True, season=None)
    assert ours == reference["model"]


def test_a_blank_history_gets_no_forecast():
    import stack_forecast as SF
    model, device = _Repeat(), torch.device("cpu")
    blank = np.full(300, np.nan, dtype=np.float32)
    fans = SF.forecast(model, [_series(1)[0][:600], blank], H, SEASON, {1: 0.5, 2: 0.5}, device)
    assert fans[0].shape == (H, len(LEVELS)) and fans[1] is None


def test_weights_fitted_on_a_sample_of_the_series():
    import stack_forecast as SF
    model, device = _Repeat(), torch.device("cpu")
    pasts = [y[:len(y) - WINDOWS * H] for y in _series(n=12)]
    every, _ = SF.mixture_weights(model, pasts, H, SEASON, device, batch_size=8)
    some, diag = SF.mixture_weights(model, pasts, H, SEASON, device, batch_size=8, max_series=6)
    assert diag["n_base"] == 6 and set(some) == set(every)
    same, _ = SF.mixture_weights(model, pasts, H, SEASON, device, batch_size=8, max_series=50)
    assert same == every

