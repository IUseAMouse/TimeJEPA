"""
evaluate_gift_items.py: a GIFT-Eval config goes through the item reader of the fev runner as a
task of its own. A model that forecasts each variate on its own must score as through
evaluate_gift.py, variates read as context only included; the items are read whole, window by
window from the oldest, at the rate of the season of the config.
"""

import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

LEVELS = [0.1 * j for j in range(1, 10)]
PERIOD, H, V = 24, 48, 3


class Model:
    """Repeats the last two steps of each row, alone (forecast) or within its item (forecast_items)."""
    input_length, handles_nan, delta_range, patch = 256, True, (1 / 64, 8.0), 16
    patching = types.SimpleNamespace(stride=8, patch_size=16)
    predictor = types.SimpleNamespace(w_film=None)

    def __init__(self):
        self.calls = []

    def forecast(self, batch, n=None, w=None, **kw):
        x = batch[..., 0] if batch.dim() == 3 else batch
        med = torch.stack([row[-2:].repeat(n // 2 + 1)[:n] for row in x]).float()
        fan = med[..., None] + torch.tensor(0.1 * norm.ppf(LEVELS), dtype=torch.float32)
        return {"forecast_denorm": med[..., None], "quantiles_denorm": fan, "quantile_levels": LEVELS}

    def forecast_items(self, x, n, w, roles, future):
        self.calls.append((tuple(x.shape), w.clone()))
        return {"quantiles_denorm": self.forecast(x.flatten(0, 1), n)["quantiles_denorm"].unflatten(0, x.shape[:2])}


def items(n_items=4, length=900):
    """Items of V aligned sines; item 1 has a variate with nothing observed in the last test
    window, item 2 a variate with no past before it."""
    rng = np.random.default_rng(3)
    t = np.arange(length)
    series = [(rng.uniform(5, 50) + rng.uniform(1, 5) * np.sin(2 * np.pi * t / PERIOD)
               + rng.normal(scale=0.05, size=length)).astype(np.float32) for _ in range(n_items * V)]
    series[1 * V + 2][-H:] = np.nan
    series[2 * V + 1][:-2 * H] = np.nan
    return series


@pytest.fixture
def GI(monkeypatch):
    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(
        DatasetDict=dict, Dataset=types.SimpleNamespace(from_dict=lambda columns: columns)))
    import evaluate_gift_items
    return evaluate_gift_items


@pytest.mark.parametrize("flip", [False, True])
def test_independent_variates_score_as_through_the_gift_harness(GI, flip):
    import evaluate_gift as EG
    series = items()
    uni = EG.evaluate_config(Model(), "mv/H/short", Path("."), torch.device("cpu"), batch_size=8, tta_flip=flip,
                             data=EG.gift.ConfigData(series, h=H, m=PERIOD, windows=2))
    model = Model()
    got = GI.evaluate_config(model, "mv/H/short", GI.gift.ConfigData(series, H, PERIOD, 2, V), "cpu", 8, flip=flip)
    assert got["n_instances"] == uni["n_instances"] == 2 * 4 * V - 2
    for key in ("MASE", "CRPS", "MAE", "sMAPE"):
        assert got["model"][key] == pytest.approx(uni["model"][key], rel=1e-5)
        assert got["seasonal_naive_local"][key] == pytest.approx(uni["seasonal_naive_local"][key], rel=1e-5)
    assert all(shape[1] == V for shape, _ in model.calls)                # the items are read whole


def test_a_config_is_read_window_by_window_from_the_oldest_at_the_rate_of_its_season(GI):
    series = items()
    series[0], series[1], series[2] = (s[-H - 10:] for s in series[:3])  # item 0: no context before the first window
    data = GI.gift.ConfigData(series, H, PERIOD, 2, V)
    task = GI.Task("bizitobs_l2c/H/short", data)
    assert [len(w.items) for w in task.windows] == [3, 4] and task.windows[0].target_columns == ["0", "1", "2"]
    past, ahead = task.windows[1].get_input_data()
    assert [len(row["0"]) for row in past] == [10, 900 - H, 900 - H, 900 - H] and ahead == [{}] * 4
    model = Model()
    GI.evaluate_config(model, "bizitobs_l2c/H/short", data, "cpu", 64, flip=False)
    assert {round(float(w[0]), 6) for _, w in model.calls} == {round(24 / 168, 6)}       # a weekly cycle only: 7 days of hours


@pytest.mark.parametrize("k", [3, 0.5])
def test_items_at_a_rate_of_ratein_are_forecast_as_the_stack_forecasts_their_rows(GI, k):
    import stack_forecast as SF
    from timessm.patched import TARGET
    series, model = items(), Model()
    kept = series[:V] + series[3 * V:]                                   # the two items without a gap
    got = GI.EF.fans_at(model, [np.stack(kept[:V]), np.stack(kept[V:])], [np.full((V, H), np.nan, np.float32)] * 2,
                        torch.full((V,), TARGET), 1.0, H, k, flip=True)
    np.testing.assert_allclose(got.reshape(2 * V, H, -1), np.stack(SF.forecast(model, kept, H, PERIOD, {k: 1.0}, "cpu")),
                               rtol=1e-5)
