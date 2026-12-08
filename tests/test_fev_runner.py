"""
evaluate_fev.load_model: a model trained to read items reads the items of a task whole, a
model that reads series does not, and `alone` has the first forecast series by themselves.
"""

import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

pytest.importorskip("timessm")
import evaluate_fev as EF  # noqa: E402
from timessm.conditioned import ConditionedSSM  # noqa: E402
from timessm.hub import _builder, export  # noqa: E402

BLOCK = dict(name="tiny", seq_length=256, prediction_length=64, patch=16, d_model=32, n_layers=2,
             d_state=4, expand=2, n_heads=4, attention=True, dropout=0.0, causal=True, loops=2)


def _export(tmp_path, name, **more):
    block = {**BLOCK, **more}
    model = _builder(block)(OmegaConf.create({"model": block}))
    return str(export(model, block, tmp_path / name))


def test_a_model_trained_on_items_reads_them_unless_alone(tmp_path):
    series = _export(tmp_path, "series", builder="timessm.patched:build_from_config")
    whole = _export(tmp_path, "whole", builder="timessm.conditioned:build_from_config",
                    causal_horizon=True, cond=dict(sites=[0, 1], qk=16, v=16, heads=4, code=8))
    assert not EF.load_model(series)[1]
    model, items = EF.load_model(whole)
    assert items and isinstance(model, ConditionedSSM)
    assert not EF.load_model(whole, alone=True)[1]


def test_a_forecast_stays_within_what_its_context_shows():
    import numpy as np
    fan = np.array([[-1.4, 0.4, 2.6], [0.2, 1.5, 3.49]])
    counts, signed, level = np.array([0.0, 3.0, np.nan, 1.0]), np.array([-2.0, 3.0]), np.array([0.5, 2.25])
    np.testing.assert_array_equal(EF.in_support(fan, counts, ""), fan)
    np.testing.assert_array_equal(EF.in_support(fan, counts, "floor"), [[0.0, 0.4, 2.6], [0.2, 1.5, 3.49]])
    np.testing.assert_array_equal(EF.in_support(fan, counts, "floor,round"), [[0.0, 0.0, 3.0], [0.0, 2.0, 3.0]])
    # A series that went below 0 is not floored; one that is not of whole values is not rounded.
    np.testing.assert_array_equal(EF.in_support(fan, signed, "floor,round"), np.round(fan))
    np.testing.assert_array_equal(EF.in_support(fan, level, "floor,round"), np.maximum(fan, 0.0))
    np.testing.assert_array_equal(EF.in_support(fan, np.array([np.nan]), "floor,round"), fan)


def test_a_series_that_rests_at_its_lowest_or_highest_value_is_not_forecast_beyond_it():
    import numpy as np
    rng = np.random.default_rng(0)
    idle = rng.normal(0.5, 1.0, 1000).clip(-0.7, None)                  # a count shifted and scaled: it rests at -0.7
    capped = rng.normal(0.0, 1.0, 1000).clip(None, 1.5)                 # a gauge that saturates at 1.5
    free = rng.normal(0.0, 1.0, 1000)
    once = free.copy()
    once[:7] = once.min()                                               # 7 steps at its lowest value: not a level it rests on
    fan = np.array([[-3.0, 0.0, 3.0], [-0.9, 1.0, 1.6]])
    np.testing.assert_array_equal(EF.in_support(fan, idle, "floor,rest"), np.maximum(fan, -0.7))
    np.testing.assert_array_equal(EF.in_support(fan, capped, "rest"), np.minimum(fan, 1.5))
    for series, support in ((free, "rest"), (once, "rest"), (idle, "floor,round"), (np.full(50, 4.0), "rest"), (np.array([np.nan]), "rest")):
        np.testing.assert_array_equal(EF.in_support(fan, series, support), fan)


def test_a_long_context_is_given_block_by_block_at_the_level_and_spread_of_its_end():
    import numpy as np
    rng, B = np.random.default_rng(0), EF.LEVEL
    T = 3 * B + B // 4                                                  # three blocks and a quarter: the oldest holds 1.25
    drift = (rng.normal(size=T) * np.linspace(1, 4, T) + np.linspace(0, 30, T)).astype(np.float32)
    idle = np.maximum(drift - 20, 0)                                    # rests at 0 over its first half
    gaps = drift.copy()
    gaps[100:300] = np.nan
    rows = np.stack([drift, idle, gaps])
    np.testing.assert_array_equal(EF.levelled(rows, "floor,rest"), rows)
    np.testing.assert_array_equal(EF.levelled(rows[:, -B - 10:], "level"), rows[:, -B - 10:])      # too short to hold a block before its last
    out = EF.levelled(rows, "level")
    assert out.dtype == np.float32 and out.shape == rows.shape
    np.testing.assert_array_equal(out[:, -B:], rows[:, -B:])
    np.testing.assert_array_equal(out[1], idle)
    near = drift[-B:].astype(np.float64)
    for lo, hi in ((0, B + B // 4), (B + B // 4, 2 * B + B // 4)):
        np.testing.assert_allclose([out[0, lo:hi].mean(), out[0, lo:hi].std()], [near.mean(), near.std()], rtol=1e-4)
        # Within a block the shape is kept: the same series up to a level and a gain.
        assert np.corrcoef(out[0, lo:hi], drift[lo:hi])[0, 1] > 0.9999
    shifted = EF.levelled(rows, "shift")                                # the level alone: a block keeps its spread
    for lo, hi in ((0, B + B // 4), (B + B // 4, 2 * B + B // 4)):
        np.testing.assert_allclose(shifted[0, lo:hi] - drift[lo:hi], near.mean() - drift[lo:hi].astype(np.float64).mean(), rtol=1e-3)
    np.testing.assert_array_equal(shifted[:, -B:], rows[:, -B:])
    np.testing.assert_array_equal(np.isfinite(out[2]), np.isfinite(gaps))
    np.testing.assert_allclose(np.nanmean(out[2, :B + B // 4]), near.mean(), rtol=1e-4)


def test_a_category_is_given_as_how_far_the_target_stood_from_the_level_of_its_phase():
    import numpy as np
    rng = np.random.default_rng(0)
    week = np.array([10.0, 12.0, 11.0, 13.0, 20.0, 30.0, 5.0])
    target = (np.resize(week, 140) + rng.normal(0, 0.1, 140)).astype(np.float32)
    names = np.array(["None"] * 150, dtype=object)
    names[[17, 80]] = "fair"        # twice in the context, the target 6 above its weekday both times
    names[45] = "strike"            # once, 8 below
    names[145] = "fair"
    names[147] = "eclipse"          # never seen before the horizon
    target[[17, 80]] += 6.0
    target[45] -= 8.0
    ctx, fut = EF._numbers(names[:140], names[140:], target, True, 7)
    assert (ctx[names[:140] == "None"] == 0).all() and fut[7] == 0 and (fut[[0, 1, 2, 3, 4, 6, 8, 9]] == 0).all()
    assert ctx[17] == ctx[80] == fut[5] and abs(ctx[17] - 6.0 * 2 / 3) < 0.2       # smoothed towards 0: 2 / (1 + 2)
    assert abs(ctx[45] + 8.0 / 2) < 0.2
    # Without a phase, the category reads as before: the mean of the target where it occurred.
    plain = EF._numbers(names[:140], names[140:], target, True)[0]
    assert plain[17] > target.mean() and (plain[names[:140] == "None"] == plain[0]).all() and plain[0] != 0


def test_a_series_that_opens_on_zeros_is_read_from_its_first_value():
    import numpy as np
    late = np.array([0.0, np.nan, 0.0, 4.0, 0.0, 2.0], dtype=np.float32)
    np.testing.assert_array_equal(EF.from_start(late, "floor,round"), late)
    np.testing.assert_array_equal(EF.from_start(late, "floor,start"), [np.nan, np.nan, np.nan, 4.0, 0.0, 2.0])
    assert np.isfinite(late[0])                                     # the series given is left as it was
    for same in (np.zeros(4, np.float32), np.array([3.0, 0.0, 0.0], np.float32), np.array([np.nan, 1.0], np.float32)):
        np.testing.assert_array_equal(EF.from_start(same, "start"), same)


def test_a_series_that_never_falls_is_read_by_its_steps():
    import numpy as np
    total = np.array([np.nan, 3.0, 3.0, 5.0, 9.0, 9.0, 10.0, 14.0, 15.0, 21.0], dtype=np.float32)
    steps, base = EF.as_steps(total, "floor,steps")
    np.testing.assert_array_equal(steps, [np.nan, np.nan, 0.0, 2.0, 4.0, 0.0, 1.0, 4.0, 1.0, 6.0])
    assert base == 21.0
    # Not asked for, a series that falls once, a flat one, a short one, one that ends on a gap: read as they are.
    fell, flat, gap = total.copy(), np.full(10, 2.0, dtype=np.float32), total.copy()
    fell[5], gap[-1] = 8.0, np.nan
    for same, support in ((total, "floor,round,start"), (fell, "steps"), (flat, "steps"), (total[:8], "steps"),
                          (gap, "steps")):
        out, none = EF.as_steps(same, support)
        assert out is same and none is None
    # The fan of the steps, kept at 0 or above by the floor, summed level by level from the last value.
    fan = np.array([[-1.0, 1.0, 2.0], [0.5, 1.0, 4.0]])
    level = EF.to_level(EF.in_support(fan, steps, "floor,steps"), base)
    np.testing.assert_array_equal(level, [[21.0, 22.0, 23.0], [21.5, 23.0, 27.0]])
    assert EF.to_level(fan, None) is fan


def test_a_flag_under_which_the_target_was_always_zero_shuts_its_forecast():
    import numpy as np
    rng = np.random.default_rng(0)
    open_ = np.ones(60, dtype=np.float32)
    open_[[3, 10, 17, 24, 40]] = 0.0
    sales = np.where(open_ == 1, rng.uniform(50, 90, 60), 0.0).astype(np.float32)
    ahead, fan = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32), np.full((4, 3), 70.0) + np.arange(3)
    got = EF.shut(fan, sales, [(open_, ahead)], "floor,shut")
    np.testing.assert_array_equal(got[[1, 3]], 0.0)
    np.testing.assert_array_equal(got[[0, 2]], fan[[0, 2]])
    # Not asked for; a flag under which the target sold once; fewer than 4 closed steps; a target that is 0 on
    # many of its open steps as well; a measure (more than 16 values): the fan stays.
    sold, few, idle = sales.copy(), open_.copy(), sales.copy()
    sold[17], few[[17, 24, 40]] = 5.0, 1.0
    idle[::3] = 0.0
    measure = rng.normal(size=60).astype(np.float32)
    for target, flag, support in ((sales, open_, "floor,round"), (sold, open_, "shut"), (np.where(few == 1, sales, 0), few, "shut"),
                                  (idle, open_, "shut"), (sales, measure, "shut")):
        np.testing.assert_array_equal(EF.shut(fan, target.astype(np.float32), [(flag, ahead)], support), fan)


def test_an_item_is_read_at_the_cadence_under_which_its_own_context_is_forecast_best(monkeypatch):
    import numpy as np
    import torch
    from timessm import regress as RG
    from timessm.conditioned import KNOWN
    from timessm.patched import TARGET

    class Model:
        delta_range = (1 / 64, 8.0)

    rng = np.random.default_rng(0)
    seen = rng.normal(size=(3, 2, 4096))
    seen[2, 0, :1000] = np.nan                                           # a target that starts late
    best, asked = (0.5, 2.0, 8.0), []

    def backtest_items(model, x, w, roles, future, valid, n):
        asked.append(float(w[0]))
        miss = np.array([abs(np.log(float(w[b]) / best[b])) for b in range(3)])
        fit = seen + 0.1 + np.stack([miss, 5 - miss], 1)[:, :, None]     # the row known in advance says the opposite
        fit[:, :, :32] = np.nan                                          # nothing is forecast from the first tokens
        return {"fit": fit, "x": seen}

    monkeypatch.setattr(RG, "backtest_items", backtest_items)
    x = torch.zeros(3, 2, 4096)
    got = EF.item_cadences(Model(), x, None, torch.tensor([TARGET, KNOWN]), 0.5)
    assert asked == [0.5, 2.0, 8.0]                                      # 32 and 128 are beyond what the model was trained at
    assert got.tolist() == [0.5, 2.0, 8.0] and got.dtype == torch.float32
    asked.clear()
    assert EF.item_cadences(Model(), x, None, torch.tensor([TARGET, KNOWN]), 4.0).tolist() == [4.0] * 3 and asked == [4.0]


def test_a_task_is_read_at_the_cadence_under_which_the_held_out_end_of_its_contexts_is_forecast_best():
    import numpy as np
    import torch
    from timessm.conditioned import KNOWN
    from timessm.patched import TARGET

    class Model:
        delta_range, patch = (1 / 64, 8.0), 16

        def __init__(self, best):
            self.best, self.asked = best, []

        def forecast_items(self, x, n, w, roles, future):
            # What a row known in advance says over the held-out steps is the forecast of the target, the
            # further from it the further the cadence from the best one.
            self.asked.append((float(w[0]), tuple(x.shape)))
            assert torch.isnan(future[:, 0]).all() and torch.isfinite(future[:, 1]).all()
            center = future[:, 1] + abs(np.log(float(w[0]) / self.best))
            return {"quantiles_denorm": center[:, None, :, None] + torch.linspace(-0.1, 0.1, 9).expand(len(x), 2, n, 9)}

    rng = np.random.default_rng(0)
    items = []
    for length in (200, 120, 40, 300):                                  # 40: too short to hold the horizon out
        target = rng.normal(size=length).astype(np.float32)
        items.append((np.stack([target, target]), None, None))
    roles = torch.tensor([TARGET, KNOWN])
    model = Model(2.0)
    assert EF.held_out_cadence(model, items, roles, 0.5, 24, 2) == 2.0
    assert [w for w, _ in model.asked[::2]] == [0.5 / 16, 0.5 / 4, 0.5, 2.0, 8.0]      # 32 is beyond the range of the model
    assert [shape for _, shape in model.asked[:2]] == [(2, 2, 176), (1, 2, 276)]         # the horizon is held out of each context
    assert EF.held_out_cadence(Model(0.5), items, roles, 0.5, 24, 8) == 0.5
    assert EF.held_out_cadence(Model(1 / 32), items, roles, 0.5, 24, 8) == 0.5 / 16
    assert EF.held_out_cadence(model, items[2:3], roles, 0.5, 24, 8) == 0.5               # nothing to hold out: the task's own


def test_the_calendar_of_an_item_is_the_one_the_trunk_is_trained_beside():
    import numpy as np
    from timessm.corpus import calendar
    days = np.arange("2024-12-28", "2025-01-11", dtype="datetime64[D]").astype("datetime64[ns]")
    past, ahead = EF.calendar_rows(days[:10], days[10:])
    assert len(past) == len(ahead) == 2 and past[0].shape == (10,) and ahead[0].shape == (4,)     # week and year
    seconds = days.astype("datetime64[s]").astype(np.float64)
    np.testing.assert_array_equal(np.concatenate([past, ahead], 1), calendar(seconds, 86400.0))
    assert past[0][2] == 0.0 and past[1][4] == 0.0                     # Monday 30 December, 1 January
    hours = np.arange("2025-03-01T00", "2025-03-03T00", dtype="datetime64[h]")
    months = np.arange("2020-01", "2024-01", dtype="datetime64[M]")
    assert len(EF.calendar_rows(hours[:40], hours[40:])[0]) == 3 and len(EF.calendar_rows(months[:36], months[36:])[0]) == 1


def test_rates_given_are_read_evenly_and_nothing_is_fitted(monkeypatch):
    import types
    import numpy as np
    seen = {}

    class Rows(list):
        def with_format(self, _):
            return self

    class Window:
        target_columns = ["target"]

    class Task:
        horizon, freq, seasonality, known_dynamic_columns, quantile_levels = 2, "W", 1, [], list(EF.LEVELS)
        def load_full_dataset(self): pass
        def iter_windows(self): return [Window()]

    past = Rows([{"target": np.arange(40.0)}])
    monkeypatch.setitem(sys.modules, "fev", types.SimpleNamespace(
        convert_input_data=lambda *a, **k: (past, past),
        utils=types.SimpleNamespace(combine_univariate_predictions_to_multivariate=lambda d, target_columns: d)))
    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(
        Dataset=types.SimpleNamespace(from_dict=lambda columns: columns)))
    monkeypatch.setattr(EF.SF, "mixture_weights", lambda *a, **k: pytest.fail("fitted"))

    def forecast(model, contexts, h, season, weights, device, batch_size, flip=True):
        seen.update(weights=weights)
        return [np.ones((h, len(EF.LEVELS)))] * len(contexts)
    monkeypatch.setattr(EF.SF, "forecast", forecast)
    _, info = EF.predict_task(None, Task(), "ratein", "cpu", 8, rates=[1.0, 0.5, 0.25])
    assert seen["weights"] == {1.0: 1 / 3, 0.5: 1 / 3, 0.25: 1 / 3} and info["forecasts"] == 1


def test_a_series_is_read_beside_itself_one_year_back_by_its_dates():
    import numpy as np
    days = np.arange("2021-01-01", "2024-03-15", dtype="datetime64[D]")
    n, y = len(days) - 14, np.arange(len(days) - 14, dtype=np.float32)
    (past,), (ahead,) = EF.echoes(days[:n], days[n:], [y])
    assert past.shape == (n,) and ahead.shape == (14,) and np.isnan(past[:365]).all()
    at = lambda d: int(np.flatnonzero(days == np.datetime64(d))[0])
    assert past[at("2022-01-01")] == at("2021-01-01") and past[at("2023-12-25")] == at("2022-12-25")
    assert past[at("2024-02-29")] == at("2023-02-28") and ahead[0] == at("2023-03-01")      # the first day ahead: 1 March 2024
    hours = np.arange("2022-01-01T00", "2024-01-03T00", dtype="datetime64[h]")
    (past,), (ahead,) = EF.echoes(hours[:-48], hours[-48:], [np.arange(len(hours) - 48, dtype=np.float32)])
    assert past[8760] == 0 and ahead[-1] == len(hours) - 1 - 8760
    # A year of 52 steps is a return the trunk takes by itself: no row. A horizon past a year: missing there.
    weeks = np.arange("2015-01-04", "2024-01-07", np.timedelta64(7, "D"), dtype="datetime64[D]")
    assert EF.echoes(weeks[:-8], weeks[-8:], [np.zeros(len(weeks) - 8, dtype=np.float32)]) == ([], [])
    (_,), (ahead,) = EF.echoes(days[:400], days[400:800], [y[:400]])
    assert np.isfinite(ahead[:365]).all() and np.isnan(ahead[365:]).all()


def test_an_item_is_read_beside_its_echo_where_an_item_of_the_window_has_a_year_behind_it(monkeypatch):
    import types
    import numpy as np
    import torch
    from timessm.conditioned import KNOWN
    from timessm.patched import TARGET
    seen = []

    class Rows(list):
        def with_format(self, _):
            return self

    def task(lengths):
        days = np.arange("2020-01-01", "2024-01-01", dtype="datetime64[D]")
        past = Rows([{"target": np.arange(n, dtype=np.float32) + 1, "timestamp": days[len(days) - 4 - n:-4]} for n in lengths])
        future = Rows([{"target": np.zeros(4, dtype=np.float32), "timestamp": days[-4:]} for _ in lengths])

        class Window:
            target_columns, known_dynamic_columns, past_dynamic_columns = ["target"], [], []
            def get_input_data(self): return past, future

        class Task:
            horizon, freq, seasonality, timestamp_column, quantile_levels = 4, "D", 7, "timestamp", list(EF.LEVELS)
            def load_full_dataset(self): pass
            def iter_windows(self): return [Window()]
        return Task()

    class Model:
        input_length, delta_range, patch, reads = 600, (1 / 64, 8.0), 16, True
        def forecast_items(self, x, n, w, roles, future):
            seen.append((x.clone(), roles.clone(), future.clone()))
            out = torch.ones(x.shape[0], x.shape[1], n, len(EF.LEVELS))
            if self.reads and x.shape[1] > 1:                                    # the target as its echo says it: 365 above
                out[:, 0] = (future[:, 1] + 365)[..., None]
            return {"quantiles_denorm": out}

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(
        DatasetDict=dict, Dataset=types.SimpleNamespace(from_dict=lambda columns: columns)))
    read = lambda lengths, support: (seen.clear(), EF.predict_task_items(Model(), task(lengths), "cpu", 8, flip=False, support=support))[1][1]
    assert read([900, 200], "floor,echo") == {"season": 7, "forecasts": 2, "fallbacks": 1, "rows_per_item": 2, "steps": 0, "echo": True,
                                              "held": {"echo": [-3.0, 0.0]}}
    x, roles, fut = seen[-1]                                                     # after the held-out ends of the history
    assert roles.tolist() == [TARGET, KNOWN] and x.shape == (2, 2, 600)
    long = int(torch.argmax(torch.isfinite(x[:, 0]).sum(-1)))                    # the item of 900 days, its last 600 read
    back = x[long, 0].numpy() - 365                                              # itself, 365 steps back, where it had begun
    np.testing.assert_array_equal(x[long, 1].numpy(), np.where(back >= 1, back, np.nan))
    np.testing.assert_array_equal(fut[long, 1].numpy(), np.arange(901, 905, dtype=np.float32) - 365)
    assert torch.isnan(x[1 - long, 1]).all() and torch.isnan(fut[1 - long, 1]).all() and torch.isnan(fut[:, 0]).all()
    # No item of the window has a year behind it, or the echo is not asked for: the items as they are.
    assert read([200, 300], "floor,echo")["rows_per_item"] == 1 and seen[0][0].shape[1] == 1
    assert read([900, 200], "floor")["rows_per_item"] == 1 and seen[0][0].shape[1] == 1
    # A model the echo does not help over the held-out ends of the history is not given it.
    monkeypatch.setattr(Model, "reads", False)
    assert read([900, 200], "floor,echo")["echo"] is False and seen[-1][0].shape[1] == 1 and len(seen) > 1
    # A history too short to hold an end out is read whole, nothing chosen.
    info = EF.predict_task_items(Model(), task([30, 20]), "cpu", 8, flip=False, support="floor", tried=[64, "level"])[1]
    assert info["ways"] == {"None": 1} and "held" not in info


def test_an_item_is_read_beside_the_series_of_its_window_that_moved_most_like_it(monkeypatch):
    import types
    import numpy as np
    import torch
    from timessm.patched import PAST_COVARIATE, TARGET
    rng = np.random.default_rng(0)
    t = np.arange(300)
    wave = lambda period, n: (10 * np.sin(2 * np.pi * t[-n:] / period) + rng.normal(0, 0.5, n)).astype(np.float32)
    series = [wave(11, 300), wave(11, 300), wave(11, 200), wave(37, 300), wave(37, 300), wave(37, 300), np.full(300, 5.0, np.float32)]
    items = [(y[None], np.full((1, 4), np.nan, np.float32), (None,)) for y in series]
    out = EF.with_kin(items, ["a"] * 6 + ["a"])
    assert all(rows.shape == (1 + EF.KIN, len(y)) and ahead.shape == (1 + EF.KIN, 4) and np.isnan(ahead).all()
               for (rows, ahead, _), y in zip(out, series))
    same = lambda a, b: np.array_equal(a, b, equal_nan=True)
    short = np.concatenate([np.full(100, np.nan, np.float32), series[2]])  # the shorter one, set on its end
    first, second = out[0][0][1:3]                                         # the two other waves of its period
    assert (same(first, series[1]) and same(second, short)) or (same(first, short) and same(second, series[1]))
    assert {tuple(r) for r in out[2][0][1:3]} == {tuple(series[0][-200:]), tuple(series[1][-200:])}
    assert {tuple(r) for r in out[3][0][1:3]} == {tuple(series[4]), tuple(series[5])}
    assert np.isnan(out[6][0][1:]).all()                                  # a series that never moves: no kin
    # A series that ends on another date is no kin of the others, nor they of it.
    apart = EF.with_kin(items[:3], ["a", "b", "a"])
    assert same(apart[0][0][1], short) and np.isnan(apart[0][0][2:]).all() and np.isnan(apart[1][0][1:]).all()

    seen = []

    class Rows(list):
        def with_format(self, _):
            return self

    days = np.arange("2023-01-01", "2023-11-01", dtype="datetime64[D]")
    past = Rows([{"target": y, "timestamp": days[:len(y)]} for y in series[:2] + series[3:5]])
    future = Rows([{"target": np.zeros(4, np.float32), "timestamp": days[300:304]}] * 4)

    class Window:
        target_columns, known_dynamic_columns, past_dynamic_columns = ["target"], [], []
        def get_input_data(self): return past, future

    class Task:
        horizon, freq, seasonality, timestamp_column, quantile_levels = 4, "D", 7, "timestamp", list(EF.LEVELS)
        def load_full_dataset(self): pass
        def iter_windows(self): return [Window()]

    class Model:
        input_length, delta_range = 600, (1 / 64, 8.0)
        def forecast_items(self, x, n, w, roles, future):
            seen.append((x.clone(), roles.clone()))
            return {"quantiles_denorm": torch.ones(x.shape[0], x.shape[1], n, len(EF.LEVELS))}

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(
        DatasetDict=dict, Dataset=types.SimpleNamespace(from_dict=lambda columns: columns)))
    _, info = EF.predict_task_items(Model(), Task(), "cpu", 64, flip=False, support="kin")
    (x, roles), = seen
    assert info["rows_per_item"] == 1 + EF.KIN and roles.tolist() == [TARGET] + [PAST_COVARIATE] * EF.KIN
    np.testing.assert_array_equal(x[0, 1].numpy(), series[1])
    np.testing.assert_array_equal(x[3, 1].numpy(), series[3])
    seen.clear()
    assert EF.predict_task_items(Model(), Task(), "cpu", 64, flip=False, support="floor")[1]["rows_per_item"] == 1


def test_a_counter_that_starts_again_at_even_spans_is_forecast_by_its_own_past():
    import numpy as np
    rng = np.random.default_rng(0)

    def counter(spans, n=1200, fall=2):
        y, level, left, k = [], 0.0, spans[0], 0
        while len(y) < n:
            if left == 0:
                for j in range(fall):                                            # a fall of `fall` steps, back to 0
                    level -= level / (fall - j)
                    y.append(level)
                k += 1
                left = spans[k % len(spans)]
            else:
                level, left = level + 3.0, left - 1
                y.append(level)
        return np.asarray(y[:n], dtype=np.float32)

    even = counter([50])
    fan = EF.replayed(even[:1000], 60)
    assert fan.shape == (60, len(EF.LEVELS)) and np.abs(fan - even[1000:1060, None]).max() < 1e-3
    near = counter(list(50 + rng.integers(-2, 3, 40)))                           # spans within two steps of 50
    fan = EF.replayed(near[:1000], 60)
    mid = fan[:, len(EF.LEVELS) // 2]
    assert (np.abs(mid - near[1000:1060]) < 6.01).mean() > 0.9 and (np.diff(fan, axis=1) >= 0).all()   # two climbs off at most, but at the fall
    # Anything else is left to the model: uneven spans, a series with a missing value near its end, a walk.
    assert EF.replayed(counter(list(rng.integers(10, 120, 60)))[:1000], 60) is None
    assert EF.replayed(np.r_[even[:900], np.nan, even[901:1000]], 60) is None
    assert EF.replayed(np.cumsum(rng.normal(size=1000)), 60) is None


def test_a_task_is_read_in_the_frame_under_which_the_held_out_ends_of_its_history_are_forecast_best():
    import numpy as np
    import torch
    from timessm.patched import TARGET

    class Model:
        patch, norm_window, best = 16, None, 64
        def forecast_items(self, x, n, w, roles, future):
            said = 5.0 if self.norm_window == self.best else 4.0
            return {"quantiles_denorm": torch.full((x.shape[0], x.shape[1], n, len(EF.LEVELS)), said)}

    row = np.r_[np.arange(196) % 7, [5.0] * 4].astype(np.float32)[None]                   # what follows the context: 5
    items = [(row, None, None), (row[:, 40:], None, None)]
    held = EF.held_ends(items, 4, 16, 64)
    assert len(held) == 64 and {r.shape[1] for r in held} == {200 - 4 * k for k in range(32)} | {160 - 4 * k for k in range(32)}
    roles, model = torch.tensor([TARGET]), Model()
    frame, apart, seen = EF.held_out_frame(model, [row, row[:, 40:]], roles, 1.0, 4, 8, [32, 64, "level", "apart"])
    assert frame == 64 and model.norm_window == 64 and not apart and seen == {"32": [0.0, 0.0], "64": [-3.0, 0.0], "level": [0.0, 0.0]}
    class Two(Model):                                                                     # two frames are better, 32 the more so
        def forecast_items(self, x, n, w, roles, future):
            said = {32: 5.0, 64: 4.5}.get(self.norm_window, 4.0)
            return {"quantiles_denorm": torch.full((x.shape[0], x.shape[1], n, len(EF.LEVELS)), said)}

    for order in ([32, 64], [64, 32]):
        assert EF.held_out_frame(Two(), [row, row[:, 40:]], roles, 1.0, 4, 8, order)[0] == 32
    model.best = 512                                                                      # longer than any context: not tried
    assert EF.held_out_frame(model, [row, row[:, 40:]], roles, 1.0, 4, 8, [32, 512, "level"])[0] is None and model.norm_window is None

    class Crowded(Model):                                                                 # right only for a target read alone
        def forecast_items(self, x, n, w, roles, future):
            assert w.shape == (x.shape[0],) and future.shape[:2] == x.shape[:2]
            return {"quantiles_denorm": torch.full((x.shape[0], x.shape[1], n, len(EF.LEVELS)), 5.0 if x.shape[1] == 1 else 4.0)}

    pair = [np.concatenate([row, row]), np.concatenate([row, row])[:, 40:]]
    frame, apart, seen = EF.held_out_frame(Crowded(), pair, torch.tensor([TARGET, TARGET]), 1.0, 4, 8, [64, "apart"])
    assert frame is None and apart and seen == {"64": [0.0, 0.0], "apart": [-3.0, 0.0]}
    fans = EF.fans_of(Crowded(), torch.zeros(3, 2, 32), torch.zeros(3, 2, 4), torch.ones(3), torch.tensor([TARGET, TARGET]), 4, apart=True)
    assert fans.shape == (3, 2, 4, len(EF.LEVELS)) and (fans == 5).all()
    assert EF.lower(np.array([1.0, 1.1, 0.9, 1.0]), np.array([2.0, 2.1, 2.0, 1.9]))
    assert not EF.lower(np.array([1.0, 3.0, 0.5, 2.0]), np.array([1.1, 2.0, 1.0, 1.5]))   # lower on average, not surely


def test_items_are_read_at_the_rates_of_ratein_under_the_weights_of_its_mixture(monkeypatch):
    import types
    import numpy as np
    import torch
    from timessm.patched import TARGET

    # An item on the grid of a rate: blocks that end on the last step of its rows, and start after it ahead.
    rows, ahead = np.arange(14, dtype=np.float32).reshape(2, 7), np.arange(10, dtype=np.float32).reshape(2, 5)
    coarse, fine = EF.at_rate(rows, ahead, 2, 64), EF.at_rate(rows, ahead, 0.5, 64)
    np.testing.assert_array_equal(coarse[0], [[1.5, 3.5, 5.5], [8.5, 10.5, 12.5]])
    np.testing.assert_array_equal(coarse[1], [[0.5, 2.5, 4.0], [5.5, 7.5, 9.0]])          # the last block ahead is short
    assert fine[0].shape == (2, 14)
    np.testing.assert_allclose(fine[1][0], np.arange(-0.25, 4.5, 0.5))                    # a straight line stays one

    class Model:
        """Right (5) when told the cadence `best`, 4 otherwise."""
        input_length, delta_range, patch = 600, (1 / 64, 8.0), 16

        def __init__(self, best):
            self.best, self.asked = best, []

        def forecast_items(self, x, n, w, roles, future):
            self.asked.append((float(w[0]), x.shape[-1], n))
            said = 5.0 if float(w[0]) == self.best else 4.0
            return {"quantiles_denorm": torch.full((x.shape[0], x.shape[1], n, len(EF.LEVELS)), said)}

    roles, model = torch.tensor([TARGET]), Model(2.0)
    assert EF.rate_cadence(model, 24, 2) == 2.0 and EF.rate_cadence(model, None, 2) == 1.0
    held = EF.held_ends([(np.full((1, 200), 5.0, np.float32), None, None)], 8, 16, 64)    # 21 ends of 40 to 200 steps
    assert EF.rate_weights(model, held, roles, 24, 8, 4) == {2: 1.0}
    assert {(2.0, 96, 4), (0.5, 384, 16)} <= set(model.asked)                             # each rate on its grid, its horizon too
    model = Model(8.0)                                 # too coarse for a third of the ends: not tried, however right
    weights = EF.rate_weights(model, held, roles, 24, 8, 4)
    assert weights == pytest.approx({1: 0.25, 2: 0.25, 3: 0.25, 4: 0.25})
    assert sorted({round(w, 3) for w, _, _ in model.asked}) == [0.25, 0.333, 0.5, 1.0, 2.0, 3.0, 4.0]

    class Rows(list):
        def with_format(self, _):
            return self

    class Window:
        target_columns, known_dynamic_columns, past_dynamic_columns = ["target"], [], []
        def get_input_data(self):
            return (Rows({"target": np.full(n, 5.0, np.float32)} for n in (300, 120, 20)),
                    Rows({"target": np.zeros(8, np.float32)} for _ in range(3)))

    class Task:
        horizon, freq, seasonality, timestamp_column, quantile_levels = 8, "H", 24, "timestamp", list(EF.LEVELS)
        def load_full_dataset(self): pass
        def iter_windows(self): return [Window(), Window()]

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(
        DatasetDict=dict, Dataset=types.SimpleNamespace(from_dict=lambda columns: columns)))
    model = Model(2.0)
    said, info = EF.predict_task_items(model, Task(), "cpu", 8, flip=False, mixture=True)
    assert info["rates"] == {"2": 1.0}
    fitted = len(model.asked)
    for window in said:                                # the item of 20 steps is too short for the rate: read as it is
        assert [float(m[0]) for m in window["target"]["predictions"]] == [5.0, 5.0, 4.0]
    assert sum(w == 2.0 and n == 4 for w, _, n in model.asked[fitted // 2:]) >= 2         # fitted once, read at each window
    said, info = EF.predict_task_items(Model(2.0), Task(), "cpu", 8, flip=False)
    assert "rates" not in info and [float(m[0]) for m in said[0]["target"]["predictions"]] == [4.0] * 3
