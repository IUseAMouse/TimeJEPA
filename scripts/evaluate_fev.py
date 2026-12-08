"""
A TimeSSM release on a fev benchmark (fev-bench by default), with its published inference
stack: sign-flip averaging, the rate tied to the declared frequency, the RateIN mixture.

    python scripts/evaluate_fev.py --model IUseAMouse/timessm-10m --out results/timessm_10m.csv
    python scripts/evaluate_fev.py --model /path/to/export --benchmark tasks_mini.yaml \
        --stack flip --tasks epf_np,ETT_1H --out results/mini_flip.csv

Every target of every item is forecast as a univariate series; static columns are not
read. `--covariates ridge` then adds, per series, the effect of the covariates known in
advance, fitted outside the model on its errors over past windows (covariate_ridge.py);
`--covariates regress` fits it on the model's own next-patch errors over the whole context,
against what the model could not foresee of each covariate (timessm.regress: no forecast of
past windows, one pass per row); without either covariates are not read at all. The RateIN weights of a task are fitted once, on the histories of its
first window, which end before every value the task scores (stack_forecast.py); the windows
are then forecast with those weights. The cycle length that sets the rate is the task's
declared seasonality when it has one (above 1), the default cycle of the frequency
otherwise (timejepa.data.frequency): metadata of the task, never its values.

A model trained to read items (an export of train_trunk.py) reads them instead: the rows
of an item (its targets, its covariates known in advance, its covariates known up to the
cutoff) together, with the flip on the targets (RateIN on items: `--mixture`); `--alone` has it
forecast every series by itself, with the stack, as a model that does not read items.
`--graft <checkpoint of train_graft.py>` puts a graft on the published trunk given as
--model and reads items the same way. With `--covariates regress` as well, the in-context
regression goes on top: fitted on the errors the model still makes over the context, added
to its forecast.

`--rates 1,0.5,0.25` reads every series at each of these rates (0.5: on a grid twice as fine,
as RateIN resamples it) and averages the forecasts evenly. Nothing is fitted: the weights of
the RateIN mixture come from the first window, and a series of fifty points gives it little
to fit them on. For the series read alone.

`--mixture` is the RateIN mixture for a model that reads items: each item is read at the rates of
the stack as well (every row by means of blocks of 2 to 48 steps, or on a grid 2 to 4 times as
fine; what is known ahead likewise; the cadence told being that of the rate) and the fans, brought
back to the grid of the task, are averaged under the weights of the stack. Those are fitted once,
on the held-out ends of the history of the first window of the task (rate_weights). Off by default.

`--support floor,round` keeps a forecast within what the context of its series shows: nothing
below 0 for a series that never was, whole values for a series of whole values. With `start`
too, a series that opens on a run of zeros is read from its first value; with `steps`, a series
that never falls (a running total) is read by its steps and its fan summed from its last value;
with `shut`, an item read whole is forecast at 0 where a flag known in advance takes a value under
which its target was always 0 (a shop said closed); with `rest`, a series that stands at its lowest
value on a hundredth of its steps or more is not forecast below it, nor above its highest value
likewise; with `level`, the rows of an item read whole are given to the model with what stands before
their last 2,048 steps brought, block by block, to the level and spread of those steps (levelled).
Off by default: the published stack does none of these.

`--calendar` gives a model that reads items the calendar of each item's dates, as rows known in
advance: where each instant stands in its day, its week and its year, the rows the trunk is
trained beside (timessm.corpus.calendar). Off by default.

`--cadence context` has a model that reads items choose, item by item, the cadence it is told
(the rate knob w, 24 over the season of the task by default): among that one and those 4, 16,
64 and 256 times as coarse within the range of the model, the one under which its own
next-patch median errs least over the end of the item's context (item_cadences). `--cadence
held` chooses one cadence for the task, on its first window: among the task's own and those up
to 16 times as fine and 64 times as coarse, the one under which the last steps of the contexts
(as many as the horizon), forecast from what stands before them, have the lowest quantile loss
(held_out_cadence). Nothing is fitted and nothing of the horizon is seen. `--cadence spread`
averages evenly the forecasts at the cadence of the task, half of it and twice it. Off by default.

The output is one row per task in fev's own format (Task.evaluation_summary), so
fev.leaderboard and the result files of the fev repository compare with it directly. A task
already in the output file is skipped: an interrupted run resumes where it stopped.

Requires `fev` (pip install fev) and the timessm package (a TimeSSM checkout next to this
repository, or TIMESSM=/path/to/TimeSSM).
"""

import argparse
import json
import logging
import os
import sys
import time
import warnings
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
for sibling in (os.environ.get("TIMESSM"), ROOT.parent / "TimeSSM", ROOT.parent / "TimeMamba"):
    if sibling and (Path(sibling) / "src" / "timessm").is_dir():
        sys.path.insert(0, str(Path(sibling) / "src"))
        break

import covariate_ridge as CR  # noqa: E402
import evaluate_gift as EG  # noqa: E402
import stack_forecast as SF  # noqa: E402
from timejepa.data import frequency as frequency_mod  # noqa: E402
from timejepa.evaluation import ratein as ratein_mod  # noqa: E402

logger = logging.getLogger("evaluate_fev")
FEV_BENCH = ("https://raw.githubusercontent.com/autogluon/fev/refs/heads/main/"
             "benchmarks/fev_bench/tasks.yaml")
LEVELS = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
STACKS = ("ratein", "flip", "raw")


def season_of(freq: str, seasonality: int) -> Optional[float]:
    """Steps in the cycle the rate knob is set on: the task's seasonality when it names a
    real cycle, the default cycle of the frequency otherwise; None for an unknown frequency
    (the model then runs at its native rate, w = 1)."""
    if seasonality and seasonality > 1:
        return float(seasonality)
    return frequency_mod.season_length(freq)


def at_levels(fan: np.ndarray, levels: List[float]) -> np.ndarray:
    """[h, 9] at the model's levels -> [h, len(levels)]: linear between levels, the outer
    level beyond them."""
    want = np.asarray(levels, dtype=np.float64)
    if len(want) == len(LEVELS) and np.allclose(want, LEVELS):
        return fan
    return np.stack([np.interp(want, LEVELS, row) for row in fan])


def last_value(context: np.ndarray, h: int, q: int) -> np.ndarray:
    """What a series the stack cannot read gets: its last observed value, 0 without one."""
    seen = context[np.isfinite(context)]
    return np.full((h, q), seen[-1] if seen.size else 0.0, dtype=np.float64)


REST = 0.01             # the share of its steps a series stands at its lowest (highest) value for it to rest there
LEVEL = 2048            # the steps of a block of --support level


def rests(seen: np.ndarray) -> tuple:
    """Whether a series (its observed values) rests at its lowest value, and at its highest: it stood
    there on REST of its steps or more, 8 at least."""
    if not seen.size or seen.min() == seen.max():
        return False, False
    need = max(8, REST * seen.size)
    return (seen == seen.min()).sum() >= need, (seen == seen.max()).sum() >= need


def levelled(rows: np.ndarray, support: str) -> np.ndarray:
    """With "level" in `support`, the rows [V, T] of an item as the model is given them: what stands
    before the last LEVEL steps of a row is brought, block of LEVEL steps by block from its end, to
    the mean and deviation of those last steps. A level and a spread that drift along a long context
    are then read as those of its end; the shapes within a block, and what ties the rows there, are
    kept. The oldest block holds what is left, half a block at least. A row that rests at its lowest
    or highest value is left as it is (its floor would move), and so is a block without two values.
    With "shift" in place of "level", a block is brought to the mean of the last steps alone, its
    spread left as it is."""
    if not {"level", "shift"} & set(support.split(",")) or rows.shape[1] < LEVEL + LEVEL // 2:
        return rows
    out = rows.astype(np.float64)
    for r in out:
        near = r[-LEVEL:][np.isfinite(r[-LEVEL:])]
        if near.size < 2 or near.std() == 0 or any(rests(r[np.isfinite(r)])):
            continue
        end = len(r) - LEVEL
        while end >= LEVEL // 2:
            start = end - LEVEL if end - LEVEL >= LEVEL // 2 else 0
            part = r[start:end]
            seen = np.isfinite(part)
            if seen.sum() > 1 and part[seen].std() > 0:
                gain = near.std() / part[seen].std() if "level" in support else 1.0
                part[seen] = (part[seen] - part[seen].mean()) * gain + near.mean()
            end = start
    return out.astype(np.float32)


def in_support(fan: np.ndarray, context: np.ndarray, support: str) -> np.ndarray:
    """A fan [h, levels] kept within what the context of its series shows (`--support`):
    with "floor", nothing below 0 for a series that never was; with "round", whole values
    for a series of whole values; with "rest", nothing below the lowest value of a series
    that rests there (rests: the 0 of a series shifted and scaled, an idle level), and nothing
    above its highest value likewise (a cap)."""
    seen = context[np.isfinite(context)]
    if "floor" in support and seen.size and seen.min() >= 0:
        fan = np.maximum(fan, 0.0)
    if "rest" in support:
        low, high = rests(seen)
        fan = np.maximum(fan, seen.min()) if low else fan
        fan = np.minimum(fan, seen.max()) if high else fan
    if "round" in support and seen.size and (seen == np.round(seen)).all():
        fan = np.round(fan)
    return fan


def from_start(series: np.ndarray, support: str) -> np.ndarray:
    """With "start" in `support`, a series that opens on a run of zeros is read from its first
    value on: what stands before is given as missing (a shop not open yet, a product not
    sold yet), as a shorter series would be."""
    live = np.flatnonzero(np.isfinite(series) & (series != 0))
    if "start" not in support or not live.size or live[0] == 0:
        return series
    series = series.copy()
    series[:live[0]] = np.nan
    return series


def as_steps(series: np.ndarray, support: str):
    """With "steps" in `support`, a series that never falls and ends on a value (a running
    total) is read by its steps: (the steps, its last value); (the series, None) otherwise.
    Its fan is then that of the steps, summed level by level from that value (to_level)."""
    seen = series[np.isfinite(series)]
    if "steps" not in support or seen.size < 8 or not np.isfinite(series[-1]):
        return series, None
    moves = np.diff(seen.astype(np.float64))
    if (moves < 0).any() or not (moves > 0).any():
        return series, None
    steps = np.full_like(series, np.nan)
    steps[1:] = np.diff(series.astype(np.float64))
    return steps, float(series[-1])


def to_level(fan: np.ndarray, base: Optional[float]) -> np.ndarray:
    """The fan [h, levels] of the steps of a series as that of the series, from its last value
    `base`: each level summed over the steps, as if they missed their forecasts together."""
    return fan if base is None else base + np.cumsum(fan, axis=0)


def shut(fan: np.ndarray, target: np.ndarray, flags, support: str) -> np.ndarray:
    """With "shut" in `support`, a fan [h, levels] is 0 where a row known in advance takes a
    value under which its target was always 0: 4 steps of its history or more, the target
    being 0 on less than a tenth of the other steps (a shop said closed). `flags`: (history,
    horizon) of each such row; a row of more than 16 values is a measure, not a flag."""
    seen = np.isfinite(target)
    if "shut" not in support or not seen.any():
        return fan
    fan = fan.copy()
    for past, ahead in flags:
        values = np.unique(past[seen & np.isfinite(past)])
        for v in values if len(values) <= 16 else ():
            under = seen & (past == v)
            rest = seen & ~under
            if (under.sum() >= 4 and not target[under].any() and rest.any()
                    and (target[rest] == 0).mean() < 0.1):
                fan[ahead == v] = 0.0
    return fan


def predict_task(model, task, stack: str, device, batch_size: int, covariates: str = "none",
                 selection_series: int = 0, support: str = "", rates: Sequence[float] = ()):
    """Predictions for every window of a fev task, and what the run did (weights, counts).
    `rates`: every series read at each of these rates, the forecasts averaged evenly."""
    import datasets
    import fev

    task.load_full_dataset()
    h = task.horizon
    season = season_of(task.freq, task.seasonality)
    weights, info, fallbacks, n_series, corrected = None, {"season": season}, 0, 0, 0
    if rates:
        weights = dict.fromkeys(rates, 1.0 / len(rates))
        info["weights"] = {str(k): round(w, 4) for k, w in weights.items()}
    known = list(task.known_dynamic_columns) if covariates in ("ridge", "regress") else []
    mid = len(LEVELS) // 2

    def medians(histories, horizon):
        # The past windows are forecast without RateIN: the flip alone, one pass per window.
        fans = SF.forecast(model, histories, horizon, season, None, device, batch_size,
                           flip=stack != "raw")
        return [None if f is None or not np.isfinite(f).all() else f[:, mid] for f in fans]

    predictions = []
    for index, window in enumerate(task.iter_windows()):
        past, future = fev.convert_input_data(window, adapter="datasets", as_univariate=True)
        rows = list(past.with_format("numpy"))
        contexts, bases = zip(*(as_steps(from_start(np.asarray(row["target"], dtype=np.float32), support),
                                         support) for row in rows))
        if index == 0 and stack == "ratein" and not rates:
            # The first window has the earliest cutoff: nothing a later window scores is in it.
            weights, diag = SF.mixture_weights(model, contexts, h, season, device, batch_size,
                                               max_series=selection_series)
            info["weights"] = {str(k): round(float(w), 4) for k, w in weights.items()}
            info["selection_series"] = diag.get("n_base")
        fans = SF.forecast(model, contexts, h, season, weights, device, batch_size,
                           flip=stack != "raw")
        shifts = [None] * len(contexts)
        if known:
            ahead = list(future.with_format("numpy"))
            feats = [CR.encode({c: row[c] for c in known}, {c: nxt[c] for c in known})
                     for row, nxt in zip(rows, ahead)]
            if covariates == "regress":
                shifts, used = regress_shifts(model, contexts, feats, h, season, device,
                                              batch_size, flip=stack != "raw")
            else:
                shifts, used = CR.corrections(contexts, feats, h, medians)
            corrected += used
        columns = {"predictions": []}
        columns.update({str(q): [] for q in task.quantile_levels})
        for context, base, fan, shift in zip(contexts, bases, fans, shifts):
            if fan is None or not np.isfinite(fan).all():
                fan = last_value(context, h, len(LEVELS))
                fallbacks += 1
            elif shift is not None and np.isfinite(shift).all():
                fan = fan + shift[:, None]
            n_series += 1
            fan = to_level(in_support(fan, context, support), base)
            columns["predictions"].append(fan[:, len(LEVELS) // 2].astype(np.float64))
            out = at_levels(fan, task.quantile_levels)
            for j, q in enumerate(task.quantile_levels):
                columns[str(q)].append(out[:, j].astype(np.float64))
        predictions.append(fev.utils.combine_univariate_predictions_to_multivariate(
            datasets.Dataset.from_dict(columns), target_columns=window.target_columns))
    info.update({"forecasts": n_series, "fallbacks": fallbacks})
    if known:
        info.update({"known_covariates": len(known), "corrected": corrected})
    return predictions, info


def regress_shifts(model, contexts, feats, h: int, season, device, batch_rows: int, flip: bool):
    """Additive corrections [h] of each series (None: no correction) and how many were made,
    by timessm.regress: the target and each covariate column are read by the model as series
    alone (one pass each: their next-patch forecasts over the context and their forecast of
    the horizon), then the target's context errors are regressed on the covariates' own.
    `feats[i]` [T_i + h, F]: the columns of covariate_ridge.encode, or None."""
    from timessm import regress as RG

    w = 1.0 if season is None else frequency_mod.delta_scale(season, *model.delta_range)
    max_len = model.input_length
    series = [i for i, f in enumerate(feats) if f is not None and len(contexts[i]) >= 3 * model.patch]
    # A batch holds whole series (a target and its columns) of one padded length: the model
    # is not exactly blind to empty tokens on the left, so no row is padded for another's sake.
    tokens = lambda i: -(-min(len(contexts[i]), max_len) // model.patch)
    series.sort(key=tokens)
    shifts, used, at = [None] * len(contexts), 0, 0
    while at < len(series):
        chunk, n_rows = [], 0
        while at < len(series) and tokens(series[at]) == tokens(series[at - len(chunk)]) and (
                not chunk or n_rows + 1 + feats[series[at]].shape[1] <= batch_rows):
            chunk.append(series[at])
            n_rows += 1 + feats[series[at]].shape[1]
            at += 1
        width = tokens(chunk[0]) * model.patch
        x = np.full((n_rows, width), np.nan, dtype=np.float32)
        r = 0
        for i in chunk:
            T = len(contexts[i])
            cols = [contexts[i]] + [feats[i][:T, c] for c in range(feats[i].shape[1])]
            for col in cols:
                col = np.asarray(col, dtype=np.float32)[-max_len:]
                x[r, width - len(col):] = col
                r += 1
        res = RG.backtest(model, torch.from_numpy(x).to(device),
                          torch.full((n_rows,), float(w), device=device), n=h, flip=flip)
        mid = res["quantiles"].shape[-1] // 2
        r = 0
        for i in chunk:
            T, F = len(contexts[i]), feats[i].shape[1]
            target = {"x": res["x"][r], "fit": res["fit"][r]}
            covs = [(np.concatenate([res["x"][r + 1 + c], feats[i][T:T + h, c]]),
                     np.concatenate([res["fit"][r + 1 + c], res["quantiles"][r + 1 + c][:, mid]]))
                    for c in range(F)]
            r += 1 + F
            shift, _ = RG.correction(target, covs, res["x"].shape[1], h)
            if shift is not None:
                shifts[i] = shift
                used += 1
    return shifts, used


def _numbers(past, future, target, single: bool, phase: int = 0):
    """A covariate column over the history and (when known) the horizon, as numbers. A
    category becomes the mean of the target over the history where it occurred (smoothed
    towards the mean of the series) when the item has one target, its code otherwise. With
    `phase` (a number of steps: the season of the task) and one target, it becomes instead how
    far the target stood, where the category occurred, from its mean one and two seasons either
    side at steps of the most frequent category (smoothed towards 0, which the most frequent
    category and one never seen read)."""
    past = np.asarray(past).ravel()
    future = None if future is None else np.asarray(future).ravel()
    if past.dtype.kind in "fiub":
        return past.astype(np.float32), None if future is None else future.astype(np.float32)
    both = past.astype(str) if future is None else np.concatenate([past, future]).astype(str)
    values = sorted(set(both))
    if single and phase:
        text, table = past.astype(str), {v: 0.0 for v in values}
        calm = (text == max(set(text), key=lambda v: (text == v).sum())) & np.isfinite(target)
        for v in set(text):
            gaps = []
            for t in np.flatnonzero((text == v) & ~calm & np.isfinite(target)):
                near = [u for u in (t + k * phase for k in (-2, -1, 1, 2)) if 0 <= u < len(text) and calm[u]]
                if near:
                    gaps.append(target[t] - target[near].mean())
            table[v] = float(np.sum(gaps)) / (1.0 + len(gaps))
    elif single:
        seen = np.isfinite(target)
        mean = float(target[seen].mean()) if seen.any() else 0.0
        table = {}
        for v in values:
            hit = (past.astype(str) == v) & seen
            table[v] = (mean + float(target[hit].sum())) / (1.0 + int(hit.sum()))
    else:
        table = {v: float(i) for i, v in enumerate(values)}
    coded = np.array([table[v] for v in both], dtype=np.float32)
    return coded[:len(past)], None if future is None else coded[len(past):]


def items_regress(model, x, fut, roles, w, h: int, quants: np.ndarray, flip: bool):
    """The in-context regression on top of a conditioned model, for a batch of items:
    x [B, V, L] raw, fut [B, V, h], roles [V], quants [B, T, h, Q] the grafted forecasts of
    the T target rows (first rows of the items). Returns (quants with the shifts added, the
    number of forecasts corrected). The targets' context errors are those of the model
    reading the item; the surprises of the rows given in advance are those of the model
    reading each of them alone."""
    from timessm import regress as RG
    from timessm.conditioned import KNOWN
    from timessm.patched import TARGET

    B, V, L = x.shape
    known = [v for v in range(V) if int(roles[v]) == KNOWN]
    targets = [v for v in range(V) if int(roles[v]) == TARGET]
    if not known:
        return quants, 0
    is_target = (roles == TARGET)[None, :, None]
    read = RG.backtest_items(model, x, w, roles, fut, None, h)
    fit = read["fit"]
    if flip:
        mirrored = RG.backtest_items(model, torch.where(is_target, -x, x), w, roles, fut, None, h)
        fit = 0.5 * (fit - mirrored["fit"])
    rows = x[:, known].reshape(B * len(known), L)
    alone = RG.backtest(model, rows, w.repeat_interleave(len(known)), n=h, flip=flip)
    mid = alone["quantiles"].shape[-1] // 2
    cov_x = alone["x"].reshape(B, len(known), -1)
    cov_fit = alone["fit"].reshape(B, len(known), -1)
    cov_med = alone["quantiles"][..., mid].reshape(B, len(known), h)
    ahead = fut[:, known].double().cpu().numpy()
    out, used = quants.copy(), 0
    for b in range(B):
        covs = [(np.concatenate([cov_x[b, c], ahead[b, c]]), np.concatenate([cov_fit[b, c], cov_med[b, c]]))
                for c in range(len(known))]
        for k, v in enumerate(targets):
            shift, _ = RG.correction({"x": read["x"][b, v], "fit": fit[b, v]}, covs,
                                     read["x"].shape[-1], h)
            if shift is not None and np.isfinite(shift).all():
                out[b, k] += shift[:, None]
                used += 1
    return out, used


def calendar_rows(past, future):
    """The calendar of the dates of an item, as the trunk is shown it in training
    (timessm.corpus.calendar: where each instant stands in its day, its week and its year, a
    row per cycle that holds two steps): the rows over the history, then over the horizon."""
    import pandas as pd
    from timessm.corpus import calendar
    past, future = np.asarray(past).ravel(), np.asarray(future).ravel()
    t = pd.DatetimeIndex(np.concatenate([past, future])).as_unit("s").asi8.astype(np.float64)
    rows = calendar(t, float(np.median(np.diff(t))))
    return list(rows[:, :len(past)]), list(rows[:, len(past):])


ECHO_MIN = 128


def echoes(past, future, ys):
    """Each series of `ys` one year back by its dates, over the history then over the horizon
    (missing where the year before is not in the history); nothing for a series whose year
    holds under ECHO_MIN steps, a return the trunk takes from its context by itself."""
    import pandas as pd
    past, future = np.asarray(past).ravel(), np.asarray(future).ravel()
    t = pd.DatetimeIndex(np.concatenate([past, future]))
    step = pd.Series(t).diff().median()
    if pd.Timedelta(days=365) / step < ECHO_MIN:
        return [], []
    at = t.get_indexer(t - pd.DateOffset(years=1), method="nearest", tolerance=step / 2)
    at[at >= len(past)] = -1
    rows = [np.where(at >= 0, np.asarray(y, dtype=np.float32)[np.clip(at, 0, len(past) - 1)], np.nan)
            .astype(np.float32) for y in ys]
    return [r[:len(past)] for r in rows], [r[len(past):] for r in rows]


COUNTER_SPANS, COUNTER_EVEN = 16, 0.1


def replayed(y, h: int) -> Optional[np.ndarray]:
    """A counter that starts again at even spans, forecast by its own past [h, Q]; None for any
    other series. A counter: over the 200 steps or more that follow its last missing value, 6
    steps in 10 within 0.4 to 1.6 of its usual climb, 8 falls or more of 1.5 climbs or more that
    bring it back within 12 climbs of its lowest value, the deviation of the last COUNTER_SPANS
    spans between its falls within COUNTER_EVEN of their mean. Each of its last COUNTER_SPANS
    gaps between falls longer than the climb under way is replayed from the last value, the
    usual climb at each step then the falls and gaps that followed it, where they cover the
    horizon: the quantiles are those of these paths."""
    y = np.asarray(y, dtype=np.float64)
    y = y[np.flatnonzero(~np.isfinite(y))[-1] + 1:] if not np.isfinite(y).all() else y
    steps = np.diff(y)
    if len(y) < 200 or (steps > 0).sum() < 50:
        return None
    climb = np.median(steps[steps > 0])
    falls = np.flatnonzero(steps < -1.5 * climb)
    first = np.r_[True, np.diff(falls) > 1]                                          # a fall of several steps is one
    if (((steps > 0.4 * climb) & (steps < 1.6 * climb)).mean() < 0.6 or falls.size < 8
            or np.median(y[falls[np.r_[first[1:], True]] + 1]) - y.min() > 12 * climb):
        return None
    spans = np.diff(falls[first])[-COUNTER_SPANS:]
    if spans.size < 2 or spans.std() > COUNTER_EVEN * spans.mean():
        return None
    gaps, since = np.diff(falls), len(y) - 2 - falls[-1]
    paths = []
    for i in range(max(0, len(gaps) - COUNTER_SPANS), len(gaps)):
        if gaps[i] <= since + 1:
            continue
        level, t, path = y[-1], since + 1, []
        while len(path) < h and i < len(gaps):
            t += 1
            if t > gaps[i]:
                level, t, i = y[falls[i + 1] + 1], 1, i + 1
            else:
                level += climb
            path.append(level)
        if len(path) == h:                                                           # the gaps that followed it cover the horizon
            paths.append(path)
    return np.quantile(np.asarray(paths), LEVELS, axis=0).T if paths else None


KIN, KIN_TAIL, KIN_POOL, KIN_SHARED = 4, 1024, 256, 64


def with_kin(items, ends):
    """Each item of a window beside the KIN series of the window that moved most like its own
    over the last KIN_TAIL steps they share (the absolute correlation of their first rows,
    KIN_SHARED steps in common at least), rows the model takes as covariates of the past: among
    the series that end on the same date as it (a series that ends later would show what
    follows its origin), KIN_POOL of them at most, drawn once. Missing rows where it has fewer."""
    rng = np.random.default_rng(0)
    tails = np.full((len(items), KIN_TAIL), np.nan, dtype=np.float32)
    for i, (rows, _, _) in enumerate(items):
        tails[i, max(0, KIN_TAIL - rows.shape[1]):] = rows[0, -KIN_TAIL:]
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        z = (tails - np.nanmean(tails, 1, keepdims=True)) / np.nanstd(tails, 1, keepdims=True)
    seen = np.isfinite(z)
    z = np.where(seen, z, 0.0).astype(np.float32)
    kin = np.full((len(items), KIN), -1)
    for end in set(ends):
        group = np.array([i for i, e in enumerate(ends) if e == end])
        pool = group if len(group) <= KIN_POOL else np.sort(rng.choice(group, KIN_POOL, replace=False))
        for j in range(0, len(group), 4096):
            part = group[j:j + 4096]
            shared = seen[part].astype(np.float32) @ seen[pool].astype(np.float32).T
            with np.errstate(invalid="ignore", divide="ignore"):
                near = np.abs(z[part] @ z[pool].T) / shared
            near[(shared < KIN_SHARED) | ~np.isfinite(near) | (part[:, None] == pool[None])] = -1.0
            best = np.argsort(-near, 1)[:, :KIN]
            kin[part, :best.shape[1]] = np.where(np.take_along_axis(near, best, 1) >= 0, pool[best], -1)
    out = []
    for i, (rows, ahead, bases) in enumerate(items):
        more = np.full((KIN, rows.shape[1]), np.nan, dtype=rows.dtype)
        for k, j in enumerate(kin[i]):
            if j >= 0:
                other = items[j][0][0, -rows.shape[1]:]
                more[k, rows.shape[1] - len(other):] = other
        out.append((np.concatenate([rows, more]),
                    np.concatenate([ahead, np.full((KIN, ahead.shape[1]), np.nan, dtype=ahead.dtype)]), bases))
    return out


COARSER, CADENCE_TAIL = (1, 4, 16, 64, 256), 2048


def item_cadences(model, x, fut, roles, w: float) -> torch.Tensor:
    """The cadence each item of a batch (x [B, V, L], fut [B, V, h], roles [V]) is read at, [B]:
    among w and the cadences COARSER times it within the range of the model, the one under
    which the next-patch median of its target rows errs least over the last CADENCE_TAIL steps
    of its context, each row over its own deviation there."""
    from timessm import regress as RG
    from timessm.patched import TARGET

    grid = [w * c for c in COARSER if c == 1 or w * c <= model.delta_range[1]]
    target = (roles == TARGET).cpu().numpy()
    errors = []
    for g in grid:
        with torch.no_grad():
            back = RG.backtest_items(model, x, torch.full((len(x),), float(g), device=x.device),
                                     roles, fut, None, 1)
        fit, seen = back["fit"][:, target, -CADENCE_TAIL:], back["x"][:, target, -CADENCE_TAIL:]
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            miss = np.nanmean(np.abs(fit - seen), -1) / np.nanstd(np.where(np.isfinite(fit), seen, np.nan), -1)
            errors.append(np.nanmean(np.where(np.isfinite(miss), miss, np.nan), -1))
    errors = np.where(np.isfinite(errors), errors, np.inf)             # [grid, B]
    return torch.tensor(np.asarray(grid)[errors.argmin(0)], dtype=torch.float32, device=x.device)


FACTORS, HELD_ITEMS = (1 / 16, 1 / 4, 1, 4, 16, 64), 256


def fans_of(model, x, fut, w, roles, h: int, apart: bool = False):
    """Quantiles [B, V, h, Q] of the model for the items x [B, V, L] and what is known ahead of
    them fut [B, V, h]; `apart`: each row read alone, an item of one target."""
    if not apart:
        return model.forecast_items(x, n=h, w=w, roles=roles, future=fut)["quantiles_denorm"]
    alone = model.forecast_items(x.flatten(0, 1)[:, None], n=h, w=w.repeat_interleave(x.shape[1]), roles=roles[:1],
                                 future=fut.flatten(0, 1)[:, None])["quantiles_denorm"]
    return alone.unflatten(0, tuple(x.shape[:2]))[:, :, 0]


def at_rate(rows: np.ndarray, ahead: np.ndarray, k, max_len: int):
    """An item (rows [V, T], what is known ahead of them [V, h]) on the grid of the rate `k` of RateIN:
    means of blocks of k steps, those of the rows ending on their last step and those ahead starting
    after it (the last one may be short), or, for k = 1/m, a grid m times as fine between block centres."""
    k = ratein_mod.norm_k(k)
    if k == 1:
        return rows, ahead
    rows = np.stack([ratein_mod.resample_context(r, k, max_len) for r in rows])
    if k < 1:
        return rows, np.stack([ratein_mod.upsample(r, round(1 / k)) for r in ahead])
    blocks = np.pad(ahead, ((0, 0), (0, -ahead.shape[1] % k)), constant_values=np.nan).reshape(len(ahead), -1, k)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return rows, np.nanmean(blocks, -1)


def fans_at(model, rows, ahead, roles, w: float, h: int, k=1, flip: bool = False, apart: bool = False) -> np.ndarray:
    """Quantiles [B, V, h, Q] of the model for items (rows [V, T] each, what is known ahead of them [V, h])
    read at the rate `k` of RateIN (at_rate) under the cadence `w`, brought back to their own grid; `flip`:
    averaged with those of the targets mirrored."""
    from timessm.patched import TARGET

    read = [(r, a) if k == 1 else at_rate(r, a, k, model.input_length) for r, a in zip(rows, ahead)]
    width, n = max(r.shape[1] for r, _ in read), ratein_mod.fc_horizon(h, k)
    x = np.full((len(read), len(roles), width), np.nan, dtype=np.float32)
    for b, (r, _) in enumerate(read):
        x[b, :, width - r.shape[1]:] = r
    x = torch.from_numpy(x).to(roles.device)
    fut = torch.from_numpy(np.stack([a for _, a in read]).astype(np.float32)).to(roles.device)
    w = torch.full((len(read),), float(w), device=roles.device)
    with torch.no_grad():
        fans = fans_of(model, x, fut, w, roles, n, apart).double()
        if flip:
            mirrored = fans_of(model, torch.where((roles == TARGET)[None, :, None], -x, x), fut, w, roles, n, apart)
            fans = 0.5 * (fans - mirrored.double().flip(-1))
    fans = fans.cpu().numpy()
    return fans if k == 1 else np.stack([[ratein_mod.to_native_fan(f, h, k) for f in item] for item in fans])


def held_out_losses(model, held, roles, w: float, h: int, size: int, support: str = "", rate=1,
                    scaled: bool = True) -> np.ndarray:
    """Quantile loss of the last h steps of each of `held` (rows [V, T]), forecast from what stands
    before them (the rows known in advance given over those steps; levelled, or each target read
    apart, under `support`; at the `rate` of RateIN, fans_at), each target over its own deviation
    unless not `scaled` [len(held), targets]; missing where a target has none. `roles` [V] on the
    device of the model."""
    from timessm.conditioned import KNOWN
    from timessm.patched import TARGET

    target, known = ((roles == r).cpu().numpy() for r in (TARGET, KNOWN))
    losses = []
    for j in range(0, len(held), size):
        chunk = held[j:j + size]
        fan = fans_at(model, [levelled(r[:, :-h], support) for r in chunk],
                      [np.where(known[:, None], r[:, -h:], np.nan) for r in chunk], roles, w, h, rate,
                      apart="apart" in support.split(","))
        miss = np.stack([r[target, -h:] for r in chunk]).astype(np.float64)[..., None] - fan[:, target]
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            loss = np.nanmean(np.maximum(LEVELS * miss, (LEVELS - 1) * miss), (-2, -1))
            if scaled:
                loss = loss / np.stack([np.nanstd(r[target, :-h], -1) for r in chunk])
        losses.append(np.where(np.isfinite(loss), loss, np.nan))
    return np.concatenate(losses)


def rate_cadence(model, season: Optional[float], k=1) -> float:
    """The cadence a model is told for a task of this season read at the rate `k` of RateIN."""
    return 1.0 if season is None else EG.freq_delta_w(model, season, k)


def rate_weights(model, held, roles, season: Optional[float], h: int, size: int, support: str = "") -> dict:
    """The weights of the RateIN mixture {rate: weight} for the items of a task, fitted on the held-out
    ends of the history of its first window as stack_forecast.mixture_weights fits them on series: the
    quantile loss of each rate of the stack over that of the items as they are, summed over the ends and
    targets both forecast; a rate under which a third of the ends are shorter than a patch is left out."""
    base, ratios = held_out_losses(model, held, roles, rate_cadence(model, season), h, size, support, scaled=False), {}
    for k in SF.RATES[1:]:
        fit = [i for i, r in enumerate(held) if (r.shape[1] - h) / k >= model.patch]
        if 3 * len(fit) < 2 * len(held):
            continue
        loss = held_out_losses(model, [held[i] for i in fit], roles, rate_cadence(model, season, k), h, size,
                               support, k, scaled=False)
        both = np.isfinite(loss) & np.isfinite(base[fit])
        if both.any() and base[fit][both].sum() > 0:
            ratios[k] = float(loss[both].sum() / base[fit][both].sum())
    return EG._mix_weights(ratios)


def held_out_cadence(model, items, roles, w: float, h: int, size: int) -> float:
    """The cadence the items of a window are read at: among w and the cadences FACTORS times it
    within the range of the model, the one under which the last h steps of their contexts have
    the lowest loss (held_out_losses), averaged over the targets of HELD_ITEMS items at most.
    `items`: (rows [V, T], ...) as predict_task_items builds them; `roles` [V] on the device of
    the model."""
    lo, hi = model.delta_range
    grid = [w * f for f in FACTORS if f == 1 or lo <= w * f <= hi]
    held = sorted((it[0] for it in items if it[0].shape[1] >= h + 2 * model.patch), key=lambda r: r.shape[1])
    held = held[::-(-len(held) // HELD_ITEMS) or 1]
    if len(grid) == 1 or not held:
        return w
    losses = [held_out_losses(model, held, roles, g, h, size) for g in grid]
    return grid[int(np.argmin([np.nanmean(one) if np.isfinite(one).any() else np.inf for one in losses]))]


HELD_SURE = 1.64


def held_ends(items, h: int, patch: int, count: int):
    """The held-out ends of the history of a window: the rows of each item [V, T], then cut h steps
    earlier and so on, the last h steps of each being what is forecast from what stands before
    them; `count` ends over the window or more, 32 of an item and HELD_ITEMS in all at most."""
    ends = min(32, -(-count // len(items)))
    held = sorted((rows[:, :rows.shape[1] - k * h] for rows, _, _ in items for k in range(ends)
                   if rows.shape[1] - k * h >= h + 2 * patch), key=lambda r: r.shape[1])
    return held[::-(-len(held) // HELD_ITEMS) or 1]


def gain(one: np.ndarray, other: np.ndarray):
    """Mean and standard error of the log of the ratio of the losses `one` to the losses `other`
    of the same held-out ends (held within 3 of zero), over ends and targets; (0, inf) under two."""
    with np.errstate(invalid="ignore", divide="ignore"):
        logs = np.clip(np.log(one / other), -3, 3)
    logs = logs[np.isfinite(logs)]
    return (float(logs.mean()), float(logs.std(ddof=1) / np.sqrt(logs.size))) if logs.size > 1 else (0.0, float("inf"))


def lower(one: np.ndarray, other: np.ndarray) -> bool:
    """Whether the losses `one` lie under the losses `other` of the same held-out ends: the mean
    of gain under zero by HELD_SURE of its standard errors or more."""
    mean, error = gain(one, other)
    return mean + HELD_SURE * error < 0


def held_out_frame(model, held, roles, w: float, h: int, size: int, tried):
    """How the items of a window are read, and the gain of each way tried (mean, standard error):
    their whole context, unless frames of `tried` have a lower loss over the held-out ends (lower),
    the lowest of them then. A number of steps: the causal frame of the model looks back over them
    only (where a context is longer); "level": the context is levelled (--support level). With
    "apart" in `tried`, each target of an item of targets alone is then read without the others
    if that lowers the loss under the frame kept. The gains of the frames are over the whole
    context, that of "apart" over the frame kept. Leaves the model in the frame kept; returns
    (frame, apart, gains)."""
    from timessm.patched import TARGET

    kept, apart, model.norm_window, seen = None, False, None, {}
    whole = least = held_out_losses(model, held, roles, w, h, size)
    for frame in tried:
        if frame == "apart" or frame != "level" and all(r.shape[1] - h <= frame for r in held):
            continue
        model.norm_window = None if frame == "level" else frame
        loss = held_out_losses(model, held, roles, w, h, size, "level" if frame == "level" else "")
        seen[str(frame)] = [round(v, 4) for v in gain(loss, whole)]
        if lower(loss, whole) and gain(loss, least)[0] < 0:
            kept, least = frame, loss
    model.norm_window = None if kept == "level" else kept
    if "apart" in tried and len(roles) > 1 and bool((roles == TARGET).all()):
        loss = held_out_losses(model, held, roles, w, h, size, "level,apart" if kept == "level" else "apart")
        seen["apart"], apart = [round(v, 4) for v in gain(loss, least)], lower(loss, least)
    return kept, apart, seen


def predict_task_items(model, task, device, batch_rows: int, flip: bool = True,
                       regress: bool = False, support: str = "", calendar: bool = False,
                       cadence: str = "season", frames: Sequence[Optional[int]] = (), tried: Sequence = (),
                       mixture: bool = False):
    """Predictions of a conditioned model for every window of a fev task: each item read
    whole (targets, known and past covariates). `regress`: the in-context regression on the
    rows given in advance, on top (items_regress). `calendar`: the calendar of its dates is
    read beside each item, as rows known in advance (calendar_rows). `cadence` "context": each
    item is read at the cadence its own context designates (item_cadences); "held": the task
    is read at the cadence the held-out end of the contexts of its first window designates
    (held_out_cadence). With "echo" in `support`, each target of an item is read beside
    itself one year back, a row known in advance (echoes), in the tasks where the held-out ends
    of the first window are forecast better so (lower);
    with "kin", an item of one target beside the series of its window that moved most like it
    (with_kin); with "counter", a counter that starts again at even spans is forecast by its
    own past (replayed). `tried`: the ways the items of a window may be read rather than whole
    over their whole context, chosen at each window on the held-out ends of the history it gives
    (held_out_frame). `mixture`: the items are read at the rates of the RateIN stack as well, the
    fans averaged under its weights, fitted once on the held-out ends of the first window (rate_weights)."""
    import datasets
    from timessm.conditioned import KNOWN
    from timessm.patched import PAST_COVARIATE, TARGET

    task.load_full_dataset()
    h, q_out = task.horizon, len(LEVELS)
    season = season_of(task.freq, task.seasonality)
    w_item = 1.0 if season is None else frequency_mod.delta_scale(season, *model.delta_range)
    max_len = model.input_length
    info, rates = {"season": season, "forecasts": 0, "fallbacks": 0, "rows_per_item": 0}, {}
    if tried:
        model.norm_window = None
    phase = max(1, int(task.seasonality)) if "depart" in support.split(",") else 0
    if regress:
        info["corrected"] = 0
    predictions = []
    for window in task.iter_windows():
        past, future = window.get_input_data()
        targets = list(window.target_columns)
        known, before = list(window.known_dynamic_columns), list(window.past_dynamic_columns)
        roles = [TARGET] * len(targets) + [KNOWN] * len(known) + [PAST_COVARIATE] * len(before)
        items, ends, kin = [], [], "kin" in support.split(",") and len(targets) == 1
        for row, nxt in zip(past.with_format("numpy"), future.with_format("numpy")):
            if kin:
                ends.append(np.asarray(row[task.timestamp_column]).ravel()[-1])
            ys, bases = zip(*(as_steps(from_start(np.asarray(row[c], dtype=np.float32).ravel(), support),
                                       support) for c in targets))
            rows, ahead = list(ys), [np.full(h, np.nan, np.float32)] * len(targets)
            for c in known:
                ctx, fut = _numbers(row[c], nxt[c], ys[0], len(targets) == 1, phase)
                rows.append(ctx)
                ahead.append(fut)
            for c in before:
                rows.append(_numbers(row[c], None, ys[0], len(targets) == 1, phase)[0])
                ahead.append(np.full(h, np.nan, np.float32))
            if calendar:
                dated = calendar_rows(row[task.timestamp_column], nxt[task.timestamp_column])
                rows, ahead = rows + dated[0], ahead + dated[1]
            if "echo" in support.split(","):
                back = echoes(row[task.timestamp_column], nxt[task.timestamp_column], ys)
                rows, ahead = rows + back[0], ahead + back[1]
            items.append((np.stack(rows), np.stack(ahead), bases))
        items = [(rows[:, -max_len:], ahead, bases) for rows, ahead, bases in items]
        own = len(roles) + (len(dated[0]) if calendar else 0)
        roles += [KNOWN] * (len(items[0][0]) - len(roles))
        alone = lambda held: ([r[:own] for r in held], torch.tensor(roles[:own], device=device), float(w_item), h,
                              max(1, batch_rows // own))
        frame, apart = None, False
        if tried:                                   # chosen again at each window, on the history it gives alone
            model.norm_window = None
            if held := held_ends(items, h, model.patch, HELD_ITEMS):
                frame, apart, info["held"] = held_out_frame(model, *alone(held), tried)
            way = str(frame) + "+apart" * apart
            info["ways"] = {**info.get("ways", {}), way: info.get("ways", {}).get(way, 0) + 1}
        framed = support + ",level" * (frame == "level") + ",apart" * apart
        if len(roles) > own:
            if "echo" not in info and apart:
                info["echo"] = False
            if "echo" not in info:
                held = held_ends(items, h, model.patch, HELD_ITEMS)
                mean, error = gain(held_out_losses(model, held, torch.tensor(roles, device=device), float(w_item), h,
                                                   max(1, batch_rows // len(roles)), framed),
                                   held_out_losses(model, *alone(held), framed)) if held and any(
                    np.isfinite(rows[own:]).any() for rows, _, _ in items) else (0.0, float("inf"))
                info["echo"], info["held"] = mean + HELD_SURE * error < 0, {**info.get("held", {}), "echo": [round(mean, 4), round(error, 4)]}
            if not info["echo"]:
                items, roles = [(rows[:own], ahead[:own], bases) for rows, ahead, bases in items], roles[:own]
        if kin and len(items) > 1:
            items, roles = with_kin(items, ends), roles + [PAST_COVARIATE] * KIN
        info["rows_per_item"] = len(roles)
        fans = [None] * len(items)
        size = max(1, batch_rows // len(roles))
        order = sorted(range(len(items)), key=lambda i: items[i][0].shape[1])
        role_t = torch.tensor(roles, device=device)
        is_target = (role_t == TARGET)[None, :, None]
        if cadence == "held" and "cadence" not in info:
            w_item = held_out_cadence(model, items, role_t, float(w_item), h, size)
            info["cadence"] = round(float(w_item), 5)
        if mixture and "rates" not in info:         # the first window has the earliest cutoff
            held = held_ends(items, h, model.patch, HELD_ITEMS)
            rates = rate_weights(model, held, role_t, season, h, size, framed) if held else {1: 1.0}
            info["rates"] = {str(k): round(v, 4) for k, v in rates.items()}
        for j in range(0, len(order), size):
            chunk = order[j:j + size]
            width = max(items[i][0].shape[1] for i in chunk)
            x = np.full((len(chunk), len(roles), width), np.nan, dtype=np.float32)
            for b, i in enumerate(chunk):
                x[b, :, width - items[i][0].shape[1]:] = levelled(items[i][0], framed)
            x = torch.from_numpy(x).to(device)
            fut = torch.from_numpy(np.stack([items[i][1] for i in chunk])).to(device)
            w = torch.full((len(chunk),), float(w_item), device=device)
            if cadence == "context":
                w = item_cadences(model, x, fut, role_t, float(w_item))
                info["coarser"] = info.get("coarser", 0) + int((w > 1.5 * w_item).sum())
                info["items"] = info.get("items", 0) + len(chunk)
            # "spread": the fans at the cadence of the task, half of it and twice it, averaged evenly.
            spread = [f for f in ((0.5, 1.0, 2.0) if cadence == "spread" else (1.0,))
                      if f == 1 or model.delta_range[0] <= w_item * f <= model.delta_range[1]]
            # `frames`: the fans of the model under each window of its causal frame (None: its whole context), averaged evenly.
            views = [(f, win) for f in spread for win in (frames or (getattr(model, "norm_window", None),))]
            quants = 0.0
            with torch.no_grad():
                for f, win in views:
                    if frames:
                        model.norm_window = win
                    one = fans_of(model, x, fut, f * w, role_t, h, apart).double()
                    if flip:
                        mirrored = fans_of(model, torch.where(is_target, -x, x), fut, f * w, role_t, h, apart)
                        one = 0.5 * (one - mirrored.double().flip(-1))
                    quants = quants + one / len(views)
            quants = quants[:, :len(targets)].cpu().numpy()
            if set(rates) - {1}:                    # each item at the rates its context is long enough for
                mixed, mass = rates.get(1, 0.0) * quants, np.full(len(chunk), rates.get(1, 0.0))
                for k, share in rates.items():
                    fit = [b for b, i in enumerate(chunk) if k != 1 and items[i][0].shape[1] / k >= model.patch]
                    if fit:
                        mixed[fit] += share * fans_at(
                            model, [levelled(items[chunk[b]][0], framed) for b in fit], [items[chunk[b]][1] for b in fit],
                            role_t, rate_cadence(model, season, k), h, k, flip, apart)[:, :len(targets)]
                        mass[fit] += share
                mass = mass[:, None, None, None]
                quants = np.where(mass > 0, mixed / np.maximum(mass, 1e-9), quants)
            if regress:
                quants, used = items_regress(model, x, fut, role_t, w, h, quants, flip)
                info["corrected"] += used
            for b, i in enumerate(chunk):
                fans[i] = quants[b]
        columns = {c: {"predictions": [], **{str(q): [] for q in task.quantile_levels}}
                   for c in targets}
        said = range(len(targets), len(targets) + len(known))
        for (rows, ahead, bases), fan in zip(items, fans):
            for k, c in enumerate(targets):
                one = fan[k]
                if "counter" in support.split(",") and bases[k] is None and (played := replayed(rows[k], h)) is not None:
                    one, info["counters"] = played, info.get("counters", 0) + 1
                if not np.isfinite(one).all():
                    one = last_value(rows[k], h, q_out)
                    info["fallbacks"] += 1
                info["forecasts"] += 1
                info["steps"] = info.get("steps", 0) + (bases[k] is not None)
                one = to_level(in_support(one, rows[k], support), bases[k])
                if bases[k] is None:
                    one = shut(one, rows[k], [(rows[r], ahead[r]) for r in said], support)
                columns[c]["predictions"].append(one[:, q_out // 2])
                out = at_levels(one, task.quantile_levels)
                for m, q in enumerate(task.quantile_levels):
                    columns[c][str(q)].append(out[:, m])
        predictions.append(datasets.DatasetDict(
            {c: datasets.Dataset.from_dict(cols) for c, cols in columns.items()}))
    return predictions, info


def task_key(task) -> str:
    return task.task_name or task.dataset_config or task.dataset_path


def load_model(model: str, graft: Optional[str] = None, alone: bool = False):
    """(model, whether it reads items whole): a release or an export directory, under a
    graft when one is given. A model that reads items does so unless `alone`."""
    if graft:
        from timessm.conditioned import load_grafted
        return load_grafted(model, graft), True
    from timessm import from_pretrained
    net = from_pretrained(model)
    return net, hasattr(net, "forecast_items") and not alone


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="a Hugging Face id or an export directory")
    ap.add_argument("--benchmark", default=FEV_BENCH, help="path or URL of a fev tasks file")
    ap.add_argument("--out", type=Path, required=True, help="CSV, one row per task (resumed)")
    ap.add_argument("--stack", choices=STACKS, default="ratein")
    ap.add_argument("--covariates", choices=("none", "ridge", "regress"), default="none",
                    help="ridge: known-future covariates through a per-series regression on the "
                         "model's errors over past windows; regress: on its next-patch errors "
                         "over the whole context, against its own forecast of each covariate")
    ap.add_argument("--name", default=None, help="model name written in the results")
    ap.add_argument("--tasks", default="", help="comma-separated task names to keep")
    ap.add_argument("--limit", type=int, default=0, help="keep the first N tasks")
    ap.add_argument("--selection-series", type=int, default=0,
                    help="fit the RateIN weights of a task on at most this many of its "
                         "series, evenly spaced (default: all)")
    ap.add_argument("--graft", default=None,
                    help="a graft checkpoint of train_graft.py: items read whole by the "
                         "conditioned model, --model being its published trunk")
    ap.add_argument("--alone", action="store_true",
                    help="a model that reads items forecasts every series by itself, with the stack")
    ap.add_argument("--only-covariates", action="store_true",
                    help="keep the tasks that have covariates, known in advance or not")
    ap.add_argument("--only-known", action="store_true",
                    help="keep the tasks that have covariates known in advance")
    ap.add_argument("--rates", default="",
                    help="comma-separated rates (1 the series as it is, 0.5 twice as fine): every "
                         "series is read at each and the forecasts averaged evenly, nothing fitted")
    ap.add_argument("--support", default="",
                    help="floor, round, start, steps, shut, rest, depart, echo, counter, kin, level or shift, joined by commas: a series never negative "
                         "is not forecast below 0, a series of whole values is forecast in whole values, "
                         "a series that opens on zeros is read from its first value, a series that "
                         "never falls is read by its steps, an item is forecast at 0 where a known flag "
                         "takes a value under which its target was always 0, a series that rests at its "
                         "lowest (highest) value is not forecast below (above) it, a covariate of categories "
                         "is given as how far the target stood from the level of its phase where each occurred, "
                         "each target of an item is read beside itself one year back where its year holds 128 steps or more "
                         "and the held-out ends of the history of the first window of the task are forecast better so, "
                         "a counter that starts again at even spans is forecast by replaying its own gaps between falls, "
                         "an item of one target is read beside the 4 series of its window that moved most like it, "
                         "a long context is read block by block at the level and spread of its end (level) or "
                         "at its level (shift)")
    ap.add_argument("--frame", default="",
                    help="ways a model that reads items may read those of a window rather than whole over their "
                         "whole context, joined by commas: steps its causal frame looks back over, level (--support "
                         "level), apart (each target of an item of targets alone read without the others); tried at "
                         "each window on the held-out ends of the history it gives, the best of those under which "
                         "they are forecast better is kept")
    ap.add_argument("--cadence", default="season", choices=("season", "context", "held", "spread"),
                    help="the cadence a model that reads items is told: that of the task's season; "
                         "context: for each item the one, among it and coarser ones, under which the "
                         "model errs least over the item's own context; held: for the task the one, "
                         "among it, finer and coarser ones, under which the end of the contexts of its "
                         "first window is forecast best from what stands before; spread: the "
                         "forecasts at the task's cadence, half of it and twice it, averaged evenly")
    ap.add_argument("--mixture", action="store_true",
                    help="a model that reads items reads them at the rates of the RateIN stack as well (means of "
                         "blocks of 2 to 48 steps, grids 2 to 4 times as fine) and averages the fans under the "
                         "weights of its mixture, fitted once on the held-out ends of the history of the first "
                         "window of the task")
    ap.add_argument("--calendar", action="store_true",
                    help="a model that reads items is given the calendar of each item's dates (where "
                         "each instant stands in its day, its week and its year) as rows known in advance")
    ap.add_argument("--norm-window", default="",
                    help="steps the causal frame of a token of the model looks back over (a multiple of "
                         "its patch): a context longer than that is read in the frame of its end rather "
                         "than of its whole; by default, all that precedes the token. Several, joined by "
                         "commas (0: all that precedes): the forecasts under each are averaged evenly")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for noisy in ("httpx", "datasets", "huggingface_hub", "fsspec", "filelock", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    import fev
    import pandas as pd

    device = torch.device(a.device)
    model, items = load_model(a.model, a.graft, a.alone)
    if a.mixture and (not items or a.cadence != "season"):
        ap.error("--mixture is for a model that reads items, at the cadence of the season")
    model = model.to(device).eval()
    tried = [int(v) if v.isdigit() else v for v in a.frame.split(",") if v]
    if any(isinstance(v, int) and (not hasattr(model, "norm_window") or v % model.patch) for v in tried):
        ap.error("a number of steps in --frame needs a model whose causal frame takes a window, and a multiple of its patch")
    frames = [int(v) or None for v in a.norm_window.split(",") if v]
    if frames:
        if not hasattr(model, "norm_window") or any(v and v % model.patch for v in frames):
            ap.error("--norm-window needs a model whose causal frame takes a window, and multiples of its patch")
        model.norm_window = frames[0]
    how = f"graft_{Path(a.graft).stem}" if a.graft else "items" if items else a.stack
    name = a.name or (f"{Path(a.model).name}_{how}"
                      + ("" if a.covariates == "none" else f"_{a.covariates}"))
    tasks = fev.Benchmark.from_yaml(a.benchmark).tasks
    if a.tasks:
        keep = set(a.tasks.split(","))
        tasks = [t for t in tasks if task_key(t) in keep]
    if a.only_known:
        tasks = [t for t in tasks if t.known_dynamic_columns]
    if a.only_covariates:
        tasks = [t for t in tasks if t.known_dynamic_columns or t.past_dynamic_columns]
    if a.limit:
        tasks = tasks[:a.limit]
    done = set()
    if a.out.exists():
        done = set(pd.read_csv(a.out)["task_name"].astype(str))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"{name}: {len(tasks)} tasks, {len(done)} already in {a.out}")
    for i, task in enumerate(tasks):
        key = task_key(task)
        if key in done:
            continue
        t0 = time.monotonic()
        if items:
            predictions, info = predict_task_items(model, task, device, a.batch_size,
                                                   flip=a.stack != "raw",
                                                   regress=a.covariates == "regress",
                                                   support=a.support, calendar=a.calendar,
                                                   cadence=a.cadence,
                                                   frames=frames if len(frames) > 1 else (),
                                                   tried=tried, mixture=a.mixture)
        else:
            predictions, info = predict_task(model, task, a.stack, device, a.batch_size,
                                             a.covariates, a.selection_series, a.support,
                                             [float(k) for k in a.rates.split(",") if k])
        seconds = time.monotonic() - t0
        summary = task.evaluation_summary(
            predictions, model_name=name, inference_time_s=seconds,
            trained_on_this_dataset=False,
            extra_info={"stack": a.stack, "covariates": a.covariates,
                        "stack_info": json.dumps({**info, "support": a.support})})
        summary["task_name"] = key
        pd.DataFrame([summary]).to_csv(a.out, mode="a", header=not a.out.exists(), index=False)
        logger.info(f"[{i + 1}/{len(tasks)}] {key}: {task.eval_metric} {summary['test_error']:.4f} "
                    f"MASE {summary.get('MASE', float('nan')):.4f} ({info['forecasts']} forecasts, "
                    f"{seconds:.0f}s) {info.get('weights', '')}"
                    + (f" corrected {info['corrected']}" if "corrected" in info else "")
                    + (f" fallbacks {info['fallbacks']}" if info["fallbacks"] else ""))


if __name__ == "__main__":
    main()
