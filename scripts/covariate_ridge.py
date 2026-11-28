"""
Known-future covariates read outside the model: a ridge regression per series of the
univariate forecast's errors on the covariates.

The univariate model forecasts a few past windows of the series (origins before the
cutoff, one horizon apart); what it missed there is regressed on the covariate values of
those steps; the fitted effect of the covariates known over the real horizon is added to
every quantile. Nothing is trained and nothing after the cutoff is read, except the
covariates the task declares as known in advance.

This is the bar a covariate path inside the model has to clear, and the simplest way to
give covariates to a univariate forecaster.

Choices, and their alternatives:
  * the effect is additive in the units of the series (alternative: multiplicative, in logs);
  * features are centred on the fitted windows and there is no intercept, so the forecast
    moves only when the covariates leave their usual values (alternative: an intercept,
    which also corrects the level of the model);
  * the penalty is chosen per series by leaving one window out, "no correction" being one of
    the candidates: a covariate that does not help on the past windows is not used;
  * nothing is extrapolated: on the horizon a covariate is read inside the range it had on
    the fitted windows, and a correction never exceeds the largest error seen there (a
    price that barely moved on the past windows and then jumps would otherwise move the
    forecast by hundreds of times its scale).
"""

from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

MAX_WINDOWS = 8                 # past windows the errors are measured on
MIN_WINDOWS = 3                 # fewer: no evidence, no correction
MIN_CONTEXT = 16                # a past window is forecast from at least this many points
PENALTIES = (0.1, 1.0, 10.0, 100.0)
MARGIN = 0.02                   # the correction must cut the left-out error by this share
MAX_CATEGORIES = 12


def encode(past: Dict[str, np.ndarray], future: Dict[str, np.ndarray]) -> Optional[np.ndarray]:
    """Covariate columns over the history [T] and the horizon [h] -> features [T + h, F].
    Numbers pass (missing values become the column mean of the history); texts and other
    categories become indicator columns of their most frequent values. None: nothing usable."""
    feats = []
    for name in past:
        if name not in future:
            continue
        col = np.concatenate([np.asarray(past[name]).ravel(), np.asarray(future[name]).ravel()])
        n_past = len(np.asarray(past[name]).ravel())
        if col.dtype.kind in "fiub":
            x = col.astype(np.float64)
            seen = x[:n_past][np.isfinite(x[:n_past])]
            x = np.where(np.isfinite(x), x, seen.mean() if seen.size else 0.0)
            feats.append(x)
        else:
            values, counts = np.unique(col[:n_past].astype(str), return_counts=True)
            for v in values[np.argsort(-counts)][:MAX_CATEGORIES]:
                feats.append((col.astype(str) == v).astype(np.float64))
    return np.stack(feats, axis=1) if feats else None


def origins(length: int, h: int) -> List[int]:
    """Origins of the past windows, most recent first: one horizon apart, the last window
    ending at the cutoff."""
    out = []
    for j in range(1, MAX_WINDOWS + 1):
        o = length - j * h
        if o < MIN_CONTEXT:
            break
        out.append(o)
    return out


def _ridge(x: np.ndarray, r: np.ndarray, penalty: float) -> np.ndarray:
    return np.linalg.solve(x.T @ x + penalty * len(x) * np.eye(x.shape[1]), x.T @ r)


def fit(features: np.ndarray, errors: np.ndarray, windows: np.ndarray) -> Optional[dict]:
    """features [n, F], errors [n] (NaN: not observed), windows [n] (window of each row).
    Returns the standardisation and the coefficients, None when no penalty beats "no
    correction" on the left-out windows."""
    ok = np.isfinite(errors)
    x, r, win = features[ok], errors[ok], windows[ok]
    ids = np.unique(win)
    if len(ids) < MIN_WINDOWS:
        return None
    mean, std = x.mean(0), x.std(0)
    keep = std > 1e-9
    if not keep.any():
        return None
    z = (x[:, keep] - mean[keep]) / std[keep]
    base = np.abs(r).mean()
    best, best_err = None, base * (1.0 - MARGIN)
    for penalty in PENALTIES:
        err = 0.0
        for w in ids:
            out = win == w
            beta = _ridge(z[~out], r[~out], penalty)
            err += np.abs(r[out] - z[out] @ beta).sum()
        err /= len(r)
        if err < best_err:
            best, best_err = penalty, err
    if best is None:
        return None
    return {"mean": mean, "std": std, "keep": keep, "beta": _ridge(z, r, best),
            "low": z.min(0), "high": z.max(0), "cap": float(np.abs(r).max()),
            "penalty": best, "gain": 1.0 - best_err / max(base, 1e-12)}


def corrections(targets: Sequence[np.ndarray], features: Sequence[Optional[np.ndarray]], h: int,
                predict: Callable[[List[np.ndarray], int], List[Optional[np.ndarray]]]):
    """Additive corrections [h] of each series (None: no correction) and how many were made.
    `targets[i]` is the history [T_i]; `features[i]` its covariates [T_i + h, F] or None;
    `predict(contexts, h)` returns the univariate median [h] of each context (or None)."""
    jobs = []                                   # (series, window, origin)
    for i, (y, f) in enumerate(zip(targets, features)):
        if f is None:
            continue
        for j, o in enumerate(origins(len(y), h)):
            jobs.append((i, j, o))
    medians = predict([np.asarray(targets[i][:o], dtype=np.float32) for i, _, o in jobs], h)
    rows = {}
    for (i, j, o), med in zip(jobs, medians):
        if med is None:
            continue
        y = np.asarray(targets[i], dtype=np.float64)
        rows.setdefault(i, []).append((features[i][o:o + h], y[o:o + h] - np.asarray(med), j))
    out, used = [None] * len(targets), 0
    for i, parts in rows.items():
        x = np.concatenate([p[0] for p in parts])
        r = np.concatenate([p[1] for p in parts])
        win = np.concatenate([np.full(len(p[1]), p[2]) for p in parts])
        model = fit(x, r, win)
        if model is None:
            continue
        future = features[i][len(targets[i]):len(targets[i]) + h]
        z = (future[:, model["keep"]] - model["mean"][model["keep"]]) / model["std"][model["keep"]]
        z = np.clip(z, model["low"], model["high"])
        out[i] = np.clip(z @ model["beta"], -model["cap"], model["cap"])
        used += 1
    return out, used
