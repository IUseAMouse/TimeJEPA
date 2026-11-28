"""
covariate_ridge: the errors of a univariate forecast, regressed per series on the covariates
known in advance. A covariate that drives the series is found and its effect added on the
horizon; one that does not is left unused; a category works like a number; nothing is done
without enough past windows.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import covariate_ridge as CR  # noqa: E402

H, T = 24, 24 * 12


def _last_cycle(contexts, h):
    """A univariate forecaster blind to covariates: the mean daily profile of the last five
    days, repeated (a promotion in the past is averaged out, not copied)."""
    out = []
    for c in contexts:
        days = min(5, len(c) // 24)
        profile = np.asarray(c[-24 * days:], dtype=np.float64).reshape(days, 24).mean(0)
        out.append(np.tile(profile, h // 24 + 1)[:h])
    return out


def _series(effect, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(T + H)
    promo = (rng.random(T + H) < 0.15).astype(np.float64)
    noise_cov = rng.normal(size=T + H)
    y = 10 + 3 * np.sin(2 * np.pi * t / 24) + effect * promo + rng.normal(scale=0.1, size=T + H)
    return y, promo, noise_cov


def test_a_driving_covariate_is_found_and_applied():
    y, promo, _ = _series(effect=4.0)
    feats = CR.encode({"promo": promo[:T]}, {"promo": promo[T:]})
    corr, used = CR.corrections([y[:T]], [feats], H, _last_cycle)
    assert used == 1
    base = _last_cycle([y[:T].astype(np.float32)], H)[0]
    before = np.abs(y[T:] - base).mean()
    after = np.abs(y[T:] - (base + corr[0])).mean()
    assert after < 0.6 * before


def test_an_idle_covariate_is_left_unused():
    y, _, noise_cov = _series(effect=0.0, seed=1)
    feats = CR.encode({"x": noise_cov[:T]}, {"x": noise_cov[T:]})
    corr, used = CR.corrections([y[:T]], [feats], H, _last_cycle)
    assert used == 0 and corr == [None]


def test_categories_and_missing_values():
    y, promo, _ = _series(effect=4.0, seed=2)
    label = np.where(promo > 0, "sale", "none")
    num = promo.copy()
    num[5] = np.nan
    feats = CR.encode({"label": label[:T], "num": num[:T]}, {"label": label[T:], "num": num[T:]})
    assert feats.shape == (T + H, 3) and np.isfinite(feats).all()
    corr, used = CR.corrections([y[:T]], [feats], H, _last_cycle)
    assert used == 1 and np.abs(corr[0]).max() > 1.0
    assert CR.encode({"only_past": promo[:T]}, {}) is None


def test_too_few_windows_and_series_without_covariates():
    y, promo, _ = _series(effect=4.0, seed=3)
    short = 24 + 2 * H                            # room for two past windows only
    feats = CR.encode({"promo": promo[T - short:T]}, {"promo": promo[T:]})
    corr, used = CR.corrections([y[T - short:T], y[:T]], [feats, None], H, _last_cycle)
    assert used == 0 and corr == [None, None]
    assert CR.origins(T, H)[0] == T - H and len(CR.origins(T, H)) == CR.MAX_WINDOWS


def test_nothing_is_extrapolated():
    """A covariate that barely moved on the past windows and jumps on the horizon: the
    correction stays within the errors seen, whatever the size of the jump."""
    y, promo, _ = _series(effect=4.0, seed=4)
    price = 10.0 + 0.001 * promo                      # the same signal, on a hair of a scale
    price[T:] = 500.0                                 # then a jump of 50 000 standard deviations
    feats = CR.encode({"price": price[:T]}, {"price": price[T:]})
    corr, used = CR.corrections([y[:T]], [feats], H, _last_cycle)
    assert used == 1 and np.abs(corr[0]).max() < 10.0

