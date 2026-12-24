"""
GIFT-Eval harness: evaluates a TimeJEPA checkpoint on the official 97 configs.

    # 1. download the benchmark data (once, ~a few GB)
    make gift-download

    # 2. run (CPU is fine for the tiny models)
    python scripts/evaluate_gift.py --config-name lotsa_tiny_eval \\
        +checkpoint_path=checkpoints/timejepa_lotsa_tiny_zs/pretrain_False/<ckpt>

    # useful extras
    #   +gift_configs='electricity/H/short,us_births/D/short'  restrict the set
    #   +gift_terms=short                                      one term only
    #   +gift_max_series=50                                    debug subsample

The protocol lives in src/timejepa/evaluation/gift.py, transcribed constant by
constant from the official harness; read its module docstring before touching
anything here. This script only does the plumbing: batching contexts, calling
`model.forecast`, streaming instances into the metric accumulators, and writing
three artifacts under evaluation/<model>/<ckpt>/gift/:

  per_config/<config>.json   one file per config, written as soon as the config
                             finishes, so a killed run resumes (the file is the
                             marker; delete it to force a re-run)
  all_results.csv            the official leaderboard row format, directly
                             comparable to results/* of the gift-eval repo
  summary.json               the two leaderboard aggregates: geometric mean of
                             per-config ratios vs Seasonal Naive, computed both
                             against the official SN numbers and against a SN
                             run through this code path (the gap between the
                             two measures our convention drift vs gluonts)

MSIS is reported as NaN: it needs the 0.025/0.975 quantiles and the decoder's
grid is the leaderboard's nine 0.1..0.9 levels. The leaderboard aggregate does
not use MSIS.

Flags (`+key=value`; any other `+key` is refused, see KNOWN_FLAGS). Each
inference variant writes to its own gift<tag> directory.

  Run
    checkpoint_path          checkpoint to evaluate (exclusive with model.external); a
                             .safetensors file, or a checkpoint read with weights_only
    trusted_checkpoint       read checkpoint_path and energy_ckpt as full Lightning
                             checkpoints (code in the file can run: known origin only)
    gift_data_dir            benchmark root (default data/gift_eval)
    gift_configs             comma-separated subset of configs
    gift_terms               short, medium or long only
    gift_max_series          first N series per config (debug)
    gift_batch_size          forward batch size (default 64)
    max_context              context cap in steps (default: the model's input length)
    seed                     seed of the refinement noise and of test-time training
  Test-time augmentation
    tta_flip                 average with the sign-flip mirror
    tta_lookbacks            '512,1024': average over context lengths
    tta_shifts               '2,4,6': average over origins t-s; shifts outside 0 < s < h are dropped
    quantile_gamma           JSON of per-level widening factors (scripts/calibrate_quantiles.py)
  RateIN (src/timejepa/evaluation/ratein.py)
    ratein                   off | fft (alias true): period-based k per instance
                             | backtest (alias bt): one k per config, causal backtest
                             | mix: per-config weighted mix of k, weights from the backtest
                             | energy: per-config k minimizing the JEPA energy (+energy_ckpt)
                             | delta: backtest k applied as w = 1/k on the model's rate knob
                             | oracle: per-config sweep scored on the test set (diagnostic)
    ratein_pool              backtest ratio table pooled like the CRPS (sum over
                             series) instead of a geometric mean over series
    ratein_k_up              upsampling factors m, candidates k = 1/m, written 2x3x4
    ratein_min_bt            shortest backtest horizon (default 16)
    ratein_bt_windows        backtest windows per series (default 2)
    ratein_mix_tau           temperature of the mix weights (default MIX_TAU = 0.05)
    ratein_delta_max_k       with +ratein=delta: the knob up to this k, decimation beyond
    ratein_control           with +ratein=oracle: smooth | subsample | samespan, a control
                             variant of the operator (ratein.control_context)
    ratein_oracle_ks         with +ratein=oracle: the factors swept, written 1x2x4 (default
                             all integer candidates)
    ratein_w                 FiLM on w = 1/k for decimated buckets with k <= 4
                             (cross-resolution models only)
    freq_delta               Delta tied to each config's declared frequency (rate-knob
                             models); composes with RateIN by resampling
    energy_ckpt              pretrain checkpoint used as the energy judge
    energy_config            config of that checkpoint (default: the evaluated one)
  Refinement of the fan along the energy
    refine                   energy | ceiling (descends the true pinball, diagnostic)
    refine_steps             maximum number of steps (default 8)
    refine_alpha             step size (default 0.1)
    refine_eps               stopping tolerance (default 1e-3)
    refine_noise             noise added to each step (default 0)
    refine_energy            cos | mse (default cos)
    refine_target            center | fan (default center)
    refine_judge             self | ckpt (the +energy_ckpt judge)
    refine_step              norm | raw (default norm: alpha is the largest displacement per step)
    refine_contextualized    contextualized targets in the energy
  Level and spread corrections
    bias                     backtest (causal level bias of the center) | oracle (diagnostic)
    bias_lambdas             '0.25,0.5,1': shrink candidates validated on the backtest
    spread                   backtest: one scale of the fan around its median per config
    spread_grid              '0.8,0.9,1.1,1.25,1.5,2': candidate scales
  Test-time training (JEPA models)
    ttt                      norm (LayerNorm/RevIN affine) | all (encoder + predictor)
    ttt_steps                adaptation steps (default 16)
    ttt_lr                   learning rate (default 1e-3 norm, 1e-5 all)
    ttt_gate                 keep the adaptation only if it lowers the backtest pinball (default true)
    ttt_margin               relative margin of that gate (default 0.01)
"""

import json
import logging
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

import hydra
from hydra.core.hydra_config import HydraConfig
import numpy as np
import torch
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from timejepa.evaluation import create_model_from_config, load_checkpoint  # noqa: E402
from timejepa.evaluation import gift  # noqa: E402
from timejepa.evaluation import ratein as ratein_mod  # noqa: E402
from timejepa.evaluation import refine as refine_mod  # noqa: E402
from timejepa.evaluation import biasin as biasin_mod  # noqa: E402
from timejepa.evaluation import ttt as ttt_mod  # noqa: E402
from timejepa.evaluation import external as external_mod  # noqa: E402
from timejepa.data import frequency as frequency_mod  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("evaluate_gift")

# Same silencing as prepare_lotsa.py: HF logs every arrow file at INFO.
for _noisy in ("datasets", "huggingface_hub", "fsspec", "filelock", "urllib3"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# Context preparation
# ---------------------------------------------------------------------------

def prepare_context(past: np.ndarray, max_len: int, stride: int,
                    min_len: int, keep_nan: bool = False) -> Optional[np.ndarray]:
    """
    Turn a raw past into a model-ready context.

    * keep the most recent `max_len` points (the model's trained maximum);
    * NaNs are linearly interpolated (edge-filled at the ends) on the model
      input only, targets are never imputed; `keep_nan` leaves them in place for a
      model that reads NaN as a missing observation (`handles_nan`, the
      third-party forecasters: their official GIFT runs pass the raw series);
    * truncate from the left to a multiple of `stride`: Patching would
      otherwise right-pad by repeating the final value, i.e. fabricate
      observations after the true last point, exactly where they hurt most;
    * series shorter than `min_len` (one patch) are edge-padded on the left.

    Returns None when the context has no finite value.
    """
    ctx = np.asarray(past[-max_len:], dtype=np.float32)

    if np.isnan(ctx).any():
        idx = np.arange(len(ctx))
        finite = ~np.isnan(ctx)
        if not finite.any():
            return None
        if not keep_nan:
            ctx = np.interp(idx, idx[finite], ctx[finite]).astype(np.float32)

    if len(ctx) > min_len:
        ctx = ctx[len(ctx) % stride:]
    if len(ctx) < min_len:
        ctx = np.concatenate([np.full(min_len - len(ctx), ctx[0],
                                      dtype=np.float32), ctx])
    return ctx


def _context(hist, max_len: int, stride: int, patch: int, keep_nan: bool, blank: bool):
    """prepare_context; with `blank` (a variate of a multivariate item), a past with nothing
    observed gives an all-NaN context of the length its siblings get, instead of None: the
    rows of an item stay together and the model reads the variate as missing. Such a row
    is context only, never scored (the univariate path skips it): see `_observed`."""
    ctx = prepare_context(hist, max_len, stride, patch, keep_nan=keep_nan)
    if ctx is None and blank:
        ctx = np.full_like(prepare_context(np.zeros(len(hist), np.float32), max_len, stride,
                                           patch), np.nan)
    return ctx


def _observed(ctx) -> bool:
    return bool(np.isfinite(ctx).any())


class VariateBatches:
    """A multivariate model behind the univariate batch interface of the harness: rows
    r * V .. r * V + V - 1 of a batch [R, L, 1] are the V variates of one item (the
    harness keeps them together and at one rate), forecast jointly by
    `forecast_multivariate`; outputs come back as R rows. Every other attribute is the
    model's."""

    def __init__(self, model, n_variates: int):
        self.model, self.n_variates = model, int(n_variates)

    def __getattr__(self, name):
        return getattr(self.__dict__["model"], name)

    def forecast(self, batch: torch.Tensor, n: Optional[int] = None, w=None, **_) -> dict:
        x = batch[..., 0] if batch.dim() == 3 else batch
        R, L = x.shape
        V = self.n_variates
        if R % V:
            raise ValueError(f"{R} rows do not make items of {V} variates")
        if isinstance(w, torch.Tensor) and w.dim() > 0:
            w = w.reshape(R // V, V)[:, 0]              # one rate per item
        out = self.model.forecast_multivariate(x.reshape(R // V, V, L), n=n, w=w)
        return {k: v.reshape(R, *v.shape[2:]) if isinstance(v, torch.Tensor) else v
                for k, v in out.items()}


# ---------------------------------------------------------------------------
# TTA: inference procedures uniform across the 97 configs. Single checkpoint;
# each variant is a deterministic transform of the context, identical for all
# configs, no per-config adaptation.
# ---------------------------------------------------------------------------

def _negated(out: dict) -> dict:
    """Sign-flip mirror: q_k(-X) = -q_{1-k}(X). The median negates; the fan
    negates and reverses along the level axis (ascending order preserved).
    Precedents: TimesFM `force_flip_invariance`, YingLong. Well defined under
    arcsinh/RevIN: both frames are odd around their center (median/mean of the
    negated context = negation of the center)."""
    res = {"forecast_denorm": -out["forecast_denorm"]}
    q = out.get("quantiles_denorm")
    if q is not None:
        qdim = -2 if q.dim() == 4 else -1
        res["quantiles_denorm"] = torch.flip(-q, dims=(qdim,))
    if "quantile_levels" in out:
        res["quantile_levels"] = out["quantile_levels"]
    return res


def tta_forecast(model, batch: torch.Tensor, h: int,
                 lookbacks=None, flip: bool = False, shifts=None,
                 w=None) -> dict:
    """
    Average of inference variants of the same checkpoint:
      * multi-lookback: context truncated to L' for each L' in `lookbacks`
        (capped to available length, stride-aligned);
      * optional sign-flip mirror on each variant;
      * `shifts`: for each s, a variant forecasts from origin t-s (the s most
        recent points removed, length re-aligned on the stride, so the
        patch-grid phase changes); its forecast is realigned onto the horizon
        and averaged per position with a coverage mask. Only 0 < s < h is
        used; other shifts are dropped.
    A scale variant f(kx)/k would be an exact no-op under RobustScale+RevIN
    (median and MAD are 1-homogeneous); the sign is the only affine-group
    element not quotiented out by normalization, hence the flip.
    Fans are averaged level by level (a weighted mean of sorted vectors stays
    sorted); the median is re-read from the averaged fan.
    With no options: strictly equivalent to model.forecast.
    """
    L = batch.shape[1]
    stride = model.patching.stride
    looks = sorted({min(int(lb), L) - (min(int(lb), L) % stride)
                    for lb in (lookbacks or [L])
                    if min(int(lb), L) >= model.patching.patch_size})
    if not looks:
        looks = [L]
    # s >= h: the shifted variant would cover no horizon position at all
    # (m4_yearly has h=6).
    shift_list = [0] + sorted({int(s) for s in (shifts or [])
                               if 0 < int(s) < h})

    outs = []                                  # (output, shift s)
    for lb in looks:
        for s in shift_list:
            ctx = batch[:, -lb:L - s] if s else batch[:, -lb:]
            # stride re-alignment: trim on the left, never on the right
            # (Patching's padding would fabricate points after the origin)
            trim = ctx.shape[1] % stride
            if trim:
                ctx = ctx[:, trim:]
            if ctx.shape[1] < model.patching.patch_size:
                continue
            # The rate is invariant under negation, so the mirrored variant
            # gets the same w. Only forwarded when set, so test doubles
            # without a w kwarg keep working.
            kw = {} if w is None else {"w": w}
            outs.append((model.forecast(ctx, n=h, **kw), s))
            if flip:
                outs.append((_negated(model.forecast(-ctx, n=h, **kw)), s))

    if len(outs) == 1:
        return outs[0][0]

    def _aligned_mean(key):
        vals = [(o.get(key), s) for o, s in outs]
        if any(v is None for v, _ in vals):
            return None
        ref = vals[0][0]
        acc = torch.zeros_like(ref)
        cnt = torch.zeros(h, device=ref.device)
        for v, s in vals:
            if s == 0:
                acc += v
                cnt += 1.0
            else:
                # variant indices s..h-1 map to horizon positions 0..h-s-1
                acc[:, :h - s] += v[:, s:]
                cnt[:h - s] += 1.0
        shape = [1, h] + [1] * (ref.dim() - 2)
        return acc / cnt.reshape(shape)

    res = {"forecast_denorm": _aligned_mean("forecast_denorm")}
    fan = _aligned_mean("quantiles_denorm")
    if fan is not None:
        res["quantiles_denorm"] = fan
        levels = next((o["quantile_levels"] for o, _ in outs
                       if "quantile_levels" in o), None)
        if levels is not None:
            mid = min(range(len(levels)), key=lambda i: abs(levels[i] - 0.5))
            res["forecast_denorm"] = fan.select(-2, mid).unsqueeze(-2) \
                if fan.dim() == 4 else fan[..., mid:mid + 1]
            res["quantile_levels"] = levels
    return res


# ---------------------------------------------------------------------------
# Per-config evaluation
# ---------------------------------------------------------------------------

def apply_quantile_gamma(out: dict, gamma) -> dict:
    """
    Uniform conformal calibration: q'_k = med + gamma_k * (q_k - med).

    gamma [Q] comes from scripts/calibrate_quantiles.py (finetune corpus,
    never GIFT; one vector for all 97 configs). The median is untouched
    (gamma_0.5 = 1), so MASE is unchanged and any delta is CRPS. gamma > 0
    preserves quantile monotonicity. Applied after the TTA average, since
    calibration was done under the same procedure.
    """
    q = out.get("quantiles_denorm")
    if q is None or gamma is None:
        return out
    med = out["forecast_denorm"]                       # [B, h, 1]
    g = gamma.to(q.device, q.dtype)
    if q.dim() == 4:                                   # [B, h, Q, 1]
        q = med.unsqueeze(-2) + g.view(1, 1, -1, 1) * (q - med.unsqueeze(-2))
    else:                                              # [B, h, Q]
        q = med + g.view(1, 1, -1) * (q - med)
    res = dict(out)
    res["quantiles_denorm"] = q
    return res


def _pinball_np(fan: np.ndarray, y: np.ndarray, levels) -> float:
    """Mean pinball loss over steps and levels (without the GluonTS x2
    factor, which does not change an argmin or a ratio)."""
    d = y[:, None] - fan
    q = np.asarray(levels, dtype=np.float64)
    return float(np.mean(np.maximum(q * d, (q - 1.0) * d)))


def _backtest_windows(series, h: int, windows: int, patch: int, n_windows: int,
                      min_bt: int, n_variates: int = 1) -> list:
    """Backtest windows before the first test target, (idx, j, sub_hist, known)
    with j = 1 the most recent. Horizon h_bt = min(h, past - 4 patches); a
    series with h_bt < min_bt has none, a window with a missing target is
    skipped. `n_variates` > 1: the windows of an item come whole, its variates in
    order; one with a missing target is kept as context (its score is NaN, never
    counted) as long as another variate of the window is complete."""
    entries = []
    for idx, y in enumerate(series):
        past = y[:len(y) - windows * h]             # before ANY test target
        avail = len(past) - 4 * patch
        h_bt = min(h, avail)
        if h_bt < min_bt:
            continue
        for j in range(1, min(n_windows, avail // h_bt) + 1):
            lo = len(past) - j * h_bt
            sub_hist, known = past[:lo], past[lo:lo + h_bt]
            if n_variates > 1 or np.isfinite(known).all():
                entries.append((idx, j, sub_hist, known))
    if n_variates > 1:
        complete = {(idx // n_variates, j) for idx, j, _, known in entries
                    if np.isfinite(known).all()}
        entries = [e for e in entries if (e[0] // n_variates, e[1]) in complete]
    return entries


DELTA_RANGE = (1.0 / 48.0, 4.0)     # default trained range of the Delta knob (TimeSSM wide arm)


def freq_delta_w(model, season, k) -> float:
    """Frequency-tied Delta scale (+freq_delta) for a context resampled by k:
    w = 24 / (season / k), a context decimated by k having a cycle k times
    shorter, clamped to the range the model declares (`delta_range`)."""
    lo, hi = getattr(model, "delta_range", DELTA_RANGE)
    return frequency_mod.delta_scale(season / k, lo, hi)


def _backtest_series_k(model, series, h: int, windows: int, max_len: int,
                       stride: int, patch: int, device,
                       batch_size: int, pooled: bool = False,
                       use_delta: bool = False, delta_max_k: int = 0,
                       k_candidates=None, min_bt: int = 16,
                       n_bt_windows: int = 2, freq_season=None,
                       n_variates: int = 1) -> tuple:
    """RateIN: per-config k chosen by causal backtest.

    For each series, drop the last h_bt steps of its past (never the test:
    the replayed window precedes the first eval target), forecast each
    candidate k, and score the pinball. A backtest captures both cycle
    canonicalization and rollout collapse without metadata, which a period
    detector cannot. h_bt is the real h (a 256 cap would hide rollout
    collapse), reduced on short histories; up to N_BT_WINDOWS windows are
    averaged, and k>1 must beat k=1 by at least REL_MARGIN since pinball on
    one or two short windows is noisy.

    k is chosen per config, with scores pooled across series: a per-series
    argmin over many candidates picks lucky draws (winner's curse). Pooling:
    pinball ratio k/k=1 per series, geomean across series (or the pooled
    CRPS weighting), and a k scored on fewer than 2/3 of the base series is
    disqualified (biased subset, typically large k on short series). The
    per-instance guard (decimated history < patch -> k=1) stays as the
    safety net.

    RateIN-Delta (`use_delta`): same candidates and selector, but the knob is
    the model's sampling interval instead of the data's: the context stays at
    its native length, the model is asked for the native horizon with
    w = 1/k (an LTI SSM run at Delta/k on the full series is the SSM run at
    Delta on the series decimated by k), and nothing is re-interpolated.
    `delta_max_k` > 0 uses the knob up to that k and the decimation path
    beyond, since the knob loses outside its trained range.
    """
    REL_MARGIN = 0.05
    N_BT_WINDOWS = int(n_bt_windows)
    # `min_bt` < 16 lets the backtest run on the short horizons (A 6, Q 8,
    # W 8-13, M 12), and `k_candidates` may carry k = 1/m (upsampling), see
    # ratein.upsample.
    candidates = tuple(k_candidates) if k_candidates else ratein_mod.K_CANDIDATES
    entries = [(idx, sub_hist, known) for idx, _, sub_hist, known
               in _backtest_windows(series, h, windows, patch, N_BT_WINDOWS, min_bt,
                                    n_variates)]

    scores = defaultdict(lambda: defaultdict(list))
    for k in candidates:
        buckets = defaultdict(list)
        knob_k = use_delta and (delta_max_k <= 0 or k <= delta_max_k)
        for idx, sub_hist, known in entries:
            hist = (ratein_mod.resample_context(sub_hist, k, max_len)
                    if k != 1 and not knob_k else sub_hist)
            if len(hist) < patch:
                continue
            ctx = _context(hist, max_len, stride, patch,
                           k == 1 and getattr(model, "handles_nan", False), n_variates > 1)
            if ctx is None:
                continue
            # h_bt varies per series (short-history fallback) -> the bucket
            # also carries h_fc so each batch stays homogeneous.
            h_fc_k = len(known) if knob_k else ratein_mod.fc_horizon(len(known), k)
            buckets[(len(ctx), h_fc_k)].append((idx, ctx, known))
        for (_, h_fc), items in buckets.items():
            for i in range(0, len(items), batch_size):
                chunk = items[i:i + batch_size]
                batch = torch.from_numpy(np.stack([c[1] for c in chunk]))
                batch = batch.unsqueeze(-1).to(device)
                kw = ({"w": torch.full((batch.shape[0],), 1.0 / k, device=device)}
                      if knob_k and k != 1 else {})
                if freq_season is not None:
                    # each candidate is judged with the scale it would be served at
                    kw = {"w": torch.full((batch.shape[0],), freq_delta_w(model, freq_season, k),
                                          device=device)}
                with torch.no_grad():
                    out = model.forecast(batch, n=h_fc, **kw)
                q = out.get("quantiles_denorm")
                if q is None:
                    continue
                levels = list(out.get("quantile_levels",
                                      gift.QUANTILE_LEVELS))
                q = q.cpu().numpy()
                if q.ndim == 4:
                    q = q[..., 0]
                for b, (idx, ctx_b, known) in enumerate(chunk):
                    if not _observed(ctx_b):
                        continue                # a blank variate, context only
                    fan_nat = (q[b] if knob_k
                               else ratein_mod.to_native_fan(q[b], len(known), k))
                    sc = _pinball_np(fan_nat, known, levels)
                    if np.isfinite(sc):
                        scores[idx][k].append(sc)
    ratios, n_base = _pool_ratios(scores, pooled)
    K = 1
    if ratios:
        kbest = min(ratios, key=ratios.get)
        if ratios[kbest] < 1.0 - REL_MARGIN:
            K = kbest
    # Selection diagnostic: the pooled ratio table is what the selector saw.
    # Cached per config so ratein_selection_gap.py can split the
    # backtest-vs-oracle residual without re-running anything.
    diag = {"K": K, "margin": REL_MARGIN, "n_base": n_base,
            "pooling": "crps" if pooled else "geomean",
            "knob": "delta" if use_delta else "decimation",
            "delta_max_k": delta_max_k if use_delta else None,
            "min_bt": int(min_bt), "windows": N_BT_WINDOWS,
            "candidates": [ratein_mod.norm_k(k) for k in candidates],
            "ratios": {str(ratein_mod.norm_k(k)): round(r, 5) for k, r in sorted(ratios.items())}}
    return {idx: K for idx in range(len(series))}, diag


def _backtest_bias(model, series, h: int, windows: int, max_len: int,
                   stride: int, patch: int, device, batch_size: int,
                   lambdas, tta_lookbacks=None, tta_flip: bool = False,
                   tta_shifts=None) -> tuple:
    """BiasIN: per-series level bias of the median, estimated on the RateIN
    backtest windows (k=1, same TTA as the test forecast), expressed in units
    of the local context scale; per-config shrink chosen by applying the
    older window's bias to the recent window's forecast (pooled pinball
    ratio, 5% margin, no-op otherwise). Strictly causal: the windows precede
    the first test target. Returns (betas {series_idx: beta}, diag)."""
    entries = _backtest_windows(series, h, windows, patch, n_windows=2, min_bt=16)
    buckets = defaultdict(list)
    for idx, j, sub_hist, known in entries:
        ctx = prepare_context(sub_hist, max_len, stride, patch)
        if ctx is None:
            continue
        buckets[(len(ctx), len(known))].append((idx, j, ctx, sub_hist, known))
    per_series = defaultdict(dict)                  # idx -> j -> record
    levels_seen = None
    for (_, h_bt), items in buckets.items():
        for i in range(0, len(items), batch_size):
            chunk = items[i:i + batch_size]
            batch = torch.from_numpy(np.stack([c[2] for c in chunk]))
            batch = batch.unsqueeze(-1).to(device)
            with torch.no_grad():
                out = tta_forecast(model, batch, h_bt, lookbacks=tta_lookbacks,
                                   flip=tta_flip, shifts=tta_shifts)
            median = out["forecast_denorm"].squeeze(-1).cpu().numpy()
            q = out.get("quantiles_denorm")
            if q is not None:
                q = q.cpu().numpy()
                if q.ndim == 4:
                    q = q[..., 0]
                levels_seen = list(out.get("quantile_levels",
                                           gift.QUANTILE_LEVELS))
            for b, (idx, j, _, sub_hist, known) in enumerate(chunk):
                sc = biasin_mod.level_scale(sub_hist)
                per_series[idx][j] = {
                    "beta": biasin_mod.level_bias(known, median[b], sc),
                    "fan": None if q is None else q[b], "known": known, "scale": sc}
    records, betas, all_windows = [], {}, []
    for idx, wins in per_series.items():
        for w in wins.values():
            all_windows.append({"fan": w["fan"], "known": w["known"]})
        betas[idx] = biasin_mod.series_beta([w["beta"] for w in wins.values()])
        if 1 in wins and 2 in wins:
            records.append({"fan": wins[1]["fan"], "known": wins[1]["known"],
                            "beta_old": wins[2]["beta"], "scale": wins[1]["scale"]})
    levels = levels_seen or gift.QUANTILE_LEVELS
    choice = biasin_mod.choose_shrink(records, levels, lambdas)
    finite = [b for b in betas.values() if np.isfinite(b)]
    diag = {"lambda": choice["lambda"], "ratios": choice["ratios"],
            "n_val": choice["n_val"], "n_series": len(finite),
            "mean_abs_beta": float(np.mean(np.abs(finite))) if finite else 0.0,
            "mean_beta": float(np.mean(finite)) if finite else 0.0,
            "levels": levels}
    return betas, diag, all_windows


def _ttt_adapt_config(model, series, h: int, windows: int, max_len: int, stride: int,
                      patch: int, device, batch_size: int, spec: dict,
                      tta_lookbacks=None, tta_flip: bool = False, tta_shifts=None) -> tuple:
    """JEPA test-time adaptation of one config (module timejepa.evaluation.ttt).

    Gate (causal, default on): adapt a copy on the pasts before the backtest
    windows, forecast those windows with the base model and with the copy,
    keep the adaptation only if the pooled pinball drops by more than the
    margin. Then adapt on the full test lookbacks (no target) and return the
    adapted model. Returns (model_to_use, diag)."""
    diag = {"params": spec["params"], "steps": spec["steps"], "lr": spec["lr"],
            "gate": bool(spec.get("gate", True)), "accepted": True}
    if spec.get("gate", True):
        pasts = []
        for y in series:
            past = y[:len(y) - windows * h]
            h_bt = min(h, len(past) - 4 * patch)
            if h_bt < 16:
                continue
            c = prepare_context(past[:len(past) - h_bt], max_len, stride, patch)
            if c is not None:
                pasts.append(c)
        m_gate, st_gate = ttt_mod.adapt(model, pasts, device, steps=spec["steps"], lr=spec["lr"],
                                        params=spec["params"], batch_size=batch_size,
                                        seed=spec.get("seed", 0))
        _, d0, w0 = _backtest_bias(model, series, h, windows, max_len, stride, patch, device,
                                   batch_size, biasin_mod.DEFAULT_LAMBDAS, tta_lookbacks,
                                   tta_flip, tta_shifts)
        _, _, w1 = _backtest_bias(m_gate, series, h, windows, max_len, stride, patch, device,
                                  batch_size, biasin_mod.DEFAULT_LAMBDAS, tta_lookbacks,
                                  tta_flip, tta_shifts)
        lv = d0["levels"]
        base = sum(biasin_mod.pinball(r["fan"], r["known"], lv) for r in w0 if r["fan"] is not None)
        adapted = sum(biasin_mod.pinball(r["fan"], r["known"], lv) for r in w1 if r["fan"] is not None)
        ratio = float(adapted / max(base, 1e-12)) if w0 else float("nan")
        diag.update({"gate_ratio": ratio, "gate_windows": len(w0),
                     "gate_loss_first": st_gate["loss_first"], "gate_loss_last": st_gate["loss_last"]})
        diag["accepted"] = bool(np.isfinite(ratio) and ratio < 1.0 - float(spec.get("margin", 0.01)))
        del m_gate
        if not diag["accepted"]:
            return model, diag
    contexts = []
    for inst in gift.iter_test_instances(series, h, windows):
        c = prepare_context(inst.context, max_len, stride, patch)
        if c is not None:
            contexts.append(c)
    m_ad, st = ttt_mod.adapt(model, contexts, device, steps=spec["steps"], lr=spec["lr"],
                             params=spec["params"], batch_size=batch_size,
                             seed=spec.get("seed", 0))
    diag.update(st)
    return m_ad, diag


def _pool_ratios(scores: dict, pooled: bool) -> tuple:
    """Per-config ratio table k -> score(k)/score(1) from per-series scores.

    scores[idx][k] = list of window scores of series idx at rate k.
    geomean: equal weight per series. pooled: sum over series, the
    leaderboard's own weighting (CRPS is sum(2 QL) / sum(|y|) over the whole
    config, so high-amplitude series dominate the metric and must dominate
    the selection too). In both cases a k scored on fewer than 2/3 of the
    base series is disqualified.
    """
    base_scored = [i for i in scores
                   if scores[i].get(1) and np.mean(scores[i][1]) > 0]
    ratios = {}
    ks_seen = sorted({k for i in base_scored for k in scores[i]}, key=float)
    for k in ks_seen:
        if k == 1:
            continue
        idx = [i for i in base_scored if scores[i].get(k)]
        if not idx or len(idx) < (2 * len(base_scored)) // 3:
            continue                                # biased subset
        num = np.array([np.mean(scores[i][k]) for i in idx])
        den = np.array([np.mean(scores[i][1]) for i in idx])
        if pooled:
            ratios[k] = float(num.sum() / max(den.sum(), 1e-12))
        else:
            ratios[k] = float(np.exp(np.mean(np.log(np.maximum(num / den, 1e-12)))))
    return ratios, len(base_scored)


@torch.no_grad()
def _energy_series_k(judge, series, h: int, windows: int, max_len: int,
                     stride: int, patch: int, device, batch_size: int,
                     pooled: bool = False) -> tuple:
    """RateIN-energy: the rate at which the series is most predictable for
    the pretrain, no forecast involved.

    For each candidate k the past (before any test target) is decimated, its
    last `n_e` steps (the judge's native target span) play the future and the
    preceding steps the context; the energy is the JEPA readout (online
    encoder both sides): 1 - cos between the predictor's latent for the
    future and the encoder's latent of the actual future. The k minimizing
    the pooled energy ratio vs k=1 wins (argmin, no margin), same 2/3
    coverage rule as the backtest. Sees cycle canonicalization, not rollout
    collapse. Cost: one encoder + predictor pass per (series, k).
    """
    n_e = int(judge.prediction_length)
    P = patch
    entries = []
    for idx, y in enumerate(series):
        past = y[:len(y) - windows * h]
        if len(past) < n_e + P:
            continue
        entries.append((idx, past))
    scores = defaultdict(lambda: defaultdict(list))
    n_tgt = (n_e - P) // stride + 1
    w_one = (torch.ones(1, device=device)
             if getattr(judge.predictor, "w_film", None) is not None else None)
    for k in ratein_mod.K_CANDIDATES:
        buckets = defaultdict(list)
        for idx, past in entries:
            hist = (ratein_mod.decimate(past[-((max_len + n_e) * k):], k)
                    if k > 1 else past[-(max_len + n_e):])
            if len(hist) < n_e + P or not np.isfinite(hist).all():
                continue
            ctx = prepare_context(hist[:-n_e], max_len, stride, P)
            if ctx is None:
                continue
            buckets[len(ctx)].append((idx, ctx, hist[-n_e:]))
        for _, items in buckets.items():
            for i in range(0, len(items), batch_size):
                chunk = items[i:i + batch_size]
                x_ctx = torch.from_numpy(np.stack([c[1] for c in chunk]))
                x_fut = torch.from_numpy(np.stack([c[2] for c in chunk]))
                x_ctx = x_ctx.unsqueeze(-1).to(device)
                x_fut = x_fut.unsqueeze(-1).to(device)
                if judge.robust_scaler is not None:
                    judge.robust_scaler.fit(x_ctx)
                    x_ctx = judge.robust_scaler.transform(x_ctx)
                    x_fut = judge.robust_scaler.transform(x_fut)
                if judge.revin is not None:
                    ctx_norm = judge.revin(x_ctx, mode='norm')
                    fut_norm = (x_fut - judge.revin.mean) / judge.revin.std
                else:
                    ctx_norm, fut_norm = x_ctx, x_fut
                ctx_emb = judge.online_encoder(judge.patching(ctx_norm))
                z_pred = judge.predictor.forward_simple(
                    context_embeddings=ctx_emb,
                    num_targets=judge.num_target_patches,
                    w=(w_one.expand(ctx_emb.shape[0]) if w_one is not None
                       else None))[:, :n_tgt, :]
                full = torch.cat([ctx_norm, fut_norm], dim=1)
                z_true = judge.online_encoder(judge.patching(full))[:, -n_tgt:, :]
                e = 1.0 - torch.nn.functional.cosine_similarity(
                    z_true.flatten(1), z_pred.flatten(1), dim=1)
                for b, (idx, _, _) in enumerate(chunk):
                    val = float(e[b])
                    if np.isfinite(val):
                        scores[idx][k].append(val)
    ratios, n_base = _pool_ratios(scores, pooled)
    K = 1
    if ratios:
        kbest = min(ratios, key=ratios.get)
        if ratios[kbest] < 1.0:
            K = kbest
    diag = {"K": K, "margin": 0.0, "n_base": n_base,
            "pooling": "crps" if pooled else "geomean", "judge_span": n_e,
            "ratios": {str(k): round(r, 5) for k, r in sorted(ratios.items())}}
    return {idx: K for idx in range(len(series))}, diag


# RateIN-mix: per-config weights over k, a softmax over -log(ratio) / T with
# k=1 kept at ratio 1; the default T equals the backtest margin, so a k that
# beats k=1 by that margin gets about e times the weight of k=1.
MIX_TAU = 0.05
RATEIN_W_MAX_K = 4              # +ratein_w: largest k inside the FiLM's trained range
MIX_MIN_WEIGHT = 0.02
MIX_MAX_COMPONENTS = 4


def _mix_weights(ratios: dict, tau: float = MIX_TAU,
                 min_weight: float = MIX_MIN_WEIGHT,
                 max_components: int = MIX_MAX_COMPONENTS) -> dict:
    """Softmax over -log(pooled pinball ratio)/tau, k=1 included at ratio 1.

    `ratios` is the selector's table ({str(k): ratio}); k's the selector
    disqualified (coverage < 2/3) are absent and get no weight. Components
    below `min_weight` are dropped, the largest `max_components` kept, and
    the result renormalized (deterministic, sorted by k).
    """
    cand = {1: 1.0}
    cand.update({ratein_mod.norm_k(float(k)): float(r) for k, r in ratios.items()})
    logits = {k: -math.log(max(r, 1e-6)) / tau for k, r in cand.items()}
    top = max(logits.values())
    w = {k: math.exp(v - top) for k, v in logits.items()}
    z = sum(w.values())
    w = {k: v / z for k, v in w.items() if v / z >= min_weight}
    w = dict(sorted(w.items(), key=lambda kv: -kv[1])[:max_components])
    z = sum(w.values())
    return {k: v / z for k, v in sorted(w.items())}


def _instance_stats(target, median, quantiles, scale) -> dict:
    """The raw sums one instance contributes to `MetricAccumulator`, kept
    per instance so a selector can be scored offline at any choice of k:
    config CRPS = mean over quantiles of sum(ql) / sum(abs)."""
    mask = ~np.isnan(target)
    y, yhat = target[mask], median[mask]
    err = np.abs(y - yhat)
    q = np.asarray(gift.QUANTILE_LEVELS)
    if quantiles is not None:
        qp = quantiles[mask]
        ql = (2.0 * np.abs((qp - y[:, None]) * ((y[:, None] <= qp) - q[None, :]))).sum(axis=0)
    else:
        e = yhat - y
        ql = np.array([2.0 * np.abs(e * ((y <= yhat) - qv)).sum() for qv in q])
    return {"ql": ql.astype(np.float64), "abs_sum": float(np.abs(y).sum()),
            "err_sum": float(err.sum()), "scale": float(scale), "n_obs": int(mask.sum())}


def evaluate_config(model, config: str, gift_root: Path, device,
                    batch_size: int, max_series: int = 0,
                    max_context: int = 0, tta_lookbacks=None,
                    tta_flip: bool = False, tta_shifts=None,
                    quantile_gamma=None,
                    ratein_mode: str = "off", forced_k: int = 0,
                    ratein_w: bool = False,
                    ratein_delta_max_k: int = 0,
                    ratein_pool: bool = False, energy_judge=None,
                    ratein_k_up=None, ratein_min_bt: int = 16,
                    ratein_bt_windows: int = 2,
                    ratein_mix_tau: float = MIX_TAU,
                    ratein_control: str = "",
                    freq_season=None,
                    refine_spec=None, refine_judge=None,
                    bias_mode: str = "off", bias_lambdas=None,
                    spread_mode: str = "off", spread_grid=None,
                    ttt_spec=None, per_instance=None, clip_nonneg: bool = False,
                    data: Optional[gift.ConfigData] = None,
                    multivariate: bool = False) -> dict:
    """One config. `data` replaces the GIFT loading (series, h, m, windows), so a
    held-out dev subset goes through the same procedure; `config` then only names it.

    `multivariate`: the items of a multivariate config are forecast whole by the model's
    `forecast_multivariate` (VariateBatches), every variate of an item at the same rate;
    the instances scored and the metrics are those of the univariate split, only the
    forecasts change. A univariate config runs as without it."""
    data = data or gift.load_config(gift_root, config, max_series, multivariate=multivariate)
    series, h, m, windows = data.series, data.h, data.m, data.windows
    V = data.n_variates if multivariate else 1
    fmodel = model
    if V > 1:
        if (ratein_mode in ("fft", "energy") or bias_mode != "off" or spread_mode != "off"
                or ttt_spec or (refine_spec is not None and refine_spec.active)):
            raise ValueError("+multivariate composes with the RateIN backtest, mix, delta "
                             "and oracle modes and the TTA flags only (one rate per item, "
                             "no per-variate step)")
        fmodel = VariateBatches(model, V)
        batch_size = max(V, batch_size // V * V)    # a chunk never splits an item

    model_acc = gift.MetricAccumulator()
    sn_acc = gift.MetricAccumulator()
    # max_context may exceed model.input_length: the encoder is RoPE
    # (length-agnostic), the predictor only depends on the number of target
    # queries.
    max_len = max_context or (model.input_length
                              if hasattr(model, "input_length") else 1024)
    ttt_diag = None
    if ttt_spec:
        # JEPA test-time adaptation on the lookbacks, before anything else
        # (the backtest layers then see the adapted model).
        model, ttt_diag = _ttt_adapt_config(
            model, series, h, windows, max_len,
            model.patching.stride, model.patching.patch_size, device, batch_size, ttt_spec,
            tta_lookbacks=tta_lookbacks, tta_flip=tta_flip, tta_shifts=tta_shifts)

    # Bucket instances by prepared-context length so each forward pass gets a
    # rectangular batch. Within a config almost everything lands in one bucket
    # (most series are longer than the 1024-step cap).
    buckets = defaultdict(list)
    stride = model.patching.stride
    n_inst = 0
    k_hist = Counter()
    # A model that owns its sampling rate (RateINForecaster) exposes the k of
    # its last forecast; absent, these stay empty and nothing is reported.
    layer_k_hist, layer_log_ks = Counter(), []
    win_counter = Counter()                    # series_idx -> next window index
    # RateIN: per-config k chosen by causal backtest (see the helper),
    # computed once before the loop, batched.
    bt_ks, bt_diag, mix_weights = None, None, None
    # RateIN-Delta: the per-config k of the backtest becomes w = 1/k on the
    # model's rate knob; the context is never decimated, the fan never
    # re-interpolated (guarded in main: the model must declare rate_knob).
    use_delta = ratein_mode == "delta"
    if ratein_mode in ("backtest", "mix", "delta") and not forced_k:
        k_cands = tuple(ratein_mod.K_CANDIDATES) + tuple(
            1.0 / int(m) for m in (ratein_k_up or []))
        bt_ks, bt_diag = _backtest_series_k(fmodel, series, h, windows, max_len,
                                            stride, model.patching.patch_size,
                                            device, batch_size,
                                            pooled=ratein_pool,
                                            use_delta=use_delta,
                                            delta_max_k=ratein_delta_max_k,
                                            k_candidates=k_cands,
                                            min_bt=ratein_min_bt,
                                            n_bt_windows=ratein_bt_windows,
                                            freq_season=freq_season,
                                            n_variates=V)
        if ratein_mode == "mix":
            # The single per-config k is replaced by per-config weights over k.
            mix_weights, bt_ks = _mix_weights(bt_diag["ratios"], tau=ratein_mix_tau), None
    if ratein_mode == "energy" and not forced_k:
        bt_ks, bt_diag = _energy_series_k(energy_judge, series, h, windows,
                                          max_len, stride,
                                          model.patching.patch_size, device,
                                          batch_size, pooled=ratein_pool)
    # RateIN-mix state: per instance, the weight-summed native fan/median of
    # the components that survived the guards (finalized after the loop).
    mix_state, mix_mid = {}, 0
    refine_chunks = []
    # BiasIN: per-series causal level bias + per-config shrink, once.
    bias_betas, bias_diag, bias_shifts = None, None, []
    spread_diag = None
    if bias_mode == "backtest" or spread_mode == "backtest":
        bias_betas, bias_diag, bt_windows = _backtest_bias(
            model, series, h, windows, max_len, stride, model.patching.patch_size,
            device, batch_size, bias_lambdas or biasin_mod.DEFAULT_LAMBDAS,
            tta_lookbacks=tta_lookbacks, tta_flip=tta_flip, tta_shifts=tta_shifts)
        if spread_mode == "backtest":
            # SpreadIN: one scale of the fan around its median per config.
            lv = bias_diag["levels"]
            mid_bt = min(range(len(lv)), key=lambda j: abs(lv[j] - 0.5))
            spread_diag = biasin_mod.choose_spread(
                bt_windows, lv, mid_bt, spread_grid or biasin_mod.DEFAULT_SPREAD_GRID)
    spread_s = spread_diag["s"] if spread_diag is not None else 1.0

    def _bias_shift(inst_series_idx, context, target, med_nat):
        if bias_mode == "oracle":
            sh = biasin_mod.oracle_shift(target, med_nat)
        elif bias_mode == "backtest":
            sh = biasin_mod.test_shift(bias_betas.get(inst_series_idx, float("nan")),
                                       bias_diag["lambda"], context)
        else:
            return 0.0
        bias_shifts.append(sh / max(biasin_mod.level_scale(context), 1e-12))
        return sh

    # Multivariate: variates read as context only (target all NaN), by (series, window).
    unscored = set()
    scores = []                                 # scored instances, accumulated after the loop
    for inst in gift.iter_test_instances(series, h, windows, V):
        if mix_weights is not None:
            comps = []
            for kk, wk in mix_weights.items():
                hist = (ratein_mod.resample_context(inst.context, kk, max_len)
                        if kk != 1 else inst.context)
                if kk != 1 and len(hist) < model.patching.patch_size:
                    continue                    # same guard as the hard path
                ctx = _context(hist, max_len, stride, model.patching.patch_size,
                               kk == 1 and getattr(model, "handles_nan", False), V > 1)
                if ctx is None:
                    continue
                # A blank component (multivariate only) rides along at weight 0.
                comps.append((kk, wk if _observed(ctx) else 0.0, ctx))
            if not comps:
                continue
            scored = inst.scored and any(c[1] > 0 for c in comps)
            scale = gift.seasonal_error(inst.context, m)
            iid = len(mix_state)
            mix_state[iid] = {"target": inst.target, "past": inst.context,
                              "scale": scale, "fan": None, "med": None, "w": 0.0,
                              "sidx": inst.series_idx, "scored": scored,
                              "order": (inst.series_idx, iid)}
            for kk, wk, ctx in comps:
                buckets[(len(ctx), kk)].append(
                    (ctx, inst.target, inst.context, scale, iid, wk, inst.series_idx))
            if scored:
                k_hist[max(comps, key=lambda c: c[1])[0]] += 1
                n_inst += 1
            continue
        # RateIN: k is a causal statistic of the past, one uniform rule across
        # the 97 configs. forced_k is the oracle mode (a diagnostic that looks
        # at the test set).
        widx = win_counter[inst.series_idx]
        win_counter[inst.series_idx] += 1
        if forced_k:
            k = forced_k
        elif bt_ks is not None:
            k = bt_ks.get(inst.series_idx, 1)
        elif ratein_mode == "fft":
            k = ratein_mod.choose_k(ratein_mod.detect_period(inst.context))
        else:
            k = 1
        knob_k = use_delta and (ratein_delta_max_k <= 0 or k <= ratein_delta_max_k)
        if ratein_control and k != 1:
            hist = ratein_mod.control_context(inst.context, k, max_len, ratein_control)
        else:
            hist = (ratein_mod.resample_context(inst.context, k, max_len)
                    if k != 1 and not knob_k else inst.context)
        if k != 1 and not knob_k and len(hist) < model.patching.patch_size:
            # Guard: a short history decimated by a large k goes empty, fall
            # back to k=1.
            k, hist = 1, inst.context
        ctx = _context(hist, max_len, stride, model.patching.patch_size,
                       k == 1 and getattr(model, "handles_nan", False), V > 1)
        if ctx is None:
            continue
        # MASE scale uses the full past, not the capped context: gluonts
        # computes the seasonal error on the entire history of the series.
        scale = gift.seasonal_error(inst.context, m)
        buckets[(len(ctx), k)].append((ctx, inst.target, inst.context, scale, inst.series_idx, widx))
        if not (inst.scored and _observed(ctx)):
            unscored.add((inst.series_idx, widx))
            continue
        k_hist[k] += 1
        n_inst += 1

    for (length, k), items in sorted(buckets.items()):
        # +ratein_w: context decimated by k, fan requested
        # directly at native rate via w = 1/k, no re-interpolation.
        # Extrapolation guard: the FiLM only saw log2(w) within the training
        # factor range ([1,2,4] -> [-2,2]); beyond RATEIN_W_MAX_K, fall back
        # to the standard decimate+reinterp path.
        use_w = (ratein_w and 1 < k <= RATEIN_W_MAX_K) or (
            use_delta and k != 1 and (ratein_delta_max_k <= 0 or k <= ratein_delta_max_k))
        # Decimated grid: h' = ceil(h/k) steps cover the native horizon
        # (fewer rollouts on long-term 10S/5T).
        native = bool(ratein_control) and ratein_mod.control_is_native(ratein_control)
        h_fc = h if (use_w or native) else ratein_mod.fc_horizon(h, k)
        for i in range(0, len(items), batch_size):
            chunk = items[i:i + batch_size]
            batch = torch.from_numpy(np.stack([c[0] for c in chunk]))
            batch = batch.unsqueeze(-1).to(device)          # [B, L, 1]

            w_vec = (torch.full((batch.shape[0],), 1.0 / k, device=device)
                     if use_w else None)
            if freq_season is not None:
                # +freq_delta: the declared frequency sets Delta, RateIN's
                # decimation (if any) still shortens the context and the horizon.
                w_vec = torch.full((batch.shape[0],),
                                   freq_delta_w(model, freq_season, 1 if native else k),
                                   device=device)
            with torch.no_grad():
                out = tta_forecast(fmodel, batch, h_fc,
                                   lookbacks=tta_lookbacks, flip=tta_flip,
                                   shifts=tta_shifts, w=w_vec)
            last_k = getattr(model, "last_k", None)
            if last_k is not None:
                for kk, lkk in zip(last_k.tolist(), model.last_log_k.tolist()):
                    layer_k_hist[round(float(kk), 2)] += 1
                    layer_log_ks.append(float(lkk))
            out = apply_quantile_gamma(out, quantile_gamma)
            if refine_spec is not None and refine_spec.active:
                # Refinement on the model's own grid (decimated context,
                # h' = ceil(h/k) steps) before any re-interpolation; mix
                # components are bucket items too, refined before weighting.
                targets_chunk = None
                if refine_spec.mode == "ceiling":
                    kk = 1 if use_w else k
                    targets_chunk = np.stack([
                        refine_mod.decimated_target(c[1], kk, h_fc) for c in chunk])
                out, rstats = refine_mod.refine_out(
                    model, batch, out, refine_spec, judge=refine_judge,
                    w=w_vec, targets=targets_chunk)
                if rstats is not None:
                    refine_chunks.append(rstats)

            median = out["forecast_denorm"].squeeze(-1).cpu().numpy()  # [B, h']
            quants = out.get("quantiles_denorm")
            if quants is not None:
                quants = quants.cpu().numpy()
                if quants.ndim == 4:                        # [B, h', Q, 1]
                    quants = quants[..., 0]
                # -> [B, h', Q]
            levels = out.get("quantile_levels")
            mid = (min(range(len(levels)), key=lambda j: abs(levels[j] - 0.5))
                   if levels is not None and quants is not None
                   else (quants.shape[-1] // 2 if quants is not None else 0))

            if clip_nonneg:
                # +clip_nonneg: a series whose whole past is >= 0 gets no forecast below 0
                # (median and every quantile, before any re-interpolation, which keeps the sign).
                nonneg = np.array([bool(np.isfinite(c[2]).any() and np.nanmin(c[2]) >= 0)
                                   for c in chunk])
                median[nonneg] = np.maximum(median[nonneg], 0.0)
                if quants is not None:
                    quants[nonneg] = np.maximum(quants[nonneg], 0.0)
            if quants is not None:
                mix_mid = mid
            for b, item in enumerate(chunk):
                _, target, past, scale = item[:4]
                if k != 1 and not use_w and not native:
                    if quants is not None:
                        fan_nat = ratein_mod.to_native_fan(quants[b], h, k)
                        med_nat = fan_nat[:, mid]
                    else:
                        fan_nat = None
                        med_nat = ratein_mod.to_native_fan(
                            median[b][:, None], h, k)[:, 0]
                else:
                    fan_nat = quants[b] if quants is not None else None
                    med_nat = median[b]
                if len(item) == 7:                      # RateIN-mix component
                    st = mix_state[item[4]]
                    wk = item[5]
                    if wk <= 0:
                        continue                        # blank variate, context only
                    if fan_nat is not None:
                        st["fan"] = (wk * fan_nat if st["fan"] is None
                                     else st["fan"] + wk * fan_nat)
                    st["med"] = (wk * med_nat if st["med"] is None
                                 else st["med"] + wk * med_nat)
                    st["w"] += wk
                    continue
                if (item[4], item[5]) in unscored:
                    continue
                if bias_mode != "off":
                    sh = _bias_shift(item[4], past, target, med_nat)
                    fan_nat, med_nat = biasin_mod.shift_fan(fan_nat, med_nat, sh)
                if spread_s != 1.0:
                    fan_nat = biasin_mod.scale_fan(fan_nat, med_nat, spread_s)
                scores.append(((length, k), item[4], item[5],
                               (target, med_nat, fan_nat, scale, past, k)))

    # Accumulated in the order of the univariate split (bucket, series, window), which
    # the multivariate grouping of the rows would otherwise change in the last bits.
    for _, sidx, widx, (target, med_nat, fan_nat, scale, past, k) in (
            sorted(scores, key=lambda r: r[:3]) if V > 1 else scores):
        model_acc.add(target, med_nat, fan_nat, scale)
        if per_instance is not None:
            st = _instance_stats(target, med_nat, fan_nat, scale)
            st.update({"series_idx": int(sidx), "window": int(widx), "k": float(k)})
            per_instance.append(st)
        sn = gift.seasonal_naive_forecast(past, h, m)
        sn_acc.add(target, sn, None, scale)

    # RateIN-mix: quantile averaging (Vincentization) of the surviving
    # components - a convex combination of monotone fans stays monotone and
    # keeps sharpness, unlike a mixture of distributions.
    # In the order of the univariate split (series, then window), as above.
    for st in (sorted(mix_state.values(), key=lambda st: st["order"]) if V > 1
               else mix_state.values()):
        if st["w"] <= 0 or not st["scored"]:
            continue
        fan = None if st["fan"] is None else st["fan"] / st["w"]
        med = fan[:, mix_mid] if fan is not None else st["med"] / st["w"]
        if bias_mode != "off":
            sh = _bias_shift(st["sidx"], st["past"], st["target"], med)
            fan, med = biasin_mod.shift_fan(fan, med, sh)
        if spread_s != 1.0:
            fan = biasin_mod.scale_fan(fan, med, spread_s)
        model_acc.add(st["target"], med, fan, st["scale"])
        sn_acc.add(st["target"], gift.seasonal_naive_forecast(st["past"], h, m),
                   None, st["scale"])

    res = {"config": config, "prediction_length": h, "seasonality": m,
           "windows": windows, "n_series": len(series), "n_instances": n_inst,
           "model": model_acc.result(), "seasonal_naive_local": sn_acc.result()}
    if ratein_mode != "off" or forced_k:
        res["ratein"] = {
            "k_hist": {str(kk): n for kk, n in sorted(k_hist.items())},
            "frac_k_gt1": (sum(n for kk, n in k_hist.items() if kk > 1)
                           / max(1, sum(k_hist.values()))),
        }
        if bt_diag is not None:
            res["ratein"]["energy" if ratein_mode == "energy" else "backtest"] = bt_diag
        if mix_weights is not None:
            res["ratein"]["mix"] = {
                "tau": ratein_mix_tau,
                "weights": {str(k): round(w, 4) for k, w in mix_weights.items()}}
    if layer_log_ks:
        hist = {str(kk): n for kk, n in sorted(layer_k_hist.items())}
        res.setdefault("ratein", {
            "k_hist": hist,
            "frac_k_gt1": sum(n for kk, n in layer_k_hist.items() if kk > 1) / max(1, len(layer_log_ks))})
        res["ratein"]["layer"] = {"k_hist": hist, "log_k_mean": float(np.mean(layer_log_ks)),
                                  "log_k_std": float(np.std(layer_log_ks)),
                                  "model_len": int(getattr(getattr(model, "layer", None), "model_len", 0))}
    if ttt_diag is not None:
        res["ttt"] = {"official": True, **ttt_diag}
    if spread_diag is not None:
        res["spread"] = {"mode": spread_mode, "official": True, **spread_diag}
    if bias_mode != "off":
        res["bias"] = {"mode": bias_mode, "official": bias_mode == "backtest",
                       "mean_abs_shift_sigma": float(np.mean(np.abs(bias_shifts))) if bias_shifts else 0.0,
                       "frac_shifted": float(np.mean([abs(x) > 0 for x in bias_shifts])) if bias_shifts else 0.0}
        if bias_diag is not None:
            res["bias"].update(bias_diag)
    if refine_spec is not None and refine_spec.active:
        res["refine"] = refine_mod.summarize_refine(
            refine_chunks, refine_spec,
            "ckpt" if refine_judge is not None else "self")
    return res


def _refine_step_norm(cfg) -> bool:
    v = str(cfg.get("refine_step", "norm")).lower()
    if v not in ("norm", "raw"):
        raise ValueError(f"unknown +refine_step={v!r} (norm, raw)")
    return v == "norm"


def parse_refine_flags(cfg) -> tuple:
    """+refine flags -> (RefineSpec, judge_kind, cache tag). Absent = inert.
    An unknown value raises rather than landing in the plain cache dir."""
    raw = str(cfg.get("refine", "") or "").lower()
    if raw in ("", "off", "false", "0", "none"):
        return None, "self", ""
    spec = refine_mod.RefineSpec(
        mode=raw,
        target=str(cfg.get("refine_target", "center")).lower(),
        n_max=int(cfg.get("refine_steps", 8)),
        alpha=float(cfg.get("refine_alpha", 0.1)),
        eps=float(cfg.get("refine_eps", 1e-3)),
        noise=float(cfg.get("refine_noise", 0.0)),
        energy=str(cfg.get("refine_energy", "cos")).lower(),
        contextualized=str(cfg.get("refine_contextualized", "")).lower() in ("true", "1", "on"),
        step_norm=_refine_step_norm(cfg),
        seed=int(cfg.get("seed", 0) or 0),
    ).validate()
    judge_kind = str(cfg.get("refine_judge", "self")).lower()
    if judge_kind not in ("self", "ckpt"):
        raise ValueError(f"unknown +refine_judge={judge_kind!r} (self, ckpt)")
    if judge_kind == "ckpt" and not cfg.get("energy_ckpt"):
        raise ValueError("+refine_judge=ckpt needs +energy_ckpt=<pretrain checkpoint>")
    if spec.mode == "ceiling" and judge_kind == "ckpt":
        raise ValueError("+refine=ceiling descends the true pinball: no judge involved")
    tag = f"_refine-{'ceiling' if spec.mode == 'ceiling' else 'E'}{spec.n_max}"
    if spec.target == "fan":
        tag += "-fan"
    if spec.alpha != 0.1:
        tag += f"-a{spec.alpha:g}"
    if spec.eps != 1e-3:
        tag += f"-eps{spec.eps:g}"
    if spec.noise > 0:
        tag += f"-noise{spec.noise:g}"
    if spec.energy != "cos":
        tag += f"-{spec.energy}"
    if spec.contextualized:
        tag += "-ctx"
    if not spec.step_norm:
        tag += "-raw"
    if judge_kind == "ckpt":
        tag += "-judge"
    return spec, judge_kind, tag


def _build_energy_judge(cfg, device):
    """The judge is a pretrain checkpoint loaded on its own config (its
    predictor never saw a forecasting loss). Shared by +ratein=energy and
    +refine_judge=ckpt."""
    from hydra import compose as _compose
    ecfg = (_compose(config_name=str(cfg.energy_config))
            if cfg.get("energy_config") else cfg)
    judge = create_model_from_config(ecfg)
    judge = load_checkpoint(judge, str(cfg.energy_ckpt), device, allow_partial=True,
                            trusted=bool(cfg.get("trusted_checkpoint", False))).eval()
    logger.info(f"energy judge: {cfg.energy_ckpt}")
    return judge


# ---------------------------------------------------------------------------
# Official CSV row
# ---------------------------------------------------------------------------

CSV_HEADER = ("dataset,model,eval_metrics/MSE[mean],eval_metrics/MSE[0.5],"
              "eval_metrics/MAE[0.5],eval_metrics/MASE[0.5],eval_metrics/MAPE[0.5],"
              "eval_metrics/sMAPE[0.5],eval_metrics/MSIS,eval_metrics/RMSE[mean],"
              "eval_metrics/NRMSE[mean],eval_metrics/ND[0.5],"
              "eval_metrics/mean_weighted_sum_quantile_loss,domain,num_variates")


def csv_row(config: str, model_name: str, r: dict) -> str:
    m = r["model"]
    # The point forecast is the median, so MSE[mean] == MSE[0.5] here; models
    # with a distinct mean head fill them differently, ours does not have one.
    return (f"{config},{model_name},{m['MSE']},{m['MSE']},{m['MAE']},"
            f"{m['MASE']},{m['MAPE']},{m['sMAPE']},nan,{m['RMSE']},"
            f"{m['NRMSE']},{m['ND']},{m['CRPS']},,")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

KNOWN_FLAGS = frozenset((
    "checkpoint_path", "energy_ckpt", "energy_config", "gift_batch_size",
    "gift_configs", "gift_data_dir", "gift_max_series", "gift_terms",
    "max_context", "quantile_gamma", "ratein", "ratein_pool", "ratein_w",
    "ratein_delta_max_k", "ratein_k_up", "ratein_min_bt", "ratein_bt_windows", "ratein_mix_tau",
    "ratein_control", "ratein_oracle_ks",
    "freq_delta", "dump_per_k",
    "refine", "refine_alpha", "refine_contextualized", "refine_energy",
    "refine_eps", "refine_judge", "refine_noise", "refine_step", "refine_steps",
    "refine_target", "seed", "trusted_checkpoint", "tta_flip", "tta_lookbacks", "tta_shifts", "clip_nonneg",
    "multivariate",
    "bias", "bias_lambdas", "spread", "spread_grid",
    "ttt", "ttt_steps", "ttt_lr", "ttt_gate", "ttt_margin",
))


def check_model_flags(model, ratein_mode: str, ratein_w: bool, refine_spec,
                      ttt_spec, freq_delta: bool = False, multivariate: bool = False) -> None:
    """Refuse the flag/model pairs that would run in silence: the Delta knob
    on a model without one (the harness would pass w to a FiLM, or to a
    stub that ignores it), the FiLM and the knob together, and the JEPA-only
    inference layers (refinement, test-time training) on a model without an
    online encoder."""
    if ratein_mode != "off" and hasattr(model, "last_k"):
        raise ValueError("this model owns its sampling rate (RateINForecaster): +ratein must "
                         "stay off, two rate operators would compose")
    if ratein_mode == "delta":
        if getattr(model, "rate_knob", None) != "delta":
            raise ValueError("+ratein=delta needs a model whose rate knob is the "
                             "sampling interval (model.rate_knob == 'delta', the "
                             "LTI SSM); this model has "
                             f"{getattr(model, 'rate_knob', None)!r}")
        if ratein_w:
            raise ValueError("+ratein_w (FiLM on w) and +ratein=delta (Delta knob) "
                             "are exclusive")
    if freq_delta:
        if getattr(model, "rate_knob", None) != "delta":
            raise ValueError("+freq_delta needs a model whose rate knob is the sampling "
                             "interval (model.rate_knob == 'delta'); this model has "
                             f"{getattr(model, 'rate_knob', None)!r}")
        if ratein_mode == "delta" or ratein_w:
            raise ValueError("+freq_delta sets Delta from the declared frequency: it is "
                             "exclusive with +ratein=delta and +ratein_w (RateIN by "
                             "decimation composes with it: backtest, mix)")
    if multivariate and not (callable(getattr(model, "forecast_multivariate", None))
                             and getattr(model, "variate_layers", True)):
        raise ValueError("+multivariate needs a model that forecasts the variates of an item "
                         "jointly (forecast_multivariate, a PatchedSSM built with "
                         "variate_layers)")
    jepa_only = ((refine_spec is not None and getattr(refine_spec, "active", False))
                 or ttt_spec is not None)
    if jepa_only and not hasattr(model, "online_encoder"):
        raise ValueError("+refine / +ttt need a JEPA model (online encoder + "
                         "predictor); this model has none")


def _resolve_data_file(path: str) -> Path:
    """A file named by a flag or by a config key: as given if it exists (or is
    absolute), otherwise relative to the repository of the config in use (the
    parent of its config directory), so a release config can name a
    calibration file shipped next to it whatever the working directory."""
    p = Path(path)
    if p.is_absolute() or p.exists():
        return p
    try:
        sources = HydraConfig.get().runtime.config_sources
    except Exception:
        return p
    for src in sources:
        if src.schema == "file" and (Path(src.path).parent / p).exists():
            return Path(src.path).parent / p
    return p


def check_unknown_flags(overrides, known=KNOWN_FLAGS):
    """Every `+key=value` override on the command line must be a flag this
    script reads. A typo, or a flag from a newer script version, would
    otherwise be ignored in silence and the run would land in (or skip on)
    the cache directory of a different configuration."""
    unknown = []
    for ov in overrides:
        if not ov.startswith("+") or ov.startswith("++"):
            continue
        key = ov[1:].split("=", 1)[0].strip()
        if key not in known:
            unknown.append(key)
    if unknown:
        raise ValueError(f"unknown flag(s) {unknown}: not read by this version of "
                         f"evaluate_gift.py (known: {sorted(known)})")


@hydra.main(version_base=None, config_path="../configs/model", config_name="tiny")
def main(cfg: DictConfig):
    check_unknown_flags(HydraConfig.get().overrides.task)
    checkpoint_path = cfg.get("checkpoint_path")
    # External models (RateIN on third-party forecasters): built by
    # model.builder from cfg.model.external, no checkpoint file; the cache is
    # keyed on the Hugging Face id (see external.run_identity).
    external = cfg.model.get("external") if cfg.get("model") else None
    if not checkpoint_path and external is None:
        raise ValueError("pass +checkpoint_path=<...> (or a config with model.external)")
    if checkpoint_path and external is not None:
        raise ValueError("model.external and +checkpoint_path are exclusive")

    gift_root = Path(cfg.get("gift_data_dir", "data/gift_eval"))
    terms = str(cfg.get("gift_terms", "")).split(",") if cfg.get("gift_terms") else []
    only = ([c.strip() for c in str(cfg.gift_configs).split(",")]
            if cfg.get("gift_configs") else [])
    batch_size = int(cfg.get("gift_batch_size", 64))
    max_series = int(cfg.get("gift_max_series", 0))

    # Flags are documented in the module docstring.
    max_context = int(cfg.get("max_context", 0))
    ratein_raw = str(cfg.get("ratein", "")).lower()
    ratein_mode_val = {"true": "fft", "1": "fft", "on": "fft", "fft": "fft",
                       "backtest": "backtest", "bt": "backtest",
                       "mix": "mix", "energy": "energy",
                       "delta": "delta"}.get(ratein_raw, "off")
    if ratein_raw and ratein_raw not in ("off", "false", "0", "oracle") \
            and ratein_mode_val == "off":
        # An unknown mode must not fall back to "off": it would land in the
        # plain cache directory and silently re-read another procedure's
        # numbers.
        raise ValueError(f"unknown +ratein={ratein_raw!r} (fft, backtest, mix, "
                         "energy, delta, oracle)")
    ratein_on = ratein_mode_val != "off"
    ratein_oracle = ratein_raw == "oracle"
    ratein_pool = str(cfg.get("ratein_pool", "")).lower() in ("true", "1", "on")
    ratein_delta_max_k = int(cfg.get("ratein_delta_max_k", 0) or 0)
    if ratein_delta_max_k and ratein_mode_val != "delta":
        raise ValueError("+ratein_delta_max_k needs +ratein=delta")
    if ratein_pool and ratein_mode_val not in ("backtest", "mix", "energy", "delta"):
        raise ValueError("+ratein_pool needs +ratein=backtest/mix/energy/delta")
    # Separator: "x" or "-" as well as ",": an unquoted `+ratein_k_up=2,3,4` is
    # a sweep for Hydra. Write +ratein_k_up=2x3x4 (or quote: '+ratein_k_up="2,3,4"').
    ratein_k_up = ([int(x) for x in re.split(r"[,x\-]", str(cfg.ratein_k_up)) if x]
                   if cfg.get("ratein_k_up") else [])
    ratein_min_bt = int(cfg.get("ratein_min_bt", 16) or 16)
    ratein_bt_windows = int(cfg.get("ratein_bt_windows", 2) or 2)
    ratein_mix_tau = float(cfg.get("ratein_mix_tau", MIX_TAU) or MIX_TAU)
    if ratein_mix_tau != MIX_TAU and ratein_mode_val != "mix":
        raise ValueError("+ratein_mix_tau needs +ratein=mix")
    ratein_control = str(cfg.get("ratein_control", "") or "").lower()
    if ratein_control and (not ratein_oracle or ratein_control not in ratein_mod.CONTROLS):
        raise ValueError(f"+ratein_control needs +ratein=oracle and one of {ratein_mod.CONTROLS}")
    ratein_oracle_ks = ([int(x) for x in re.split(r"[,x\-]", str(cfg.ratein_oracle_ks)) if x]
                        if cfg.get("ratein_oracle_ks") else list(ratein_mod.K_CANDIDATES))
    if not ratein_oracle and cfg.get("ratein_oracle_ks"):
        raise ValueError("+ratein_oracle_ks needs +ratein=oracle")
    if 1 not in ratein_oracle_ks:
        raise ValueError("+ratein_oracle_ks must include 1 (the reference of the gain)")
    if any(m < 2 for m in ratein_k_up):
        raise ValueError("+ratein_k_up factors must be >= 2")
    if ratein_k_up and not (ratein_mode_val in ("backtest", "mix", "delta") or ratein_raw == "oracle"):
        raise ValueError("+ratein_k_up needs +ratein=backtest/mix/delta (or the oracle sweep)")
    if (ratein_min_bt != 16 or ratein_bt_windows != 2) \
            and ratein_mode_val not in ("backtest", "mix", "delta"):
        raise ValueError("+ratein_min_bt / +ratein_bt_windows need +ratein=backtest/mix/delta")
    if ratein_mode_val == "energy" and not cfg.get("energy_ckpt"):
        raise ValueError("+ratein=energy needs +energy_ckpt=<pretrain checkpoint>")
    refine_spec, refine_judge_kind, refine_tag = parse_refine_flags(cfg)
    bias_mode = str(cfg.get("bias", "off")).lower()
    if bias_mode not in ("off", "backtest", "oracle"):
        raise ValueError(f"unknown +bias={bias_mode!r} (backtest, oracle)")
    bias_lambdas = ([float(x) for x in str(cfg.bias_lambdas).split(",")]
                    if cfg.get("bias_lambdas") else None)
    if bias_mode == "oracle":
        logger.warning("BIAS-ORACLE: shifts the center by the target's median residual - "
                       "a diagnostic bound on the level drift, never official")
    spread_mode = str(cfg.get("spread", "off")).lower()
    if spread_mode not in ("off", "backtest"):
        raise ValueError(f"unknown +spread={spread_mode!r} (backtest)")
    spread_grid = ([float(x) for x in str(cfg.spread_grid).split(",")]
                   if cfg.get("spread_grid") else None)
    ttt_spec = None
    ttt_params = str(cfg.get("ttt", "off")).lower()
    if ttt_params not in ("off", "norm", "all"):
        raise ValueError(f"unknown +ttt={ttt_params!r} (norm, all)")
    if ttt_params != "off":
        ttt_spec = {"params": ttt_params, "steps": int(cfg.get("ttt_steps", 16)),
                    "lr": float(cfg.get("ttt_lr", 1e-3 if ttt_params == "norm" else 1e-5)),
                    "gate": str(cfg.get("ttt_gate", "true")).lower() in ("true", "1", "on"),
                    "margin": float(cfg.get("ttt_margin", 0.01)), "seed": int(cfg.get("seed", 0) or 0)}
    if refine_spec is not None and refine_spec.mode == "ceiling":
        logger.warning("REFINE-CEILING: descends the TRUE target - a diagnostic "
                       "bound on what refinement can give, never an official number")
    # +ratein_w: fan at native rate via w=1/k on decimated buckets (k <= 4).
    # Requires a cross_resolution model and an active ratein mode (without
    # decimation, w=1 everywhere is a no-op).
    ratein_w = str(cfg.get("ratein_w", "")).lower() in ("true", "1", "on")
    if ratein_w and not (ratein_on or ratein_oracle):
        raise ValueError("+ratein_w requires +ratein=backtest/fft/oracle "
                         "(without decimation, w would be 1 everywhere)")
    tta_lookbacks = ([int(x) for x in str(cfg.tta_lookbacks).split(",")]
                     if cfg.get("tta_lookbacks") else None)
    tta_flip = bool(cfg.get("tta_flip", False))
    tta_shifts = ([int(x) for x in str(cfg.tta_shifts).split(",")]
                  if cfg.get("tta_shifts") else None)
    quantile_gamma, gamma_tag = None, ""
    if cfg.get("quantile_gamma"):
        gpath = _resolve_data_file(str(cfg.quantile_gamma))
        gdata = json.loads(gpath.read_text())
        quantile_gamma = torch.tensor(gdata["gamma"], dtype=torch.float32)
        gamma_tag = "_gamma-" + gpath.stem
        logger.info(f"quantile_gamma: {gdata['gamma']} ({gpath})")

    configs = [c for c in gift.GIFT_CONFIGS
               if (not only or c in only)
               and (not terms or c.split("/")[2] in terms)]
    logger.info(f"{len(configs)} configs to evaluate")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model_from_config(cfg)
    if external is None:
        model = load_checkpoint(model, checkpoint_path, device,
                                trusted=bool(cfg.get("trusted_checkpoint", False)))
        run_stem = Path(checkpoint_path).stem
        ckpt_stat = Path(checkpoint_path).stat()
        fingerprint = f"{ckpt_stat.st_mtime_ns}:{ckpt_stat.st_size}"
        run_label = str(checkpoint_path)
    else:
        run_stem, fingerprint = external_mod.run_identity(
            str(external.hf_id), external.get("revision"))
        run_label = fingerprint
        logger.info(f"external model {model.name} ({fingerprint}), context cap "
                    f"{model.input_length}")

    # Each inference variant gets its own directory: the per_config JSONs act
    # as resume markers, and mixing two procedures in one cache would re-read
    # one procedure's numbers as if they measured the other.
    tag = ""
    if max_context:
        tag += f"_ctx{max_context}"
    if tta_lookbacks:
        tag += "_lb" + "-".join(str(x) for x in tta_lookbacks)
    if tta_flip:
        tag += "_flip"
    clip_nonneg = bool(cfg.get("clip_nonneg", False))
    if clip_nonneg:
        tag += "_clip0"
    if ratein_w and getattr(model.predictor, "w_film", None) is None:
        raise ValueError("+ratein_w requires a cross_resolution model "
                         "(no w FiLM in the predictor)")
    # +freq_delta: w = 24 / season (data/frequency.py, FlowState's rule).
    freq_delta = bool(cfg.get("freq_delta", False))
    #   +multivariate=true      the items of the multivariate configs forecast whole
    #                           (forecast_multivariate), same instances and metrics. Tag _mv.
    multivariate = bool(cfg.get("multivariate", False))
    check_model_flags(model, ratein_mode_val, ratein_w, refine_spec, ttt_spec, freq_delta,
                      multivariate)
    if getattr(model, "expects_frequency", False) and not freq_delta:
        logger.warning("this model was trained with Delta tied to the frequency "
                       "(model.ssm.delta_from_frequency) and is evaluated WITHOUT "
                       "+freq_delta=true: every config runs at Delta scale 1")
    if ratein_mode_val == "fft":
        tag += "_ratein"
    elif ratein_mode_val == "backtest":
        tag += "_ratein-bt"
    elif ratein_mode_val == "mix":
        tag += "_ratein-mix"
    elif ratein_mode_val == "energy":
        tag += "_ratein-energy"
    elif ratein_mode_val == "delta":
        tag += "_ratein-delta" + (f"-k{ratein_delta_max_k}" if ratein_delta_max_k else "")
    elif ratein_oracle:
        tag += "_ratein-oracle"
        if ratein_control:
            tag += f"-ctl{ratein_control}"
        if cfg.get("ratein_oracle_ks"):
            tag += "-ks" + "x".join(str(k) for k in ratein_oracle_ks)
    if ratein_pool:
        tag += "-pool"
    if ratein_k_up:
        tag += "-up" + "".join(str(m) for m in ratein_k_up)
    if ratein_min_bt != 16:
        tag += f"-bt{ratein_min_bt}"
    if ratein_bt_windows != 2:
        tag += f"-w{ratein_bt_windows}"
    if ratein_mix_tau != MIX_TAU:
        tag += f"-tau{ratein_mix_tau:g}"
    energy_judge = None
    if ratein_mode_val == "energy" or refine_judge_kind == "ckpt":
        energy_judge = _build_energy_judge(cfg, device)
    refine_judge = energy_judge if refine_judge_kind == "ckpt" else None
    if refine_judge is not None and (
            refine_judge.patching.patch_size != model.patching.patch_size
            or refine_judge.patching.stride != model.patching.stride):
        raise ValueError("+refine_judge=ckpt: the judge's patch/stride differ from "
                         "the evaluated model's - the fan grid would not align")
    if ratein_w:
        tag += "-w"
    if freq_delta:
        tag += "_fdelta"
    if multivariate:
        tag += "_mv"
    # +dump_per_k=true (oracle mode only): per-instance sums at every k, to
    # score per-series selectors offline. Tag _perk: never the cached oracle dir.
    dump_per_k = bool(cfg.get("dump_per_k", False))
    if dump_per_k:
        if not ratein_oracle:
            raise ValueError("+dump_per_k needs +ratein=oracle")
        tag += "_perk"
    tag += refine_tag
    if bias_mode == "backtest":
        tag += "_bias-bt" + ("" if bias_lambdas is None else
                             "-l" + "-".join(f"{x:g}" for x in bias_lambdas))
    elif bias_mode == "oracle":
        tag += "_bias-oracle"
    if spread_mode == "backtest":
        tag += "_spread-bt" + ("" if spread_grid is None else
                               "-g" + "-".join(f"{x:g}" for x in spread_grid))
    if ttt_spec is not None:
        tag += (f"_ttt-{ttt_spec['params']}{ttt_spec['steps']}-lr{ttt_spec['lr']:g}"
                + ("" if ttt_spec["gate"] else "-nogate"))
    if tta_shifts:
        tag += "_sh" + "-".join(str(x) for x in tta_shifts)
    tag += gamma_tag
    out_dir = (Path("evaluation") / cfg.model.name / run_stem / f"gift{tag}")
    per_config = out_dir / "per_config"
    per_config.mkdir(parents=True, exist_ok=True)

    # Resume trap: the directory is keyed on the checkpoint name, and
    # `last.ckpt` gets overwritten during a run, so a re-eval of `last` could
    # re-read the old checkpoint's JSONs as if they measured the new one. The
    # fingerprint (mtime+size) catches it. Refuse rather than clean: nothing
    # is ever deleted here.
    fp_file = out_dir / "checkpoint_fingerprint.txt"
    if fp_file.exists() and fp_file.read_text().strip() != fingerprint:
        raise RuntimeError(
            f"{out_dir} holds results from a DIFFERENT version of "
            f"{run_stem} (fingerprint mismatch - the file was "
            f"overwritten since, typically a last.ckpt from a running job). "
            f"Resuming would re-read the old JSONs as if they measured the new "
            f"checkpoint. Move or rename this directory, then relaunch."
        )
    fp_file.write_text(fingerprint)

    results = {}
    for i, config in enumerate(configs, 1):
        marker = per_config / (config.replace("/", "__") + ".json")
        if marker.exists():
            results[config] = json.loads(marker.read_text())
            logger.info(f"[{i}/{len(configs)}] {config}: already done, skipped")
            continue
        t0 = time.time()
        freq_season = frequency_mod.gift_season(config) if freq_delta else None
        try:
            if ratein_oracle:
                # Per-config k sweep: the upper bound on the gain reachable
                # by rate canonicalization.
                per_k, best = {}, None
                dump_rows = [] if dump_per_k else None
                # With +ratein_k_up the sweep also scores the upsampling rates
                # (and +dump_per_k records them); the tag carries -up<m...>.
                for kk in tuple(ratein_oracle_ks) + tuple(1.0 / int(m) for m in (ratein_k_up or [])):
                    r_k = evaluate_config(model, config, gift_root, device,
                                          batch_size, max_series,
                                          max_context=max_context,
                                          tta_lookbacks=tta_lookbacks,
                                          tta_flip=tta_flip,
                                          tta_shifts=tta_shifts,
                                          quantile_gamma=quantile_gamma,
                                          forced_k=kk, ratein_w=ratein_w,
                                          ratein_control=ratein_control,
                                          freq_season=freq_season,
                                          refine_spec=refine_spec,
                                          refine_judge=refine_judge,
                                          bias_mode=bias_mode,
                                          bias_lambdas=bias_lambdas,
                                          spread_mode=spread_mode,
                                          spread_grid=spread_grid,
                                          ttt_spec=ttt_spec,
                                          per_instance=dump_rows,
                                          clip_nonneg=clip_nonneg,
                                          multivariate=multivariate)
                    per_k[str(kk)] = r_k["model"]["CRPS"]
                    if best is None or r_k["model"]["CRPS"] < best["model"]["CRPS"]:
                        best, best_k = r_k, kk
                res = best
                if dump_rows:
                    np.savez_compressed(
                        per_config / (config.replace("/", "__") + "__per_instance.npz"),
                        series_idx=np.array([r["series_idx"] for r in dump_rows], dtype=np.int32),
                        window=np.array([r["window"] for r in dump_rows], dtype=np.int32),
                        k=np.array([r["k"] for r in dump_rows], dtype=np.float64),
                        ql=np.stack([r["ql"] for r in dump_rows]),
                        abs_sum=np.array([r["abs_sum"] for r in dump_rows]),
                        err_sum=np.array([r["err_sum"] for r in dump_rows]),
                        scale=np.array([r["scale"] for r in dump_rows]),
                        n_obs=np.array([r["n_obs"] for r in dump_rows], dtype=np.int32),
                        quantile_levels=np.asarray(gift.QUANTILE_LEVELS))
                res["oracle"] = {"per_k_crps": per_k, "best_k": best_k,
                                 "gain_vs_k1": 1.0 - per_k[str(best_k)]
                                 / per_k["1"] if per_k["1"] > 0 else 0.0}
            else:
                res = evaluate_config(model, config, gift_root, device,
                                      batch_size, max_series,
                                      max_context=max_context,
                                      tta_lookbacks=tta_lookbacks,
                                      tta_flip=tta_flip,
                                      tta_shifts=tta_shifts,
                                      quantile_gamma=quantile_gamma,
                                      ratein_mode=ratein_mode_val,
                                      ratein_w=ratein_w,
                                      ratein_delta_max_k=ratein_delta_max_k,
                                      ratein_pool=ratein_pool,
                                      energy_judge=energy_judge,
                                      ratein_k_up=ratein_k_up,
                                      ratein_min_bt=ratein_min_bt,
                                      ratein_bt_windows=ratein_bt_windows,
                                      ratein_mix_tau=ratein_mix_tau,
                                      freq_season=freq_season,
                                      refine_spec=refine_spec,
                                      refine_judge=refine_judge,
                                      bias_mode=bias_mode,
                                      bias_lambdas=bias_lambdas,
                                      spread_mode=spread_mode,
                                      spread_grid=spread_grid,
                                      ttt_spec=ttt_spec,
                                      clip_nonneg=clip_nonneg,
                                      multivariate=multivariate)
        except FileNotFoundError as exc:
            logger.error(str(exc))
            return
        except Exception as exc:  # one broken config must not kill 96 others
            logger.error(f"[{i}/{len(configs)}] {config} FAILED: "
                         f"{type(exc).__name__}: {exc}")
            continue
        marker.write_text(json.dumps(res, indent=1))
        results[config] = res
        mm = res["model"]
        extra = ""
        if "ratein" in res and not ratein_oracle:
            extra = f" k>1: {res['ratein']['frac_k_gt1']:.0%}"
            if "mix" in res["ratein"]:
                extra += " mix " + " ".join(
                    f"k{k}:{w:.2f}" for k, w in res["ratein"]["mix"]["weights"].items())
        if "oracle" in res:
            extra = (f" best_k={res['oracle']['best_k']} "
                     f"(gain {res['oracle']['gain_vs_k1']:+.1%} vs k=1)")
        if "bias" in res:
            bs = res["bias"]
            extra += (f" {'ORACLE ' if bs['mode'] == 'oracle' else ''}bias: "
                      + (f"lambda {bs['lambda']:g}, n_val {bs['n_val']}, " if 'lambda' in bs else "")
                      + f"|shift| {bs['mean_abs_shift_sigma']:.3f}s, shifted {bs['frac_shifted']:.0%}")
        if "ttt" in res:
            tt = res["ttt"]
            extra += (f" ttt: {'ON' if tt['accepted'] else 'off'}"
                      + (f" gate {tt['gate_ratio']:.3f}" if 'gate_ratio' in tt else "")
                      + (f" loss {tt['loss_first']:.3f}->{tt['loss_last']:.3f}" if tt['accepted'] and tt.get('steps') else ""))
        if "spread" in res:
            extra += f" spread: s {res['spread']['s']:g} ({res['spread']['n_windows']} win)"
        if "refine" in res:
            rf = res["refine"]
            extra += (f" {'CEILING ' if rf['mode'] == 'ceiling' else ''}refine: "
                      f"{rf['mean_steps']:.1f} steps, early {rf['frac_stopped_early']:.0%}, "
                      f"dE {rf['mean_dE']:.4f}, |d| {rf['mean_abs_delta']:.3f}")
        logger.info(
            f"[{i}/{len(configs)}] {config}: MASE {mm['MASE']:.3f} "
            f"CRPS {mm['CRPS']:.3f} ({res['n_instances']} inst, "
            f"{time.time() - t0:.0f}s){extra}")

    # ---- official-format CSV + leaderboard aggregates ----
    rows = [CSV_HEADER] + [csv_row(c, cfg.model.name, results[c])
                           for c in gift.GIFT_CONFIGS if c in results]
    (out_dir / "all_results.csv").write_text("\n".join(rows) + "\n")

    model_metrics = {c: results[c]["model"] for c in results}
    local_sn = {c: results[c]["seasonal_naive_local"] for c in results}
    summary = {
        "checkpoint": run_label,
        "n_configs": len(results),
        "vs_official_seasonal_naive":
            gift.aggregate(model_metrics, gift.official_seasonal_naive()),
        "vs_local_seasonal_naive":
            gift.aggregate(model_metrics, local_sn),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    logger.info(f"\n{'=' * 60}\nLEADERBOARD AGGREGATES ({len(results)} configs)")
    for key in ("vs_official_seasonal_naive", "vs_local_seasonal_naive"):
        a = summary[key]
        logger.info(f"  {key}: MASE ratio {a['geomean_MASE_ratio']:.4f} | "
                    f"CRPS ratio {a['geomean_CRPS_ratio']:.4f}")
    # Mean empirical coverage (nominal q10=0.10, q90=0.90 => 80% interval).
    covs = [r["model"].get("coverage") for r in results.values()
            if r["model"].get("coverage")]
    if covs:
        c10 = float(np.mean([c["0.1"] for c in covs]))
        c90 = float(np.mean([c["0.9"] for c in covs]))
        logger.info(f"  coverage (mean over {len(covs)} configs): q10 {c10:.3f} (nominal 0.100) | "
                    f"q90 {c90:.3f} (nominal 0.900) | 80% interval -> {c90 - c10:.3f}")
    if ratein_on:
        fr = [r["ratein"]["frac_k_gt1"] for r in results.values()
              if "ratein" in r]
        n_active = sum(1 for f in fr if f > 0.5)
        logger.info(f"  RateIN: {n_active}/{len(fr)} configs with "
                    f"mostly k>1 | share of k>1 instances (mean): "
                    f"{float(np.mean(fr)):.1%}")
    bss = [r["bias"] for r in results.values() if "bias" in r]
    if bss:
        mode = bss[0]["mode"]
        line = (f"  BIAS[{mode}]{' (diagnostic, never official)' if mode == 'oracle' else ''}: "
                f"|shift| {np.mean([b['mean_abs_shift_sigma'] for b in bss]):.3f} sigma | "
                f"shifted {np.mean([b['frac_shifted'] for b in bss]):.0%}")
        if mode == "backtest":
            lams = [b.get("lambda", 0.0) for b in bss]
            line += (f" | configs active {sum(1 for l in lams if l > 0)}/{len(lams)} | "
                     f"lambda hist " + " ".join(f"{k:g}:{v}" for k, v in sorted(Counter(lams).items()))
                     + f" | mean |beta| {np.mean([b.get('mean_abs_beta', 0) for b in bss]):.3f}")
        logger.info(line)
    tts = [r["ttt"] for r in results.values() if "ttt" in r]
    if tts:
        acc = [t for t in tts if t["accepted"]]
        gr = [t["gate_ratio"] for t in tts if np.isfinite(t.get("gate_ratio", float("nan")))]
        logger.info(f"  TTT[{tts[0]['params']}{tts[0]['steps']}]: accepted {len(acc)}/{len(tts)} configs"
                    + (f" | gate ratio mean {np.mean(gr):.3f}" if gr else ""))
    sps = [r["spread"] for r in results.values() if "spread" in r]
    if sps:
        ss = [p["s"] for p in sps]
        logger.info(f"  SPREAD[backtest]: configs rescaled {sum(1 for x in ss if x != 1.0)}/{len(ss)} | "
                    f"s hist " + " ".join(f"{k:g}:{v}" for k, v in sorted(Counter(ss).items())))
    rfs = [r["refine"] for r in results.values() if "refine" in r]
    if rfs:
        mode = rfs[0]["mode"]
        logger.info(
            f"  REFINE[{mode}]{' (diagnostic, never official)' if mode == 'ceiling' else ''}: "
            f"steps {np.mean([r['mean_steps'] for r in rfs]):.2f} | early "
            f"{np.mean([r['frac_stopped_early'] for r in rfs]):.0%} | dE "
            f"{np.mean([r['mean_dE'] for r in rfs]):.4f} | |d| "
            f"{np.mean([r['mean_abs_delta'] for r in rfs]):.3f} | judge cover "
            f"{np.mean([r['judge_cover'] or 0 for r in rfs]):.2f}")
    if ratein_oracle:
        # How many configs gain > 5% even with the best k chosen by cheating.
        gains = {c: r["oracle"]["gain_vs_k1"] for c, r in results.items()
                 if "oracle" in r}
        big = sorted(((g, c) for c, g in gains.items() if g > 0.05),
                     reverse=True)
        logger.info(f"  ORACLE-k (diagnostic, never official): "
                    f"{len(big)}/{len(gains)} configs gain > 5% vs k=1")
        for g, c in big[:8]:
            logger.info(f"    {c}: {g:+.1%} (best_k="
                        f"{results[c]['oracle']['best_k']})")
        if not big:
            logger.info("    none: no config gains more than 5% with its best k")
    logger.info(f"Results: {out_dir}")


if __name__ == "__main__":
    main()
