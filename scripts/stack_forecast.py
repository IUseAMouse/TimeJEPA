"""
The published inference stack as forecasts: sign-flip averaging, the rate tied to the
declared frequency (+freq_delta) and the RateIN mixture, for any list of histories.

evaluate_gift.evaluate_config scores a GIFT-Eval config and keeps no forecast. A benchmark
with its own windows and metrics (fev-bench) needs the forecasts themselves:

    weights, diag = mixture_weights(model, pasts, h, season, device)     # once per task
    fans = forecast(model, contexts, h, season, weights, device)         # [n, h, Q] per window

`pasts` are histories that end before every test target of the task (the first window's
contexts): the weights never see a value the task scores. Both functions call the helpers
of evaluate_gift, in the order of its RateIN-mix path, so a model scored through them gets
the metrics evaluate_config gives (tests/test_stack_forecast.py).
"""

from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

import evaluate_gift as EG
from timejepa.evaluation import ratein as ratein_mod

# The published stack: +ratein=mix +ratein_pool=true +ratein_k_up=2x3x4 +ratein_min_bt=4
# +ratein_bt_windows=4 +tta_flip=true +freq_delta=true.
K_UP = (2, 3, 4)
MIN_BT, BT_WINDOWS = 4, 4
NATIVE = {1: 1.0}


def _max_len(model) -> int:
    return model.input_length if hasattr(model, "input_length") else 1024


def mixture_weights(model, pasts: Sequence[np.ndarray], h: int, season: Optional[float],
                    device, batch_size: int = 64,
                    max_series: int = 0) -> Tuple[Dict[float, float], dict]:
    """RateIN weights of a task, pooled over its series like the metric, and the selector's
    diagnostic. `pasts` must end before every target the task scores. `max_series` > 0
    fits the weights on that many series, evenly spaced in the list, instead of all of them
    (the weights are one pooled ratio per rate: a few thousand series pin them down)."""
    pasts = list(pasts)
    if max_series and len(pasts) > max_series:
        pasts = [pasts[i] for i in np.linspace(0, len(pasts) - 1, max_series).round().astype(int)]
    candidates = tuple(ratein_mod.K_CANDIDATES) + tuple(1.0 / m for m in K_UP)
    _, diag = EG._backtest_series_k(
        model, pasts, h, 0, _max_len(model), model.patching.stride,
        model.patching.patch_size, device, batch_size, pooled=True, k_candidates=candidates,
        min_bt=MIN_BT, n_bt_windows=BT_WINDOWS, freq_season=season)
    return EG._mix_weights(diag["ratios"]), diag


def forecast(model, contexts: Sequence[np.ndarray], h: int, season: Optional[float],
             weights: Optional[Dict[float, float]], device, batch_size: int = 64,
             flip: bool = True) -> List[Optional[np.ndarray]]:
    """Quantile fans [h, Q] on the native grid, one per context; None for a context the
    stack cannot read (nothing observed). `weights` None or {1: 1.0}: no RateIN."""
    weights = weights or NATIVE
    max_len, stride = _max_len(model), model.patching.stride
    patch = model.patching.patch_size
    keeps_nan = getattr(model, "handles_nan", False)
    state = [{"fan": None, "w": 0.0} for _ in contexts]
    buckets = defaultdict(list)
    for i, past in enumerate(contexts):
        past = np.asarray(past, dtype=np.float32)
        for k, wk in weights.items():
            hist = ratein_mod.resample_context(past, k, max_len) if k != 1 else past
            if k != 1 and len(hist) < patch:
                continue                         # the guard of the harness: too short at this rate
            ctx = EG._context(hist, max_len, stride, patch, k == 1 and keeps_nan, False)
            if ctx is None or not EG._observed(ctx):
                continue
            buckets[(len(ctx), k)].append((i, wk, ctx))
    for (_, k), items in sorted(buckets.items()):
        h_fc = ratein_mod.fc_horizon(h, k)
        for j in range(0, len(items), batch_size):
            chunk = items[j:j + batch_size]
            batch = torch.from_numpy(np.stack([c[2] for c in chunk])).unsqueeze(-1).to(device)
            w_vec = None
            if season is not None:
                w_vec = torch.full((batch.shape[0],), EG.freq_delta_w(model, season, k),
                                   device=device)
            with torch.no_grad():
                out = EG.tta_forecast(model, batch, h_fc, flip=flip, w=w_vec)
            quants = out["quantiles_denorm"].cpu().numpy()
            if quants.ndim == 4:
                quants = quants[..., 0]
            for b, (i, wk, _) in enumerate(chunk):
                fan = ratein_mod.to_native_fan(quants[b], h, k) if k != 1 else quants[b]
                st = state[i]
                st["fan"] = wk * fan if st["fan"] is None else st["fan"] + wk * fan
                st["w"] += wk
    return [None if st["w"] <= 0 else st["fan"] / st["w"] for st in state]
