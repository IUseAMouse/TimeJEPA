"""GIFT-Eval of a model that reads items, under the rules of the fev runner.

Each config is given to `evaluate_fev.predict_task_items` as a task: one row per item, its
variates as target columns, one window per window of the official split. The rate is tied to
the season of the config (frequency.gift_season), and the forecasts are scored as
evaluate_gift.py scores them: the same instances, the same sums, the same result files.

    python scripts/evaluate_gift_items.py --model <export> --gift <GIFT-Eval root> --out <folder> \
        [--support floor,round,start,steps,shut,rest,counter] [--frame level] [--mixture] [--raw] \
        [--configs a/H/short,...]

Writes per_config.json (a config in it is not read again), all_results.csv (the rows of the
leaderboard) and summary.json (the two aggregates against Seasonal Naive).
"""

import argparse
import json
import logging
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import evaluate_fev as EF
from evaluate_gift import CSV_HEADER, csv_row
from timejepa.data import frequency
from timejepa.evaluation import gift

logger = logging.getLogger("gift_items")


class Rows(list):
    def with_format(self, _):
        return self


class Window:
    known_dynamic_columns = past_dynamic_columns = ()

    def __init__(self, items, width: int):
        self.items, self.target_columns = items, [str(c) for c in range(width)]

    def get_input_data(self):
        past = Rows({c: one.context for c, one in zip(self.target_columns, item)} for item in self.items)
        return past, Rows({} for _ in past)


class Task:
    """A GIFT-Eval config as the fev runner reads a task: the instances of the official split,
    grouped by window (the oldest first) and by item."""
    timestamp_column, quantile_levels = None, list(gift.QUANTILE_LEVELS)

    def __init__(self, config: str, data: gift.ConfigData):
        self.freq, self.horizon = config.split("/")[1], data.h
        self.seasonality = frequency.gift_season(config) or 0
        left = defaultdict(dict)                    # windows left to the end of the series -> item -> its instances
        for one in gift.iter_test_instances(data.series, data.h, data.windows, data.n_variates):
            k = (len(data.series[one.series_idx]) - len(one.context)) // data.h
            left[k].setdefault(one.series_idx // data.n_variates, []).append(one)
        self.windows = [Window(list(left[k].values()), data.n_variates) for k in sorted(left, reverse=True)]

    def load_full_dataset(self):
        pass

    def iter_windows(self):
        return self.windows


def evaluate_config(model, config: str, data: gift.ConfigData, device, batch_rows: int, **how) -> dict:
    """One config: the metrics of the model and of Seasonal Naive over the scored instances (a
    variate with a target and something observed in the context the model is given)."""
    task = Task(config, data)
    predictions, info = EF.predict_task_items(model, task, device, batch_rows, **how)
    ours, naive = gift.MetricAccumulator(), gift.MetricAccumulator()
    for window, said in zip(task.windows, predictions):
        for c, column in zip(window.target_columns, zip(*window.items)):
            fans = np.stack([np.asarray(said[c][str(q)], dtype=np.float64) for q in task.quantile_levels], -1)
            for one, fan in zip(column, fans):
                if not (one.scored and np.isfinite(one.context[-model.input_length:]).any()):
                    continue
                scale = gift.seasonal_error(one.context, data.m)
                ours.add(one.target, fan[:, fan.shape[1] // 2], fan, scale)
                naive.add(one.target, gift.seasonal_naive_forecast(one.context, data.h, data.m), None, scale)
    return {"config": config, "prediction_length": data.h, "seasonality": data.m, "windows": data.windows,
            "n_series": len(data.series), "n_instances": ours.n_instances, "model": ours.result(),
            "seasonal_naive_local": naive.result(), "info": info}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="a Hugging Face id or an export directory")
    ap.add_argument("--gift", type=Path, required=True, help="the GIFT-Eval snapshot")
    ap.add_argument("--out", type=Path, required=True, help="folder of the result files (resumed)")
    ap.add_argument("--name", default=None, help="model name written in the results")
    ap.add_argument("--support", default="", help="as in evaluate_fev.py")
    ap.add_argument("--frame", default="", help="as in evaluate_fev.py")
    ap.add_argument("--mixture", action="store_true", help="as in evaluate_fev.py")
    ap.add_argument("--raw", action="store_true", help="no flip of the targets")
    ap.add_argument("--configs", default="", help="comma-separated configs to keep")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    device = torch.device(a.device)
    model, items = EF.load_model(a.model)
    if not items:
        ap.error("the model does not read items: evaluate_gift.py reads it series by series")
    model = model.to(device).eval()
    tried = [int(v) if v.isdigit() else v for v in a.frame.split(",") if v]
    name = a.name or f"{Path(a.model).name}_items"
    keep = set(a.configs.split(",")) - {""}
    configs = [c for c in gift.GIFT_CONFIGS if not keep or c in keep]
    a.out.mkdir(parents=True, exist_ok=True)
    per = a.out / "per_config.json"
    results = json.loads(per.read_text()) if per.exists() else {}
    logger.info(f"{name}: {len(configs)} configs, {len(results)} already in {per}")
    for i, config in enumerate(configs):
        if config in results:
            continue
        t0 = time.monotonic()
        data = gift.load_config(a.gift, config, multivariate=True)
        results[config] = r = evaluate_config(model, config, data, device, a.batch_size, flip=not a.raw,
                                              support=a.support, tried=tried, mixture=a.mixture)
        per.write_text(json.dumps(results, indent=1))
        logger.info(f"[{i + 1}/{len(configs)}] {config}: MASE {r['model']['MASE']:.3f} CRPS {r['model']['CRPS']:.3f} "
                    f"({r['n_instances']} inst, {time.monotonic() - t0:.0f}s)")
    rows = [CSV_HEADER] + [csv_row(c, name, results[c]) for c in gift.GIFT_CONFIGS if c in results]
    (a.out / "all_results.csv").write_text("\n".join(rows) + "\n")
    metrics = {c: r["model"] for c, r in results.items()}
    summary = {"model": name, "n_configs": len(results), "support": a.support, "frame": a.frame, "flip": not a.raw,
               "mixture": a.mixture,
               "vs_official_seasonal_naive": gift.aggregate(metrics, gift.official_seasonal_naive()),
               "vs_local_seasonal_naive": gift.aggregate(
                   metrics, {c: r["seasonal_naive_local"] for c, r in results.items()})}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    for key in ("vs_official_seasonal_naive", "vs_local_seasonal_naive"):
        logger.info(f"{key}: MASE {summary[key]['geomean_MASE_ratio']:.4f} CRPS {summary[key]['geomean_CRPS_ratio']:.4f} "
                    f"({summary[key]['n_configs_CRPS']} configs)")


if __name__ == "__main__":
    main()
