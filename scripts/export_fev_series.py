"""
The series of a fev benchmark as reference datasets for the by-value audit of the TimeSSM
corpus (TimeSSM/scripts/audit_overlap.py --gift <out>): one directory per dataset, each row
an item, its numeric columns (targets and covariates) as the channels of `target`.

    python scripts/export_fev_series.py --out /workspace/data/fev_series
    python ../TimeSSM/scripts/audit_overlap.py --gift /workspace/data/fev_series \
        --corpus /workspace/data/v11 --out overlap_fev.json --verify --all --min-aligned 5

The whole series are exported, test windows included: the audit asks whether a stretch of
a benchmark series sits in the corpus, wherever it lies.
"""

import argparse
from pathlib import Path

import numpy as np

FEV_BENCH = ("https://raw.githubusercontent.com/autogluon/fev/refs/heads/main/"
             "benchmarks/fev_bench/tasks.yaml")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--benchmark", default=FEV_BENCH)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import datasets
    import fev

    by_config = {}
    for task in fev.Benchmark.from_yaml(a.benchmark).tasks:
        by_config.setdefault(task.dataset_config or task.dataset_path, []).append(task)
    a.out.mkdir(parents=True, exist_ok=True)
    for config, tasks in sorted(by_config.items()):
        target = a.out / config.replace("/", "_")
        if (target / "state.json").exists():
            continue
        columns, full = [], None
        for task in tasks:
            ds = task.load_full_dataset()
            full = ds if full is None else full
            for c in list(task.target_columns) + list(task.dynamic_columns):
                if c not in columns and c in full.column_names:
                    columns.append(c)

        def rows(ds=full, cols=tuple(columns)):
            for row in ds.select_columns(list(cols)).with_format("numpy"):
                channels = []
                for c in cols:
                    x = np.asarray(row[c]).ravel()
                    if x.dtype.kind in "fiub":
                        channels.append(x.astype(np.float64).tolist())
                if channels:
                    yield {"target": channels}

        datasets.Dataset.from_generator(rows).save_to_disk(str(target))
        print(config, len(full), "items", len(columns), "columns", flush=True)


if __name__ == "__main__":
    main()
