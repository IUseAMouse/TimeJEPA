"""
Skill scores on a fev benchmark, over all its tasks and over the tasks with and without
covariates, for our result files next to the public ones.

    python scripts/fev_scores.py --public <dir of the fev repository's result CSVs> \
        ours_ratein.csv "ours_ridge=ours_ratein.csv+ours_ratein_ridge.csv"

Skill = 100 * (1 - geometric mean over the tasks of error / error of seasonal naive), on
SQL (the benchmark's metric) and on MASE, as fev's leaderboard computes it. A public model
trained on a task's dataset has its error replaced by Chronos-Bolt's there, fev's rule.

`name=a.csv+b.csv` builds one entry from several files, a later file replacing the earlier
ones on the tasks it has (a run restricted to the covariate tasks on top of a full run).
Tasks one of our entries lacks are reported and left out of every score of the table, so
that all rows are compared on the same tasks.

Our own entries follow the same rule on the tasks of OURS_TRAINED_ON (the ERCOT loads, whose
measurements were in the training corpus of the published 10M), but those named FROM_ZERO*
(the trunks, trained from zero on a corpus that does not hold them).

`--exposed` lists tasks to leave out in a second table: datasets our checkpoints were not
trained on but were selected with (the held-out dev subsets of the corpus).
"""

import argparse
import ast
from pathlib import Path

import numpy as np
import pandas as pd

BASELINE, LEAK_FILL = "seasonal_naive", "chronos-bolt"
# fev-bench tasks whose datasets are held-out dev subsets of the TimeSSM corpus (never
# trained on, but the published checkpoint was selected on them).
DEV_EXPOSED = ("favorita_stores_1D", "favorita_stores_1M", "favorita_stores_1W",
               "favorita_transactions_1D", "favorita_transactions_1M", "favorita_transactions_1W",
               "fred_md_2025/cee", "fred_md_2025/macro", "kdd_cup_2022_10T", "kdd_cup_2022_1D",
               "kdd_cup_2022_30T", "m5_1D", "m5_1M", "m5_1W", "proenfo_gfc12", "proenfo_gfc14",
               "proenfo_gfc17")


# fev-bench tasks whose measurements were in the training corpus of the published 10M and of
# what is built on it: corpora v8 to v10 held the hourly demand of the Texas grid's weather zones as the US EIA
# publishes it (EIA-930, from May 2019), the quantity the ERCOT tasks score up to August 2021
# (not the same file: the two differ by 1 to 2 % on the large zones, correlation 0.995). Our
# error there is replaced by Chronos-Bolt's, fev's rule for a model trained on a task's data.
OURS_TRAINED_ON = ("ercot_1H", "ercot_1D", "ercot_1W", "ercot_1M")
# The trunks start from zero on corpora v13 and later, built without the Texas grid (no series of
# its loads is found in them by a search for exact copies): their entries keep their own error.
FROM_ZERO = "trunk"


def _columns(value) -> list:
    return ast.literal_eval(value) if isinstance(value, str) and value.startswith("[") else []


def load_public(folder: Path) -> pd.DataFrame:
    frames = []
    for f in sorted(folder.glob("*.csv")):
        df = pd.read_csv(f)
        df["entry"] = f.stem
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def load_ours(spec: str) -> pd.DataFrame:
    name, _, files = spec.rpartition("=")
    parts = [pd.read_csv(f) for f in files.split("+")]
    df = pd.concat(parts, ignore_index=True).drop_duplicates("task_name", keep="last")
    df["entry"] = name or Path(files.split("+")[0]).stem
    df["trained_on_this_dataset"] = df["task_name"].isin(OURS_TRAINED_ON) & (not df["entry"].iloc[0].startswith(FROM_ZERO))
    return df


def skill(errors: pd.DataFrame, tasks) -> pd.Series:
    tasks = sorted(tasks)
    rel = errors.loc[tasks].div(errors.loc[tasks, BASELINE], axis=0).clip(0.01, 100)
    return 100 * (1 - np.exp(np.log(rel).mean(axis=0)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ours", nargs="+", help="result CSVs, or name=a.csv+b.csv")
    ap.add_argument("--public", type=Path, required=True)
    ap.add_argument("--show", default="", help="comma-separated public entries to print "
                                               "(default: all)")
    ap.add_argument("--exposed", default=",".join(DEV_EXPOSED))
    a = ap.parse_args()

    public = load_public(a.public)
    ours = pd.concat([load_ours(s) for s in a.ours], ignore_index=True)
    our_names = list(dict.fromkeys(ours["entry"]))
    res = pd.concat([public, ours], ignore_index=True)
    base = res[res.entry == BASELINE].set_index("task_name")
    known = {t for t, r in base.iterrows() if _columns(r["known_dynamic_columns"])}
    dynamic = known | {t for t, r in base.iterrows() if _columns(r["past_dynamic_columns"])}
    all_tasks = set(base.index)
    have = set.intersection(*[set(ours[ours.entry == n]["task_name"]) for n in our_names])
    missing = sorted(all_tasks - have)
    if missing:
        print(f"{len(missing)} tasks missing from our entries, left out of every score: "
              f"{', '.join(missing[:8])}{' ...' if len(missing) > 8 else ''}")
    tasks = all_tasks & have
    keep = set(a.show.split(",")) if a.show else None
    for metric in ("SQL", "MASE"):
        errors = res.pivot_table(index="task_name", columns="entry", values=metric, aggfunc="first")
        leak = res.pivot_table(index="task_name", columns="entry",
                               values="trained_on_this_dataset", aggfunc="first")
        leak = leak.reindex_like(errors).fillna(False).astype(bool)
        for c in errors.columns:
            if c in (BASELINE, LEAK_FILL):
                continue
            errors.loc[leak[c], c] = errors.loc[leak[c], LEAK_FILL]
        errors = errors.loc[sorted(tasks)]
        exposed = set(a.exposed.split(",")) & tasks
        table = pd.DataFrame({
            "all": skill(errors, tasks),
            "covariates": skill(errors, tasks & dynamic),
            "known-future": skill(errors, tasks & known),
            "none": skill(errors, tasks - dynamic),
            "unexposed": skill(errors, tasks - exposed),
        }).sort_values("all", ascending=False)
        if keep is not None:
            table = table[[i in keep or i in our_names for i in table.index]]
        table.index = [f"> {i}" if i in our_names else i for i in table.index]
        print(f"\n{metric} skill (%), {len(tasks)} tasks: {len(tasks & dynamic)} with covariates "
              f"({len(tasks & known)} known in advance), {len(tasks - dynamic)} without; "
              f"'unexposed' leaves out {len(exposed)} tasks our checkpoint was selected on")
        print(table.round(1).to_string())


if __name__ == "__main__":
    main()
