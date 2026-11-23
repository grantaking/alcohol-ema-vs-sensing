"""Descriptive statistics for every EMA item, on the analytic sample.

Written for the supplementary appendix's EMA inventory. The point of running
it through load_flat_df, rather than reading the combined CSV, is that the
appendix reports these numbers beside the feature sets, and they must describe
the rows the models actually saw: only participants in
outer_fold_groupings.json, support then query, and rows whose outcome is the
-100 missing sentinel dropped. Reading the combined CSV would give a larger,
different sample and the table would quietly disagree with itself.

Two consequences worth knowing when reading the output. The PM items are
already shifted by one day in these files, so a PM column at row t holds the
previous evening's answer, which is what the model sees. And missingness is
reported rather than dropped, because the models are given the NaNs.

Run where the preprocessed data is, normally the cluster, then fetch:

    python -m scripts.preprocessing.describe_ema_items \
        --ppts-dir data/combined/individual_ppts_v2 \
        --out outputs/ema_item_descriptives.csv

    bash scripts/remote/remote_fetch_file.sh outputs/ema_item_descriptives.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.experiments.autogluon_holdout_group import load_flat_df  # noqa: E402

# The feature set that contains every EMA item, so one load covers all of them.
ALL_EMA = "baseline_dow+ema_no_drink_intent+ema_drink_intent"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ppts-dir", default="data/combined/individual_ppts_v2")
    p.add_argument("--config", default="config/data_config.yml")
    p.add_argument("--feature-set", default=ALL_EMA,
                   help="must contain every EMA item; default is the all-EMA set")
    p.add_argument("--out", default="outputs/ema_item_descriptives.csv")
    return p.parse_args()


def main():
    a = parse_args()
    groups = yaml.safe_load(open(a.config))["feature_groups"]
    items = list(groups["ema_no_drink_intent"]) + list(groups["ema_drink_intent"])

    df, target_col, _ = load_flat_df(Path(a.ppts_dir), a.feature_set)
    print("analytic sample: {0} rows, {1} participants".format(len(df), df.PID.nunique()))

    missing = [c for c in items if c not in df.columns]
    if missing:
        sys.exit("these EMA items are not in feature set {0}: {1}\nPick a feature "
                 "set that contains every item.".format(a.feature_set, ", ".join(missing)))

    rows = []
    for col in items:
        x = pd.to_numeric(df[col], errors="coerce")
        obs = x.dropna()
        vals = set(np.unique(obs.values)) if len(obs) else set()
        # Treat as binary only when the observed values are exactly 0/1. A
        # count like num_drinks_am that happens to be 0 or 1 in a tiny sample
        # would be misread, so require at least one of each and nothing else.
        binary = vals.issubset({0.0, 1.0}) and len(vals) == 2
        rows.append({
            "var": col,
            "n_observed": int(len(obs)),
            "pct_missing": round(100.0 * (1.0 - len(obs) / len(df)), 1),
            "type": "binary" if binary else "continuous",
            "mean": None if binary else (round(float(obs.mean()), 2) if len(obs) else None),
            "sd": None if binary else (round(float(obs.std(ddof=1)), 2) if len(obs) > 1 else None),
            "prop_1": round(float(obs.mean()), 3) if binary and len(obs) else None,
            "min": round(float(obs.min()), 2) if len(obs) else None,
            "max": round(float(obs.max()), 2) if len(obs) else None,
        })

    out = pd.DataFrame(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print("{0} items: {1} continuous, {2} binary".format(
        len(out), int((out.type == "continuous").sum()), int((out.type == "binary").sum())))
    print("missingness: median {0:.1f}%, max {1:.1f}% ({2})".format(
        out.pct_missing.median(), out.pct_missing.max(),
        out.loc[out.pct_missing.idxmax(), "var"]))
    print("wrote {0}".format(a.out))


if __name__ == "__main__":
    main()
