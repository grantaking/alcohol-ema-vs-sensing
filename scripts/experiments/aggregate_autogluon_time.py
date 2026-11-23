"""Collect the within-person temporal holdout results into tidy CSVs.

The temporal design has no resampling dimension. Each participant's days are
split chronologically at a fixed fraction, so there is exactly one result per
feature set and the split is deterministic. The participant is therefore the
only unit of analysis available, and the metric for a participant is computed
on that participant's own held-out later days.

Writes, next to the result JSONs:

    per_participant.csv  one row per (ppts_tag, features, pid)
    summary.csv          one row per (ppts_tag, features): mean, SD and SE
                         over participants

SD and SE here are BETWEEN PARTICIPANTS, not between resamples, so they are
much larger than the between-repetition SDs in the group-holdout summary and
they mean something different. They describe how much prediction quality
varies from person to person. Use per_participant.csv for paired tests across
feature sets (see corrected_resampled_ttest.py, which falls back to the
participant-level tests when there is no per_fold.csv).

roc_auc is undefined for a participant whose held-out days are all one class;
those participants are dropped from that metric's mean, and n_scored_<metric>
records how many contributed.

Usage:
    python scripts/experiments/aggregate_autogluon_time.py \\
        --output-dir outputs/autogluon_holdout_time/<timestamp>
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path

GENERATED = {"per_participant.csv", "summary.csv"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-dir", required=True,
                   help="Directory holding the result JSONs (a fetched results dir)")
    p.add_argument("--presets", default=None,
                   help="Use only results produced with this AutoGluon preset. "
                        "A results directory accumulates across runs, so this is "
                        "how you select one run without moving or deleting files.")
    p.add_argument("--time-limit", type=int, default=None,
                   help="Use only results produced with this per-fit time limit.")
    return p.parse_args()


def _mean(values):
    vals = [v for v in values if v is not None and not math.isnan(v)]
    return sum(vals) / len(vals) if vals else float("nan")


def _sd(values):
    vals = [v for v in values if v is not None and not math.isnan(v)]
    if len(vals) < 2:
        return 0.0 if vals else float("nan")
    m = sum(vals) / len(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))


def main():
    args = parse_args()
    out_dir = Path(args.output_dir)
    if not out_dir.is_dir():
        sys.exit("not a directory: {0}".format(out_dir))

    results = {}
    skipped = []
    for path in sorted(out_dir.glob("*.json")):
        if path.name in GENERATED:
            continue
        with open(path) as fh:
            doc = json.load(fh)
        if "per_participant" not in doc or "train_fraction" not in doc:
            skipped.append((path.name, "not a temporal holdout result"))
            continue
        if args.presets and doc.get("presets") != args.presets:
            skipped.append((path.name, "presets={0}".format(doc.get("presets"))))
            continue
        if args.time_limit and doc.get("time_limit") != args.time_limit:
            skipped.append((path.name, "time_limit={0}".format(doc.get("time_limit"))))
            continue
        features = doc["features"]
        tag = path.stem.split("_" + features.split("+")[0])[0] or "individual_ppts"
        key = (tag, features)
        if key in results:
            sys.exit("two result files claim features='{0}'. Narrow the run with "
                     "--presets / --time-limit.".format(features))
        results[key] = doc

    if not results:
        sys.exit("no temporal holdout results matched in {0}\n"
                 "skipped: {1}".format(out_dir, skipped or "nothing"))

    # a results directory must not mix run configurations
    configs = {(d.get("presets"), d.get("time_limit"), d.get("train_fraction"))
               for d in results.values()}
    if len(configs) > 1:
        sys.exit("results mix run configurations {0}. Select one with "
                 "--presets / --time-limit.".format(sorted(configs)))

    metric_keys = sorted({k for d in results.values() for k in d["mean_metrics"]})

    ppt_rows = []
    summary_rows = []
    for (tag, features), doc in sorted(results.items()):
        per_ppt = doc["per_participant"]
        for pid, m in sorted(per_ppt.items()):
            row = {"ppts_tag": tag, "features": features, "pid": pid}
            for k in metric_keys:
                row[k] = m.get(k, float("nan"))
            ppt_rows.append(row)

        srow = {
            "ppts_tag": tag,
            "features": features,
            "presets": doc.get("presets"),
            "time_limit": doc.get("time_limit"),
            "train_fraction": doc.get("train_fraction"),
            "n_ppts": len(per_ppt),
            "n_train": doc.get("n_train"),
            "n_test": doc.get("n_test"),
            "elapsed_sec": doc.get("elapsed_sec"),
        }
        for k in metric_keys:
            vals = [m.get(k) for m in per_ppt.values()]
            scored = [v for v in vals if v is not None and not math.isnan(v)]
            srow["{0}_mean".format(k)] = _mean(vals)
            srow["{0}_sd".format(k)] = _sd(vals)
            srow["{0}_se".format(k)] = (
                _sd(vals) / math.sqrt(len(scored)) if len(scored) > 1 else float("nan"))
            srow["n_scored_{0}".format(k)] = len(scored)
            # the script's own pooled figure, as a cross-check on the mean above
            srow["{0}_reported".format(k)] = doc["mean_metrics"].get(k)
        summary_rows.append(srow)

    try:
        import pandas as pd
    except ImportError:
        sys.exit("pandas is required; run inside the alcoholmaml environment.")

    ppt = pd.DataFrame(ppt_rows)
    summary = pd.DataFrame(summary_rows)
    # Pick the headline metric from what the run actually produced: a binary
    # outcome has roc_auc, a count outcome has pearson and friends instead.
    if "roc_auc_mean" in summary.columns:
        sort_key, display = "roc_auc_mean", ["features", "roc_auc_mean", "roc_auc_sd",
                                             "accuracy_mean", "majority_class_acc_mean",
                                             "n_scored_roc_auc", "elapsed_sec"]
    elif "pearson_mean" in summary.columns:
        # pearson, not r2_corr: the squared version cannot go negative, so a
        # participant whose predictions run backwards is scored as if the model
        # had tracked them equally well forwards.
        sort_key, display = "pearson_mean", ["features", "pearson_mean", "r2_oos_mean",
                                             "spearman_mean", "rmse_mean",
                                             "rmse_person_mean_mean", "n_scored_r2_oos",
                                             "elapsed_sec"]
    else:
        sort_key, display = None, ["features", "elapsed_sec"]
    if sort_key:
        summary = summary.sort_values(sort_key, ascending=False)
    ppt.to_csv(out_dir / "per_participant.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)

    presets, time_limit, train_fraction = sorted(configs)[0]
    print("feature sets   : {0}".format(len(results)))
    print("participants   : {0}".format(ppt.pid.nunique()))
    print("presets        : {0}".format(presets))
    print("time limit     : {0}".format(time_limit))
    print("train fraction : {0}".format(train_fraction))
    if skipped:
        print("skipped        : {0} file(s)".format(len(skipped)))
    print("")
    cols = [c for c in display if c in summary.columns]
    print(summary[cols].to_string(index=False))
    print("")
    print("wrote {0} and {1}".format(out_dir / "per_participant.csv",
                                     out_dir / "summary.csv"))


if __name__ == "__main__":
    main()
