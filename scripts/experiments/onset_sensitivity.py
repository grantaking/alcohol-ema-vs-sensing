"""Onset sensitivity analysis: pooled AUC by drink-onset-vs-PM-survey timing.

Post-hoc sensitivity analysis asking whether predictive performance differs
between nights where the reported drinking start time was AFTER the PM survey
submission (the survey was genuinely prospective) and nights where it was
BEFORE (the survey was contemporaneous with, or followed, drinking onset).
If the advantage of the EMA intention items rests on the latter nights, it is
partly report, not prediction.

Inputs, both produced elsewhere:
  1. Per-night prediction CSVs saved by the experiment scripts
     (*_predictions.csv: pid, study_day, y_true, y_pred, y_prob_0, y_prob_1),
     fetched from the cluster with remote_fetch_predictions.sh.
  2. The night classification table from classify_drink_onset.py
     (PID, night_date, study_day, ..., onset_after_pm), built on the cluster
     from the raw AM and PM survey files.

Design (pooled): nights are POOLED across participants
within each stratum, so no participant is lost for lacking nights of a given
kind. Drinking nights are split into three buckets:

    onset_after_pm   onset reported after that evening's PM submission
    onset_before_pm  onset reported before it
    unclassifiable   drinking nights with no parseable onset time or no PM
                     submission that evening

Each bucket is scored against the SAME negative pool (every non-drinking
night), so differences between buckets come from the positives alone. An
'all drinking nights' row is included as the reference. The pooled AUC is
computed per repetition (each repetition's folds tile the full sample exactly
once) via the rank-based Mann-Whitney formulation, then summarised as mean
and SD across repetitions.

CAVEAT worth repeating in the paper: pooled AUC mixes within-person and
between-person discrimination, so its level is not comparable to the
within-person AUCs reported everywhere else in this project. It is used here
only to COMPARE strata under an identical pooling rule.

Usage:
    python -m scripts.experiments.onset_sensitivity \
        --predictions-dir outputs/autogluon_holdout_group/<timestamp> \
        --classification outputs/drink_onset_classification.csv
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STRATA = ["all_drinking", "onset_after_pm", "onset_before_pm", "unclassifiable"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--predictions-dir", required=True,
                   help="directory holding the fetched *_predictions.csv files")
    p.add_argument("--classification", required=True,
                   help="CSV written by classify_drink_onset.py")
    p.add_argument("--ppts-tag", default="individual_ppts",
                   help="task-directory tag prefixing every prediction filename")
    p.add_argument("--within-person", action="store_true",
                   help="Score each stratum WITHIN participant against that person's own "
                        "non-drinking nights, instead of pooling nights across "
                        "participants. Same metric as the main analysis, so the levels "
                        "are comparable, but it restricts to participants who have at "
                        "least one drinking night in BOTH onset strata.")
    p.add_argument("--night-index", default=None,
                   help="CSV from build_night_index.py (pid, night_order, study_day). "
                        "Supply it when the predictions carry no study_day, which is "
                        "the case for any feature set without days-in-study: the "
                        "nights are then dated positionally instead of being dropped.")
    p.add_argument("--out", default=None,
                   help="output CSV (default: <predictions-dir>/onset_sensitivity.csv)")
    return p.parse_args()


def pooled_auc(y, prob):
    """Mann-Whitney AUC with tie handling; nan if either class is absent."""
    y = np.asarray(y, dtype=float)
    prob = np.asarray(prob, dtype=float)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    from scipy.stats import rankdata
    r = rankdata(prob)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def date_positionally(out, index_by_pid, src):
    """Fill an all-missing study_day from each participant's night order.

    Valid only because of how the grouped holdout splits: a held-out
    participant contributes EVERY one of their nights to the test set, and the
    rows keep the frame's order, so within one fold a participant's prediction
    rows are their complete night sequence from the start. Position therefore
    maps one-to-one onto the ordered night list that build_night_index.py
    emits.

    The row count per participant is the check on that claim: if it does not
    match the index exactly, the assumption is wrong for this run and the
    function refuses rather than silently misdating every night by an offset,
    which would shift drinking nights into the wrong onset stratum and quietly
    corrupt the whole analysis.
    """
    filled, bad = [], []
    for pid, grp in out.groupby("pid", sort=False):
        nights = index_by_pid.get(str(pid))
        if nights is None:
            bad.append("{0}: not in the night index".format(pid))
            continue
        if len(grp) != len(nights):
            bad.append("{0}: {1} prediction rows but {2} nights in the index"
                       .format(pid, len(grp), len(nights)))
            continue
        g = grp.copy()
        g["study_day"] = nights
        filled.append(g)
    if bad:
        sys.exit("cannot date {0} positionally; the night index does not line up:\n  {1}\n"
                 "{2}\nThis usually means the index came from a different ppts "
                 "directory than the run, or the run dropped rows. Rebuild the index "
                 "from the directory the sweep actually used."
                 .format(src, "\n  ".join(bad[:8]),
                         "  (+{0} more)".format(len(bad) - 8) if len(bad) > 8 else ""))
    return pd.concat(filled) if filled else out


def load_predictions(pred_dir, ppts_tag, night_index=None):
    """Return tidy frame: features, rep, pid, study_day, y_true, y_prob_1.

    The feature set comes from the filename:
    <ppts_tag>_<features-with-underscores>[_rep<r>][_fold<f>]_predictions.csv

    The repetition is taken from the file's own ``rep`` column when it has one,
    because that is what the experiment actually recorded; the filename tag is
    only a fallback (the temporal arm writes no tag, and those files get rep 0).

    Two conditions in a real fetch directory are handled rather than reported
    as a mysterious duplicate count, because the remote output directory is
    flat and accumulates every run ever written to that subdirectory:

    1. A feature set with BOTH rep-tagged and untagged files. The untagged
       ones predate repeated CV (they have no ``rep`` column at all) and are
       dropped as stale.
    2. A feature set whose ``study_day`` is entirely missing. The experiment
       writes study_day only when it is among the features, so feature sets
       without the ``numdays`` block (in practice day-of-week-only) carry NaN
       for every row. Those rows cannot be matched to a calendar night, so the
       feature set is dropped from this analysis.
    """
    pat = re.compile(
        r"^" + re.escape(ppts_tag) + r"_(?P<feat>.+?)(?:_rep(?P<rep>\d+))?(?:_fold(?P<fold>\d+))?_predictions\.csv$")
    frames = []
    files = sorted(Path(pred_dir).glob("*_predictions.csv"))
    if not files:
        sys.exit("no *_predictions.csv in {0}\nFetch them first: "
                 "bash scripts/remote/remote_fetch_predictions.sh -o <subdir>".format(pred_dir))
    for f in files:
        m = pat.match(f.name)
        if not m:
            print("  skipping unrecognised filename:", f.name)
            continue
        df = pd.read_csv(f)
        if "y_prob_1" not in df.columns:
            sys.exit("{0} has no y_prob_1 column; this analysis needs the binary "
                     "arm's predicted probabilities.".format(f.name))
        tagged = m.group("rep") is not None
        if "rep" in df.columns:
            rep = df["rep"].astype(int)
        else:
            rep = int(m.group("rep") or 0)
        out = df[["pid", "study_day", "y_true", "y_prob_1"]].copy()
        if night_index is not None and out["study_day"].isna().all():
            out = date_positionally(out, night_index, f.name)
        out["features"] = m.group("feat")
        out["rep"] = rep
        out["_tagged"] = tagged
        out["_src"] = f.name
        frames.append(out)
    df = pd.concat(frames, ignore_index=True)

    # 1. stale pre-repeated-CV files alongside the current tagged ones
    by_feat = df.groupby("features")["_tagged"]
    mixed = [f for f, s in by_feat if s.any() and not s.all()]
    if mixed:
        stale = sorted(df[df.features.isin(mixed) & ~df._tagged]["_src"].unique())
        print("dropping {0} untagged prediction file(s) that sit beside rep-tagged "
              "files for the same feature set (an earlier run left them in the flat "
              "remote output directory):".format(len(stale)))
        for s in stale:
            print("    ", s)
        df = df[~(df.features.isin(mixed) & ~df._tagged)]

    # 2. feature sets with no usable study_day
    nostudy = [f for f, g in df.groupby("features") if g.study_day.isna().all()]
    if nostudy:
        print("pass --night-index to date these positionally instead of dropping them "
              "(build it with scripts/experiments/build_night_index.py).")
        print("dropping {0} feature set(s) whose predictions carry no study_day, so "
              "their nights cannot be dated (the experiment records study_day only "
              "when it is a feature, i.e. when the set includes numdays):"
              .format(len(nostudy)))
        for f in nostudy:
            print("     {0}".format(f))
        df = df[~df.features.isin(nostudy)]
    if df.empty:
        sys.exit("no prediction rows left after dropping undatable feature sets.")

    n_partial = int(df.study_day.isna().sum())
    if n_partial:
        print("dropping {0} individual row(s) with a missing study_day".format(n_partial))
        df = df[df.study_day.notna()]
    df["study_day"] = df["study_day"].astype(int)

    dup = df.duplicated(["features", "rep", "pid", "study_day"])
    if dup.any():
        worst = (df[dup].groupby(["features", "rep"]).size()
                 .sort_values(ascending=False).head(5))
        sys.exit("{0} duplicate (features, rep, pid, study_day) prediction rows remain "
                 "after dropping stale and undatable files. Worst offenders:\n{1}\n"
                 "Point --predictions-dir at a single fetch, or remove the older run's "
                 "files from it.".format(int(dup.sum()), worst.to_string()))
    return df.drop(columns=["_tagged", "_src"])


def main():
    args = parse_args()
    out_path = args.out or str(Path(args.predictions_dir) / "onset_sensitivity.csv")

    night_index = None
    if args.night_index:
        ni = pd.read_csv(args.night_index)
        for col in ("pid", "study_day"):
            if col not in ni.columns:
                sys.exit("{0} has no '{1}' column; expected the output of "
                         "build_night_index.py".format(args.night_index, col))
        ni = ni.sort_values(["pid", "study_day"])
        night_index = {str(pid): g["study_day"].astype(int).tolist()
                       for pid, g in ni.groupby("pid", sort=False)}
        print("night index: {0} participants, {1} nights".format(len(night_index), len(ni)))

    preds = load_predictions(args.predictions_dir, args.ppts_tag, night_index)
    cls = pd.read_csv(args.classification)
    cls = cls.rename(columns={"PID": "pid"})[
        ["pid", "study_day", "pm_present", "onset_reported", "onset_after_pm"]]
    # both sides must be the same dtype or the merge silently matches nothing
    cls["study_day"] = cls["study_day"].astype(int)
    cls["pid"] = cls["pid"].astype(str)
    preds["pid"] = preds["pid"].astype(str)

    df = preds.merge(cls, on=["pid", "study_day"], how="left", validate="many_to_one")
    n_unmatched = int(df["pm_present"].isna().sum())
    if n_unmatched:
        print("WARNING: {0} of {1} prediction rows have no row in the classification "
              "table. The table was probably built from a different preprocessing run; "
              "rebuild it with the matching --ppts-dir.".format(n_unmatched, len(df)))

    # ---- alignment canary -------------------------------------------------
    # study_day is an index into each participant's own gap-filled date range,
    # so if the classification table was built from a preprocessing run whose
    # date ranges differ from the sweep's, the keys still join but attach the
    # WRONG night, silently. A reported drink onset can only come from a night
    # the participant drank, so on a correctly aligned join nearly every night
    # with onset_reported == 1 must also carry y_true == 1. Under a shift that
    # agreement collapses towards the base rate.
    nights_u = df.drop_duplicates(["pid", "study_day"])
    base = float((nights_u.y_true == 1).mean())
    with_onset = nights_u[nights_u.onset_reported == 1]
    if len(with_onset) == 0:
        print("WARNING: no night in the merged data has a reported drink onset; "
              "the classification table and the predictions may not correspond.")
    else:
        agree = float((with_onset.y_true == 1).mean())
        print("alignment check: {0:.1%} of the {1} nights with a reported drink onset "
              "are labelled drinking nights (base rate {2:.1%})".format(
                  agree, len(with_onset), base))
        if agree < 0.90:
            print("  *** WARNING: that should be close to 100%. An onset time is only "
                  "reported for nights the participant drank, so this level of "
                  "disagreement means study_day in the classification table does not "
                  "line up with study_day in the predictions: the table was built from "
                  "a different preprocessing run than the sweep. Rebuild it against the "
                  "task directory the sweep used before trusting anything below. ***")
        elif agree < 0.98:
            print("  (slightly below 100%; a little slippage is normal if a few onset "
                  "times were reported on nights the binary item said no drinking)")

    # Stratum of each POSITIVE night; negatives form one shared pool.
    def stratum(row):
        if row.y_true != 1:
            return "negative"
        if row.onset_after_pm == 1:
            return "onset_after_pm"
        if row.onset_after_pm == 0:
            return "onset_before_pm"
        return "unclassifiable"   # no onset time, no PM submission, or unmatched
    df["stratum"] = df.apply(stratum, axis=1)

    nights = df[df.y_true == 1].drop_duplicates(["pid", "study_day"])
    print("distinct drinking nights per stratum:")
    for s in STRATA[1:]:
        print("  {0:<16} {1:6d}".format(s, int((nights.stratum == s).sum())))

    if args.within_person:
        # Restrict to participants with at least one drinking night in BOTH
        # onset strata. Scoring the strata on different subsets of people would
        # reintroduce, between strata, exactly the between-person variation
        # that pooling was criticised for; a paired subset keeps the comparison
        # within the same participants throughout.
        have = {s: set(df[df.stratum == s].pid.unique())
                for s in ("onset_after_pm", "onset_before_pm")}
        keep = have["onset_after_pm"] & have["onset_before_pm"]
        print("\nwithin-person: {0} of {1} participants have a drinking night in both "
              "onset strata and are retained".format(len(keep), df.pid.nunique()))
        df = df[df.pid.isin(keep)]

        rows = []
        for (feat, rep, pid), g in df.groupby(["features", "rep", "pid"], sort=False):
            neg = g.loc[g.y_true == 0, "y_prob_1"].values
            for s in STRATA:
                pos = (g.loc[g.y_true == 1, "y_prob_1"].values if s == "all_drinking"
                       else g.loc[g.stratum == s, "y_prob_1"].values)
                rows.append({"features": feat, "rep": rep, "pid": pid, "stratum": s,
                             "n_pos": len(pos), "n_neg": len(neg),
                             "auc": pooled_auc(
                                 np.r_[np.ones(len(pos)), np.zeros(len(neg))],
                                 np.r_[pos, neg]) if len(pos) and len(neg) else np.nan})
        per_ppt = pd.DataFrame(rows)
        per_ppt.to_csv(out_path.replace(".csv", "_per_participant.csv"), index=False)
        # participants first, then repetitions: a repetition is the unit the
        # design replicates, and every repetition covers the same people
        per_rep = (per_ppt.groupby(["features", "rep", "stratum"])
                   .agg(n_pos=("n_pos", "sum"), n_neg=("n_neg", "sum"),
                        pooled_auc=("auc", "mean"))
                   .reset_index())
    else:
        rows = []
        for (feat, rep), g in df.groupby(["features", "rep"]):
            neg = g[g.y_true == 0]
            for s in STRATA:
                gpos = g[g.y_true == 1] if s == "all_drinking" else g[g.stratum == s]
                sub = pd.concat([gpos, neg])
                rows.append({"features": feat, "rep": rep, "stratum": s,
                             "n_pos": len(gpos), "n_neg": len(neg),
                             "pooled_auc": pooled_auc(sub.y_true.values, sub.y_prob_1.values)})
        per_rep = pd.DataFrame(rows)

    summary = (per_rep.groupby(["features", "stratum"])
               .agg(n_reps=("rep", "nunique"),
                    mean_n_pos=("n_pos", "mean"),
                    mean_n_neg=("n_neg", "mean"),
                    auc_mean=("pooled_auc", "mean"),
                    auc_sd=("pooled_auc", "std"))
               .reset_index())
    # order strata sensibly
    summary["stratum"] = pd.Categorical(summary["stratum"], categories=STRATA, ordered=True)
    summary = summary.sort_values(["features", "stratum"]).reset_index(drop=True)

    per_rep.to_csv(out_path.replace(".csv", "_per_rep.csv"), index=False)
    summary.to_csv(out_path, index=False)
    print("\nwrote {0} (and _per_rep.csv beside it)\n".format(out_path))

    with pd.option_context("display.width", 160, "display.max_rows", 200):
        print(summary.to_string(index=False,
                                formatters={"auc_mean": "{:.4f}".format,
                                            "auc_sd": "{:.4f}".format,
                                            "mean_n_pos": "{:.0f}".format,
                                            "mean_n_neg": "{:.0f}".format}))
    if args.within_person:
        print("\nReminder: this is the same within-person AUC as the main analysis, so "
              "the levels are comparable, but it is computed on the participants who "
              "have nights in both onset strata, who drink more than those excluded and "
              "score slightly higher overall.")
    else:
        print("\nReminder: pooled AUC mixes within- and between-person discrimination; "
              "compare strata to each other, not to the within-person AUCs in the main "
              "results.")


if __name__ == "__main__":
    main()
