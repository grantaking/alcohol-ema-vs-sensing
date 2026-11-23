"""Paired significance tests comparing feature sets in the group-holdout sweep.

Two complementary tests are reported for every pair of feature sets, because the
two defensible units of analysis give different error terms:

1. Corrected resampled t-test (Nadeau & Bengio, 2003; Bouckaert & Frank, 2004).
   The unit is a cross-validation split, so there are n_reps * n_folds paired
   differences. Repeated-CV splits share training data, so the naive paired
   t-test is badly anti-conservative. The corrected test inflates the variance:

       SE = sqrt( (1/n + n_test/n_train) * var(d) ),  df = n - 1

   For k-fold CV, n_test/n_train = 1/(k - 1), following Bouckaert & Frank.

2. Participant-level paired t-test and Wilcoxon signed-rank test. The unit is a
   participant, averaged over repetitions. Participants are independent, so this
   test needs no correction, but it averages over the split-to-split variability
   that test 1 is designed to capture. Agreement between the two is the evidence
   that a difference is real rather than an artifact of the resampling scheme.

Inputs are the per_fold.csv and per_participant.csv written by
aggregate_autogluon_group.py. The temporal holdout design has no resampling
dimension, so aggregate_autogluon_time.py writes no per_fold.csv; when that
file is absent this script reports test 2 only, which is the only test the
temporal design supports.

Usage:
    python scripts/experiments/corrected_resampled_ttest.py RESULTS_DIR
    python scripts/experiments/corrected_resampled_ttest.py RESULTS_DIR --metric accuracy
"""

import argparse
import itertools
import math
import os
import sys

import pandas as pd
from scipy import stats


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results_dir",
                   help="directory holding per_fold.csv and per_participant.csv")
    p.add_argument("--metric", default="roc_auc",
                   help="metric column to test (default: roc_auc)")
    p.add_argument("--n-folds", type=int, default=None,
                   help="folds per repetition; inferred from per_fold.csv if omitted")
    p.add_argument("--out", default=None,
                   help="output CSV path (default: RESULTS_DIR/tests_<metric>.csv)")
    return p.parse_args()


def corrected_resampled_t(diffs, n_folds):
    """Nadeau-Bengio corrected resampled t-test for repeated k-fold CV."""
    n = len(diffs)
    mean = diffs.mean()
    var = diffs.var(ddof=1)
    # n_test / n_train for k-fold is 1 / (k - 1)
    rho = 1.0 / n + 1.0 / (n_folds - 1)
    se = math.sqrt(rho * var)
    df = n - 1
    if se == 0.0:
        return mean, math.sqrt(var), se, float("nan"), df, float("nan")
    t = mean / se
    p = 2.0 * stats.t.sf(abs(t), df)
    return mean, math.sqrt(var), se, t, df, p


def holm(pvals):
    """Holm-Bonferroni adjusted p-values, order preserved."""
    indexed = sorted(range(len(pvals)), key=lambda i: pvals[i])
    m = len(pvals)
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(indexed):
        val = (m - rank) * pvals[i]
        running = max(running, val)
        adjusted[i] = min(1.0, running)
    return adjusted


def main():
    args = parse_args()
    fold_path = os.path.join(args.results_dir, "per_fold.csv")
    ppt_path = os.path.join(args.results_dir, "per_participant.csv")
    if not os.path.exists(ppt_path):
        sys.exit("missing {0}\nRun aggregate_autogluon_group.py or "
                 "aggregate_autogluon_time.py first.".format(ppt_path))
    # no per_fold.csv means a design with no resampling dimension (temporal holdout)
    split_level = os.path.exists(fold_path)

    per_ppt = pd.read_csv(ppt_path)
    metric = args.metric
    if metric not in per_ppt.columns:
        sys.exit("per_participant.csv has no column '{0}'. Available: {1}".format(
            metric, ", ".join(sorted(per_ppt.columns))))

    if split_level:
        per_fold = pd.read_csv(fold_path)
        if metric not in per_fold.columns:
            sys.exit("per_fold.csv has no column '{0}'.".format(metric))
        n_folds = args.n_folds or int(
            per_fold.groupby(["features", "rep"]).fold.nunique().max())
        reps = sorted(per_fold.rep.unique())
        feature_sets = sorted(per_fold.features.unique())
        n_splits = len(reps) * n_folds
    else:
        per_fold = None
        n_folds = reps = n_splits = None
        feature_sets = sorted(per_ppt.features.unique())

    # split-level vectors, aligned on (rep, fold)
    fold_vec = {}
    if split_level:
        for feat in feature_sets:
            sub = per_fold[per_fold.features == feat].set_index(["rep", "fold"]).sort_index()
            if len(sub) != n_splits:
                sys.exit("feature set '{0}' has {1} splits, expected {2}; the sweep is "
                         "incomplete or mixes run configurations.".format(
                             feat, len(sub), n_splits))
            fold_vec[feat] = sub[metric]

    # participant-level vectors, averaged over repetitions, aligned on pid
    ppt_vec = {}
    for feat in feature_sets:
        sub = per_ppt[per_ppt.features == feat]
        ppt_vec[feat] = sub.groupby("pid")[metric].mean()
    pids = sorted(set.intersection(*[set(v.index) for v in ppt_vec.values()]))
    for feat in feature_sets:
        ppt_vec[feat] = ppt_vec[feat].reindex(pids)

    print("metric             : {0}".format(metric))
    print("feature sets       : {0}".format(len(feature_sets)))
    print("participants       : {0}".format(len(pids)))
    if split_level:
        print("repetitions x folds: {0} x {1} = {2} splits".format(
            len(reps), n_folds, n_splits))
        print("variance inflation : 1/{0} + 1/{1} = {2:.4f}  "
              "(SE ratio vs naive paired t: {3:.2f}x)".format(
                  n_splits, n_folds - 1, 1.0 / n_splits + 1.0 / (n_folds - 1),
                  math.sqrt((1.0 / n_splits + 1.0 / (n_folds - 1)) * n_splits)))
    else:
        print("resampling         : none (no per_fold.csv); the design has a single")
        print("                     deterministic split, so only the participant-level")
        print("                     tests apply and no variance correction is needed.")
    print("")

    nan = float("nan")
    rows = []
    for a, b in itertools.combinations(feature_sets, 2):
        if split_level:
            split_d = (fold_vec[a] - fold_vec[b]).dropna()
            mean_d, sd_d, se_c, t_c, df_c, p_c = corrected_resampled_t(split_d, n_folds)
            se_naive = sd_d / math.sqrt(len(split_d))
            t_naive = mean_d / se_naive if se_naive else nan
            p_naive = (2.0 * stats.t.sf(abs(t_naive), len(split_d) - 1)
                       if se_naive else nan)
            n_split = len(split_d)
            mean_a, mean_b = fold_vec[a].mean(), fold_vec[b].mean()
        else:
            mean_d = sd_d = se_c = t_c = df_c = p_c = nan
            t_naive = p_naive = nan
            n_split = 0
            mean_a, mean_b = ppt_vec[a].mean(), ppt_vec[b].mean()

        ppt_d = (ppt_vec[a] - ppt_vec[b]).dropna()
        if ppt_d.std(ddof=1) > 0:
            t_p, p_p = stats.ttest_rel(ppt_vec[a].dropna(), ppt_vec[b].dropna())
            _, p_w = stats.wilcoxon(ppt_d)
            dz = ppt_d.mean() / ppt_d.std(ddof=1)
        else:
            t_p = p_p = p_w = dz = float("nan")

        rows.append({
            "features_a": a,
            "features_b": b,
            "metric": metric,
            "mean_a": mean_a,
            "mean_b": mean_b,
            "split_mean_diff": mean_d,
            "split_sd_diff": sd_d,
            "split_n": n_split,
            "corrected_se": se_c,
            "corrected_t": t_c,
            "corrected_df": df_c,
            "corrected_p": p_c,
            "naive_paired_t": t_naive,
            "naive_paired_p": p_naive,
            "ppt_n": int(ppt_d.notna().sum()),
            "ppt_mean_diff": ppt_d.mean(),
            "ppt_sd_diff": ppt_d.std(ddof=1),
            # These three sum to 100. Ties are NOT negligible: a participant whose
            # held-out days are few and whose predicted ranking is unchanged scores
            # exactly the same under both feature sets. Never derive one share by
            # subtracting another from 100 — that silently folds ties into a winner.
            "ppt_pct_favoring_a": 100.0 * (ppt_d > 0).mean(),
            "ppt_pct_favoring_b": 100.0 * (ppt_d < 0).mean(),
            "ppt_pct_tied": 100.0 * (ppt_d == 0).mean(),
            "ppt_cohens_dz": dz,
            "ppt_paired_t": t_p,
            "ppt_paired_p": p_p,
            "ppt_wilcoxon_p": p_w,
        })

    out = pd.DataFrame(rows)
    if split_level:
        out["corrected_p_holm"] = holm(list(out.corrected_p.fillna(1.0)))
    else:
        out["corrected_p_holm"] = float("nan")
    out["ppt_paired_p_holm"] = holm(list(out.ppt_paired_p.fillna(1.0)))
    out = out.sort_values("split_mean_diff" if split_level else "ppt_mean_diff",
                          ascending=False)

    dest = args.out or os.path.join(args.results_dir, "tests_{0}.csv".format(metric))
    out.to_csv(dest, index=False)

    def short(name):
        return name.replace("baseline_dow+numdays+demographics", "demo") \
                   .replace("sensor_s0e7+sensor_s7e13+sensor_s13e22", "sensor")

    if split_level:
        print("{0:<32} {1:<32} {2:>9} {3:>7} {4:>8} {5:>8} {6:>6} {7:>6}".format(
            "A", "B", "diff", "t_corr", "p_corr", "p_holm", "%A", "%tie"))
        for _, r in out.iterrows():
            print("{0:<32} {1:<32} {2:>+9.5f} {3:>7.2f} {4:>8.4f} {5:>8.4f} "
                  "{6:>5.1f}% {7:>5.1f}%".format(
                      short(r.features_a)[:32], short(r.features_b)[:32],
                      r.split_mean_diff, r.corrected_t, r.corrected_p,
                      r.corrected_p_holm, r.ppt_pct_favoring_a, r.ppt_pct_tied))
    else:
        print("{0:<32} {1:<32} {2:>9} {3:>6} {4:>7} {5:>9} {6:>9} {7:>6} {8:>6}".format(
            "A", "B", "diff", "dz", "t_ppt", "p_ppt", "p_holm", "%A", "%tie"))
        for _, r in out.iterrows():
            print("{0:<32} {1:<32} {2:>+9.5f} {3:>6.3f} {4:>7.2f} {5:>9.2e} "
                  "{6:>9.2e} {7:>5.1f}% {8:>5.1f}%".format(
                      short(r.features_a)[:32], short(r.features_b)[:32],
                      r.ppt_mean_diff, r.ppt_cohens_dz, r.ppt_paired_t,
                      r.ppt_paired_p, r.ppt_paired_p_holm,
                      r.ppt_pct_favoring_a, r.ppt_pct_tied))
    print("")
    print("wrote {0}".format(dest))


if __name__ == "__main__":
    main()
