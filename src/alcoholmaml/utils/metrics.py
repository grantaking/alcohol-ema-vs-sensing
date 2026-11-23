"""Per-participant metrics for continuous outcomes.

The binary arm scores each participant with within-person AUC: can the model
rank this person's drinking nights above their non-drinking nights? A count
outcome has no single analogue, so this module reports several, because they
disagree in ways that change the conclusion.

r2_oos
    1 - SS_res / SS_tot, with SS_tot taken around THIS PARTICIPANT'S OWN MEAN of
    their held-out nights. This is out-of-sample R-squared and it DOES go
    negative, whenever the model predicts a participant worse than simply
    guessing their own average every night. That is not a bug and not an edge
    case. In the group-holdout design the model has never seen this participant,
    so it cannot know their average; a model well calibrated on the population
    will sit above the level of light drinkers and below the level of heavy ones,
    and for those people SS_res exceeds SS_tot. Expect a substantial share of
    negative values, and report the distribution rather than only the mean, since
    one badly mispredicted participant can drag a mean arbitrarily far down.

pearson
    The correlation between predictions and observations, SIGNED. This is the
    headline count metric, the closest analogue of within-person AUC: it asks
    whether the model tracks this person's ups and downs. Like r2_corr it
    ignores bias and scale, so a model predicting every count at double the
    truth still scores 1.0, but unlike r2_corr it can go negative, and it
    should, because a model can rank a participant's nights backwards.

r2_corr
    The SQUARE of that correlation. Reported for continuity, but do not use it
    as the headline: squaring folds the negative half of the range onto the
    positive one, so a participant the model ranked backwards at r = -0.15 is
    scored 0.023, exactly as if it had ranked them as well forwards. Averaged
    over participants that turns genuine failures into apparent performance and
    inflates the mean. It is bounded [0, 1] by construction, which looks like a
    convenience and is really the defect. Prefer pearson, and read r2_corr only
    as variance explained by the best linear rescaling, for participants whose
    correlation is already known to be positive.

spearman
    Rank correlation, also signed. Unaffected by the scale distortion the zero
    inflation creates. Reported alongside pearson so a monotone-but-nonlinear
    fit is visible as a gap between the two.

rmse, mae
    In drinks, so directly interpretable, but scale-dependent: a heavy drinker's
    errors are larger by construction, so averaging these across participants
    quietly weights heavy drinkers more than light ones.

rmse_person_mean
    What a predictor that always guessed this participant's own mean would
    achieve. This is the trivial-baseline counterpart to majority_class_acc in
    the binary arm, and it is the reference r2_oos is computed against:
        r2_oos = 1 - (rmse / rmse_person_mean) ** 2
    so a participant whose rmse exceeds their rmse_person_mean has negative
    r2_oos, by definition.

Every metric except rmse and mae is undefined when a participant's held-out
counts are constant, which here usually means all zeros. That is the same
dropout mechanism that leaves within-person AUC undefined for a participant
whose held-out nights are all one class, and it is reported per fold as
n_scored_<metric> by the aggregator.

Deliberately numpy-only: the conda environment on the cluster was built before
scipy was added to the environment files, and these run inside every fold.
"""

import math

import numpy as np

REGRESSION_METRIC_KEYS = [
    "r2_oos",
    "r2_corr",
    "spearman",
    "pearson",
    "rmse",
    "mae",
    "rmse_person_mean",
    "n_obs",
]


def _average_ranks(a):
    """Ranks with ties averaged, matching scipy.stats.rankdata's default."""
    a = np.asarray(a, dtype=float)
    n = len(a)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    ranks[order] = np.arange(1, n + 1, dtype=float)
    sorted_a = a[order]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_a[j + 1] == sorted_a[i]:
            j += 1
        if j > i:
            ranks[order[i : j + 1]] = ranks[order[i : j + 1]].mean()
        i = j + 1
    return ranks


def _pearson(x, y):
    """Pearson r; nan when either side has no variance (undefined, not zero)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2:
        return float("nan")
    sx = x.std(ddof=0)
    sy = y.std(ddof=0)
    if sx == 0.0 or sy == 0.0:
        return float("nan")
    return float(np.mean((x - x.mean()) * (y - y.mean())) / (sx * sy))


def regression_metrics_for_participant(y_true, y_pred):
    """Metrics for one participant's held-out nights. See the module docstring."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    out = {k: float("nan") for k in REGRESSION_METRIC_KEYS}
    n = len(y_true)
    out["n_obs"] = float(n)
    if n == 0:
        return out

    resid = y_true - y_pred
    out["rmse"] = float(math.sqrt(float(np.mean(resid ** 2))))
    out["mae"] = float(np.mean(np.abs(resid)))

    ybar = float(y_true.mean())
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y_true - ybar) ** 2))
    out["rmse_person_mean"] = float(math.sqrt(ss_tot / n))

    # Undefined, not zero, when the participant's own counts never vary: there is
    # no within-person variance for the model to have explained or missed.
    if ss_tot > 0.0:
        out["r2_oos"] = float(1.0 - ss_res / ss_tot)

    r = _pearson(y_true, y_pred)
    out["pearson"] = r
    out["r2_corr"] = float(r ** 2) if r == r else float("nan")
    out["spearman"] = _pearson(_average_ranks(y_true), _average_ranks(y_pred))
    return out
