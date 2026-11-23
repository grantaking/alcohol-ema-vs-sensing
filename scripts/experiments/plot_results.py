"""
Manuscript figures for the feature-set comparison: passive sensing vs EMA for
predicting evening alcohol use.

Reads the tidy CSVs written by aggregate_autogluon_group.py and
aggregate_autogluon_time.py, plus the tests_<metric>.csv written by
corrected_resampled_ttest.py. Nothing here recomputes a model.

Figures (each written as .pdf and .png):
  auc_by_feature_set   per-participant AUC per feature set, both designs
  contrast_forest      the paired contrasts the argument rests on, with CIs
  sensor_increment     per-participant distribution of the sensor increment
  pair_win_matrix      share of participants favouring each feature set over each
                       other (ported from plot_pair_heatmap in the .qmd report)

Conventions follow plot_data_splits.py: Agg backend, module-level colours,
.pdf for the manuscript and .png at dpi=150 for docs/markdown embedding.

The group-holdout arm has 10 repetitions, so a participant has 10 AUCs. Those
are averaged to one value per participant before plotting, which is the same
unit the participant-level tests use. The temporal arm has a single
deterministic split, so each participant already has one value.

Usage:
    python -m scripts.experiments.plot_results \\
        --group-results-dir outputs/autogluon_holdout_group/<timestamp> \\
        --time-results-dir  outputs/autogluon_holdout_time/<timestamp> \\
        --out-dir docs/imgs
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Validated two-colour categorical pair for the design mapping (purple = leave
# participants out, gold = forecast later days). Checked for CVD separation
# (protan dE 28.7, tritan 22.4), normal-vision separation (dE 30.4) and >=3:1
# contrast on white, so the two are distinguishable in print and to colourblind
# readers without relying on hue alone (every panel also labels the design).
GROUP = "#5E4FA2"
TIME = "#B8860B"
ZERO = "#444444"
GRID = "#D9D9D9"

# Second validated pair, for the sensor contrast inside a faceted panel (blue =
# no sensing, orange = sensing added). protan dE 23.2, tritan 29.5, normal 30.6,
# both >=3:1 on white. Rows are also adjacent and bracketed, so the pairing does
# not rest on hue alone.
NOSENSOR = "#0F6CBD"
SENSOR = "#C8551F"

# Feature sets arranged so each set sits directly next to its +sensor twin. The
# first two have no sensor counterpart and stand alone. Within a pair the only
# difference is the three sensor blocks, so the gap between the two boxes IS the
# sensor increment.
# ---------------------------------------------------------------------------
# Feature-set vocabulary: the names, pairings, contrasts and key for the nine
# feature sets. Day of week is the only calendar feature, the intention
# contrast is the single likelihood item, and one set carries passive sensing
# with no calendar feature at all.
# ---------------------------------------------------------------------------
_S = "sensor_s0e7+sensor_s7e13+sensor_s13e22"

VOCAB = {
    "pair_groups": [
        # sensing alone leads: it is the weakest set, so it reads as the floor
        # the calendar and EMA sets are built up from.
        [_S],
        ["baseline_dow", "baseline_dow+" + _S],
        ["baseline_dow+ema_no_drink_intent", "baseline_dow+ema_no_drink_intent+" + _S],
        ["baseline_dow+ema_likelihood", "baseline_dow+ema_likelihood+" + _S],
        ["baseline_dow+ema_no_drink_intent+ema_drink_intent",
         "baseline_dow+ema_no_drink_intent+ema_drink_intent+" + _S],
    ],
    "feature_map": {
        _S: "sensor only",
        "baseline_dow": "dow",
        "baseline_dow+" + _S: "dow+sensor",
        "baseline_dow+ema_no_drink_intent": "dow+ema_nodrink",
        "baseline_dow+ema_no_drink_intent+" + _S: "dow+ema_nodrink+sensor",
        "baseline_dow+ema_likelihood": "dow+ema_likely",
        "baseline_dow+ema_likelihood+" + _S: "dow+ema_likely+sensor",
        "baseline_dow+ema_no_drink_intent+ema_drink_intent": "dow+ema_all",
        "baseline_dow+ema_no_drink_intent+ema_drink_intent+" + _S: "dow+ema_all+sensor",
    },
    "key": (
        "Feature-set names:  dow = day of week   |   ema_nodrink = EMA items other than drinking intentions\n"
        "ema_likely = the single self-rated likelihood item   |   ema_all = every EMA item   |   "
        "sensor = passive sensing (three daily time blocks)\n"
        "'sensor only' carries no calendar feature at all."
    ),
    "contrasts": [
        ("dow+ema_likely  ->  +sensor",
         "baseline_dow+ema_likelihood+" + _S, "baseline_dow+ema_likelihood"),
        ("dow+ema_nodrink  ->  +sensor",
         "baseline_dow+ema_no_drink_intent+" + _S, "baseline_dow+ema_no_drink_intent"),
        ("dow  ->  +sensor", "baseline_dow+" + _S, "baseline_dow"),
        ("dow+ema_all  ->  +sensor",
         "baseline_dow+ema_no_drink_intent+ema_drink_intent+" + _S,
         "baseline_dow+ema_no_drink_intent+ema_drink_intent"),
        ("dow+ema_nodrink  ->  +ema_all",
         "baseline_dow+ema_no_drink_intent+ema_drink_intent", "baseline_dow+ema_no_drink_intent"),
        ("dow+ema_likely  vs  dow+sensor",
         "baseline_dow+ema_likelihood", "baseline_dow+" + _S),
        ("sensor only  vs  dow+sensor", _S, "baseline_dow+" + _S),
    ],
}

# Filled in by select_vocabulary() before any figure is drawn.
PAIR_GROUPS, FEATURE_MAP, FEATURE_KEY, CONTRASTS, CENTRAL = [], {}, "", [], None


def select_vocabulary(columns):
    """Install the feature-set vocabulary, after checking the results use it.

    A results directory whose feature-set names are unknown is reported rather
    than plotted, because it would silently produce near-empty figures.
    """
    global PAIR_GROUPS, FEATURE_MAP, FEATURE_KEY, CONTRASTS, CENTRAL
    cols = set(columns)
    if not cols & set(VOCAB["feature_map"]):
        raise SystemExit(
            "none of the known feature-set names are in these results.\n"
            "Present: " + ", ".join(sorted(cols)[:6]) + " ...\n"
            "Add them to VOCAB in plot_results.py.")
    chosen = VOCAB
    PAIR_GROUPS = chosen["pair_groups"]
    FEATURE_MAP = chosen["feature_map"]
    FEATURE_KEY = chosen["key"]
    CONTRASTS = chosen["contrasts"]
    CENTRAL = CONTRASTS[0]
    missing = [f for f in FEATURE_MAP if f not in cols]
    print("feature sets: {0} of {1} present".format(
        len(FEATURE_MAP) - len(missing), len(FEATURE_MAP)))
    for f in missing:
        print("  absent from results: {0}".format(f))


# CENTRAL is set by select_vocabulary(); the central contrast differs by version.
N_FOLDS = 5


def short(features):
    """Short display name for a feature set; used by every figure."""
    return FEATURE_MAP[features]


def holm(pvals):
    """Holm-Bonferroni adjusted p-values, order preserved."""
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    m = len(pvals)
    out = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        out[i] = min(1.0, running)
    return out


def corrected_p(a, b, n_folds=5):
    """Nadeau-Bengio corrected resampled t-test over the cross-validation splits.

    The error term the repeated-CV design was built for. Its power depends
    heavily on the number of splits: at 10 repetitions it has 50 splits and
    df=49, but at 1 repetition it has 5 splits and df=4, where the variance
    inflation of 1/5 + 1/4 leaves almost nothing detectable.
    """
    from scipy import stats
    d = (a - b).dropna()
    n = len(d)
    if n < 3 or d.var(ddof=1) == 0:
        return float("nan")
    rho = 1.0 / n + 1.0 / (n_folds - 1)
    se = math.sqrt(rho * d.var(ddof=1))
    if se == 0:
        return float("nan")
    t = d.mean() / se
    return float(2.0 * stats.t.sf(abs(t), n - 1))


def paired_p(a, b):
    """Paired t-test over participants, who are the independent units here."""
    from scipy import stats
    d = (a - b).dropna()
    if len(d) < 3 or d.std(ddof=1) == 0:
        return float("nan")
    return float(stats.ttest_rel(a.dropna(), b.dropna())[1])


def stars(p):
    """Significance marker. 'ns' is printed, never left blank, so the reader can
    tell a non-significant contrast from one that was simply not tested."""
    if p != p:
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


# The contrasts the manuscript argues from, as (label, set A, set B); the plotted
# quantity is always A minus B. Labels use the same short names as every other
# figure: "->" reads as "with X added", "vs" as a straight comparison.
# How each metric is drawn. `reference` is the value that means "no predictive
# information", drawn as a dashed line: 0.5 for AUC, 0 for a correlation-type
# measure. `limits` pins the x axis where the metric has a natural range and is
# None where it does not (r2_oos is unbounded below, so it is left to autoscale).


def titled(outcome, text):
    """Figure title, led by the outcome so a reader never has to infer it."""
    return "{0}: {1}".format(outcome, text) if outcome else text[0].upper() + text[1:]


METRIC_SPEC = {
    "roc_auc": {
        "label": "Within-person AUC", "short": "AUC",
        "reference": 0.5, "reference_name": "chance",
        "limits": (0.33, 1.02), "ticks": [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    },
    "pearson": {
        "label": "Within-person Pearson correlation", "short": "r",
        "reference": 0.0, "reference_name": "no association",
        "limits": (-1.02, 1.02), "ticks": [-1.0, -0.5, 0.0, 0.5, 1.0],
    },
    # Kept so old runs still plot, but prefer "pearson": squaring folds a
    # negative correlation onto the positive axis, so a participant the model
    # ranked BACKWARDS scores the same as one it ranked equally well forwards.
    "r2_corr": {
        "label": "Within-person R\u00b2 (squared Pearson)", "short": "R\u00b2",
        "reference": 0.0, "reference_name": "no association",
        "limits": (-0.02, 1.02), "ticks": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
    },
    "spearman": {
        "label": "Within-person Spearman correlation", "short": "rho",
        "reference": 0.0, "reference_name": "no association",
        "limits": (-1.02, 1.02), "ticks": [-1.0, -0.5, 0.0, 0.5, 1.0],
    },
    "r2_oos": {
        "label": "Within-person out-of-sample R\u00b2", "short": "R\u00b2 (OOS)",
        "reference": 0.0, "reference_name": "person-mean baseline",
        "limits": None, "ticks": None,
    },
    "accuracy": {
        "label": "Within-person accuracy", "short": "accuracy",
        "reference": None, "reference_name": None,
        "limits": (0.0, 1.02), "ticks": [0.0, 0.25, 0.5, 0.75, 1.0],
    },
    "rmse": {
        "label": "Within-person RMSE (drinks)", "short": "RMSE",
        "reference": None, "reference_name": None,
        "limits": None, "ticks": None,
    },
}


def spec(metric):
    """Drawing spec for a metric, with a usable fallback for anything unlisted."""
    return METRIC_SPEC.get(metric, {
        "label": "Within-person {0}".format(metric), "short": metric,
        "reference": None, "reference_name": None, "limits": None, "ticks": None,
    })



def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group-results-dir", required=True)
    p.add_argument("--time-results-dir", default=None,
                   help="Temporal hold-out results. Omit to draw the "
                        "held-out-participants panel alone, which is what a "
                        "group-only sweep supports.")
    p.add_argument("--out-dir", default="docs/imgs")
    p.add_argument("--metric", default="roc_auc",
                   help="Per-participant metric to plot. roc_auc for a binary "
                        "outcome; pearson, spearman, r2_oos or rmse for a count "
                        "outcome (see alcoholmaml.utils.metrics).")
    p.add_argument("--outcome-label", default="",
                   help="Outcome name shown at the start of every figure title, "
                        "e.g. 'Any drinking (yes/no)'. Omitted when blank.")
    p.add_argument("--prefix", default="results",
                   help="Filename prefix, so figures from different outcomes can "
                        "share one directory (e.g. --prefix results_binge).")
    p.add_argument("--no-corrected-interval", action="store_true",
                   help="Omit the Nadeau-Bengio interval from the forest plot. "
                        "Applied automatically when the group arm has a single "
                        "repetition, where that interval rests on 5 splits and "
                        "is not worth drawing.")
    return p.parse_args()


def style():
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#666666",
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "figure.dpi": 110,
    })


def load_ppt(results_dir, metric):
    """One value per (features, pid), averaged over repetitions if present."""
    path = Path(results_dir) / "per_participant.csv"
    if not path.exists():
        sys.exit("missing {0}\nRun the matching aggregate_autogluon_*.py first.".format(path))
    df = pd.read_csv(path)
    if metric not in df.columns:
        sys.exit("{0} has no column '{1}'".format(path, metric))
    unmapped = sorted(set(df.features) - set(FEATURE_MAP))
    if unmapped:
        # Fail loudly rather than letting a feature set vanish from every panel.
        sys.exit("feature sets in the data but missing from FEATURE_MAP:\n  "
                 + "\n  ".join(unmapped))
    return df.groupby(["features", "pid"])[metric].mean().unstack(0)


def load_fold(results_dir, metric):
    """Split-level values aligned on (rep, fold); None when the design has none."""
    path = Path(results_dir) / "per_fold.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    return df.pivot_table(index=["rep", "fold"], columns="features", values=metric)


def ppt_ci(a, b):
    """Paired 95% CI over participants. Participants are independent units."""
    from scipy import stats
    d = (a - b).dropna()
    n = len(d)
    se = d.std(ddof=1) / math.sqrt(n)
    half = stats.t.ppf(0.975, n - 1) * se
    return d.mean(), d.mean() - half, d.mean() + half, n, float((d > 0).mean())


def corrected_ci(a, b, n_folds=N_FOLDS):
    """Nadeau-Bengio corrected resampled 95% CI over repeated-CV splits."""
    from scipy import stats
    d = (a - b).dropna()
    n = len(d)
    rho = 1.0 / n + 1.0 / (n_folds - 1)
    half = stats.t.ppf(0.975, n - 1) * math.sqrt(rho * d.var(ddof=1))
    return d.mean(), d.mean() - half, d.mean() + half, n


def save(fig, out_dir, stem):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "{0}.pdf".format(stem), bbox_inches="tight")
    fig.savefig(out_dir / "{0}.png".format(stem), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  wrote {0}.pdf / .png".format(out_dir / stem))


# ---------------------------------------------------------------- figure 1
def _pair_layout(available):
    """Row positions with each feature set beside its +sensor twin.

    Returns (rows, groups). rows is a list of (feature, y, is_sensor); groups is
    a list of (y_top, y_bottom, nosensor_feature, sensor_feature) for the pairs,
    used to draw the bracket and the within-pair delta.
    """
    rows, groups = [], []
    y = 0.0
    for members in PAIR_GROUPS:
        present = [f for f in members if f in available]
        if not present:
            continue
        ys = []
        for f in present:
            is_sensor = "sensor_" in f or f == "all"
            rows.append((f, -y, is_sensor))
            ys.append(-y)
            y += 1.0
        if len(present) == 2:
            groups.append((ys[0], ys[1], present[0], present[1]))
        y += 0.55           # visual gap between pairs
    return rows, groups


def fig_auc_by_feature_set(g_ppt, t_ppt, out_dir, metric, prefix="results",
                           n_reps=1, g_fold=None, outcome=""):
    sp = spec(metric)
    rows, groups = _pair_layout((set(g_ppt.columns) & set(t_ppt.columns) if t_ppt is not None else set(g_ppt.columns)))
    # Where the pair brackets and their labels sit, just past the data range.
    if sp["limits"]:
        _lo, _hi = sp["limits"]
    else:
        vals = [v for f, _, _ in rows for v in g_ppt[f].dropna().tolist()
                + (t_ppt[f].dropna().tolist() if t_ppt is not None else [])]
        _lo, _hi = min(vals), max(vals)
    _span = _hi - _lo
    bracket_x = (_hi + 0.015 * _span, _hi + 0.035 * _span, _hi + 0.055 * _span)
    panels = [(g_ppt, g_fold, GROUP,
               "Held-out participants  ({0} x 5-fold)".format(n_reps))]
    if t_ppt is not None:
        panels.append((t_ppt, None, TIME,
                       "Held-out later days  (70/30 within person)"))
    fig, axes = plt.subplots(1, len(panels),
                             figsize=(5.3 * len(panels), 5.8),
                             sharey=True, sharex=True, squeeze=False,
                             gridspec_kw={"wspace": 0.05})
    axes = list(axes[0])

    # The left panel is a repeated-CV design, so its significance comes from the
    # corrected resampled t-test over splits, the error term that design was
    # built for. The right panel has a single deterministic split and no such
    # error term exists for it, so it falls back to the paired test over
    # participants, who are independent units.
    for ax, (src, fold_src, title_colour, name) in zip(axes, panels):
        ax.set_axisbelow(True)
        ax.xaxis.grid(True)
        for f, yy, is_sensor in rows:
            # Hue encodes holdout type, as in the other figures. Within a panel the
            # +sensor row is the denser fill; pairing is also carried by adjacency
            # and the bracket, so it never rests on fill alone.
            colour = title_colour
            vals = src[f].dropna().values
            bp = ax.boxplot([vals], positions=[yy], vert=False, widths=0.62,
                            patch_artist=True, showfliers=False, whis=(5, 95))
            bp["boxes"][0].set(facecolor=colour, alpha=0.45 if is_sensor else 0.16,
                               edgecolor=colour, linewidth=1.1)
            for part in ("whiskers", "caps"):
                for ln in bp[part]:
                    ln.set(color=colour, linewidth=1.0)
            bp["medians"][0].set(color=colour, linewidth=1.9)
            ax.plot(vals.mean(), yy, "D", color=colour, markersize=4.2,
                    markeredgecolor="white", markeredgewidth=0.6, zorder=5)

        # within-pair increment, in a reserved right margin so nothing collides.
        # Positions are in data units, so they follow the metric's own range.
        bx0 = bracket_x[0]
        bx1 = bracket_x[1]
        tx = bracket_x[2]
        # Holm-adjusted across the four sensor contrasts in this panel.
        #
        # The left panel's test is the corrected resampled t-test over splits.
        # With a single repetition that is 5 splits at df=4 and a variance
        # inflation of 1/5 + 1/4, which cannot resolve differences of the size
        # these contrasts produce. Marking everything "ns" there would read as
        # evidence of no effect when it is only an absence of power, so no
        # markers are drawn. The right panel is unaffected: its test is over
        # participants and does not depend on the repetition count.
        if fold_src is not None and n_reps <= 1:
            raw_p = [float("nan")] * len(groups)
        elif fold_src is not None:
            raw_p = [corrected_p(fold_src[f_yes], fold_src[f_no])
                     for _, _, f_no, f_yes in groups]
        else:
            raw_p = [paired_p(src[f_yes], src[f_no]) for _, _, f_no, f_yes in groups]
        adj_p = holm([p if p == p else 1.0 for p in raw_p])
        for (y_top, y_bot, f_no, f_yes), p_adj, p_raw in zip(groups, adj_p, raw_p):
            delta = src[f_yes].mean() - src[f_no].mean()
            ymid = (y_top + y_bot) / 2.0
            ax.plot([bx0, bx1, bx1, bx0], [y_top, y_top, y_bot, y_bot],
                    color="#999999", linewidth=0.8, clip_on=False)
            mark = stars(p_adj if p_raw == p_raw else float("nan"))
            ax.annotate("{0:+.3f}".format(delta), (tx, ymid - 0.17),
                        annotation_clip=False, fontsize=7.6, va="center",
                        color=title_colour)
            ax.annotate(mark, (tx, ymid + 0.26), annotation_clip=False,
                        fontsize=7.4, va="center",
                        color=title_colour if mark != "ns" else "#888888")

        if sp["reference"] is not None:
            ax.axvline(sp["reference"], linestyle="--", color=ZERO, linewidth=0.9)
        ax.set_xlabel(sp["label"])
        ax.set_title(name, loc="left", color=title_colour, fontsize=9.5)

    if sp["reference"] is not None:
        axes[0].text(sp["reference"], rows[0][1] + 0.62, " " + sp["reference_name"],
                     color=ZERO, fontsize=7.6, va="bottom")
    axes[0].set_yticks([yy for _, yy, _ in rows])
    axes[0].set_yticklabels([FEATURE_MAP[f] for f, _, _ in rows])
    axes[0].set_ylim(rows[-1][1] - 0.9, rows[0][1] + 0.9)
    if sp["limits"]:
        lo, hi = sp["limits"]
        # reserve a right margin in data units for the paired-difference brackets
        axes[0].set_xlim(lo, hi + 0.17 * (hi - lo))
        if sp["ticks"]:
            axes[0].set_xticks(sp["ticks"])
    else:
        lo, hi = axes[0].get_xlim()
        axes[0].set_xlim(lo, hi + 0.22 * (hi - lo))
    # Placed on the figure, above the panels: inside the axes it collided with
    # the reference line at low values of the metric.
    fig.legend(handles=[
        Patch(facecolor="#777777", alpha=0.16, edgecolor="#777777", label="no sensing"),
        Patch(facecolor="#777777", alpha=0.45, edgecolor="#777777", label="+ passive sensing")],
        loc="upper right" if len(panels) > 1 else "upper left",
        bbox_to_anchor=(1.0, 1.045) if len(panels) > 1 else (0.0, 1.045),
        ncol=2, fontsize=8.5)

    fig.suptitle(titled(outcome, "per-participant {0} by feature set".format(sp["short"])),
                 x=0.005, y=1.02 if len(panels) > 1 else 1.105,
                 ha="left", fontsize=11)
    fig.text(0.0, -0.01,
             "Box = IQR, whiskers = 5th-95th percentile, diamond = mean; one value per participant" + ("" if n_reps == 1 else ", averaged over the {0} repetitions{1}".format(n_reps, " in the left panel" if len(panels) > 1 else "")) + ".\nFeature sets are paired so each sits directly above its +sensor twin; "
             "the bracketed number is that pair's difference in mean {0}.\n{4}{1}\n"
             "{5}*** p<.001   ** p<.01   * p<.05   ns = not significant.\n\n{2}".format(
                 sp["short"],
                 " Dashed line = {0}.".format(sp["reference_name"])
                 if sp["reference"] is not None else "",
                 FEATURE_KEY, n_reps * 5,
                 _unpaired_note(rows, groups),
                 (("Significance of each pair difference, Holm-adjusted across the sensor contrasts: "
                   "Nadeau-Bengio corrected\nresampled t-test over the {0} cross-validation splits.\n"
                   if len(panels) == 1 else
                   "Significance of each pair difference, Holm-adjusted across the four sensor contrasts in that panel: "
                   "LEFT = Nadeau-Bengio\ncorrected resampled t-test over the {0} cross-validation splits; RIGHT = paired "
                   "t-test over participants, since a single deterministic\nsplit has no resampling error term.\n"
                   )).format(n_reps * 5)
                 if n_reps > 1 else
                 ("Significance is shown for the RIGHT panel only: paired t-test over participants, Holm-adjusted across "
                  "the four sensor contrasts.\nThe left panel's test is the corrected resampled t-test, which with a single "
                  "repetition rests on 5 splits at df=4 and cannot resolve\ndifferences of this size.\n")),
             fontsize=7.2, color="#555555", va="top")
    save(fig, out_dir, prefix + "_by_feature_set")


def _unpaired_note(rows, groups):
    """Name the rows that have no +sensor twin, since which ones they are
    depends on the feature-set vocabulary rather than being fixed."""
    paired = {f for _, _, a, b in [(None, None, g[2], g[3]) for g in groups] for f in (a, b)}
    lone = [FEATURE_MAP[f] for f, _, _ in rows if f not in paired]
    if not lone:
        return ""
    if len(lone) == 1:
        return "'{0}' has no non-sensing counterpart.".format(lone[0])
    return "{0} have no non-sensing counterpart.".format(
        ", ".join("'{0}'".format(x) for x in lone))


# ---------------------------------------------------------------- figure 2
def fig_contrast_forest(g_ppt, g_fold, t_ppt, out_dir, metric,
                        prefix="results", show_corrected=True, outcome=""):
    sp = spec(metric)
    rows = []
    for label, a, b in CONTRASTS:
        gm, glo, ghi, gn, gpct = ppt_ci(g_ppt[a], g_ppt[b])
        if show_corrected:
            cm, clo, chi, _ = corrected_ci(g_fold[a], g_fold[b])
        else:
            clo = chi = float("nan")
        if t_ppt is not None:
            tm, tlo, thi, tn, tpct = ppt_ci(t_ppt[a], t_ppt[b])
        else:
            tm = tlo = thi = tpct = float("nan")
            tn = 0
        rows.append((label, gm, glo, ghi, clo, chi, gpct, tm, tlo, thi, tpct, gn, tn))

    y = np.arange(len(rows))[::-1]
    which_panels = ["group"] + (["time"] if t_ppt is not None else [])
    fig, axes = plt.subplots(1, len(which_panels),
                             figsize=(5.2 * len(which_panels), 4.3),
                             sharey=True, squeeze=False,
                             gridspec_kw={"wspace": 0.06})
    axes = list(axes[0])

    for ax, which in zip(axes, which_panels):
        ax.set_axisbelow(True)
        ax.xaxis.grid(True)
        ax.axvline(0.0, color=ZERO, linewidth=1.0)
        for i, r in enumerate(rows):
            yy = y[i]
            if which == "group":
                m, lo, hi, clo, chi = r[1], r[2], r[3], r[4], r[5]
                # outer whisker = corrected resampled interval (split-level),
                # inner = participant-level interval; see caption
                if clo == clo:      # nan when the corrected interval is suppressed
                    ax.plot([clo, chi], [yy, yy], color=GROUP, linewidth=1.0, alpha=0.55)
                    ax.plot([clo, clo], [yy - .14, yy + .14], color=GROUP, lw=1.0, alpha=0.55)
                    ax.plot([chi, chi], [yy - .14, yy + .14], color=GROUP, lw=1.0, alpha=0.55)
                ax.plot([lo, hi], [yy, yy], color=GROUP, linewidth=2.6)
                ax.plot(m, yy, "o", color=GROUP, markersize=6,
                        markeredgecolor="white", markeredgewidth=0.8, zorder=5)
                xr = chi if chi == chi else hi
            else:
                m, lo, hi = r[7], r[8], r[9]
                ax.plot([lo, hi], [yy, yy], color=TIME, linewidth=2.6)
                ax.plot(m, yy, "o", color=TIME, markersize=6,
                        markeredgecolor="white", markeredgewidth=0.8, zorder=5)
                xr = hi
            ax.annotate("{0:+.3f}".format(m),
                        (xr, yy), xytext=(5, 0), textcoords="offset points",
                        fontsize=7.4, va="center", color="#444444")
        ax.set_xlabel("Difference in within-person {0}".format(sp["short"]))
    axes[0].set_title("Held-out participants", loc="left", color=GROUP)
    if len(axes) > 1:
        axes[1].set_title("Held-out later days", loc="left", color=TIME)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([r[0] for r in rows])
    for ax in axes:
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo, hi + 0.16 * (hi - lo))   # room for the annotations

    fig.suptitle(titled(outcome, "paired feature-set contrasts (A minus B), 95% confidence intervals"),
                 x=0.005, ha="left", fontsize=11)
    _corr_note = (
        "Thin bar, left panel only = Nadeau-Bengio corrected resampled interval over the cross-validation splits, the wider "
        "and more\nconservative error term; the temporal design has a single deterministic split, so none exists for it. "
        if show_corrected else
        "Only the participant-level interval is drawn: with a single repetition the corrected resampled interval rests on "
        "5 splits and is\ntoo coarse to be informative. ")
    fig.text(0.0, -0.02,
             "Thick bar = paired interval over participants, who are independent units (n = {0} left, {1} right). "
             "{2}The share of\nparticipants each contrast favours is in the win-matrix figure.".format(
                 int(rows[0][11]) if len(rows[0]) > 11 else len(g_ppt),
                 int(rows[0][12]) if len(rows[0]) > 12 else len(t_ppt),
                 _corr_note) + "\n\n" + FEATURE_KEY,
             fontsize=7.2, color="#555555", va="top")
    save(fig, out_dir, prefix + "_contrast_forest")


# ---------------------------------------------------------------- figure 3
def fig_sensor_increment(g_ppt, t_ppt, out_dir, metric, prefix="results", outcome=""):
    sp = spec(metric)
    label, a, b = CENTRAL
    panels = [(g_ppt, GROUP, "Held-out participants")]
    if t_ppt is not None:
        panels.append((t_ppt, TIME, "Held-out later days"))
    fig, axes = plt.subplots(1, len(panels),
                             figsize=(4.5 * len(panels), 3.5),
                             sharey=True, squeeze=False,
                             gridspec_kw={"wspace": 0.12})
    axes = list(axes[0])
    for ax, (src, colour, name) in zip(axes, panels):
        d = (src[a] - src[b]).dropna()
        ax.set_axisbelow(True)
        ax.yaxis.grid(True)
        ax.hist(d, bins=28, color=colour, alpha=0.55, edgecolor="white", linewidth=0.6)
        ax.axvline(0.0, color=ZERO, linewidth=1.2)
        ax.axvline(d.mean(), color=colour, linewidth=1.8, linestyle="--")
        ax.set_title("{0}\nmean {1:+.4f},  {2:.0f}% improve,  dz = {3:.2f}".format(
            name, d.mean(), 100 * (d > 0).mean(), d.mean() / d.std(ddof=1)),
            loc="left", fontsize=9, pad=8)
        ax.set_xlabel("Change in within-person {0}".format(sp["short"]))
    axes[0].set_ylabel("Participants")
    # Name the base set from CENTRAL rather than hardcoding it, so the title
    # cannot drift from the data.
    fig.suptitle(titled(outcome, "effect of adding passive sensing to " + short(b)),
                 x=0.005, y=1.16, ha="left", fontsize=11)
    fig.text(0.0, -0.04,
             "One value per participant. Solid line = no change, dashed = mean. A positive value means sensing helped that person. "
             "Note the panels use\nDIFFERENT x scales: the temporal spread is genuinely about four times wider, because each participant has only ~26 held-out days "
             "there.\nIn both designs the distribution straddles zero, so the mean increment is reliably positive but small next to its "
             "person-to-person variation.\n\n" + FEATURE_KEY,
             fontsize=7.2, color="#555555", va="top")
    save(fig, out_dir, prefix + "_sensor_increment")


# ---------------------------------------------------------------- figure 4
def fig_pair_win_matrix(g_ppt, t_ppt, out_dir, metric, prefix="results", outcome=""):
    """Ported from plot_pair_heatmap() in a retired Quarto comparison report.

    One panel per design, each an upper triangle. Cell (row, column) is the
    share of participants whose score under the COLUMN feature set is strictly
    higher than under the ROW set. Blue means the column set won, red the row
    set. Exact ties count in n but as a win for neither side.
    """
    order = [f for grp in PAIR_GROUPS for f in grp if f in g_ppt.columns]
    labels = [short(f) for f in order]
    k = len(order)
    # Upper triangle only, so the last row and first column are always empty.
    row_labels, col_labels = labels[:-1], labels[1:]

    panels = [(g_ppt, GROUP, "Held-out participants", True)]
    if t_ppt is not None:
        panels.append((t_ppt, TIME, "Held-out later days", False))
    fig, axes = plt.subplots(1, len(panels),
                             figsize=(6.7 * len(panels), 6.2), squeeze=False,
                             gridspec_kw={"wspace": 0.10})
    axes = list(axes[0])
    im = None
    for ax, (src, title_colour, name, show_rows) in zip(axes, panels):
        mat = np.full((k - 1, k - 1), np.nan)
        ns = []
        for i in range(k):
            for j in range(i + 1, k):
                d = (src[order[j]] - src[order[i]]).dropna()
                mat[i, j - 1] = float((d > 0).mean())
                ns.append(len(d))
        im = ax.imshow(mat, cmap="RdBu", vmin=0.0, vmax=1.0)
        for i in range(k - 1):
            for j in range(k - 1):
                if np.isnan(mat[i, j]):
                    continue
                shade = "white" if abs(mat[i, j] - 0.5) > 0.33 else "#222222"
                ax.text(j, i, "{0:.2f}".format(mat[i, j]), ha="center",
                        va="center", fontsize=7.6, color=shade)
        ax.set_xticks(range(k - 1))
        ax.set_yticks(range(k - 1))
        ax.set_xticklabels(col_labels, rotation=40, ha="right", fontsize=7.4)
        # Both panels share the row order, so only the left one is labelled;
        # labelling the right one prints over the left panel's cells.
        ax.set_yticklabels(row_labels if show_rows else [], fontsize=7.4)
        ax.set_xticks(np.arange(-0.5, k - 1, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, k - 1, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.2)
        ax.tick_params(which="minor", length=0)
        n_note = ("n = {0}".format(ns[0]) if len(set(ns)) == 1
                  else "n = {0}-{1}".format(min(ns), max(ns)))
        ax.set_title("{0}   ({1} per pair)".format(name, n_note),
                     loc="left", color=title_colour, fontsize=9.5)

    cb = fig.colorbar(im, ax=axes, fraction=0.022, pad=0.02)
    cb.set_label("P(column feature set beats row feature set)", fontsize=8)
    cb.ax.tick_params(labelsize=7.5)

    fig.suptitle(titled(outcome, "share of participants for whom one feature set beats another"),
                 x=0.005, y=1.02, ha="left", fontsize=11)
    fig.text(0.0, -0.12,
             "Each cell is the share of participants whose within-person {0} is STRICTLY higher under the COLUMN feature set "
             "than under the ROW set.\nBlue means the column set won, red means the row set won, white is an even split. "
             "The four sensor contrasts lie immediately next to\nthe diagonal.\n\n{1}".format(
                 spec(metric)["short"], FEATURE_KEY),
             fontsize=7.2, color="#555555", va="top")
    save(fig, out_dir, prefix + "_pair_win_matrix")


def main():
    args = parse_args()
    style()
    # The vocabulary has to be chosen before load_ppt runs, because load_ppt
    # validates the feature names against FEATURE_MAP.
    _fs_path = Path(args.group_results_dir) / "per_participant.csv"
    if not _fs_path.exists():
        sys.exit("missing {0}\nRun aggregate_autogluon_group.py first.".format(_fs_path))
    select_vocabulary(pd.read_csv(_fs_path, usecols=["features"]).features.unique())

    g_ppt = load_ppt(args.group_results_dir, args.metric)
    t_ppt = (load_ppt(args.time_results_dir, args.metric)
             if args.time_results_dir else None)
    g_fold = load_fold(args.group_results_dir, args.metric)
    if g_fold is None:
        sys.exit("{0} has no per_fold.csv; run aggregate_autogluon_group.py "
                 "first.".format(args.group_results_dir))

    # The corrected interval is only worth drawing with several repetitions. With
    # one it rests on 5 splits at df=4 and is too coarse to mean anything.
    n_reps = len(set(i[0] for i in g_fold.index))
    show_corrected = (n_reps > 1) and not args.no_corrected_interval
    if not show_corrected:
        print("note: corrected resampled interval omitted ({0} repetition(s))".format(n_reps))

    if t_ppt is None:
        print("no --time-results-dir: drawing the held-out-participants panel only")
        print("group: {0} ppts x {1} feature sets".format(len(g_ppt), g_ppt.shape[1]))
    else:
        common = [f for f in FEATURE_MAP if f in g_ppt.columns and f in t_ppt.columns]
        if len(common) != len(FEATURE_MAP):
            print("note: {0} of {1} feature sets present in both designs".format(
                len(common), len(FEATURE_MAP)))
        print("group: {0} ppts x {1} feature sets   time: {2} ppts".format(
            len(g_ppt), g_ppt.shape[1], len(t_ppt)))

    print("metric: {0}".format(args.metric))
    out_dir = Path(args.out_dir)
    fig_auc_by_feature_set(g_ppt, t_ppt, out_dir, args.metric, args.prefix,
                           n_reps, g_fold, args.outcome_label)
    fig_contrast_forest(g_ppt, g_fold, t_ppt, out_dir, args.metric,
                        args.prefix, show_corrected, args.outcome_label)
    fig_sensor_increment(g_ppt, t_ppt, out_dir, args.metric, args.prefix,
                         args.outcome_label)
    fig_pair_win_matrix(g_ppt, t_ppt, out_dir, args.metric, args.prefix,
                        args.outcome_label)


if __name__ == "__main__":
    main()
