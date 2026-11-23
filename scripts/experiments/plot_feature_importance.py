"""Permutation feature importance for one feature set, averaged over folds.

Reads the per-fold CSVs that autogluon_holdout_group.py writes under
<results-dir>/feature_importance/ when a run used --feature-importance, and
draws two panels:

  left   the top-N individual features, mean importance across folds with the
         spread across folds as an error bar, coloured by sensor domain
  right  total importance by domain and by time-of-day window, which is the
         level most readers will reason about

Importance is permutation importance measured on the held-out participants:
the drop in score when that column is shuffled. It can be negative, meaning
the model did better without the column on those folds, and negative values
are drawn rather than clipped so that noise around zero stays visible.

Importance is per column, so a feature computed in three windows is three
columns. The right panel is where the per-sensor picture is, since it sums
those back together.

Usage:
    python -m scripts.experiments.plot_feature_importance \
        --results-dir outputs/autogluon_holdout_group_v2b_fi/<timestamp> \
        --out-dir docs/imgs --prefix results_fi \
        --outcome-label "any drinking"
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

WINDOWS = {"s0e7": "12am-7am", "s7e13": "7am-1pm", "s13e22": "1pm-10pm"}
DOMAINS = {
    "activity_recognition": "Activity",
    "battery": "Battery",
    "calls": "Calls",
    "locations": "Location",
    "screen": "Screen",
    "wifi": "Wi-Fi",
}
# Colourblind-safe, distinguishable in greyscale by ordering.
DOMAIN_COLOUR = {
    "Activity": "#4C72B0", "Battery": "#DD8452", "Calls": "#55A868",
    "Location": "#C44E52", "Screen": "#8172B3", "Wi-Fi": "#937860",
    "Other": "#999999",
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", required=True,
                   help="run directory holding feature_importance/")
    p.add_argument("--out-dir", default="docs/imgs")
    p.add_argument("--prefix", default="results_fi")
    p.add_argument("--outcome-label", default="")
    p.add_argument("--top", type=int, default=25,
                   help="features shown in the left panel (default 25)")
    return p.parse_args()


def decompose(col):
    """(domain, window, short label) for a sensor column name.

    Names run phone_<domain>_<provider>_<metric>_<window>, with an optional
    _missing suffix on the end for the indicator column. The window therefore
    sits second-to-last on those, not last, so strip _missing before looking
    for it or every indicator lands in a spurious "whole day" bucket.
    """
    col_body, flag = col, False
    if col_body.endswith("_missing"):
        col_body, flag = col_body[: -len("_missing")], True
    window = "whole day"
    for suffix, pretty in WINDOWS.items():
        if col_body.endswith("_" + suffix):
            window = pretty
            col_body = col_body[: -(len(suffix) + 1)]
            break
    domain = "Other"
    for key, pretty in DOMAINS.items():
        if key in col_body:
            domain = pretty
            break
    short = re.sub(r"^phone_[a-z_]*?_(rapids|doryab)_", "", col_body)
    if flag:
        short += " [missing flag]"
    return domain, window, short


def load(results_dir):
    fi_dir = Path(results_dir) / "feature_importance"
    files = sorted(fi_dir.glob("*.csv"))
    if not files:
        sys.exit("no CSVs in {0}\nRun the sweep with --feature-importance, then "
                 "fetch it (remote_fetch.sh brings feature_importance/ down).".format(fi_dir))
    frames, long = [], []
    for f in files:
        d = pd.read_csv(f, index_col=0)
        if "importance" not in d.columns:
            sys.exit("{0} has no 'importance' column".format(f.name))
        frames.append(d["importance"].rename(f.stem))
        rec = d.copy()
        rec.insert(0, "fold_file", f.stem)
        rec.index.name = "feature"
        long.append(rec)
    wide = pd.concat(frames, axis=1)
    print("{0} fold file(s), {1} features".format(wide.shape[1], wide.shape[0]))
    return wide, pd.concat(long)


def main():
    args = parse_args()
    wide, long = load(args.results_dir)
    n_folds = wide.shape[1]

    # Two different uncertainties, kept side by side because they answer
    # different questions and differ by a factor of two or more in practice.
    #   sd_across_folds  spread of the per-fold means over the k folds. Each
    #                    fold is a different model on different training and
    #                    held-out participants, so this carries model and
    #                    sample variation. This is what the figure draws.
    #   ag_stddev_mean   AutoGluon's own stddev, averaged over folds: shuffle
    #                    to shuffle noise WITHIN a fold, with the fitted model
    #                    and the held-out sample held fixed. Narrower, and not
    #                    the right width for a claim about sensing in general.
    stats = pd.DataFrame({
        "mean": wide.mean(axis=1),
        "sd_across_folds": wide.std(axis=1, ddof=1) if n_folds > 1 else np.nan,
        "n_folds": wide.notna().sum(axis=1),
    })
    for col, name in (("stddev", "ag_stddev_mean"), ("p_value", "ag_p_value_mean")):
        if col in long.columns:
            stats[name] = long.groupby("feature")[col].mean()
    # t interval across folds, the honest one at this sample size (k folds, df k-1)
    stats["se_across_folds"] = stats["sd_across_folds"] / np.sqrt(stats["n_folds"])
    if n_folds > 1:
        TWO_SIDED_95 = {1: float("nan"), 2: 12.706, 3: 4.303, 4: 3.182,
                        5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306,
                        10: 2.262, 11: 2.228}
        try:
            from scipy import stats as _st
            tcrit = _st.t.ppf(0.975, stats["n_folds"] - 1)
        except ImportError:
            tcrit = stats["n_folds"].map(lambda k: TWO_SIDED_95.get(k, 1.96))
        se = stats["se_across_folds"]
        stats["ci95_lo"] = stats["mean"] - tcrit * se
        stats["ci95_hi"] = stats["mean"] + tcrit * se
    meta = pd.DataFrame([decompose(c) for c in stats.index],
                        index=stats.index, columns=["domain", "window", "short"])

    # Domain x window totals, summed WITHIN each fold first and only then
    # varied across folds. Summing the per-column SDs instead would assume the
    # columns move independently, which they do not: a fold whose model leaned
    # on screen features has every screen column up together, so the per-fold
    # sum is the only thing that carries that covariance correctly.
    cm = meta.reindex(wide.index)
    cell = wide.groupby([cm["domain"], cm["window"]]).sum(min_count=1)
    cells = pd.DataFrame({
        "mean": cell.mean(axis=1),
        "sd_across_folds": cell.std(axis=1, ddof=1) if n_folds > 1 else np.nan,
        "n_cols": wide.groupby([cm["domain"], cm["window"]]).size(),
    })
    cells["se_across_folds"] = cells["sd_across_folds"] / np.sqrt(n_folds)
    if n_folds > 1:
        se = cells["se_across_folds"]
        tc = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571,
              7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}.get(n_folds, 1.96)
        cells["ci95_lo"], cells["ci95_hi"] = cells["mean"] - tc * se, cells["mean"] + tc * se
    cells.sort_values("mean", ascending=False).to_csv(
        Path(args.results_dir) / "feature_importance_domain_summary.csv")

    stats = stats.join(meta).sort_values("mean", ascending=False)
    stats.to_csv(Path(args.results_dir) / "feature_importance_summary.csv")
    long.to_csv(Path(args.results_dir) / "feature_importance_by_fold.csv")

    plt.rcParams.update({
        "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": "#E6E6E6", "figure.dpi": 150,
    })
    top = stats.head(args.top).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, max(5.0, 0.30 * len(top))),
                             gridspec_kw={"width_ratios": [1.45, 1.0], "wspace": 0.34})

    # ---- left: individual features ------------------------------------
    ax = axes[0]
    ax.set_axisbelow(True)
    ax.xaxis.grid(True)
    y = np.arange(len(top))
    ax.barh(y, top["mean"], color=[DOMAIN_COLOUR[d] for d in top["domain"]],
            alpha=0.9, height=0.74)
    if n_folds > 1:
        ax.errorbar(top["mean"], y, xerr=top["se_across_folds"], fmt="none",
                    ecolor="#444444", elinewidth=0.9, capsize=2.0)
    ax.axvline(0.0, color="#555555", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(["{0} \u00b7 {1}  ({2})".format(d, s, w)
                        for d, s, w in zip(top["domain"], top["short"], top["window"])],
                       fontsize=7.4)
    ax.set_ylim(-0.8, len(top) - 0.2)
    ax.set_xlabel("Drop in AUC when the column is shuffled")
    ax.set_title("Top {0} columns".format(len(top)), loc="left")

    # ---- right: domain x window ---------------------------------------
    ax = axes[1]
    ax.set_axisbelow(True)
    ax.xaxis.grid(True)
    order = [d for d in DOMAIN_COLOUR if d in set(stats["domain"])]
    wins = [w for w in list(WINDOWS.values()) + ["whole day"]
            if w in set(stats["window"])]
    h = 0.8 / max(1, len(wins))
    yy = np.arange(len(order))
    for i, w in enumerate(wins):
        vals = [cells["mean"].get((d, w), np.nan) for d in order]
        errs = [cells["se_across_folds"].get((d, w), np.nan) for d in order]
        yoff = yy + (i - (len(wins) - 1) / 2) * h
        ax.barh(yoff, vals, height=h * 0.92, label=w,
                alpha=min(1.0, 0.62 + 0.12 * i),
                color=[DOMAIN_COLOUR[d] for d in order])
        if n_folds > 1:
            ax.errorbar(vals, yoff, xerr=errs, fmt="none", ecolor="#444444",
                        elinewidth=0.8, capsize=1.8)
    ax.axvline(0.0, color="#555555", linewidth=1.0)
    ax.set_yticks(yy)
    ax.set_yticklabels(order)
    ax.invert_yaxis()
    ax.set_xlabel("Summed importance across that domain's columns")
    ax.set_title("By sensor domain and time of day", loc="left")
    handles = [matplotlib.patches.Patch(facecolor="#555555",
                                        alpha=min(1.0, 0.62 + 0.12 * i), label=w)
               for i, w in enumerate(wins)]
    ax.legend(handles=handles, title="window (shade)", fontsize=7.4,
              title_fontsize=7.4, loc="lower right", frameon=False)

    head = "permutation feature importance, passive sensing alone"
    if args.outcome_label:
        head = "{0}: {1}".format(args.outcome_label, head)
    fig.suptitle(head, x=0.005, y=1.012, ha="left", fontsize=11)
    fig.text(0.0, -0.015,
             "Permutation importance on the held-out participants, averaged over "
             "{0} fold(s); error bars are the standard error across folds.\n"
             "A value is the drop in AUC when that single column is shuffled, so "
             "negative means the model scored better without it: the zero line is "
             "the reference, not the floor.\nImportance is per column, so a sensor "
             "measured in three windows contributes three columns; the right panel "
             "sums them back together by domain.".format(n_folds),
             fontsize=7.2, color="#555555", va="top")

    # Default margins leave ~12% of a tall figure blank above the panels, which
    # bbox_inches="tight" keeps because the suptitle sits above it.
    fig.subplots_adjust(top=0.945, bottom=0.075)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / "{0}_feature_importance.{1}".format(args.prefix, ext),
                    bbox_inches="tight")
    plt.close(fig)
    print("  wrote {0}/{1}_feature_importance.png / .pdf".format(out_dir, args.prefix))
    print("  wrote {0}/feature_importance_summary.csv".format(args.results_dir))
    print("  wrote {0}/feature_importance_by_fold.csv".format(args.results_dir))
    print("  wrote {0}/feature_importance_domain_summary.csv".format(args.results_dir))
    print("\ntop 8 columns:")
    for name, r in stats.head(8).iterrows():
        print("  {0:+.4f}  {1:<44} {2} / {3}".format(
            r["mean"], r["short"][:44], r["domain"], r["window"]))


if __name__ == "__main__":
    main()
