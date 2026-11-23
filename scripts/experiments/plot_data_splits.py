"""
Generate a 2x2 schematic of how data is split for training vs held-out evaluation,
across {group holdout, time holdout} x {AutoGluon, custom methods}.

Colours:
  blue   = training data (population; no per-person adaptation)
  orange = support / personalization slice (target's own earlier data)
  red    = held-out evaluation (scored)

Writes five figures to docs/imgs/, each as .pdf and .png. The .png files are
embedded by docs/personalization_methods.md, so re-render that after changing
any figure here:
  data_splits      — the 2x2 schematic above
  method_data_use  — per-method timelines (which slice each method trains on)
  cv_scheme        — outer CV scheme
  group_inner_cv   — inner HPO folds within the group design
  time_cv          — the temporal 3-slice split

Usage:  python -m scripts.experiments.plot_data_splits
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch

TRAIN  = "#4E79A7"   # blue
SUPPORT = "#F28E2B"  # orange
EVAL   = "#E15759"   # red

N_PPTS   = 6         # participants drawn per panel
EARLY    = 0.70      # early-window fraction for the time panels / support share (schematic)
GRP_SUP  = 0.30      # custom group_cv support fraction (earliest days of held-out ppt)
N_HELD   = 2         # held-out participants in the group panels (bottom rows)

# --- per-method schematics (Figure-1-style timelines, amended per method) ---
UNUSED = "#CCCCCC"   # grey: slice not used
# Per custom method, how the two designs colour the slices:
#   group_pop      : fill for the population rows (other participants' full sequence)
#   group_support  : fill for the held-out target's support slice (early 30%)
#   time_early     : fill for every participant's early window
#   time_adapt     : draw an orange "per-person adaptation" underline on the early window
#   time_ok        : method is run in the time design (joint is not)
CUSTOM = [
    # name,               group_pop, group_support, time_early, time_adapt, time_ok, note
    ("pretrained_0step",  TRAIN,     UNUSED,        TRAIN,      False,      True,
     "pooled model; NO per-person step"),
    ("joint",             TRAIN,     TRAIN,         None,       False,      False,
     "target support folded into the training pool"),
    ("pretrained_1step",  TRAIN,     SUPPORT,       TRAIN,      True,       True,
     "standard pretrain, then 1 gradient step on support"),
    ("maml",              TRAIN,     SUPPORT,       TRAIN,      True,       True,
     "meta-learned init, then 1 inner step on support"),
    ("adam_scratch",      UNUSED,    SUPPORT,       SUPPORT,    False,      True,
     "per-person from scratch; no population"),
]


def _bar(ax, y, x0, x1, colour):
    ax.add_patch(Rectangle((x0, y + 0.1), x1 - x0, 0.8, facecolor=colour,
                           edgecolor="white", linewidth=0.8))


def _panel(ax, title, kind, method):
    """kind: 'group' | 'time';  method: 'autogluon' | 'custom'"""
    for p in range(N_PPTS):
        y = N_PPTS - 1 - p          # draw ppt 0 at top
        held = p >= (N_PPTS - N_HELD)   # bottom N_HELD rows are the held-out group

        if kind == "group":
            if not held:                        # training participants: whole sequence trains
                _bar(ax, y, 0, 1, TRAIN)
            else:                               # held-out participants
                if method == "autogluon":       # entire sequence scored (no support)
                    _bar(ax, y, 0, 1, EVAL)
                else:                           # custom: early support + later query
                    _bar(ax, y, 0, GRP_SUP, SUPPORT)
                    _bar(ax, y, GRP_SUP, 1, EVAL)
        else:  # time: split every participant by time
            if method == "autogluon":           # early trains, late scored
                _bar(ax, y, 0, EARLY, TRAIN)
                _bar(ax, y, EARLY, 1, EVAL)
            else:                               # custom: early trains (blue) + per-person
                _bar(ax, y, 0, EARLY, TRAIN)    # adaptation accent (orange underline); late scored
                ax.add_patch(Rectangle((0, y + 0.0), EARLY, 0.12, facecolor=SUPPORT, edgecolor="none"))
                _bar(ax, y, EARLY, 1, EVAL)

    # group panels: separator + labels for the people split
    if kind == "group":
        ax.axhline(N_HELD, color="black", linewidth=1.0, linestyle="--")
        ax.text(1.02, (N_HELD + N_PPTS) / 2, "training\nparticipants",
                va="center", ha="left", fontsize=8)
        ax.text(1.02, N_HELD / 2, "held-out\nparticipants",
                va="center", ha="left", fontsize=8, color=EVAL)
    else:
        ax.text(EARLY / 2, N_PPTS + 0.15, "early (time)", va="bottom", ha="center", fontsize=8)
        ax.text((1 + EARLY) / 2, N_PPTS + 0.15, "late", va="bottom", ha="center", fontsize=8)

    ax.set_xlim(0, 1.28)
    ax.set_ylim(0, N_PPTS + 0.6)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_yticks([])
    ax.set_xticks([])
    ax.set_ylabel("participants", fontsize=8)
    ax.set_xlabel("time  (each row = one participant's day sequence)", fontsize=8)
    for s in ax.spines.values():
        s.set_visible(False)


def main() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2))

    _panel(axes[0][0], "GROUP holdout  -  AutoGluon", "group", "autogluon")
    _panel(axes[0][1], "GROUP holdout  -  custom methods", "group", "custom")
    _panel(axes[1][0], "TIME holdout  -  AutoGluon", "time", "autogluon")
    _panel(axes[1][1], "TIME holdout  -  custom methods", "time", "custom")

    # Row / column framing text
    fig.text(0.5, 0.965, "How data is split: training vs held-out evaluation",
             ha="center", fontsize=13, fontweight="bold")
    fig.text(0.5, 0.02,
             "GROUP = split by PEOPLE (some participants held out).   "
             "TIME = split by TIME (each person's late window held out).",
             ha="center", fontsize=9)

    legend = [
        Patch(facecolor=TRAIN,   label="Train (population; no per-person adaptation)"),
        Patch(facecolor=SUPPORT, label="Support (personalize to the target; custom only)"),
        Patch(facecolor=EVAL,    label="Held-out evaluation (scored)"),
    ]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.945),
               ncol=3, frameon=False, fontsize=9)

    fig.tight_layout(rect=[0, 0.04, 1, 0.90])
    out = Path("docs/imgs")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "data_splits.pdf")
    fig.savefig(out / "data_splits.png", dpi=150)

    _make_method_figs(out)
    _cv_fig(out)
    _group_inner_cv_fig(out)
    _time_cv_fig(out)
    print(f"Wrote data_splits, method_data_use, cv_scheme, "
          f"group_inner_cv, time_cv (.pdf/.png) to {out}/")


def _group_inner_cv_fig(out: Path) -> None:
    """The 5-fold inner CV run INSIDE one outer fold's training set (for HPO)."""
    fig, ax = plt.subplots(figsize=(11, 4.8))
    n_ppt, n_fold = 10, 5
    block = n_ppt // n_fold
    for f in range(n_fold):
        for p in range(n_ppt):
            is_val = block * f <= p < block * (f + 1)
            ax.add_patch(Rectangle((f + 0.15, (n_ppt - 1 - p) + 0.1), 0.7, 0.8,
                                   facecolor=(SUPPORT if is_val else TRAIN),
                                   edgecolor="white", linewidth=0.6))
        ax.text(f + 0.5, -0.5, f"inner\nfold {f + 1}", ha="center", va="top", fontsize=8)
    ax.text(-0.12, n_ppt / 2, "training participants\nof one outer fold",
            ha="right", va="center", fontsize=9)
    ax.set_title("Inner HPO CV — 5-fold over the TRAINING participants only "
                 "(hpo_n_folds=5)", fontsize=11, fontweight="bold")
    ax.text(2.5, -1.6,
            "For each hyperparameter config: train on 4/5 of the training participants, score AUC "
            "on the held-out 1/5 (orange);\naverage over the 5 inner folds = the HPO objective. "
            "The outer held-out group is NEVER used here.",
            ha="center", va="top", fontsize=8.5)
    ax.legend(handles=[Patch(facecolor=TRAIN, label="inner-train (4/5)"),
                       Patch(facecolor=SUPPORT, label="inner-val — HPO scoring (1/5)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False, fontsize=9)
    ax.set_xlim(-2.2, 5.1); ax.set_ylim(-2.6, 10.2); ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "group_inner_cv.pdf"); fig.savefig(out / "group_inner_cv.png", dpi=150)


def _time_cv_fig(out: Path) -> None:
    """TIME holdout's nested temporal slices, with MAML shown for BOTH the HPO and
    Final stages. The 'fit' region is split A|B to meta-train the init; the init is
    then adapted on the whole fit region (A+B) before scoring the held-out slice."""
    fig, ax = plt.subplots(figsize=(11, 8.2))
    ET, EH = 0.49, 0.70          # early_train end, early end; late = [0.70, 1]
    ETA, MID = ET / 2, EH / 2    # A|B split of early_train (HPO) / of whole early (Final)
    GREY, LB = "#DDDDDD", "#9FC0DE"
    H = 0.6

    def seg(y, x0, x1, colour, label=None, tc="black"):
        ax.add_patch(Rectangle((x0, y), x1 - x0, H, facecolor=colour, edgecolor="white", lw=1))
        if label:
            ax.text((x0 + x1) / 2, y + H / 2, label, ha="center", va="center", fontsize=8, color=tc)

    def lab(y, s):
        ax.text(-0.02, y + H / 2, s, ha="right", va="center", fontsize=8.5, fontweight="bold")

    def adapt(y, x1):            # orange 'adapted-on before scoring' band from 0 to x1 (= A+B)
        ax.add_patch(Rectangle((0, y - 0.14), x1, 0.12, facecolor=SUPPORT, edgecolor="none"))

    # ---- slice ruler ----
    yR = 7.0
    seg(yR, 0, ET, GREY, "early_train (49%)")
    seg(yR, ET, EH, GREY, "early_holdout (21%)")
    seg(yR, EH, 1, GREY, "late (30%)")
    ax.annotate("", xy=(EH, yR + 0.85), xytext=(0, yR + 0.85), arrowprops=dict(arrowstyle="-"))
    ax.text(EH / 2, yR + 0.9, "early (70%)", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # ---- general (pooled) two stages ----
    yH = 5.8
    seg(yH, 0, ET, TRAIN, "fit"); seg(yH, ET, EH, EVAL, "score"); seg(yH, EH, 1, GREY)
    lab(yH, "HPO")
    yF = 4.8
    seg(yF, 0, EH, TRAIN, "refit"); seg(yF, EH, 1, EVAL, "score")
    lab(yF, "Final")

    ax.text(0.5, 4.1, "MAML — the blue 'fit' region is split A | B to meta-train the init; the init "
            "is then adapted on the WHOLE fit region (A+B, orange) before scoring:",
            ha="center", va="center", fontsize=8.5, fontweight="bold", color="#7a4d00")

    # HPO (MAML): fit = early_train (split A|B); score = early_holdout; late blank
    yMH = 3.3
    seg(yMH, 0, ETA, TRAIN, "early A"); seg(yMH, ETA, ET, LB, "early B")
    seg(yMH, ET, EH, EVAL, "score"); seg(yMH, EH, 1, GREY, "late (unused)")
    adapt(yMH, ET)
    lab(yMH, "HPO (MAML)")

    # Final (MAML): fit = whole early (split A|B); score = late
    yMF = 2.3
    seg(yMF, 0, MID, TRAIN, "early A"); seg(yMF, MID, EH, LB, "early B")
    seg(yMF, EH, 1, EVAL, "score")
    adapt(yMF, EH)
    lab(yMF, "Final (MAML)")

    ax.set_title("TIME holdout — nested temporal CV (one participant; no participant CV)",
                 fontsize=11, fontweight="bold")
    ax.text(0.5, 1.5,
            "Meta-train: inner-adapt on A, compute the meta-loss on B  ->  LEARN the init.  Then adapt "
            "the init on the whole fit region (A+B, orange band) and SCORE the held-out slice:\n"
            "HPO (MAML): fit = early_train, score = early_holdout, late is unused.     "
            "Final (MAML): fit = whole early, score = late.",
            ha="center", va="top", fontsize=8)
    ax.legend(handles=[Patch(facecolor=TRAIN, label="fit / adapt-on"),
                       Patch(facecolor=SUPPORT, label="adapted-on before scoring (A+B)"),
                       Patch(facecolor=LB, label="meta-query B (trains the init)"),
                       Patch(facecolor=EVAL, label="scored (held-out)"),
                       Patch(facecolor=GREY, label="not used")],
              loc="upper center", bbox_to_anchor=(0.5, 0.06), ncol=5, frameon=False, fontsize=7.5)
    ax.set_xlim(-0.16, 1.02); ax.set_ylim(0.2, 8.2); ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "time_cv.pdf"); fig.savefig(out / "time_cv.png", dpi=150)


def _cv_fig(out: Path) -> None:
    """Where cross-validation sits: GROUP = 5-fold leave-one-group-out (outer),
    each with a further 5-fold inner CV for HPO; TIME = a single split (no
    participant CV)."""
    fig, ax = plt.subplots(figsize=(11, 4.2))
    n = 5
    for f in range(n):                      # folds along x
        for g in range(n):                  # the 5 participant groups, stacked
            colour = EVAL if g == f else TRAIN
            ax.add_patch(Rectangle((f + 0.15, (n - 1 - g) + 0.12), 0.7, 0.76,
                                   facecolor=colour, edgecolor="white", linewidth=1))
        ax.text(f + 0.5, -0.35, f"Fold {f + 1}", ha="center", va="top", fontsize=9)
    for g in range(n):
        ax.text(-0.1, (n - 1 - g) + 0.5, f"Group {g + 1}", ha="right", va="center", fontsize=8)

    ax.set_title("GROUP holdout — 5-fold leave-one-group-out CV "
                 "(each group is the held-out target in exactly one fold)",
                 fontsize=11, fontweight="bold")
    ax.text(2.5, -1.05,
            "Per-participant results are pooled across folds (every participant scored once). "
            "Inside each fold,\nhyperparameters are tuned by a FURTHER 5-fold inner CV on the "
            "training groups (hpo_n_folds=5).\n"
            "TIME holdout has NO participant CV: one early/late split; HPO is scored on a single "
            "held-out early tail.",
            ha="center", va="top", fontsize=8.5)
    legend = [Patch(facecolor=TRAIN, label="Training groups (this fold)"),
              Patch(facecolor=EVAL,  label="Held-out group (scored this fold)")]
    ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, -0.02),
              ncol=2, frameon=False, fontsize=9)
    ax.set_xlim(-1.1, 5.1); ax.set_ylim(-2.2, 5.2); ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "cv_scheme.pdf"); fig.savefig(out / "cv_scheme.png", dpi=150)


def _seg(ax, y, rx0, rx1, t0, t1, colour):
    """Draw a bar for participant-row y over normalized time [t0,t1], mapped into
    the horizontal sub-region [rx0, rx1] of the axes (a mini-panel)."""
    x0 = rx0 + (rx1 - rx0) * t0
    x1 = rx0 + (rx1 - rx0) * t1
    ax.add_patch(Rectangle((x0, y + 0.34), x1 - x0, 0.48, facecolor=colour,
                           edgecolor="white", linewidth=0.8))


def _adapt_underline(ax, y, rx0, rx1, t0, t1):
    x0 = rx0 + (rx1 - rx0) * t0
    x1 = rx0 + (rx1 - rx0) * t1
    ax.add_patch(Rectangle((x0, y + 0.17), x1 - x0, 0.13, facecolor=SUPPORT, edgecolor="none"))


def _method_row(ax, spec):
    """One method = a GROUP mini-panel (left) + a TIME mini-panel (right), Fig-1 style."""
    name, g_pop, g_sup, t_early, t_adapt, t_ok, note = spec
    GX0, GX1 = 0.03, 0.35     # group mini-panel region
    TX0, TX1 = 0.47, 0.79     # time mini-panel region
    nrow = 4                  # participants drawn per mini-panel

    # ---- GROUP: 3 population rows (top) + 1 held-out target row (bottom) ----
    for r in range(1, nrow):
        _seg(ax, r, GX0, GX1, 0, 1, g_pop)
    _seg(ax, 0, GX0, GX1, 0, GRP_SUP, g_sup)     # target support (earliest 30%)
    _seg(ax, 0, GX0, GX1, GRP_SUP, 1, EVAL)      # target query (scored)
    ax.plot([GX0, GX1], [1.0, 1.0], "k--", lw=0.8)   # people split
    ax.text(GX1 + 0.005, 0.58, "target", va="center", ha="left", fontsize=6.5, color=EVAL)

    # ---- TIME: every participant split by time (all are targets) ----
    if t_ok:
        for r in range(nrow):
            _seg(ax, r, TX0, TX1, 0, EARLY, t_early)
            _seg(ax, r, TX0, TX1, EARLY, 1, EVAL)
            if t_adapt:                                   # per-person adaptation on early
                _adapt_underline(ax, r, TX0, TX1, 0, EARLY)
    else:
        ax.text((TX0 + TX1) / 2, 2, "not run\n(= pretrained_0step)",
                ha="center", va="center", fontsize=8, style="italic", color="grey")

    ax.text(-0.16, 2, name, ha="left", va="center", fontsize=10, fontweight="bold",
            family="monospace")
    ax.text(0.82, 2, note, ha="left", va="center", fontsize=8.5)
    ax.set_xlim(-0.17, 1.34)
    ax.set_ylim(-0.15, nrow)
    ax.axis("off")


def _make_method_figs(out: Path) -> None:
    methods = CUSTOM
    fig, axes = plt.subplots(len(methods), 1, figsize=(12, 1.35 * len(methods) + 1.2))
    for ax, spec in zip(axes, methods):
        _method_row(ax, spec)

    # column headers (over the top row's two mini-panels) + slice labels (under bottom)
    axes[0].text(0.19, 4.35, "GROUP holdout", ha="center", fontsize=11, fontweight="bold", clip_on=False)
    axes[0].text(0.63, 4.35, "TIME holdout",  ha="center", fontsize=11, fontweight="bold", clip_on=False)
    axes[0].text(0.19, 4.02, "(held-out participant; support | query)", ha="center", fontsize=7.5,
                 color="grey", clip_on=False)
    axes[0].text(0.63, 4.02, "(every participant; early | late)", ha="center", fontsize=7.5,
                 color="grey", clip_on=False)

    legend = [
        Patch(facecolor=TRAIN,  label="Train shared model (population)"),
        Patch(facecolor=SUPPORT, label="Adapt / personalize to target (support)"),
        Patch(facecolor=EVAL,   label="Held-out, scored (query / late)"),
        Patch(facecolor=UNUSED, label="Not used"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Per-method data use (custom) — Figure-1 panels amended for each method",
                 fontsize=13, fontweight="bold")
    fig.text(0.5, 0.94, "Group panels show a single held-out participant for illustration only; "
             "the whole held-out group is treated identically.",
             ha="center", fontsize=8.5, style="italic", color="grey")
    fig.tight_layout(rect=[0, 0.05, 1, 0.92])
    fig.savefig(out / "method_data_use.pdf"); fig.savefig(out / "method_data_use.png", dpi=150)


if __name__ == "__main__":
    main()
