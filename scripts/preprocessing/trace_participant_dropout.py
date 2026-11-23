"""
Trace where participants are dropped through the pipeline and why, and validate
the trace against the actual analysis outputs.

THIS SCRIPT DROPS NOTHING. It re-runs each real filter to reconstruct the funnel,
then reconciles that reconstruction against the participants actually present in
the result files. The real drops live in three other files, at two different times:

  ┌──────────────────────────────────────────────────────────────────────────┐
  │ WHERE EACH DROP ACTUALLY HAPPENS                                         │
  ├──────┬──────────────────────────┬───────────────────────────┬────────────┤
  │ Node │ Test                     │ File:line                 │ When       │
  ├──────┼──────────────────────────┼───────────────────────────┼────────────┤
  │ D1   │ n_obs < min_obs          │ ema_loader.py:397         │ preprocess │
  │ D2   │ pct_ema > max_ema_...    │ ema_loader.py:405         │ preprocess │
  │ D3   │ pct_sensor > max_sen_... │ ema_loader.py:413         │ preprocess │
  │ D4   │ support OR query has no  │ save_individual_tasks.py: │ preprocess │
  │      │ valid label / one class  │   238-248                 │            │
  │ D5a  │ temporal geometry: cannot│ custom_holdout_time.py:   │ RUN TIME   │
  │      │ form the early/late      │   180-182                 │            │
  │      │ 3-slice split            │                           │            │
  │ D5b  │ late or early_holdout    │ custom_holdout_time.py:   │ RUN TIME   │
  │      │ single-class; meta A/B   │   197-200                 │            │
  │      │ slice has no label       │                           │            │
  └──────┴──────────────────────────┴───────────────────────────┴────────────┘

Counts below are illustrative — they are what the current dataset and the current
config/data_config.yml thresholds produce. The script computes them at run time;
never trust these literals over participant_dropout_summary.md.

  300 participants in combined_EMA_sensor_blocked.csv
    │
    ├─ run_preprocessing.sh step 6 -> save_individual_tasks.py
    │     ├─ calls load_participant_tasks()  <- D1, D2, D3 fire HERE, inside the
    │     │                                     library (three bare `continue`s)
    │     └─ filters its own return          <- D4 fires HERE, in the caller
    │
    └─> 214 participants get folders in individual_ppts/<feature_set>/
          │
          ├─ group CV ────────┐
          ├─ AutoGluon group ─┤ read all 214, no further drops
          ├─ AutoGluon time ──┘   (7 score as NaN — unscorable, NOT dropped)
          │
          └─ custom_holdout_time.py -> load_temporal_tasks()
                                       <- D5a, D5b fire HERE, at run time
                └─> 184 participants

Two things that make this hard to follow in the source:
  * D1-D3 are inside a library function while D4 is in its caller, so the "QC
    filter" is split across two files.
  * D5 is NOT a preprocessing drop. All 30 of those participants DO have folders
    on disk; they are excluded afresh every time custom_holdout_time.py runs
    (hence n_skipped / skipped_pids in its output JSON). The other three arms
    never apply it — which is why the same time window gives 214 vs 184.

Each numbered step in main() below replays exactly one box above; the step
comments name the node (D1-D5) it reconstructs.

Outputs (outputs/reports/participant_dropout/):
  participant_dropout_trace.csv   — one row per initial participant, with reasons + validation
  participant_dropout_summary.md  — the drop funnel + validation result

Usage:
    python -m scripts.preprocessing.trace_participant_dropout
"""

from __future__ import annotations

import glob
import json
from pathlib import Path

import pandas as pd

from alcoholmaml.utils.config import load_data_config, load_train_config
from alcoholmaml.utils.ema_loader import load_participant_tasks, resolve_features
from scripts.experiments.custom_holdout_time import load_temporal_tasks
from scripts.preprocessing.save_individual_tasks import DATE_DERIVED_COLS

DATA_PATH   = "data/combined/all_ppts/combined_EMA_sensor_blocked.csv"
PPTS_DIR    = "data/combined/individual_ppts"
TRACE_FSET  = "baseline_dow+numdays+demographics"   # any saved set (time skip is feature-agnostic)
OUT_DIR     = Path("outputs/reports/participant_dropout")


def _both_sets_valid(task) -> bool:
    """save_individual_tasks label filter: support and query each need >=2 classes."""
    for key in ("y_train", "y_val"):
        y = task[key].squeeze(0).numpy()
        valid = y[y != -100]
        if len(valid) == 0 or len(set(valid.tolist())) < 2:
            return False
    return True


def _latest(root: str) -> str | None:
    dirs = sorted(glob.glob(f"{root}/*/"))
    return dirs[-1] if dirs else None


def _pids_autogluon_group(d: str | None) -> set[str]:
    """Participants present in AutoGluon group results (per_participant nested in folds)."""
    if not d:
        return set()
    s: set[str] = set()
    for fp in glob.glob(f"{d}/*.json"):
        j = json.load(open(fp))
        for fold in j.get("folds", []):
            s |= set(fold.get("per_participant", {}).keys())
    return s


def _pids_flat(d: str | None) -> set[str]:
    """Participants present where per_participant is at the JSON top level."""
    if not d:
        return set()
    s: set[str] = set()
    for fp in glob.glob(f"{d}/*.json"):
        j = json.load(open(fp))
        s |= set(j.get("per_participant", {}).keys())
    return s


def main() -> None:
    cfg  = load_data_config("config/data_config.yml")
    tcfg = load_train_config("config/train_config.yml")
    cols = cfg["columns"]

    ema_features = (cfg["feature_groups"]["ema_no_drink_intent"]
                    + cfg["feature_groups"]["ema_drink_intent"])
    all_sensor_features = [c for g, gc in cfg["feature_groups"].items()
                           if g.startswith("sensor_") for c in gc]

    # 1. Initial participants (300).
    initial_pids = sorted(pd.read_csv(DATA_PATH, usecols=[cols["pid"]])[cols["pid"]]
                          .astype(str).unique())

    # 2. REPLAYS D1-D3 (ema_loader.py:397/405/413), at preprocessing time.
    #    Feature-set-independent: the thresholds are evaluated against the FULL
    #    EMA + sensor sets (ema_features / all_sensor_features below) regardless
    #    of which features are requested, so "all" here is just a safe superset.
    features         = resolve_features("all", cfg["feature_groups"], cfg["sensor_time_blocks"])
    feature_set_cols = set(features)
    qc_log: list[dict] = []
    tasks, _ = load_participant_tasks(
        data_path=DATA_PATH, features=features,
        date_derived_cols={k: v for k, v in DATE_DERIVED_COLS.items() if k in feature_set_cols},
        min_obs=cfg["filtering"]["min_obs"], target=cols["target"],
        pid_col=cols["pid"], date_col=cols["date"],
        ema_features=ema_features, sensor_features=all_sensor_features,
        demographics_features=cfg["feature_groups"]["demographics"],
        max_ema_missing=cfg["filtering"]["max_ema_missing"],
        max_sensor_missing=cfg["filtering"]["max_sensor_missing"],
        support_fraction=tcfg["support_fraction"], drop_log=qc_log,
    )
    qc = {str(e["pid"]): (e["stage"], e["detail"]) for e in qc_log}

    # 3. REPLAYS D4 (save_individual_tasks.py:238-248), at preprocessing time.
    #    Survivors are exactly the participants written to individual_ppts/ —
    #    the 214 used by group_cv, AutoGluon-group and AutoGluon-time.
    label_dropped = {str(pid): "support or query set <2 classes"
                     for pid, t in tasks.items() if not _both_sets_valid(t)}
    group_cv_pids = {str(pid) for pid, t in tasks.items() if _both_sets_valid(t)}

    # 4. REPLAYS D5a + D5b (custom_holdout_time.py:180-182 / 197-200), at RUN time.
    #    Applies to the 214 above and affects the time-holdout arm only; these
    #    participants still have folders on disk. Reads the saved CSVs, so it takes
    #    a folder name (TRACE_FSET) rather than a resolved column list — any saved
    #    set gives the same answer, since both tests use only sequence length and
    #    labels. A small set is chosen to keep the I/O down.
    time_log: list[dict] = []
    load_temporal_tasks(
        PPTS_DIR, TRACE_FSET,
        early_fraction=tcfg["holdout_time_early_fraction"],
        hpo_holdout_fraction=tcfg["holdout_time_hpo_holdout_fraction"],
        meta_fraction=tcfg["holdout_time_meta_fraction"],
        drop_log=time_log,
    )
    time_drop = {str(e["pid"]): (e["stage"], e["detail"]) for e in time_log}

    # 5. ACTUAL participants present in each analysis's outputs (ground truth).
    actual_ag_group = _pids_autogluon_group(_latest("outputs/autogluon_holdout_group"))
    actual_ag_time  = _pids_flat(_latest("outputs/autogluon_holdout_time"))
    gc_root         = _latest("outputs/group_cv")
    actual_gc       = _pids_flat(f"{gc_root}aggregated" if gc_root else None)
    actual_ct       = _pids_flat(_latest("outputs/custom_holdout_time"))

    # ── Build per-participant trace ────────────────────────────────────────────
    # "trail" references the decision nodes D1-D5 documented in
    # docs/participant_dropout_flowchart.md (which shows where each drop happens).
    qc_node = {"qc_min_obs": "D1", "qc_ema_missing": "D2", "qc_sensor_missing": "D3"}
    rows = []
    for pid in initial_pids:
        if pid in qc:
            stage, detail = qc[pid]
            trail = f"dropped at {qc_node[stage]} ({stage.replace('qc_', '')}): {detail}"
        elif pid in label_dropped:
            trail = "dropped at D4 (label single-class): support/query has <2 classes"
        elif pid in time_drop:
            trail = f"passed D1-D4; dropped at D5 (time-holdout): {time_drop[pid][1]}"
        else:
            trail = "passed D1-D5 (kept in all analyses)"

        rows.append({
            "pid": pid,
            "trail": trail,
            "in_autogluon_group":     pid in actual_ag_group,
            "in_custom_group_cv":     pid in actual_gc,
            "in_autogluon_time":      pid in actual_ag_time,
            "in_custom_time_holdout": pid in actual_ct,
        })
    trace = pd.DataFrame(rows).sort_values(["trail", "pid"]).reset_index(drop=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    trace.to_csv(OUT_DIR / "participant_dropout_trace.csv", index=False)

    # ── Summary funnel + one-line validation (not per-row) ─────────────────────
    n_initial = len(initial_pids)
    n_qc      = len(qc)
    n_label   = len(label_dropped)
    n_group   = len(group_cv_pids)
    n_time_dr = len(time_drop)
    n_time    = n_group - n_time_dr

    # Validation: replayed logic vs actual result files (summarised, not per row).
    replayed_time_in = group_cv_pids - set(time_drop)
    mismatches = sum(
        1 for pid in initial_pids
        if (pid in actual_gc)       != (pid in group_cv_pids)
        or (pid in actual_ag_group) != (pid in group_cv_pids)
        or (pid in actual_ct)       != (pid in replayed_time_in)
    )

    qc_counts = {s: sum(1 for v in qc.values() if v[0] == s)
                 for s in ("qc_min_obs", "qc_ema_missing", "qc_sensor_missing")}

    lines = [
        "# Participant dropout trace", "",
        "## Funnel", "",
        f"- **Initial** (combined_EMA_sensor_blocked.csv): **{n_initial}**",
        f"- minus QC filter in `load_participant_tasks`: **{n_qc}**  "
        f"(min_obs {qc_counts['qc_min_obs']}, sensor-missing {qc_counts['qc_sensor_missing']}, "
        f"EMA-missing {qc_counts['qc_ema_missing']})",
        f"- minus single-class label filter in `save_individual_tasks`: **{n_label}**",
        f"- = **in {n_group}** - used by AutoGluon-group & custom group_cv "
        f"(AutoGluon-time keeps all {n_group})",
        f"- minus single-class 'late' / geometry in `custom_holdout_time`: **{n_time_dr}**",
        f"- = **in {n_time}** - custom time-holdout", "",
        "## Analysis membership (from the actual result files)", "",
        "| analysis | participants |", "| --- | --- |",
        f"| AutoGluon group      | {len(actual_ag_group)} |",
        f"| custom group_cv      | {len(actual_gc)} |",
        f"| AutoGluon time       | {len(actual_ag_time)} |",
        f"| custom time-holdout  | {len(actual_ct)} |",
        "",
        f"> **Why AutoGluon-time keeps {len(actual_ag_time)} but custom time-holdout keeps "
        f"{len(actual_ct)}.** Neither is wrong; they apply different rules.",
        ">",
        "> AutoGluon-time applies **no** up-front filter. It fits and scores every "
        "participant, and one whose late window turns out to be single-class simply gets "
        "`NaN` for every metric (`majority_class_acc` = 1.0) — present in the file, but "
        "unscorable. Those rows are dropped later, at report time, by `!is.na(roc_auc)`.",
        ">",
        f"> custom_holdout_time filters **before** running, skipping {n_time_dr} participants "
        "(`n_skipped` / `skipped_pids` in its output JSON). Its rule is stricter: it needs a "
        "3-way split (early_train / early_holdout / late) with >=2 classes in *both* "
        "AUC-scored slices, not just the late window, plus enough days for the geometry.",
        ">",
        "> So the AutoGluon-time NaN participants are a **subset** of the custom skips; the "
        "extra ones fail the early_holdout or geometry conditions that AutoGluon never "
        "checks. Compare like-for-like on the scored counts, not the row counts.", "",
        "## Validation", "",
        f"- Replayed drop logic vs actual result files: **{mismatches} mismatch(es)** across "
        f"{n_initial} participants"
        + ("  [OK] consistent" if mismatches == 0 else "  [!] see CSV"), "",
        "Decision points D1-D5 (and their code locations) are documented in "
        "`docs/participant_dropout_flowchart.md`.",
        f"Per-participant `trail` + membership columns: `participant_dropout_trace.csv` ({n_initial} rows).",
    ]
    (OUT_DIR / "participant_dropout_summary.md").write_text("\n".join(lines))

    print("\n".join(lines))
    print(f"\n==> Wrote {OUT_DIR}/participant_dropout_trace.csv and participant_dropout_summary.md")


if __name__ == "__main__":
    main()
