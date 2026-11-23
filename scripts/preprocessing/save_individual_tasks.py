# TO MANUALLY CHECK
#   - consistency check fires correctly when participant sets differ across feature sets
#   - meta.json feature_cols matches what loo_experiment.py expects
#   - centering cols_to_center correctly excludes baseline, demographics, and _missing cols
#   - apply_centering produces correct _running_avg and _centered columns

"""
Load ema_loader tasks from combined_EMA_sensor_blocked.csv and save each
participant's support and query sets as separate CSVs, one subfolder per feature set.

The feature sets are built by build_feature_sets() from the config's sensor
blocks: four base sets on day of week, each with and without the full passive
sensing block, plus a sensing-only set.

For centering feature sets, each EMA/sensor feature column is replaced by two
columns: {col}_running_avg (expanding mean over non-missing obs) and
{col}_centered (value minus running avg). Two corresponding mask columns are
also produced. See docs/experiment_summary.tex § Running Average Decomposition
for the full treatment of missing data.

Output per feature set ({--output-dir}/{feature_set}/):
  ppt_{pid}_x_support.csv  — feature columns only, earliest 30% of days
  ppt_{pid}_y_support.csv  — target column only (-100 for missing)
  ppt_{pid}_x_query.csv    — remaining 70%
  ppt_{pid}_y_query.csv
  meta.json                 — feature_cols, target_col, target_kind,
                              target_validity_scope, and run provenance

The outcome defaults to columns.target in the data config; --target overrides
it (validated against outcomes_available). Give each outcome its own
--output-dir: the directory name becomes the ppts_tag stamped into every
downstream result filename, which is what keeps outcomes from colliding.

Usage:
    python -m scripts.preprocessing.save_individual_tasks
    python -m scripts.preprocessing.save_individual_tasks \
        --target next_AM_binge_TF --output-dir data/combined/individual_ppts_binge

See docs/CODE_TOUR.md for where this step sits in the pipeline.
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from alcoholmaml.utils.config import load_data_config, load_expt_config, load_train_config
from alcoholmaml.utils.ema_loader import load_participant_tasks, resolve_features


# The feature-set list is built in main() from the config's sensor blocks
# (see build_feature_sets).

CENTERING_SUFFIX = "+centering"


def build_feature_sets(feature_groups: dict[str, list[str]]) -> list[str]:
    """
    Build the list of feature-set strings to save, derived from the config's
    sensor block groups so it tracks data_config.yml automatically.

    Nine sets. Day of week is the only calendar feature. Four base sets
    (day of week alone; plus the EMA items other than drinking intention and
    likelihood; plus the single likelihood item; plus all EMA items) each
    appear with and without the full passive sensing block, and the last set
    carries passive sensing with no calendar feature at all, to characterise
    sensing on its own. It is the only feature set without baseline_dow.
    """
    # Fail fast if a group this function names ever disappears from the config
    # (otherwise the generated names would only break later in
    # resolve_features). Sensor groups are discovered dynamically.
    required_groups = ["baseline_dow", "ema_no_drink_intent",
                       "ema_drink_intent", "ema_likelihood"]
    missing = [g for g in required_groups if g not in feature_groups]
    if missing:
        raise ValueError(f"build_feature_sets: feature groups missing from config: {missing}")

    sensor_groups = [g for g in feature_groups if g.startswith("sensor_")]
    if not sensor_groups:
        raise ValueError("build_feature_sets: no sensor_<block> groups found in config")
    full_sensor = "+".join(sensor_groups)

    return [
        "baseline_dow",
        f"baseline_dow+{full_sensor}",
        "baseline_dow+ema_no_drink_intent",
        f"baseline_dow+ema_no_drink_intent+{full_sensor}",
        "baseline_dow+ema_likelihood",
        f"baseline_dow+ema_likelihood+{full_sensor}",
        "baseline_dow+ema_no_drink_intent+ema_drink_intent",
        f"baseline_dow+ema_no_drink_intent+ema_drink_intent+{full_sensor}",
        full_sensor,
    ]

DATE_DERIVED_COLS = {
    "day_0":     lambda d: (d.dt.dayofweek == 0).astype(int),
    "day_1":     lambda d: (d.dt.dayofweek == 1).astype(int),
    "day_2":     lambda d: (d.dt.dayofweek == 2).astype(int),
    "day_3":     lambda d: (d.dt.dayofweek == 3).astype(int),
    "day_4":     lambda d: (d.dt.dayofweek == 4).astype(int),
    "day_5":     lambda d: (d.dt.dayofweek == 5).astype(int),
    "day_6":     lambda d: (d.dt.dayofweek == 6).astype(int),
    "study_day": lambda d: (d - d.min()).dt.days + 1,
}

# Baseline cols are derived from the date and should not be centered
BASELINE_COLS = set(DATE_DERIVED_COLS.keys())


# Centering helpers (centering_col_names, apply_centering) now live in
# alcoholmaml.utils.ema_loader and are applied inside load_participant_tasks on the
# full per-participant sequence (before the support/query split).


def _assign_groups(pids: list[str], n_groups: int, seed: int) -> list[list[str]]:
    """Randomly assign participants to n_groups. Last group absorbs any remainder."""
    import random
    rng = random.Random(seed)
    shuffled = sorted(pids)  # sort first for determinism regardless of dict order
    rng.shuffle(shuffled)
    group_size = len(shuffled) // n_groups
    groups = []
    for i in range(n_groups - 1):
        groups.append(shuffled[i * group_size : (i + 1) * group_size])
    groups.append(shuffled[(n_groups - 1) * group_size :])
    return groups


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Save per-participant task CSVs for all feature sets (including centering variants)")
    p.add_argument("--data-path",    default="data/combined/all_ppts/combined_EMA_sensor_blocked.csv")
    p.add_argument("--config",       default="config/data_config.yml")
    p.add_argument("--train-config", default="config/train_config.yml")
    p.add_argument("--expt-config",  default="config/expt_config.yml")
    p.add_argument("--output-dir",   default="data/combined/individual_ppts")
    p.add_argument("--target", default=None,
                   help="Outcome column to write into the y files, overriding "
                        "columns.target in the data config. Must be one of "
                        "outcomes_available. The chosen outcome is recorded in "
                        "each feature set's meta.json, so a run's provenance "
                        "does not depend on remembering the flag.")
    p.add_argument("--feature-sets", nargs="+", default=None,
                   help="Save only these exact feature-set names (a subset of the full "
                        "matrix, to save disk space). Each must be a name produced by "
                        "build_feature_sets; an unknown name prints the full list. "
                        "Default: save all.")
    p.add_argument("--shift-pm", action=argparse.BooleanOptionalAction, default=False,
                   help="Shift PM features by 1 day: (am_t, pm_{t-1}) -> drink_t. "
                        "Default: same-day PM (am_t, pm_t) -> drink_t.")
    p.add_argument("--shift-sensor", action=argparse.BooleanOptionalAction, default=False,
                   help="Shift sensor features by 1 day: sensor_{t-1} -> drink_t. "
                        "Default: same-day sensor.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)

    cfg   = load_data_config(args.config)
    tcfg  = load_train_config(args.train_config)
    ecfg  = load_expt_config(args.expt_config)
    cols = cfg["columns"]
    # A --target on the command line overrides columns.target in the config.
    # Validated against outcomes_available here because load_data_config only
    # sees the config value, not the override.
    if args.target:
        available = cfg.get("outcomes_available") or {}
        if available and args.target not in available:
            raise ValueError(
                f"--target {args.target!r} is not in outcomes_available "
                f"({sorted(available)}). Add it to config/data_config.yml and "
                f"make sure preprocessing derives it.")
        if args.target != cols["target"]:
            print(f"Target overridden on the command line: "
                  f"{cols['target']} -> {args.target}")
        cols = dict(cols, target=args.target)
    # Outcome kind drives the dtype of the y files and, downstream, whether the
    # experiment scripts fit a classifier or a regressor. Unknown outcomes fall
    # back to binary, which is what every outcome was before counts existed.
    _outcome_meta = (cfg.get("outcomes_available") or {}).get(cols["target"]) or {}
    outcome_kind = _outcome_meta.get("kind", "binary")
    target_is_continuous = outcome_kind in ("count", "continuous")
    print(f"Outcome: {cols['target']}  (kind={outcome_kind})")

    demo_cols = set(cfg["feature_groups"]["demographics"])

    # All sensor feature columns, unioned across the per-block sensor_* groups.
    # Used for participant QC (counting all-NaN sensor rows); independent of which
    # feature set is being saved.
    all_sensor_features = []
    for group, group_cols in cfg["feature_groups"].items():
        if group.startswith("sensor_"):
            all_sensor_features.extend(group_cols)

    feature_sets = build_feature_sets(cfg["feature_groups"])
    if args.feature_sets is not None:
        requested = set(args.feature_sets)
        unknown   = requested - set(feature_sets)
        if unknown:
            raise SystemExit(
                "Unknown --feature-sets: " + ", ".join(sorted(unknown)) +
                "\nAvailable feature sets:\n  " + "\n  ".join(feature_sets)
            )
        # Keep canonical order (and drop any duplicates the user passed).
        feature_sets = [fs for fs in feature_sets if fs in requested]
    print(f"Saving {len(feature_sets)} feature sets.")

    pid_sets: dict[str, set[str]] = {}

    for feature_set in feature_sets:
        print(f"\n==> Feature set: {feature_set}")

        centering = feature_set.endswith(CENTERING_SUFFIX)
        base_fs   = feature_set[: -len(CENTERING_SUFFIX)] if centering else feature_set

        features = resolve_features(base_fs, cfg["feature_groups"], cfg["sensor_time_blocks"])
        subdir   = output_dir / feature_set
        subdir.mkdir(parents=True, exist_ok=True)

        feature_set_cols = set(features)
        tasks, meta = load_participant_tasks(
            data_path=args.data_path,
            features=features,
            date_derived_cols={k: v for k, v in DATE_DERIVED_COLS.items() if k in feature_set_cols},
            min_obs=cfg["filtering"]["min_obs"],
            target=cols["target"],
            target_is_continuous=target_is_continuous,
            pid_col=cols["pid"],
            date_col=cols["date"],
            ema_features=cfg["feature_groups"]["ema_no_drink_intent"] + cfg["feature_groups"]["ema_drink_intent"],
            sensor_features=all_sensor_features,
            demographics_features=cfg["feature_groups"]["demographics"],
            max_ema_missing=cfg["filtering"]["max_ema_missing"],
            max_sensor_missing=cfg["filtering"]["max_sensor_missing"],
            support_fraction=tcfg["support_fraction"],
            shift_pm=args.shift_pm,
            shift_sensor=args.shift_sensor,
            center=centering,
        )

        feature_cols        = meta["all_feature_cols"]
        target_col          = meta["target_col"]
        study_day_date_map  = meta["study_day_date_map"]

        # Centering (for +centering feature sets) is applied inside
        # load_participant_tasks on the full per-participant sequence, so meta's
        # all_feature_cols already reflects the centered column layout.
        save_feature_cols = feature_cols

        # Filter out participants whose support or query set has no valid labels or only one class
        def _both_sets_valid(task):
            for key in ("y_train", "y_val"):
                y = task[key].squeeze(0).numpy()
                valid = y[y != -100]
                if len(valid) == 0 or len(set(valid)) < 2:
                    return False
            return True

        n_before = len(tasks)
        tasks = {pid: t for pid, t in tasks.items() if _both_sets_valid(t)}
        n_removed = n_before - len(tasks)
        if n_removed > 0:
            print(f"    Removed {n_removed} participants with no valid or single-class support/query labels.")

        print(f"    Participants: {len(tasks)}  |  Features: {len(save_feature_cols)}")

        (subdir / "meta.json").write_text(
            json.dumps({
                "feature_cols":        save_feature_cols,
                "target_col":          target_col,
                # Read by load_flat_df / load_time_split to choose problem_type.
                "target_kind":         outcome_kind,
                "study_day_date_map":  study_day_date_map,
                # Decode table for the sensor block suffixes: {'s0e7': [0, 7), ...}
                # so a feature like '..._s0e7' is interpretable from meta alone.
                "sensor_time_blocks":  cfg["sensor_time_blocks"],
            }, indent=2)
        )

        for pid, task in tasks.items():
            # Tensors from load_participant_tasks are already centered when this is a
            # +centering set (save_feature_cols == meta all_feature_cols).
            x_support = pd.DataFrame(task["x_train"].squeeze(0).numpy(), columns=save_feature_cols)
            x_query   = pd.DataFrame(task["x_val"].squeeze(0).numpy(),   columns=save_feature_cols)

            # -100 stays the missing-label sentinel for both kinds: drink counts
            # are never negative, so the experiment scripts' `!= -100` filter is
            # still exact for a continuous outcome. Only the dtype changes, so a
            # non-integral outcome is not silently truncated.
            _y_dtype = float if target_is_continuous else int
            y_support = pd.DataFrame({target_col: task["y_train"].squeeze(0).numpy().astype(_y_dtype)})
            y_query   = pd.DataFrame({target_col: task["y_val"].squeeze(0).numpy().astype(_y_dtype)})

            x_support.to_csv(subdir / f"ppt_{pid}_x_support.csv", index=False)
            y_support.to_csv(subdir / f"ppt_{pid}_y_support.csv", index=False)
            x_query.to_csv(  subdir / f"ppt_{pid}_x_query.csv",   index=False)
            y_query.to_csv(  subdir / f"ppt_{pid}_y_query.csv",   index=False)

        pid_sets[feature_set] = set(tasks.keys())

    # Verify all feature sets produced the same participant set
    print("\n==> Checking participant consistency across feature sets...")
    reference_fs   = feature_sets[0]
    reference_pids = pid_sets[reference_fs]
    all_consistent = True
    for fs in feature_sets[1:]:
        if pid_sets[fs] != reference_pids:
            only_ref = reference_pids - pid_sets[fs]
            only_fs  = pid_sets[fs] - reference_pids
            print(f"    ERROR: {fs} differs from {reference_fs}")
            if only_ref:
                print(f"      In {reference_fs} only: {sorted(only_ref)}")
            if only_fs:
                print(f"      In {fs} only: {sorted(only_fs)}")
            all_consistent = False

    if all_consistent:
        print(f"    OK: all feature sets have {len(reference_pids)} participants.")
    else:
        raise ValueError("Participant sets differ across feature sets — see above.")

    # Write outer fold groupings, one file per repetition of the k-fold split.
    # Repetition r uses seed (outer_fold_seed + r), so rep 0 is identical to the
    # single-split behaviour this replaced.
    n_groups = ecfg["n_outer_fold_groups"]
    seed     = ecfg["outer_fold_seed"]
    n_reps   = int(ecfg.get("n_outer_fold_reps", 1))
    if n_reps < 1:
        raise ValueError(f"n_outer_fold_reps must be >= 1, got {n_reps}")

    for rep in range(n_reps):
        rep_seed = seed + rep
        groups   = _assign_groups(sorted(reference_pids), n_groups, rep_seed)
        groupings = {
            "n_groups":        n_groups,
            "rep":             rep,
            "outer_fold_seed": rep_seed,
            "groups":          {f"group_{i}": g for i, g in enumerate(groups)},
        }
        rep_path = output_dir / f"outer_fold_groupings_rep{rep}.json"
        rep_path.write_text(json.dumps(groupings, indent=2))

        # Rep 0 is also written under the original filename. group_cv_experiment.py,
        # autogluon_holdout_time.py and load_flat_df all read that path, and the
        # participant set is identical across reps, so they are unaffected.
        if rep == 0:
            legacy = dict(groupings)
            legacy.pop("rep")
            (output_dir / "outer_fold_groupings.json").write_text(json.dumps(legacy, indent=2))

    (output_dir / "N_OUTER_FOLD_GROUPS.txt").write_text(f"N_OUTER_FOLD_GROUPS={n_groups}\n")
    (output_dir / "N_OUTER_FOLD_REPS.txt").write_text(f"N_OUTER_FOLD_REPS={n_reps}\n")
    print(f"\nOuter fold groupings written: {n_reps} rep(s) x {n_groups} groups "
          f"(seeds {seed}..{seed + n_reps - 1}) in {output_dir}")

    # Write a stamp file so remote_push_data.sh can detect stale data on the server
    git_hash = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], text=True
    ).strip()
    stamp = f"{datetime.now(timezone.utc).isoformat()} git={git_hash}\n"
    (output_dir / ".data_stamp").write_text(stamp)
    print(f"\nData stamp written: {stamp.strip()}")

    print("\nDone.")


if __name__ == "__main__":
    main()
