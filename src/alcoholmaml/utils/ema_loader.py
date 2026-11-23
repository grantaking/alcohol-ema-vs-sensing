"""
Load the combined EMA+sensor dataset and format it as per-participant task dicts
suitable for MAML and other meta-learning methods.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def resolve_features(
    feature_set: str,
    feature_groups: dict[str, list[str]],
    sensor_time_blocks: dict[str, list[int]] | None = None,
) -> list[str]:
    """
    Return the list of feature columns for a given feature_set string.

    'all' expands to all groups. Every feature set includes 'baseline_dow'
    except the sensing-only set, which deliberately carries no calendar
    feature so that passive sensing can be characterised on its own.

    Sensor features are split across hourly time-block groups in data_config.yml
    (feature_groups keys 'sensor_<block>'). Each block is selected explicitly by
    its own token; there is no bare 'sensor' shorthand. This lets a feature_set
    include some blocks but not others, e.g.
        'baseline_dow+...+sensor_midnight_to_7am+sensor_afternoon_1pm_to_10pm'.

    When feature_set is 'all', the sensor block groups are sorted chronologically
    by start hour (sensor_time_blocks is required in that case). Full canonical order:
        baseline_dow → numdays → demographics → ema_no_drink_intent
        → ema_drink_intent → sensor_<block>.

    Examples: 'baseline_dow', 'baseline_dow+numdays', 'baseline_dow+numdays+demographics',
              'baseline_dow+numdays+demographics+ema_no_drink_intent+ema_drink_intent',
              'baseline_dow+numdays+demographics+sensor_midnight_to_7am', 'all'

    'all' is shorthand for every group above (all EMA groups + every sensor block).
    """
    # Collect the sensor block groups (the feature_groups keys named "sensor_<block>").
    sensor_groups = [g for g in feature_groups if g.startswith("sensor_")]

    # Sort those groups chronologically by the block's start hour. A group named
    # "sensor_midnight_to_7am" maps to the block "midnight_to_7am", and
    # sensor_time_blocks["midnight_to_7am"] is [start_hour, end_hour), so the
    # start hour is element [0]. (Skip sorting if the blocks weren't passed in.)
    if feature_set == "all":
        if sensor_time_blocks is not None:
            def block_start_hour(group_name: str) -> int:
                block_name = group_name.removeprefix("sensor_")   # "sensor_midnight_to_7am" -> "midnight_to_7am"
                return sensor_time_blocks[block_name][0]           # [0, 7] -> 0
            sensor_groups = sorted(sensor_groups, key=block_start_hour)
        else:
            raise ValueError("sensor_time_blocks is required to determine the order of sensor groups")

    CANONICAL_ORDER = (
        ["baseline_dow", "numdays", "demographics", "ema_no_drink_intent",
         "ema_likelihood", "ema_drink_intent"]
        + sensor_groups
    )

    if feature_set == "all":
        # ema_likelihood is the single likelihood item and so is contained in
        # ema_drink_intent. 'all' takes the full block and leaves the narrower
        # group out rather than requesting the same column twice.
        requested = set(CANONICAL_ORDER) - {"ema_likelihood"}
    else:
        requested = set(feature_set.split("+"))

    if not requested:
        raise ValueError(f"feature_set resolved to no feature groups: '{feature_set}'")
    unknown = requested - set(feature_groups.keys())
    if unknown:
        raise ValueError(f"Unknown feature groups: {unknown}. Available: {set(feature_groups.keys())}")

    features: list[str] = []
    seen: set[str] = set()
    for g in CANONICAL_ORDER:
        if g in requested:
            for col in feature_groups[g]:
                # Groups may overlap (ema_likelihood sits inside
                # ema_drink_intent), and a duplicated column would be fed to
                # the model twice, so keep the first occurrence only.
                if col not in seen:
                    seen.add(col)
                    features.append(col)
    return features


# ---------------------------------------------------------------------------
# Loading pre-saved individual participant task CSVs
# ---------------------------------------------------------------------------

def load_tasks_from_dir(
    individual_ppts_dir: str | Path,
    feature_set: str,
) -> tuple[dict[str, dict[str, torch.Tensor]], dict]:
    """
    Load pre-saved per-participant task tensors from a feature-set subfolder
    produced by save_individual_tasks.py.

    Args:
        individual_ppts_dir: Path to data/combined/individual_ppts/.
        feature_set:         One of 'baseline_dow', 'baseline_dow+numdays',
                             'baseline_dow+numdays+demographics+ema', 'all', etc.

    Returns:
        tasks : dict[pid -> task dict] with keys x_train, y_train, y_train_valid,
                x_val, y_val, y_val_valid (same format as load_participant_tasks).
        meta  : dict with keys all_feature_cols and target_col.
    """
    subdir = Path(individual_ppts_dir) / feature_set
    meta_path = subdir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"meta.json not found in {subdir}. Run save_individual_tasks.py first."
        )
    with open(meta_path) as f:
        meta = json.load(f)

    feature_cols = meta["feature_cols"]
    target_col   = meta["target_col"]

    def _to_tensors(
        x_df: pd.DataFrame, y_df: pd.DataFrame
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x      = torch.tensor(x_df.values, dtype=torch.float32).unsqueeze(0)
        y_vals = y_df.iloc[:, 0].values
        y      = torch.tensor(y_vals, dtype=torch.long).unsqueeze(0)
        y_valid = torch.tensor(y_vals != -100, dtype=torch.bool).unsqueeze(0)
        return x, y, y_valid

    tasks: dict[str, dict[str, torch.Tensor]] = {}
    for x_support_path in sorted(subdir.glob("ppt_*_x_support.csv")):
        pid = x_support_path.stem[len("ppt_"):-len("_x_support")]
        x_tr, y_tr, y_tr_v = _to_tensors(
            pd.read_csv(x_support_path),
            pd.read_csv(subdir / f"ppt_{pid}_y_support.csv"),
        )
        x_val, y_val, y_val_v = _to_tensors(
            pd.read_csv(subdir / f"ppt_{pid}_x_query.csv"),
            pd.read_csv(subdir / f"ppt_{pid}_y_query.csv"),
        )
        tasks[pid] = {
            "x_train":       x_tr,
            "y_train":       y_tr,
            "y_train_valid": y_tr_v,
            "x_val":         x_val,
            "y_val":         y_val,
            "y_val_valid":   y_val_v,
        }

    return tasks, {"all_feature_cols": feature_cols, "target_col": target_col}


# ---------------------------------------------------------------------------
# Centering (running-average decomposition)
# ---------------------------------------------------------------------------

def centering_col_names(
    feature_cols: list[str],
    cols_to_center: list[str],
) -> list[str]:
    """
    Return the output column name list produced by apply_centering, without
    touching any data.
    """
    center_set      = set(cols_to_center)
    center_mask_set = {f"{c}_missing" for c in cols_to_center}
    result: list[str] = []
    for col in feature_cols:
        if col in center_set:
            result += [
                f"{col}_running_avg",
                f"{col}_running_avg_missing",
                f"{col}_centered",
                f"{col}_centered_missing",
            ]
        elif col in center_mask_set:
            pass
        else:
            result.append(col)
    return result


def apply_centering(
    x_df: pd.DataFrame,
    cols_to_center: list[str],
    out_cols: list[str],
) -> pd.DataFrame:
    """
    For each col in cols_to_center, replace it and its {col}_missing mask with
    four columns:
      {col}_running_avg         — expanding mean over non-missing observations
      {col}_running_avg_missing — 1 before the first valid observation is seen
      {col}_centered            — value minus running avg (NaN when original missing)
      {col}_centered_missing    — same as original {col}_missing

    The running average is computed only over non-missing observations (identified
    via the existing {col}_missing column). All NaN values in the output are filled
    with 0 (missingness info captured in the mask columns). Columns not in
    cols_to_center (and their masks) are passed through unchanged.

    IMPORTANT: the expanding mean is causal but cumulative, so this must be applied
    to a participant's FULL chronological sequence before any support/query split —
    applying it to a split piece restarts the running average at that boundary.
    """
    center_set      = set(cols_to_center)
    center_mask_set = {f"{c}_missing" for c in cols_to_center}

    new_data: dict[str, np.ndarray] = {}

    for col in x_df.columns:
        if col in center_set:
            mask_col   = f"{col}_missing"
            is_missing = x_df[mask_col].astype(bool)

            # Restore NaN where missing so expanding().mean() skips those rows
            real_vals   = x_df[col].where(~is_missing, other=np.nan)
            running_avg = real_vals.expanding().mean()   # NaN until first valid obs
            centered    = real_vals - running_avg         # NaN wherever original is NaN

            new_data[f"{col}_running_avg"]         = running_avg.fillna(0.0).values
            new_data[f"{col}_running_avg_missing"] = running_avg.isna().astype(np.float32).values
            new_data[f"{col}_centered"]            = centered.fillna(0.0).values
            new_data[f"{col}_centered_missing"]    = is_missing.astype(np.float32).values
        elif col in center_mask_set:
            pass  # already emitted above alongside its feature col
        else:
            new_data[col] = x_df[col].values

    return pd.DataFrame(new_data, columns=out_cols)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_participant_tasks(
    data_path: str | Path,
    features: list[str],
    date_derived_cols: dict[str, Callable[[pd.Series], pd.Series]],
    min_obs: int,
    target: str,
    pid_col: str,
    date_col: str,
    ema_features: list[str],
    sensor_features: list[str],
    demographics_features: list[str] | None = None,
    max_ema_missing: float = 1.0,
    max_sensor_missing: float = 1.0,
    support_fraction: float = 0.3,
    shift_pm: bool = False,
    shift_sensor: bool = False,
    center: bool = False,
    drop_log: list | None = None,
    target_is_continuous: bool = False,
) -> tuple[dict[str, dict[str, torch.Tensor]], dict]:
    """
    Load combined CSV, split each participant's time series into support / query
    sets, and return a dict mapping PID -> task dict, plus a metadata dict.

    Returns:
        tasks : dict[pid -> task dict] with keys:
            x_train       : (1, n_support, n_features + n_maskable)
            y_train       : (1, n_support)   — integer class indices; -100 = missing
            y_train_valid : (1, n_support)   — True where label is real
            x_val         : (1, n_query,   n_features + n_maskable)
            y_val         : (1, n_query)
            y_val_valid   : (1, n_query)
        meta : dict with keys:
            all_feature_cols  : list[str]  — ordered column names for x_train / x_val
            target_col    : str        — target column name

    Args:
        data_path:         Path to combined_EMA_sensor_blocked.csv.
        features:          List of feature column names to include as model input.
        date_derived_cols: Dict mapping column name -> function(date_series) -> values.
                           These columns are recomputed from the Date after gap-filling
                           so they are never NaN. No missingness mask is created for them.
                           Example:
                               {
                                   "day_0":     lambda d: (d.dt.dayofweek == 0).astype(int),
                                   ...
                                   "day_6":     lambda d: (d.dt.dayofweek == 6).astype(int),
                                   "study_day": lambda d: (d - d.min()).dt.days + 1,
                               }
        target:            Binary target column name.
        pid_col:           Participant ID column name.
        date_col:          Date column name.
        ema_features:      Full list of EMA feature column names from data_config.yml
                           (ema_no_drink_intent + ema_drink_intent combined). Used for
                           participant quality checks regardless of which features are
                           requested, so the same participants are included across all
                           feature-set conditions.
        sensor_features:   Full list of sensor feature column names from data_config.yml
                           feature_groups["sensor"]. These are shifted by 1 row per
                           participant (so at timestep t the model sees sensor_{t-1})
                           and renamed with a _prev_day suffix. Also used for quality
                           checks (same reason as ema_features).
        max_ema_missing:   Exclude participant if the fraction of timepoints where all
                           EMA features are NaN exceeds this threshold.
        max_sensor_missing: Exclude participant if the fraction of timepoints where all
                           sensor features are NaN exceeds this threshold.
        support_fraction:  Fraction of each participant's days used as support
                           set (earliest days). The rest are query.
        min_obs:           Minimum number of observed timepoints (at least one EMA or
                           sensor feature non-NaN) required to include a participant.
    """
    data_path = Path(data_path)
    df = pd.read_csv(data_path)
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values([pid_col, date_col]).reset_index(drop=True)

    required_cols = features + [target]
    # Date-derived cols are computed from the Date column after gap-filling, so
    # they don't need to exist in the CSV.
    csv_required = [c for c in required_cols if c not in date_derived_cols]
    missing = [c for c in csv_required if c not in df.columns]
    if missing:
        raise ValueError(f"Columns not found in data: {missing}")

    # PM features are shifted by 1 row per participant (see loop below);
    # rename them so output column names reflect that they are previous-evening values.
    # Sensor features (from data_config.yml feature_groups["sensor"]) are also shifted
    # by 1 row and renamed with a _prev_day suffix for the same reason: at timestep t
    # the model should see sensor_{t-1}, not sensor_t.
    pm_rename     = ({c: c[:-3] + "_prev_pm" for c in features if c.endswith("_pm")}
                     if shift_pm else {})
    _sensor_set   = set(sensor_features)
    sensor_rename = ({c: c + "_prev_day" for c in features if c in _sensor_set}
                     if shift_sensor else {})
    all_renames   = {**pm_rename, **sensor_rename}
    features_out  = [all_renames.get(c, c) for c in features]

    maskable         = [c for c in features_out if c not in date_derived_cols]
    mask_cols        = [f"{c}_missing" for c in maskable]
    all_feature_cols = features_out + mask_cols

    # Centering: decompose each time-varying feature (maskable, minus demographics
    # which are time-invariant) into running_avg + centered columns. cols_to_center
    # here == ema/sensor columns (baseline is excluded by `maskable`, demographics
    # by `_demo_set`). The output layout is data-independent so compute it once;
    # apply_centering is run per participant on the FULL sequence below (before the
    # split) so the expanding mean is continuous across the support/query boundary —
    # like the shifts above.
    if center:
        _demo_set        = set(demographics_features or [])
        cols_to_center   = [c for c in maskable if c not in _demo_set]
        out_feature_cols = centering_col_names(all_feature_cols, cols_to_center)
    else:
        cols_to_center   = []
        out_feature_cols = all_feature_cols

    # QC columns: full EMA + sensor from config, used for participant filtering
    # regardless of which features are requested. This ensures the same participants
    # are included across all feature-set conditions (baseline, +ema, +sensor, all).
    _qc_ema    = [c for c in ema_features    if c not in date_derived_cols]
    _qc_sensor = [c for c in sensor_features if c not in date_derived_cols]
    assert all(c in df.columns for c in _qc_ema + _qc_sensor), \
        f"QC columns missing from CSV: {[c for c in _qc_ema + _qc_sensor if c not in df.columns]}"
    # Extra cols to load for QC that are not already in csv_required
    _qc_extra  = [c for c in _qc_ema + _qc_sensor if c not in csv_required]

    tasks: dict[str, dict[str, torch.Tensor]] = {}
    study_day_date_map: dict[str, dict[str, int]] = {}

    for pid, grp in df.groupby(pid_col):
        grp = grp[[pid_col, date_col] + csv_required + _qc_extra].copy().reset_index(drop=True)

        # Fill in missing dates as rows of NaN so the sequence has no time jumps
        full_dates = pd.date_range(grp[date_col].min(), grp[date_col].max(), freq="D")
        grp = (
            grp.set_index(date_col)
            .reindex(full_dates)
            .rename_axis(date_col)
            .reset_index()
        )
        grp[pid_col] = pid

        # ── Demographics check ───────────────────────────────────────────────
        # Demographics are time-invariant and broadcast to every row in
        # combine_EMA_sensor.R via the date spine. If any row has all-NaN
        # demographics, the R join failed for that participant (likely a PID
        # mismatch). Re-run combine_EMA_sensor.R after verifying the PID.
        if demographics_features:
            _demo_present = [c for c in demographics_features if c in grp.columns]
            if _demo_present and grp[_demo_present].isna().all(axis=1).any():
                raise ValueError(
                    f"Participant {pid}: at least one row has all demographics columns "
                    "NaN. Demographics should be broadcast to every row by "
                    "combine_EMA_sensor.R — check for a PID mismatch in that script."
                )

        # ── Participant quality checks (pre-shift, using full EMA+sensor cols) ──
        # Same missingness definition as combined_eda.qmd: a timepoint is EMA-missing
        # (sensor-missing) if ALL EMA (sensor) columns are NaN for that row.
        # Checks are on the full column sets from config so results are consistent
        # across feature-set conditions.
        n = len(grp)

        n_obs = int(grp[_qc_ema + _qc_sensor].notna().any(axis=1).sum()) \
                if (_qc_ema or _qc_sensor) else n
        if n_obs < min_obs:
            if drop_log is not None:
                drop_log.append({"pid": pid, "stage": "qc_min_obs",
                                 "detail": f"n_obs={n_obs} < min_obs={min_obs}"})
            continue

        if _qc_ema:
            pct_ema = float(grp[_qc_ema].isna().all(axis=1).mean())
            if pct_ema > max_ema_missing:
                if drop_log is not None:
                    drop_log.append({"pid": pid, "stage": "qc_ema_missing",
                                     "detail": f"pct_ema_missing={pct_ema:.3f} > {max_ema_missing}"})
                continue

        if _qc_sensor:
            pct_sensor = float(grp[_qc_sensor].isna().all(axis=1).mean())
            if pct_sensor > max_sensor_missing:
                if drop_log is not None:
                    drop_log.append({"pid": pid, "stage": "qc_sensor_missing",
                                     "detail": f"pct_sensor_missing={pct_sensor:.3f} > {max_sensor_missing}"})
                continue

        # Drop QC-only columns before feature engineering
        grp = grp.drop(columns=_qc_extra)

        # Compute date-derived columns from Date after gap-filling.
        # These must not be pre-existing CSV columns — they are always derived here.
        for col, fn in date_derived_cols.items():
            if col in grp.columns:
                raise ValueError(f"date_derived_col '{col}' already exists in data; it should not be a raw CSV column")
            grp[col] = fn(grp[date_col])

        # Record the night index for EVERY run, not only when study_day happens
        # to be a requested feature. It is an identifier, not a predictor: the
        # prediction CSVs join to night-level tables on (pid, study_day), so a
        # feature set without days-in-study, which is all of the reported sets, would
        # otherwise produce predictions whose nights cannot be dated at all.
        # Computed here rather than added to grp so the feature columns are
        # untouched; the formula matches the date_derived_cols lambda exactly.
        if "study_day" in grp.columns:
            _days = grp["study_day"].astype(int)
        else:
            _d = grp[date_col]
            _days = ((_d - _d.min()).dt.days + 1).astype(int)
        study_day_date_map[str(pid)] = copy.deepcopy(
            dict(zip(grp[date_col].dt.strftime("%Y-%m-%d"), _days)))

        # Shift PM features down by 1 row (per participant) so that at timestep t
        # the model sees PM_{t-1} (previous evening) alongside AM_t (current morning).
        # Shift sensor features down by 1 row for the same reason: sensor_{t-1} avoids
        # using same-day sensor data concurrent with the drinking event on night t.
        # The first row's shifted values become NaN, which are caught by the missingness
        # mask below and zero-padded. The last row already has NaN target and is
        # effectively dropped, so no information is lost at that end.
        pm_cols = [c for c in features if c.endswith("_pm")]
        if pm_cols and shift_pm:
            grp[pm_cols] = grp[pm_cols].shift(1)
            grp = grp.rename(columns=pm_rename)

        sensor_cols = [c for c in features if c in _sensor_set]
        if sensor_cols and shift_sensor:
            grp[sensor_cols] = grp[sensor_cols].shift(1)
            grp = grp.rename(columns=sensor_rename)

        grp = grp[features_out + [target]].reset_index(drop=True)

        n_support = max(1, int(np.floor(n * support_fraction)))

        # Sanity check: date-derived columns must have no NaNs after recomputation
        derived_cols = list(date_derived_cols.keys())
        if grp[derived_cols].isna().any().any():
            raise ValueError(
                f"Participant {pid}: NaNs found in date-derived columns {derived_cols}"
            )

        # Missingness mask only for non-date-derived features, then fill NaN with 0
        grp[mask_cols] = grp[maskable].isna().astype(np.float32)
        grp[features_out] = grp[features_out].fillna(0.0)

        # Center over the FULL per-participant sequence (before the split below) so
        # the expanding mean is continuous; passthrough when center is False.
        grp_out = (apply_centering(grp[all_feature_cols], cols_to_center, out_feature_cols)
                   if center else grp[all_feature_cols])
        x = torch.tensor(grp_out.values, dtype=torch.float32)

        # NaN targets encoded as -100 (ignored by CrossEntropyLoss by default)
        # y_valid marks which timesteps have a real label.
        # A continuous target keeps the same sentinel but stays float, so a
        # non-integral value is not truncated on the way to the y CSVs.
        y_valid = torch.tensor(grp[target].notna().values, dtype=torch.bool)
        y = torch.tensor(grp[target].fillna(-100).values,
                         dtype=torch.float32 if target_is_continuous else torch.long)

        tasks[str(pid)] = {
            "x_train":       x[:n_support].unsqueeze(0),        # (1, n_support, n_features*2)
            "y_train":       y[:n_support].unsqueeze(0),        # (1, n_support)
            "y_train_valid": y_valid[:n_support].unsqueeze(0),  # (1, n_support)
            "x_val":         x[n_support:].unsqueeze(0),        # (1, n_query, n_features*2)
            "y_val":         y[n_support:].unsqueeze(0),        # (1, n_query)
            "y_val_valid":   y_valid[n_support:].unsqueeze(0),  # (1, n_query)
        }

    meta = {"all_feature_cols": out_feature_cols, "target_col": target, "study_day_date_map": study_day_date_map}
    return tasks, meta
