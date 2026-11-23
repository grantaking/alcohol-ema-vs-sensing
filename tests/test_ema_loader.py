import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from alcoholmaml.utils.config import load_data_config
from alcoholmaml.utils.ema_loader import load_participant_tasks, resolve_features


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

N_PARTICIPANTS = 3
N_DAYS = 20  # enough for support/query split at 0.3 (6 support, 14 query)

# EMA is split into no-drink-intent / drink-intent groups, and sensor features
# are split into per-time-block groups (sensor_<block>), mirroring data_config.yml.
FEATURE_GROUPS = {
    "baseline_dow":        ["day_of_week"],
    "numdays":             ["study_day"],
    "demographics":        ["demo_age"],
    "ema_no_drink_intent": ["happy", "stress"],
    "ema_drink_intent":    ["drink_intent"],
    "sensor_s0e12":        ["steps_s0e12"],
    "sensor_s12e24":       ["steps_s12e24"],
}

# Half-open [start, end) hour ranges for each sensor block (keys match the
# 'sensor_<block>' group suffixes above). Used to order blocks for 'all'.
SENSOR_TIME_BLOCKS = {
    "s0e12":  [0, 12],
    "s12e24": [12, 24],
}

EMA_FEATURES    = FEATURE_GROUPS["ema_no_drink_intent"] + FEATURE_GROUPS["ema_drink_intent"]
SENSOR_FEATURES = FEATURE_GROUPS["sensor_s0e12"] + FEATURE_GROUPS["sensor_s12e24"]

COLUMNS = {
    "pid":    "PID",
    "date":   "Date",
    "target": "drink_TF",
}

DATE_DERIVED_COLS = {
    "day_of_week": lambda d: d.dt.dayofweek,
    "study_day":   lambda d: (d - d.min()).dt.days + 1,
}


def make_combined_csv(tmp_path, n_participants=N_PARTICIPANTS, n_days=N_DAYS,
                      seed=42):
    """
    Minimal synthetic combined_EMA_sensor_blocked.csv mimicking the output of
    combine_EMA_sensor.R joined with CHEEARS_data_cleaning.py output.

    Columns:
        PID          — participant ID, e.g. "p1" (matches post-normalised format
                       in combine_EMA_sensor.R: strip leading zeros from EMA PIDs)
        Date         — one row per participant per day, chronologically ordered
        day_of_week  — 0 (Mon) – 6 (Sun)   [baseline_dow]
        study_day    — integer day index since participant start  [numdays]
        demo_age     — time-invariant demographic  [demographics]
        happy/stress — EMA mood items  [ema_no_drink_intent]
        drink_intent — EMA drink-intent item  [ema_drink_intent]
        steps_s0e12  — placeholder sensor feature, midnight–noon block  [sensor_s0e12]
        steps_s12e24 — placeholder sensor feature, noon–midnight block  [sensor_s12e24]
        drink_TF     — binary outcome from am_data.csv (0/1)
    """
    rng = np.random.default_rng(seed)
    base_date = pd.Timestamp("2023-01-01")
    rows = []
    for pid_num in range(1, n_participants + 1):
        pid = f"p{pid_num}"
        for day in range(n_days):
            date = base_date + pd.Timedelta(days=day)
            rows.append({
                "PID": pid,
                "Date": date.date(),
                "day_of_week": date.dayofweek,
                "study_day": day,
                "demo_age": 20 + pid_num,  # time-invariant; same value every row
                "happy": int(rng.integers(0, 101)),
                "stress": int(rng.integers(0, 101)),
                "drink_intent": int(rng.integers(0, 2)),
                "steps_s0e12": int(rng.integers(1_000, 10_001)),
                "steps_s12e24": int(rng.integers(1_000, 10_001)),
                "drink_TF": int(rng.integers(0, 2)),
            })
    path = tmp_path / "combined_EMA_sensor_blocked.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def make_data_config(tmp_path):
    path = tmp_path / "data_config.yml"
    with open(path, "w") as f:
        yaml.dump({"files": {}, "filtering": {}, "feature_groups": FEATURE_GROUPS,
                   "columns": COLUMNS, "sensor_time_blocks": SENSOR_TIME_BLOCKS}, f)
    return path


# ---------------------------------------------------------------------------
# load_data_config
# ---------------------------------------------------------------------------

def test_load_data_config(tmp_path):
    config_path = make_data_config(tmp_path)
    cfg = load_data_config(config_path)
    groups = cfg["feature_groups"]
    cols = cfg["columns"]
    assert set(groups.keys()) == set(FEATURE_GROUPS.keys())
    assert groups["baseline_dow"] == FEATURE_GROUPS["baseline_dow"]
    assert groups["ema_no_drink_intent"] == FEATURE_GROUPS["ema_no_drink_intent"]
    assert groups["sensor_s0e12"] == FEATURE_GROUPS["sensor_s0e12"]
    assert cols == COLUMNS
    assert cfg["sensor_time_blocks"] == SENSOR_TIME_BLOCKS


# ---------------------------------------------------------------------------
# resolve_features
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("feature_set,expected_groups", [
    ("baseline_dow",                              ["baseline_dow"]),
    ("baseline_dow+numdays",                      ["baseline_dow", "numdays"]),
    ("baseline_dow+numdays+demographics",         ["baseline_dow", "numdays", "demographics"]),
    ("baseline_dow+numdays+demographics+ema_no_drink_intent",
        ["baseline_dow", "numdays", "demographics", "ema_no_drink_intent"]),
    ("baseline_dow+numdays+demographics+ema_no_drink_intent+ema_drink_intent",
        ["baseline_dow", "numdays", "demographics", "ema_no_drink_intent", "ema_drink_intent"]),
    ("baseline_dow+numdays+demographics+sensor_s0e12",
        ["baseline_dow", "numdays", "demographics", "sensor_s0e12"]),
    ("baseline_dow+numdays+demographics+sensor_s0e12+sensor_s12e24",
        ["baseline_dow", "numdays", "demographics", "sensor_s0e12", "sensor_s12e24"]),
    ("all",
        ["baseline_dow", "numdays", "demographics", "ema_no_drink_intent",
         "ema_drink_intent", "sensor_s0e12", "sensor_s12e24"]),
])
def test_resolve_features(feature_set, expected_groups):
    expected = []
    for g in expected_groups:
        expected.extend(FEATURE_GROUPS[g])
    result = resolve_features(feature_set, FEATURE_GROUPS, SENSOR_TIME_BLOCKS)
    assert result == expected


def test_resolve_features_always_includes_baseline():
    for fs in ["baseline_dow", "baseline_dow+numdays", "baseline_dow+numdays+demographics",
               "baseline_dow+numdays+demographics+ema_no_drink_intent",
               "baseline_dow+numdays+demographics+sensor_s0e12", "all"]:
        features = resolve_features(fs, FEATURE_GROUPS, SENSOR_TIME_BLOCKS)
        for col in FEATURE_GROUPS["baseline_dow"]:
            assert col in features, f"baseline_dow column '{col}' missing from '{fs}'"


def test_resolve_features_invalid():
    with pytest.raises(ValueError):
        resolve_features("ema_no_drink_intent", FEATURE_GROUPS)  # bare ema without baseline
    with pytest.raises(ValueError):
        resolve_features("sensor_s0e12", FEATURE_GROUPS)
    with pytest.raises(ValueError):
        resolve_features("ema_no_drink_intent+sensor_s0e12", FEATURE_GROUPS)


def test_resolve_features_all_requires_time_blocks():
    # 'all' must sort the sensor blocks chronologically, so it needs the blocks.
    with pytest.raises(ValueError, match="sensor_time_blocks"):
        resolve_features("all", FEATURE_GROUPS)


# ---------------------------------------------------------------------------
# load_participant_tasks — structure and shapes
# ---------------------------------------------------------------------------

EXPECTED_TASK_KEYS = {
    "x_train", "y_train", "y_train_valid",
    "x_val",   "y_val",   "y_val_valid",
}


def test_load_participant_tasks_keys_and_dtypes(tmp_path):
    data_path = make_combined_csv(tmp_path)
    features = resolve_features("all", FEATURE_GROUPS, SENSOR_TIME_BLOCKS)
    tasks, meta = load_participant_tasks(data_path, features, DATE_DERIVED_COLS,
                                   min_obs=4, target=COLUMNS["target"],
                                   pid_col=COLUMNS["pid"], date_col=COLUMNS["date"],
                                   ema_features=EMA_FEATURES,
                                   sensor_features=SENSOR_FEATURES,
                                   support_fraction=0.3)

    assert len(tasks) == N_PARTICIPANTS
    for pid, task in tasks.items():
        assert set(task.keys()) == EXPECTED_TASK_KEYS
        assert task["x_train"].dtype == torch.float32
        assert task["y_train"].dtype == torch.long
        assert task["x_val"].dtype == torch.float32
        assert task["y_val"].dtype == torch.long
        assert task["y_train_valid"].dtype == torch.bool
        assert task["y_val_valid"].dtype == torch.bool


def test_load_participant_tasks_shapes(tmp_path):
    data_path = make_combined_csv(tmp_path)
    features = resolve_features("all", FEATURE_GROUPS, SENSOR_TIME_BLOCKS)
    n_features = len(features)
    support_fraction = 0.3
    n_support = max(1, int(np.floor(N_DAYS * support_fraction)))  # 6
    n_query = N_DAYS - n_support                                   # 14

    tasks, meta = load_participant_tasks(data_path, features, DATE_DERIVED_COLS,
                                   min_obs=4, target=COLUMNS["target"],
                                   pid_col=COLUMNS["pid"], date_col=COLUMNS["date"],
                                   ema_features=EMA_FEATURES,
                                   sensor_features=SENSOR_FEATURES,
                                   support_fraction=support_fraction)
    n_maskable = len([f for f in features if f not in DATE_DERIVED_COLS])
    for pid, task in tasks.items():
        # x has original features + missingness mask columns (date-derived excluded)
        assert task["x_train"].shape == (1, n_support, n_features + n_maskable), \
            f"x_train shape mismatch for {pid}: {task['x_train'].shape}"
        assert task["y_train"].shape == (1, n_support)
        assert task["y_train_valid"].shape == (1, n_support)
        assert task["x_val"].shape == (1, n_query, n_features + n_maskable)
        assert task["y_val"].shape == (1, n_query)
        assert task["y_val_valid"].shape == (1, n_query)


# ---------------------------------------------------------------------------
# load_participant_tasks — edge cases
# ---------------------------------------------------------------------------

def test_load_participant_tasks_excludes_sparse_participants(tmp_path):
    """Participants with fewer than min_obs rows should be excluded."""
    data_path = make_combined_csv(tmp_path, n_participants=2, n_days=20)
    df = pd.read_csv(data_path)
    sparse = pd.DataFrame([{
        "PID": "p99", "Date": "2023-01-01",
        "day_of_week": 0, "study_day": 0, "demo_age": 25,
        "happy": 50, "stress": 50, "drink_intent": 0,
        "steps_s0e12": 5000, "steps_s12e24": 5000, "drink_TF": 0,
    }, {
        "PID": "p99", "Date": "2023-01-02",
        "day_of_week": 1, "study_day": 1, "demo_age": 25,
        "happy": 60, "stress": 40, "drink_intent": 1,
        "steps_s0e12": 6000, "steps_s12e24": 6000, "drink_TF": 1,
    }])
    pd.concat([df, sparse]).to_csv(data_path, index=False)

    features = resolve_features("baseline_dow", FEATURE_GROUPS, SENSOR_TIME_BLOCKS)
    feat_set = set(features)
    tasks, meta = load_participant_tasks(data_path, features,
                                   {k: v for k, v in DATE_DERIVED_COLS.items() if k in feat_set},
                                   min_obs=4, target=COLUMNS["target"],
                                   pid_col=COLUMNS["pid"], date_col=COLUMNS["date"],
                                   ema_features=EMA_FEATURES,
                                   sensor_features=SENSOR_FEATURES,
                                   support_fraction=0.3)
    assert "p99" not in tasks
    assert len(tasks) == 2


def test_load_participant_tasks_nan_feature_sets_mask(tmp_path):
    """NaN features should set missingness mask to 1 and be filled with 0."""
    data_path = make_combined_csv(tmp_path, n_participants=1, n_days=20)
    df = pd.read_csv(data_path)
    df.loc[df.index[0], "happy"] = np.nan
    df.to_csv(data_path, index=False)

    features = resolve_features("baseline_dow+numdays+demographics+ema_no_drink_intent",
                                FEATURE_GROUPS, SENSOR_TIME_BLOCKS)
    tasks, meta = load_participant_tasks(data_path, features, DATE_DERIVED_COLS,
                                   min_obs=4, target=COLUMNS["target"],
                                   pid_col=COLUMNS["pid"], date_col=COLUMNS["date"],
                                   ema_features=EMA_FEATURES,
                                   sensor_features=SENSOR_FEATURES,
                                   support_fraction=0.3)
    assert "p1" in tasks
    # Row count unchanged — NaN rows are kept
    n_total = tasks["p1"]["x_train"].shape[1] + tasks["p1"]["x_val"].shape[1]
    assert n_total == N_DAYS
    happy_missing_idx = meta["all_feature_cols"].index("happy_missing")
    happy_idx         = meta["all_feature_cols"].index("happy")
    # NaN row: mask=1, value=0
    assert tasks["p1"]["x_train"][0, 0, happy_missing_idx].item() == 1.0
    assert tasks["p1"]["x_train"][0, 0, happy_idx].item() == 0.0
    # Non-NaN row: mask=0
    assert tasks["p1"]["x_train"][0, 1, happy_missing_idx].item() == 0.0


def test_load_participant_tasks_nan_target_encoded(tmp_path):
    """NaN targets should be encoded as -100 with y_valid=False."""
    data_path = make_combined_csv(tmp_path, n_participants=1, n_days=20)
    df = pd.read_csv(data_path)
    df.loc[df.index[0], "drink_TF"] = np.nan
    df.to_csv(data_path, index=False)

    features = resolve_features("baseline_dow", FEATURE_GROUPS, SENSOR_TIME_BLOCKS)
    feat_set = set(features)
    tasks, meta = load_participant_tasks(data_path, features,
                                   {k: v for k, v in DATE_DERIVED_COLS.items() if k in feat_set},
                                   min_obs=4, target=COLUMNS["target"],
                                   pid_col=COLUMNS["pid"], date_col=COLUMNS["date"],
                                   ema_features=EMA_FEATURES,
                                   sensor_features=SENSOR_FEATURES,
                                   support_fraction=0.3)
    assert "p1" in tasks
    n_total = tasks["p1"]["x_train"].shape[1] + tasks["p1"]["x_val"].shape[1]
    assert n_total == N_DAYS
    assert tasks["p1"]["y_train"][0, 0].item() == -100
    assert tasks["p1"]["y_train_valid"][0, 0].item() == False
    # Non-NaN rows should have y_valid=True
    assert tasks["p1"]["y_train_valid"][0, 1:].all()


def test_load_participant_tasks_missing_dates_filled(tmp_path):
    """A gap in dates should be filled with a NaN row."""
    n_days = 20
    data_path = make_combined_csv(tmp_path, n_participants=1, n_days=n_days)
    df = pd.read_csv(data_path)
    df = df.drop(df[df["study_day"].isin([5, 6, 10])].index)
    df.to_csv(data_path, index=False)

    features = resolve_features("baseline_dow+numdays+demographics+ema_no_drink_intent",
                                FEATURE_GROUPS, SENSOR_TIME_BLOCKS)
    tasks, meta = load_participant_tasks(data_path, features, DATE_DERIVED_COLS,
                                   min_obs=4, target=COLUMNS["target"],
                                   pid_col=COLUMNS["pid"], date_col=COLUMNS["date"],
                                   ema_features=EMA_FEATURES,
                                   sensor_features=SENSOR_FEATURES,
                                   support_fraction=0.3)
    assert "p1" in tasks
    n_total = tasks["p1"]["x_train"].shape[1] + tasks["p1"]["x_val"].shape[1]
    assert n_total == n_days


def test_load_participant_tasks_missing_column_raises(tmp_path):
    """Requesting a column not in the CSV should raise ValueError."""
    data_path = make_combined_csv(tmp_path)
    features = ["day_of_week", "nonexistent_col"]
    with pytest.raises(ValueError, match="Columns not found"):
        load_participant_tasks(data_path, features, DATE_DERIVED_COLS,
                               min_obs=4, target=COLUMNS["target"],
                               pid_col=COLUMNS["pid"], date_col=COLUMNS["date"],
                               ema_features=EMA_FEATURES,
                               sensor_features=SENSOR_FEATURES)


def test_load_participant_tasks_targets_are_binary_or_sentinel(tmp_path):
    """Valid drink_TF values should be 0 or 1; missing encoded as -100."""
    data_path = make_combined_csv(tmp_path)
    features = resolve_features("baseline_dow", FEATURE_GROUPS, SENSOR_TIME_BLOCKS)
    feat_set = set(features)
    tasks, meta = load_participant_tasks(data_path, features,
                                   {k: v for k, v in DATE_DERIVED_COLS.items() if k in feat_set},
                                   min_obs=4, target=COLUMNS["target"],
                                   pid_col=COLUMNS["pid"], date_col=COLUMNS["date"],
                                   ema_features=EMA_FEATURES,
                                   sensor_features=SENSOR_FEATURES)
    for task in tasks.values():
        for key in ("y_train", "y_val"):
            vals = set(task[key].flatten().tolist())
            assert all(v in {0, 1, -100} for v in vals)


def test_load_participant_tasks_sensor_renamed_and_shifted(tmp_path):
    """Sensor features should be renamed to _prev_day and shifted by 1 row."""
    data_path = make_combined_csv(tmp_path, n_participants=1, n_days=20, seed=0)
    df = pd.read_csv(data_path)

    features = resolve_features("all", FEATURE_GROUPS, SENSOR_TIME_BLOCKS)
    tasks, meta = load_participant_tasks(data_path, features, DATE_DERIVED_COLS,
                                   min_obs=4, target=COLUMNS["target"],
                                   pid_col=COLUMNS["pid"], date_col=COLUMNS["date"],
                                   ema_features=EMA_FEATURES,
                                   sensor_features=SENSOR_FEATURES,
                                   support_fraction=0.3,
                                   shift_sensor=True)

    # Renamed column should be present; original name should not
    assert "steps_s0e12_prev_day" in meta["all_feature_cols"]
    assert "steps_s0e12" not in meta["all_feature_cols"]

    # Row 0: NaN from shift → value=0, mask=1
    col_idx  = meta["all_feature_cols"].index("steps_s0e12_prev_day")
    mask_idx = meta["all_feature_cols"].index("steps_s0e12_prev_day_missing")
    assert tasks["p1"]["x_train"][0, 0, col_idx].item() == 0.0
    assert tasks["p1"]["x_train"][0, 0, mask_idx].item() == 1.0

    # Row 1: should contain the original row-0 sensor value (shifted down by 1)
    original_row0_val = float(df.loc[df["PID"] == "p1", "steps_s0e12"].iloc[0])
    assert tasks["p1"]["x_train"][0, 1, col_idx].item() == original_row0_val
