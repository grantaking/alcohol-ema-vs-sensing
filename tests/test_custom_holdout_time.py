"""
Tests for scripts/experiments/custom_holdout_time.py

load_temporal_tasks : the four temporal task views, slice geometry, study_day
                      alignment, leakage-safety (no future slice in any training
                      range), and skipping.
build_predictions_df: study_day alignment + chunk-phantom padding.

run_temporal_hpo    : one Ray-backed integration smoke test (slow) confirming the
                      HPO -> run_method wiring returns a best config.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from scripts.experiments.custom_holdout_time import (
    load_temporal_tasks,
    build_predictions_df,
    run_temporal_hpo,
)
from scripts.experiments.hpo import _build_search_space

FEATURE_COLS = ["day_0", "study_day", "happy"]
TARGET_COL = "drink_TF"
SD = FEATURE_COLS.index("study_day")


def _write_feature_set(tmp_path, *, n_ppts=2, n_days=20, seed=0, y_full=None):
    """Minimal saved feature-set folder; study_day = 1..n_days so slices are checkable.
    y_full: optional explicit label array (default: alternating 0/1)."""
    rng = np.random.default_rng(seed)
    subdir = tmp_path / "fs"
    subdir.mkdir()
    (subdir / "meta.json").write_text(json.dumps({
        "feature_cols": FEATURE_COLS, "target_col": TARGET_COL,
    }))
    n_support = max(1, int(np.floor(n_days * 0.3)))  # earliest days -> support
    # Alternating 0/1 labels guarantee both classes in every contiguous slice of
    # length >= 2, so the >=2-class scored-query filter keeps these participants.
    default_y = (np.arange(n_days) % 2).astype(int) if y_full is None else np.asarray(y_full)
    for i in range(n_ppts):
        pid = f"p{i}"
        x = np.column_stack([
            rng.integers(0, 2, n_days),       # day_0
            np.arange(1, n_days + 1),         # study_day 1..n_days
            rng.integers(0, 100, n_days),     # happy
        ]).astype(float)
        y = default_y
        for split, sl in (("support", slice(0, n_support)), ("query", slice(n_support, None))):
            pd.DataFrame(x[sl], columns=FEATURE_COLS).to_csv(
                subdir / f"ppt_{pid}_x_{split}.csv", index=False)
            pd.DataFrame({TARGET_COL: y[sl]}).to_csv(
                subdir / f"ppt_{pid}_y_{split}.csv", index=False)
    return tmp_path


def _days(task, key):
    """study_day values in a task's support ('x_train') or query ('x_val')."""
    return task[key][0, :, SD].round().long().tolist()


def _load(root, **kw):
    return load_temporal_tasks(root, "fs", **kw)


# ---------------------------------------------------------------------------
# Slice geometry (n_days=20, early=0.7, hpo_holdout=0.3, meta=0.5)
#   early=1..14, late=15..20; early_train=1..9, early_holdout=10..14
#   final meta: 1..7 | 8..14 ;  hpo meta: 1..4 | 5..9
# ---------------------------------------------------------------------------

def test_slice_days_are_correct(tmp_path):
    root = _write_feature_set(tmp_path, n_ppts=1, n_days=20)
    fmt, fev, hmt, hev, meta, skipped = _load(root)
    assert skipped == []
    pid = next(iter(fev))

    assert _days(fev[pid], "x_train") == list(range(1, 15))    # final eval support = early
    assert _days(fev[pid], "x_val")   == list(range(15, 21))   # final eval query  = late
    assert _days(fmt[pid], "x_train") == list(range(1, 8))     # final meta A
    assert _days(fmt[pid], "x_val")   == list(range(8, 15))    # final meta B
    assert _days(hev[pid], "x_train") == list(range(1, 10))    # hpo eval support = early_train
    assert _days(hev[pid], "x_val")   == list(range(10, 15))   # hpo eval query   = early_holdout
    assert _days(hmt[pid], "x_train") == list(range(1, 5))     # hpo meta A
    assert _days(hmt[pid], "x_val")   == list(range(5, 10))    # hpo meta B


def test_no_future_slice_leaks_into_training_ranges(tmp_path):
    """'late' must not appear in any training range; 'early_holdout' must not appear
    in the HPO meta-training tasks (MAML's leakage guard)."""
    root = _write_feature_set(tmp_path, n_ppts=2, n_days=20)
    fmt, fev, hmt, hev, meta, skipped = _load(root)
    late = set(range(15, 21))
    early_holdout = set(range(10, 15))
    for pid in fev:
        # late never trained on
        for task, key in [(fmt[pid], "x_train"), (fmt[pid], "x_val"),
                          (fev[pid], "x_train"),
                          (hmt[pid], "x_train"), (hmt[pid], "x_val"),
                          (hev[pid], "x_train")]:
            assert set(_days(task, key)).isdisjoint(late)
        # early_holdout never in HPO meta-training (it is the HPO score slice)
        assert set(_days(hmt[pid], "x_train")).isdisjoint(early_holdout)
        assert set(_days(hmt[pid], "x_val")).isdisjoint(early_holdout)


def test_all_views_share_the_same_participants(tmp_path):
    root = _write_feature_set(tmp_path, n_ppts=3, n_days=20)
    fmt, fev, hmt, hev, meta, skipped = _load(root)
    keys = set(fev)
    assert set(fmt) == keys == set(hmt) == set(hev)


def test_short_sequence_skipped(tmp_path):
    """A sequence too short to form all the slices is skipped."""
    root = _write_feature_set(tmp_path, n_ppts=2, n_days=3)
    fmt, fev, hmt, hev, meta, skipped = _load(root)
    assert fev == {} and set(skipped) == {"p0", "p1"}


def test_single_class_scored_query_skipped(tmp_path):
    """A participant whose 'late' scored query is single-class is skipped (AUC would be NaN)."""
    n_days = 20
    y = (np.arange(n_days) % 2).astype(int)
    y[14:] = 0   # late = days 15..20 (indices 14..19) all class 0 -> single class
    root = _write_feature_set(tmp_path, n_ppts=1, n_days=n_days, y_full=y)
    fmt, fev, hmt, hev, meta, skipped = _load(root)
    assert fev == {} and skipped == ["p0"]


def test_validity_masks_set(tmp_path):
    root = _write_feature_set(tmp_path, n_ppts=1, n_days=20)
    _, fev, _, _, _, _ = _load(root)
    pid = next(iter(fev))
    assert fev[pid]["y_train_valid"].dtype == torch.bool
    assert fev[pid]["y_val_valid"].dtype == torch.bool


# ---------------------------------------------------------------------------
# build_predictions_df
# ---------------------------------------------------------------------------

def test_build_predictions_df_study_day_and_phantom_padding():
    n_query, n_feat = 5, len(FEATURE_COLS)
    xv = torch.zeros(1, n_query, n_feat)
    xv[0, :, SD] = torch.tensor([15., 16., 17., 18., 19.])
    eval_tasks = {"p0": {"x_val": xv}}
    preds = {"p0": {
        "y_true":   [1, 0, 1, 0, 1, -100, -100],   # 2 trailing chunk phantoms
        "y_pred":   [1, 0, 0, 0, 1, 0, 0],
        "y_prob_0": [.1, .9, .6, .7, .2, .5, .5],
        "y_prob_1": [.9, .1, .4, .3, .8, .5, .5],
    }}
    df = build_predictions_df(preds, eval_tasks, FEATURE_COLS)
    assert list(df.columns) == ["pid", "study_day", "y_true", "y_pred", "y_prob_0", "y_prob_1"]
    assert df["study_day"].iloc[:5].tolist() == [15, 16, 17, 18, 19]
    assert df["study_day"].iloc[5:].isna().all()


def test_build_predictions_df_no_study_day_column():
    cols = ["day_0", "happy"]
    xv = torch.zeros(1, 3, len(cols))
    eval_tasks = {"p0": {"x_val": xv}}
    preds = {"p0": {"y_true": [1, 0, 1], "y_pred": [1, 0, 1],
                    "y_prob_0": [.2, .8, .3], "y_prob_1": [.8, .2, .7]}}
    df = build_predictions_df(preds, eval_tasks, cols)
    assert "study_day" not in df.columns


# ---------------------------------------------------------------------------
# run_temporal_hpo — integration smoke test (uses Ray; slow)
# ---------------------------------------------------------------------------

_HPO_INPUT_DIM = 4
_HPO_SPACE = _build_search_space({
    "meta_lr":      {"dist": "loguniform", "low": 1e-4, "high": 1e-1},
    "inner_lr":     {"dist": "loguniform", "low": 1e-4, "high": 1e-1},
    "hidden_dim":   {"dist": "choice",     "values": [8]},
    "dropout":      {"dist": "uniform",    "low": 0.1,  "high": 0.3},
    "weight_decay": {"dist": "loguniform", "low": 1e-4, "high": 1e-1},
})


def _torch_task(n_tr=6, n_val=4, seed=0):
    """Tiny task with both label classes present (so AUC is defined)."""
    g = torch.Generator().manual_seed(seed)
    yt = torch.tensor([(i % 2) for i in range(n_tr)]).unsqueeze(0)
    yv = torch.tensor([(i % 2) for i in range(n_val)]).unsqueeze(0)
    return {
        "x_train": torch.randn(1, n_tr,  _HPO_INPUT_DIM, generator=g),
        "y_train": yt,
        "x_val":   torch.randn(1, n_val, _HPO_INPUT_DIM, generator=g),
        "y_val":   yv,
    }


def test_run_temporal_hpo_returns_config():
    """End-to-end wiring: HPO scores configs on a fixed train/holdout split and
    returns a best config. adam_scratch drops inner_lr from the search space."""
    meta_train = [_torch_task(seed=i)       for i in range(4)]
    eval_tasks = [_torch_task(seed=100 + i) for i in range(4)]
    cfg = run_temporal_hpo(
        method="adam_scratch", model_type="gru",
        meta_train_tasks=meta_train, eval_tasks=eval_tasks,
        input_dim=_HPO_INPUT_DIM, search_space=_HPO_SPACE,
        max_t=2, n_trials=2, tune_seed=42, torch_seed=42,
        device=torch.device("cpu"), ray_tmpdir=None, n_cpus=1,
        time_budget_s=None, trial_time_limit_s=None, chunk_size=None,
    )
    assert {"meta_lr", "hidden_dim", "dropout", "weight_decay"} <= set(cfg)
    assert "inner_lr" not in cfg   # adam_scratch is not in _METHODS_WITH_INNER_LR
