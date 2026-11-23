"""
Config loaders for data_config.yml, train_config.yml, and expt_config.yml.
"""

from __future__ import annotations

from pathlib import Path

import yaml


def _check_no_extra_keys(cfg: dict, expected: set, config_path: str | Path) -> None:
    extra = set(cfg) - expected
    if extra:
        raise ValueError(f"Unexpected keys in {config_path}: {sorted(extra)}")


def load_data_config(config_path: str | Path) -> dict:
    """
    Load data configuration from a YAML file.

    Returns a dict with keys:
        files          : dict
        filtering      : dict
        feature_groups : dict[str, list[str]]
        columns        : dict with keys 'pid', 'date', 'target'
        outcomes_available : dict[str, dict] | None  (metadata for each derived
                             outcome; `columns.target` selects the active one)
        binge_definition   : dict | None  (NIAAA thresholds by sex code, consumed
                             by combine_EMA_sensor.R, not by Python)
    """
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    _check_no_extra_keys(
        cfg,
        {"files", "filtering", "feature_groups", "columns", "demographics_recoding",
         "sensor_time_blocks", "sensor_columns_to_use", "outcomes_available",
         "binge_definition"},
        config_path,
    )
    outcomes = cfg.get("outcomes_available")
    target = cfg["columns"]["target"]
    if outcomes and target not in outcomes:
        raise ValueError(
            f"columns.target is '{target}' but outcomes_available lists "
            f"{sorted(outcomes)}. Add it there, or fix the target."
        )
    return {
        "files":                  cfg["files"],
        "filtering":              cfg["filtering"],
        "feature_groups":         cfg["feature_groups"],
        "columns":                cfg["columns"],
        "demographics_recoding":  cfg.get("demographics_recoding"),
        "sensor_time_blocks":     cfg.get("sensor_time_blocks"),
        "sensor_columns_to_use":  cfg.get("sensor_columns_to_use"),
        "outcomes_available":     outcomes,
        "binge_definition":       cfg.get("binge_definition"),
    }


def load_expt_config(config_path: str | Path) -> dict:
    """
    Load experiment configuration from a YAML file (expt_config.yml).

    Returns a dict with keys:
        n_outer_fold_groups : int
        outer_fold_seed     : int
        n_outer_fold_reps   : int  (repetitions of the k-fold split; default 1,
                                   so configs written before repeated CV existed
                                   still load and behave as a single split)
    """
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    _check_no_extra_keys(
        cfg,
        {"n_outer_fold_groups", "outer_fold_seed", "n_outer_fold_reps"},
        config_path,
    )
    return {
        "n_outer_fold_groups": cfg["n_outer_fold_groups"],
        "outer_fold_seed":     cfg["outer_fold_seed"],
        "n_outer_fold_reps":   int(cfg.get("n_outer_fold_reps", 1)),
    }


def load_train_config(config_path: str | Path) -> dict:
    """
    Load training configuration from a YAML file (train_config.yml).

    Returns a dict with keys:
        support_fraction  : float
        hidden_dim        : int
        dropout           : float
        weight_decay      : float
        meta_steps        : int
        meta_lr           : float
        inner_lr          : float
        inner_steps       : int
        train_steps       : int
        torch_seed        : int
        tune_seed         : int
        shuffle_seed      : int
        hpo_n_trials      : int
        hpo_n_folds       : int
        hpo_search_space  : dict
    """
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    _check_no_extra_keys(cfg, {
        "support_fraction", "hidden_dim", "dropout", "weight_decay",
        "meta_steps", "meta_lr", "inner_lr", "inner_steps", "train_steps",
        "torch_seed", "tune_seed", "shuffle_seed",
        "hpo_n_trials", "hpo_n_folds", "hpo_search_space",
        "hpo_time_budget_s", "trial_time_limit_s",
        "holdout_time_early_fraction", "holdout_time_hpo_holdout_fraction",
        "holdout_time_meta_fraction",
        "chunk_size",
    }, config_path)
    return {
        "support_fraction": cfg["support_fraction"],
        "hidden_dim":       cfg["hidden_dim"],
        "dropout":          cfg["dropout"],
        "weight_decay":     cfg["weight_decay"],
        "meta_steps":       cfg["meta_steps"],
        "meta_lr":          cfg["meta_lr"],
        "inner_lr":         cfg["inner_lr"],
        "inner_steps":      cfg["inner_steps"],
        "train_steps":      cfg["train_steps"],
        "torch_seed":       cfg["torch_seed"],
        "tune_seed":        cfg["tune_seed"],
        "shuffle_seed":     cfg["shuffle_seed"],
        "hpo_n_trials":     cfg["hpo_n_trials"],
        "hpo_n_folds":      cfg["hpo_n_folds"],
        "hpo_search_space": cfg["hpo_search_space"],
        "hpo_time_budget_s":  cfg.get("hpo_time_budget_s", None),
        "trial_time_limit_s": cfg.get("trial_time_limit_s", None),
        "holdout_time_early_fraction":        cfg.get("holdout_time_early_fraction", 0.7),
        "holdout_time_hpo_holdout_fraction":  cfg.get("holdout_time_hpo_holdout_fraction", 0.3),
        "holdout_time_meta_fraction":         cfg.get("holdout_time_meta_fraction", 0.5),
        "chunk_size":       cfg.get("chunk_size", None),
    }
