# TO MANUALLY CHECK
#   - SEARCH_SPACE bounds match intended ranges for your data
#   - n_trials is sufficient for your compute budget
#   - max_t matches what you intend to pass from group_cv_experiment.py

"""
Hyperparameter optimisation (HPO) for group-CV experiment.

Uses Ray Tune + Optuna TPE (seeded, sequential) with k-fold inner CV.
For a given method and set of meta-train participants, `run_hpo` returns
the best hyperparameter config as a plain dict.

Usage (from group_cv_experiment.py):
    from scripts.experiments.hpo import run_hpo
    best_cfg = run_hpo(method, model_type, meta_train_tasks, input_dim,
                       max_t=1000, n_trials=50, device=device)
"""

from __future__ import annotations

import math
import random
from functools import partial
from typing import Optional

import optuna
import ray
import torch
from ray import tune
from ray.tune.search.optuna import OptunaSearch

from alcoholmaml.experiments.methods import run_method


# ---------------------------------------------------------------------------
# Search space
# ---------------------------------------------------------------------------

def _build_search_space(space_cfg: dict) -> dict:
    """
    Convert a train_config hpo_search_space dict into Ray Tune distribution objects.
    Supported dist values: loguniform, uniform, choice.
    """
    _builders = {
        "loguniform": lambda p: tune.loguniform(p["low"], p["high"]),
        "uniform":    lambda p: tune.uniform(p["low"], p["high"]),
        "choice":     lambda p: tune.choice(p["values"]),
    }
    return {k: _builders[v["dist"]](v) for k, v in space_cfg.items()}


# ---------------------------------------------------------------------------
# Fold construction
# ---------------------------------------------------------------------------

def _make_folds(
    tasks: list[dict],
    n_folds: int = 5,
    seed: int = 42,
) -> list[tuple[list, list]]:
    """
    Randomly partition tasks into n_folds equal-sized val folds.
    Returns a list of (train_tasks, val_tasks) pairs, one per fold.
    Remainder tasks (len(tasks) % n_folds != 0) are included in training for all folds.
    """
    rng = random.Random(seed)
    shuffled = tasks[:]
    rng.shuffle(shuffled)

    fold_size = len(shuffled) // n_folds
    folds = []
    for i in range(n_folds):
        val_start = i * fold_size
        val_end   = val_start + fold_size
        val_tasks   = shuffled[val_start:val_end]
        train_tasks = shuffled[:val_start] + shuffled[val_end:]
        folds.append((train_tasks, val_tasks))
    return folds


# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------

def _objective(
    config: dict,
    method: str,
    model_type: str,
    folds: list[tuple[list, list]],
    input_dim: int,
    max_t: int,
    torch_seed: int,
    device: torch.device,
    time_limit_s: Optional[float] = None,
    chunk_size: Optional[int] = None,
) -> None:
    """
    Ray Tune objective: train on each inner fold and average val AUC.
    config comes from Ray Tune (sampled from SEARCH_SPACE).
    time_limit_s caps the training wall-clock of each fold (per run_method call).
    chunk_size must match the final fit so HPO evaluates configs under the same
    sequence-chunking regime (GRU only); omitting it makes HPO run unchunked.
    """
    # Merge sampled hyperparameters with fixed training config
    cfg = {
        **config,
        "meta_steps":   max_t,
        "train_steps":  max_t,
        "inner_steps":  1,
        "torch_seed":   torch_seed,
        "time_limit_s": time_limit_s,
        "chunk_size":   chunk_size,
    }

    fold_aucs = []
    for train_tasks, val_tasks in folds:
        results, _ = run_method(
            method=method,
            model_type=model_type,
            meta_train_tasks=train_tasks,
            meta_test_tasks=val_tasks,
            input_dim=input_dim,
            cfg=cfg,
            device=device,
        )
        valid_aucs = [r["auc"] for r in results if not math.isnan(r["auc"])]
        if valid_aucs:
            fold_aucs.append(sum(valid_aucs) / len(valid_aucs))

    mean_auc = sum(fold_aucs) / len(fold_aucs) if fold_aucs else float("nan")
    tune.report({"auc": mean_auc})


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def run_hpo(
    method: str,
    model_type: str,
    meta_train_tasks: list[dict],
    input_dim: int,
    search_space: dict,
    max_t: int = 500,
    n_trials: int = 20,
    n_folds: int = 5,
    tune_seed: int = 42,
    shuffle_seed: int = 42,
    torch_seed: int = 42,
    device: torch.device = torch.device("cpu"),
    ray_tmpdir: Optional[str] = None,
    n_cpus: int = 1,
    time_budget_s: Optional[float] = None,
    trial_time_limit_s: Optional[float] = None,
    chunk_size: Optional[int] = None,
) -> dict:
    """
    Run HPO over search_space using Optuna TPE (seeded) with k-fold inner CV.
    Returns the best config dict (ready to pass to run_method as cfg).
    search_space: dict of Ray Tune distributions (build with _build_search_space).
    tune_seed: seeds Optuna TPE sampler (which configs are proposed).
    shuffle_seed: seeds inner fold assignment in _make_folds.
    torch_seed: passed through to run_method for model weight initialization.
    time_budget_s: total HPO wall-clock budget; Tune stops launching new trials
        once exceeded and returns the best config so far (None = no budget).
    trial_time_limit_s: per-fold training wall-clock cap inside each trial
        (None = no cap). Both default None so behavior is unchanged unless set.
    """
    _METHODS_WITH_INNER_LR = {"maml", "pretrained_1step"}
    if method not in _METHODS_WITH_INNER_LR:
        search_space = {k: v for k, v in search_space.items() if k != "inner_lr"}

    ray_cpus = max(1, int(n_cpus * 0.75))
    best = None
    ray.init(num_cpus=ray_cpus, _temp_dir=ray_tmpdir)
    try:
        folds = _make_folds(meta_train_tasks, n_folds=n_folds, seed=shuffle_seed)
        objective = partial(
            _objective,
            method=method,
            model_type=model_type,
            folds=folds,
            input_dim=input_dim,
            max_t=max_t,
            torch_seed=torch_seed,
            device=device,
            time_limit_s=trial_time_limit_s,
            chunk_size=chunk_size,
        )
        searcher = OptunaSearch(
            sampler=optuna.samplers.TPESampler(seed=tune_seed),
        )
        tuner = tune.Tuner(
            tune.with_resources(objective, resources={"cpu": ray_cpus}),
            tune_config=tune.TuneConfig(
                search_alg=searcher,
                metric="auc",
                mode="max",
                num_samples=n_trials,
                max_concurrent_trials=1,
                time_budget_s=time_budget_s,
            ),
            run_config=tune.RunConfig(storage_path=ray_tmpdir),
            param_space=search_space,
        )
        results = tuner.fit()
        best = results.get_best_result(metric="auc", mode="max")
    finally:
        ray.shutdown()
    print(f"Best config: {best.config}  (inner AUC={best.metrics['auc']:.4f})")
    return best.config
