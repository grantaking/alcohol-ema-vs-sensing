"""
Within-person temporal holdout for the custom GRU/MLP methods.

Mirrors group_cv_experiment.py's question ("does the maml / pooled / pretrained /
scratch comparison hold?") under a TIME holdout instead of a GROUP holdout: no
participant is held out — each participant's days are split chronologically into
'early' (first early_fraction) and 'late' (the rest), and the model must predict
the late days from the early ones. Every participant is in both the training and
eval views (a time split, not a person split).

Three temporal slices of 'early' (so MAML's HPO is leakage-safe):

    full  ->  early                                  +  late
    early ->  early_train         +  early_holdout

  * Final fit  : train on the whole 'early', predict 'late'.
  * HPO        : train on 'early_train', score on the held-out 'early_holdout'.
                 MAML consumes its meta-query during meta-training, so it needs a
                 slice it has not seen to be scored — that is early_holdout.

Per phase, every method trains on a "train range" and scores on a held-out query:

                  meta_train (maml splits A/B)      meta_test (support -> query)
    HPO           early_train split at meta_frac    support=early_train,  query=early_holdout
    Final fit     early       split at meta_frac    support=early,        query=late

run_method then does the right thing per method: maml meta-fits on the A/B tasks
then adapts on the support and predicts the query; pretrained_0step trains one
pooled model on the train range and predicts the query; pretrained_1step adds a
per-person gradient step; adam_scratch trains per person from scratch.

joint is dropped: reusing run_method it is identical in result to pretrained_0step
here (no held-out people), just with doubled compute. pretrained_0step is kept as
the pooled baseline.

A dedicated single-split HPO is used (not run_hpo's participant k-fold), because
the eval objective is within-person temporal, not people-generalization.

# TO MANUALLY CHECK ############################################################
# Verify:
#   - Slice reconstruction (support then query == full chronological) and the
#     early / early_train / early_holdout / late boundaries land where intended;
#     no future slice leaks into any training range.
#   - For MAML, early_holdout is never seen during HPO meta-training.
#   - study_day in predictions aligns with the late days (NaN-padded for any
#     chunk-padding phantom rows).
#   - The skip rule drops an acceptable number of participants (n_skipped).
################################################################################

Usage:
    conda run -n alcoholmaml --no-capture-output \\
        python -m scripts.experiments.custom_holdout_time \\
            --features baseline_dow+numdays+demographics+ema_no_drink_intent+ema_drink_intent \\
            --method maml \\
            --output-dir outputs/custom_holdout_time
"""

from __future__ import annotations

import argparse
import json
import math
import time
from functools import partial
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch

import optuna
import ray
from ray import tune
from ray.tune.search.optuna import OptunaSearch

from alcoholmaml.utils.config import load_train_config
from alcoholmaml.experiments.methods import run_method
from scripts.experiments.hpo import _build_search_space

# joint dropped (== pretrained_0step here, just doubled compute).
VALID_METHODS = ["maml", "pretrained_0step", "pretrained_1step", "adam_scratch"]


# ---------------------------------------------------------------------------
# Temporal task construction
# ---------------------------------------------------------------------------

def _make_task(x_train: np.ndarray, y_train: np.ndarray,
               x_val: np.ndarray, y_val: np.ndarray) -> dict[str, torch.Tensor]:
    """Build a task dict of (1, T, ...) tensors; -100 is the missing-label sentinel."""
    def _x(a: np.ndarray) -> torch.Tensor:
        return torch.tensor(a, dtype=torch.float32).unsqueeze(0)

    def _y(a: np.ndarray) -> torch.Tensor:
        return torch.tensor(a, dtype=torch.long).unsqueeze(0)

    return {
        "x_train":       _x(x_train),
        "y_train":       _y(y_train),
        "y_train_valid": torch.tensor(y_train != -100, dtype=torch.bool).unsqueeze(0),
        "x_val":         _x(x_val),
        "y_val":         _y(y_val),
        "y_val_valid":   torch.tensor(y_val != -100, dtype=torch.bool).unsqueeze(0),
    }


def _has_label(y: np.ndarray) -> bool:
    """True if the slice has at least one valid (non -100) label."""
    return (y != -100).sum() > 0


def _has_both_classes(y: np.ndarray) -> bool:
    """True if the slice has at least two distinct valid (non -100) labels.
    Required for the AUC-scored queries (a single-class slice gives AUC=NaN)."""
    return len(np.unique(y[y != -100])) >= 2


def load_temporal_tasks(
    individual_ppts_dir: str | Path,
    feature_set: str,
    early_fraction: float = 0.7,
    hpo_holdout_fraction: float = 0.3,
    meta_fraction: float = 0.5,
    drop_log: list | None = None,
) -> tuple[dict[str, dict], dict[str, dict], dict[str, dict], dict[str, dict], dict, list[str]]:
    """
    Build the four leakage-safe temporal task views from the saved per-participant
    CSVs (one entry per pid in each):

      final_meta_train : split 'early' at meta_fraction (support/query both in early)
      final_eval       : support = entire 'early', query = 'late'
      hpo_meta_train   : split 'early_train' at meta_fraction (both in early_train)
      hpo_eval         : support = 'early_train', query = 'early_holdout'

    where  early = first early_fraction of the full sequence,  late = the rest,
    and    early -> early_train (first 1 - hpo_holdout_fraction) + early_holdout.

    Returns (final_meta_train, final_eval, hpo_meta_train, hpo_eval, meta, skipped).
    A participant is skipped if any required slice is empty or has no valid labels.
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

    final_meta_train: dict[str, dict] = {}
    final_eval:       dict[str, dict] = {}
    hpo_meta_train:   dict[str, dict] = {}
    hpo_eval:         dict[str, dict] = {}
    skipped: list[str] = []

    for x_support_path in sorted(subdir.glob("ppt_*_x_support.csv")):
        pid = x_support_path.stem[len("ppt_"):-len("_x_support")]

        # Reconstruct the full chronological sequence: support = earliest days,
        # query = latest days (save_individual_tasks.py), so support then query.
        x_sup = pd.read_csv(x_support_path).values
        y_sup = pd.read_csv(subdir / f"ppt_{pid}_y_support.csv").iloc[:, 0].values
        x_qry = pd.read_csv(subdir / f"ppt_{pid}_x_query.csv").values
        y_qry = pd.read_csv(subdir / f"ppt_{pid}_y_query.csv").iloc[:, 0].values
        x_full = np.concatenate([x_sup, x_qry], axis=0)
        y_full = np.concatenate([y_sup, y_qry], axis=0)
        T = len(y_full)

        # --- split boundaries ---
        n_early = max(1, int(T * early_fraction))                       # early | late
        n_train = max(1, int(n_early * (1 - hpo_holdout_fraction)))     # early_train | early_holdout
        n_mf    = max(1, int(n_early * meta_fraction))                  # early A | B (final meta)
        n_mh    = max(1, int(n_train * meta_fraction))                  # early_train A | B (hpo meta)

        # Degenerate-size guards (each split must leave both sides non-empty,
        # and late / early_holdout must be non-empty).
        if (n_early < 2 or n_early >= T or n_mf >= n_early
                or n_train < 2 or n_train >= n_early or n_mh >= n_train):
            skipped.append(pid)
            if drop_log is not None:
                drop_log.append({"pid": pid, "stage": "time_too_short_geometry",
                                 "detail": f"T={T}: cannot form early/late 3-slice split"})
            continue

        x_early, y_early = x_full[:n_early], y_full[:n_early]
        x_late,  y_late  = x_full[n_early:], y_full[n_early:]
        x_etr,   y_etr   = x_early[:n_train], y_early[:n_train]   # early_train
        x_eho,   y_eho   = x_early[n_train:], y_early[n_train:]   # early_holdout

        # The AUC-scored queries (late, early_holdout) must have BOTH classes —
        # a single-class slice gives AUC=NaN, and group_cv applies the same
        # >=2-class filter. (>=2 classes already implies >=1 valid label.) The
        # training / meta slices just need at least one valid label.
        if not (_has_both_classes(y_late) and _has_both_classes(y_eho)
                and _has_label(y_early[:n_mf]) and _has_label(y_early[n_mf:])   # final meta A/B
                and _has_label(y_etr[:n_mh])   and _has_label(y_etr[n_mh:])):   # hpo meta A/B
            skipped.append(pid)
            if drop_log is not None:
                reason = ("late window single-class" if not _has_both_classes(y_late)
                          else "early_holdout single-class" if not _has_both_classes(y_eho)
                          else "a meta slice has no valid label")
                drop_log.append({"pid": pid, "stage": "time_single_class_or_no_label",
                                 "detail": reason})
            continue

        final_meta_train[pid] = _make_task(x_early[:n_mf], y_early[:n_mf], x_early[n_mf:], y_early[n_mf:])
        final_eval[pid]       = _make_task(x_early, y_early, x_late, y_late)
        hpo_meta_train[pid]   = _make_task(x_etr[:n_mh], y_etr[:n_mh], x_etr[n_mh:], y_etr[n_mh:])
        hpo_eval[pid]         = _make_task(x_etr, y_etr, x_eho, y_eho)

    return (final_meta_train, final_eval, hpo_meta_train, hpo_eval,
            {"feature_cols": feature_cols, "target_col": target_col}, skipped)


# ---------------------------------------------------------------------------
# Temporal HPO (single fixed train/holdout split — not participant k-fold)
# ---------------------------------------------------------------------------

def _temporal_objective(config, method, model_type, meta_train_tasks, eval_tasks,
                        input_dim, max_t, torch_seed, device, time_limit_s, chunk_size) -> None:
    """Ray Tune objective: train on meta_train_tasks, score on eval_tasks (early_holdout).
    chunk_size must match the final fit so HPO evaluates configs under the same
    chunking regime (GRU only)."""
    cfg = {
        **config,
        "meta_steps":   max_t,
        "train_steps":  max_t,
        "inner_steps":  1,
        "torch_seed":   torch_seed,
        "time_limit_s": time_limit_s,
        "chunk_size":   chunk_size,
    }
    results, _ = run_method(
        method=method, model_type=model_type,
        meta_train_tasks=meta_train_tasks, meta_test_tasks=eval_tasks,
        input_dim=input_dim, cfg=cfg, device=device,
    )
    valid = [r["auc"] for r in results if not math.isnan(r["auc"])]
    tune.report({"auc": sum(valid) / len(valid) if valid else float("nan")})


def run_temporal_hpo(
    method: str,
    model_type: str,
    meta_train_tasks: list[dict],
    eval_tasks: list[dict],
    input_dim: int,
    search_space: dict,
    max_t: int,
    n_trials: int,
    tune_seed: int,
    torch_seed: int,
    device: torch.device,
    ray_tmpdir: Optional[str],
    n_cpus: int,
    time_budget_s: Optional[float],
    trial_time_limit_s: Optional[float],
    chunk_size: Optional[int],
) -> dict:
    """
    HPO that scores each config on ONE fixed train/holdout split (early_train ->
    early_holdout), mirroring the temporal eval objective. Mirrors run_hpo's Ray +
    Optuna setup but with no participant folds.
    """
    _METHODS_WITH_INNER_LR = {"maml", "pretrained_1step"}
    if method not in _METHODS_WITH_INNER_LR:
        search_space = {k: v for k, v in search_space.items() if k != "inner_lr"}

    ray_cpus = max(1, int(n_cpus * 0.75))
    best = None
    ray.init(num_cpus=ray_cpus, _temp_dir=ray_tmpdir)
    try:
        objective = partial(
            _temporal_objective,
            method=method, model_type=model_type,
            meta_train_tasks=meta_train_tasks, eval_tasks=eval_tasks,
            input_dim=input_dim, max_t=max_t, torch_seed=torch_seed,
            device=device, time_limit_s=trial_time_limit_s, chunk_size=chunk_size,
        )
        searcher = OptunaSearch(sampler=optuna.samplers.TPESampler(seed=tune_seed))
        tuner = tune.Tuner(
            tune.with_resources(objective, resources={"cpu": ray_cpus}),
            tune_config=tune.TuneConfig(
                search_alg=searcher, metric="auc", mode="max",
                num_samples=n_trials, max_concurrent_trials=1,
                time_budget_s=time_budget_s,
            ),
            run_config=tune.RunConfig(storage_path=ray_tmpdir),
            param_space=search_space,
        )
        results = tuner.fit()
        best = results.get_best_result(metric="auc", mode="max")
    finally:
        ray.shutdown()
    print(f"Best config: {best.config}  (early_holdout AUC={best.metrics['auc']:.4f})")
    return best.config


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------

def build_predictions_df(
    preds_with_pids: dict[str, dict],
    eval_tasks_with_pids: dict[str, dict],
    feature_cols: list[str],
) -> pd.DataFrame:
    """
    Assemble the day-wise predictions DataFrame:
        pid, study_day, y_true, y_pred, y_prob_0, y_prob_1

    study_day is read from its (un-chunked) feature column on each task's late
    tensor (x_val); trailing chunk-padding phantom rows (y=-100) get study_day
    None. No study_day column when the feature set has no numdays/study_day.
    """
    sd_idx = feature_cols.index("study_day") if "study_day" in feature_cols else None
    rows = []
    for pid, p in preds_with_pids.items():
        df = pd.DataFrame(p)
        if sd_idx is not None:
            sd = eval_tasks_with_pids[pid]["x_val"][0, :, sd_idx].round().to(torch.long).tolist()
            sd += [None] * (len(df) - len(sd))
            df.insert(0, "study_day", sd)
        df.insert(0, "pid", pid)
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Within-person temporal holdout for custom GRU/MLP methods")
    p.add_argument("--individual-ppts-dir", default="data/combined/individual_ppts")
    p.add_argument(
        "--features", default="all",
        help="Feature-set name; must match a saved subfolder under "
             "--individual-ppts-dir (validated against the folders that exist).",
    )
    p.add_argument("--method", default="maml", choices=VALID_METHODS)
    p.add_argument("--model-type", default="gru", choices=["gru", "mlp"])
    p.add_argument("--output-dir", default="outputs/custom_holdout_time")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--early-fraction", type=float, default=None,
                   help="Fraction of days used as 'early' (train); rest is 'late' (test). "
                        "Overrides train_config holdout_time_early_fraction.")
    p.add_argument("--hpo-holdout-fraction", type=float, default=None,
                   help="Fraction of 'early' reserved as 'early_holdout' to score HPO configs. "
                        "Overrides train_config holdout_time_hpo_holdout_fraction.")
    p.add_argument("--meta-fraction", type=float, default=None,
                   help="Support/query split within a training range, for MAML meta-training. "
                        "Overrides train_config holdout_time_meta_fraction.")
    p.add_argument("--hpo-n-trials", type=int, default=None,
                   help="HPO trials (overrides train_config hpo_n_trials)")
    p.add_argument("--hpo-time-budget-s", type=float, default=None,
                   help="Total HPO wall-clock budget in seconds (overrides train_config hpo_time_budget_s)")
    p.add_argument("--trial-time-limit-s", type=float, default=None,
                   help="Per-config training wall-clock cap in seconds (overrides train_config trial_time_limit_s)")
    p.add_argument("--train-config", default="config/train_config.yml")
    p.add_argument("--ray-tmpdir", default=None,
                   help="Base temp dir for Ray sockets. Must be short enough for AF_UNIX (<~40 chars).")
    p.add_argument("--n-cpus", type=int, default=1,
                   help="Total CPUs allocated to this job. Ray will use 75%%, rest reserved for system.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Valid feature sets are exactly the saved subfolders (each has a meta.json).
    individual_ppts_dir = Path(args.individual_ppts_dir)
    available = sorted(d.name for d in individual_ppts_dir.iterdir() if (d / "meta.json").exists())
    if args.features not in available:
        raise SystemExit(
            f"--features '{args.features}' not found in {individual_ppts_dir}.\n"
            "Available feature sets:\n  " + "\n  ".join(available)
        )

    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tcfg         = load_train_config(args.train_config)
    hpo_n_trials = args.hpo_n_trials if args.hpo_n_trials is not None else tcfg["hpo_n_trials"]
    time_budget_s      = (args.hpo_time_budget_s if args.hpo_time_budget_s is not None
                          else tcfg.get("hpo_time_budget_s"))
    trial_time_limit_s = (args.trial_time_limit_s if args.trial_time_limit_s is not None
                          else tcfg.get("trial_time_limit_s"))
    early_fraction       = (args.early_fraction if args.early_fraction is not None
                            else tcfg["holdout_time_early_fraction"])
    hpo_holdout_fraction = (args.hpo_holdout_fraction if args.hpo_holdout_fraction is not None
                            else tcfg["holdout_time_hpo_holdout_fraction"])
    meta_fraction        = (args.meta_fraction if args.meta_fraction is not None
                            else tcfg["holdout_time_meta_fraction"])

    print(f"Feature set: {args.features}  |  method: {args.method}  |  model: {args.model_type}")
    print(f"Temporal split: early={early_fraction:.0%} / late={1 - early_fraction:.0%}; "
          f"HPO holdout={hpo_holdout_fraction:.0%} of early; meta split={meta_fraction:.0%}")

    (final_meta_train, final_eval, hpo_meta_train, hpo_eval,
     meta, skipped) = load_temporal_tasks(
        args.individual_ppts_dir, args.features,
        early_fraction=early_fraction,
        hpo_holdout_fraction=hpo_holdout_fraction,
        meta_fraction=meta_fraction,
    )
    if not final_eval:
        raise SystemExit("No usable participants after the temporal split.")
    feature_cols = meta["feature_cols"]

    # The model input width is the number of feature columns. Every participant's
    # feature tensor must have the same width; verify it (rather than trusting one).
    n_features = len(feature_cols)
    for pid, task in final_eval.items():
        width = task["x_val"].shape[-1]   # x_val: (1, n_query, n_features)
        if width != n_features:
            raise ValueError(
                f"Participant {pid}: x_val has {width} feature columns, expected "
                f"{n_features} (from meta.json feature_cols). All participants must match."
            )
    input_dim = n_features
    print(f"Participants: {len(final_eval)} usable, {len(skipped)} skipped  |  {input_dim} features")

    max_t = tcfg["meta_steps"] if args.method == "maml" else tcfg["train_steps"]

    # --- HPO: score configs on early_train -> early_holdout ---
    t0 = time.perf_counter()
    best_hpo_cfg = run_temporal_hpo(
        method=args.method, model_type=args.model_type,
        meta_train_tasks=list(hpo_meta_train.values()),
        eval_tasks=list(hpo_eval.values()),
        input_dim=input_dim,
        search_space=_build_search_space(tcfg["hpo_search_space"]),
        max_t=max_t, n_trials=hpo_n_trials,
        tune_seed=tcfg["tune_seed"], torch_seed=tcfg["torch_seed"],
        device=device, ray_tmpdir=args.ray_tmpdir, n_cpus=args.n_cpus,
        time_budget_s=time_budget_s, trial_time_limit_s=trial_time_limit_s,
        chunk_size=tcfg.get("chunk_size"),
    )

    # --- Final fit: train on entire 'early', predict 'late' ---
    full_cfg = {**tcfg, **best_hpo_cfg, "time_limit_s": trial_time_limit_s}
    results, preds_list = run_method(
        method=args.method, model_type=args.model_type,
        meta_train_tasks=list(final_meta_train.values()),
        meta_test_tasks=list(final_eval.values()),
        input_dim=input_dim, cfg=full_cfg, device=device,
    )
    total_elapsed = round(time.perf_counter() - t0, 3)

    pids = list(final_eval.keys())
    per_participant = {pid: m for pid, m in zip(pids, results)}
    preds_with_pids = {pid: p for pid, p in zip(pids, preds_list)}

    mean_acc = sum(v["accuracy"] for v in per_participant.values()) / len(per_participant)
    mean_f1  = sum(v["f1"]       for v in per_participant.values()) / len(per_participant)
    auc_vals = [v["auc"] for v in per_participant.values() if not math.isnan(v["auc"])]
    mean_auc = sum(auc_vals) / len(auc_vals) if auc_vals else float("nan")
    print(f"Mean accuracy: {mean_acc:.4f}  Mean F1: {mean_f1:.4f}  Mean AUC: {mean_auc:.4f}  ({total_elapsed:.1f}s)")

    ppts_tag      = Path(args.individual_ppts_dir).name
    features_safe = args.features.replace("+", "_")
    result = {
        "experiment":           "holdout_time",
        "ppts_tag":             ppts_tag,
        "features":             args.features,
        "method":               args.method,
        "model_type":           args.model_type,
        "early_fraction":       early_fraction,
        "hpo_holdout_fraction": hpo_holdout_fraction,
        "meta_fraction":        meta_fraction,
        "train_config":         tcfg,
        "hpo_n_trials":         hpo_n_trials,
        "n_participants":       len(per_participant),
        "n_skipped":            len(skipped),
        "skipped_pids":         skipped,
        "hpo_cfg":              best_hpo_cfg,
        "timing":               {"total_elapsed_sec": total_elapsed},
        "per_participant":      per_participant,
        "mean_metrics":         {"accuracy": mean_acc, "f1": mean_f1, "auc": mean_auc},
    }

    out_file = output_dir / f"{ppts_tag}_{features_safe}_{args.method}_{args.model_type}.json"
    with open(out_file, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Results saved to {out_file}")

    if preds_with_pids:
        pred_file = out_file.with_name(out_file.stem + "_predictions.csv")
        build_predictions_df(preds_with_pids, final_eval, feature_cols).to_csv(pred_file, index=False)
        print(f"Predictions saved to {pred_file}")


if __name__ == "__main__":
    main()
