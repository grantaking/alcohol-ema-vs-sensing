"""
5-group leave-one-group-out CV with HPO.

For each held-out group:
  1. Run HPO (Ray Tune + Optuna TPE) on the inner 4 groups
  2. Retrain on all 4 groups with the best config
  3. Evaluate on held-out group participants

Usage:
    python -m scripts.experiments.group_cv_experiment \\
        --features baseline+demographics+ema \\
        --method maml \\
        --output-dir outputs/group_cv/

Design note — outer split reproducibility:
    Group assignments are currently computed at runtime from shuffle_seed in
    train_config.yml. This means all methods share the same splits as long as
    the seed and participant set are unchanged, but the splits are not saved to
    disk. If the participant set changes (e.g. after re-preprocessing), the
    splits will silently shift even with the same seed.

    TODO: save group assignments to a file during preprocessing (or on first
    run) and reload them in subsequent runs, so that cross-method comparisons
    are guaranteed to use identical outer splits regardless of participant order.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import pandas as pd
import torch

from alcoholmaml.utils.config import load_train_config
from alcoholmaml.utils.ema_loader import load_tasks_from_dir
from alcoholmaml.experiments.methods import run_method
from scripts.experiments.hpo import run_hpo, _build_search_space


def _load_outer_fold_groupings(individual_ppts_dir: Path) -> list[list[str]]:
    """
    Load pre-computed outer fold group assignments from outer_fold_groupings.json.
    Raises FileNotFoundError with a clear message if the file is missing
    (run save_individual_tasks.py first).
    """
    groupings_path = Path(individual_ppts_dir) / "outer_fold_groupings.json"
    if not groupings_path.exists():
        raise FileNotFoundError(
            f"Outer fold groupings file not found: {groupings_path}\n"
            "Run save_individual_tasks.py first to generate it."
        )
    with open(groupings_path) as f:
        groupings = json.load(f)
    n_groups = groupings["n_groups"]
    return [groupings["groups"][f"group_{i}"] for i in range(n_groups)]


def run_one_group(
    meta_train_tasks_with_pids: dict[str, dict],
    meta_test_tasks_with_pids: dict[str, dict],
    method: str,
    model_type: str,
    input_dim: int,
    tcfg: dict,
    hpo_n_trials: int,
    hpo_n_folds: int,
    device: torch.device,
    ray_tmpdir: str | None = None,
    n_cpus: int = 1,
    time_budget_s: float | None = None,
    trial_time_limit_s: float | None = None,
) -> tuple[dict, dict, dict]:
    """
    Run HPO + final evaluation for one held-out group.
    meta_train/test_tasks_with_pids: pid → task dicts (from load_tasks_from_dir).
    Returns (per_participant metrics dict, best_hpo_cfg, preds_with_pids).
    Seeds are read from tcfg: tune_seed (HPO/folds), torch_seed (model init).
    time_budget_s caps total HPO wall-clock; trial_time_limit_s caps per-fold
    training inside each trial and also bounds the final fit. Both None = no cap.
    """
    meta_train_tasks = list(meta_train_tasks_with_pids.values())
    meta_test_tasks  = list(meta_test_tasks_with_pids.values())

    if method == "maml":
        max_t = tcfg["meta_steps"]
    elif method in {"joint", "pretrained_0step", "pretrained_1step", "adam_scratch"}:
        max_t = tcfg["train_steps"]
    else:
        raise ValueError(f"Unknown method '{method}'")

    best_hpo_cfg = run_hpo(
        method=method,
        model_type=model_type,
        meta_train_tasks=meta_train_tasks,
        input_dim=input_dim,
        search_space=_build_search_space(tcfg["hpo_search_space"]),
        max_t=max_t,
        n_trials=hpo_n_trials,
        n_folds=hpo_n_folds,
        tune_seed=tcfg["tune_seed"],
        shuffle_seed=tcfg["shuffle_seed"],
        torch_seed=tcfg["torch_seed"],
        device=device,
        ray_tmpdir=ray_tmpdir,
        n_cpus=n_cpus,
        time_budget_s=time_budget_s,
        trial_time_limit_s=trial_time_limit_s,
        chunk_size=tcfg.get("chunk_size"),
    )

    # tcfg provides steps/inner_steps; best_hpo_cfg overrides tuned hyperparameters;
    # the per-fold time cap (trial_time_limit_s) also bounds this final fit.
    full_cfg = {**tcfg, **best_hpo_cfg, "time_limit_s": trial_time_limit_s}

    results, preds_list = run_method(
        method=method,
        model_type=model_type,
        meta_train_tasks=meta_train_tasks,
        meta_test_tasks=meta_test_tasks,
        input_dim=input_dim,
        cfg=full_cfg,
        device=device,
    )

    # run_method returns results in the same order as meta_test_tasks;
    # dict.keys() and .values() iterate in insertion order (Python 3.7+)
    pids = list(meta_test_tasks_with_pids.keys())
    per_participant = {pid: m for pid, m in zip(pids, results)}
    preds_with_pids = {pid: p for pid, p in zip(pids, preds_list)}
    return per_participant, best_hpo_cfg, preds_with_pids


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="5-group LOGO-CV experiment with HPO")
    p.add_argument("--individual-ppts-dir", default="data/combined/individual_ppts")
    p.add_argument("--train-config", default="config/train_config.yml")
    p.add_argument(
        "--features", default="all",
        help="Feature-set name; must match a saved subfolder under "
             "--individual-ppts-dir (validated against the folders that exist).",
    )
    p.add_argument(
        "--method", default="maml",
        choices=["maml", "joint", "pretrained_0step", "pretrained_1step", "adam_scratch"],
    )
    p.add_argument("--model-type", default="gru", choices=["gru", "mlp"])
    p.add_argument("--output-dir", default="outputs/group_cv")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--hpo-n-folds",  type=int, default=None,
                   help="Inner CV folds for HPO (overrides train_config hpo_n_folds)")
    p.add_argument("--hpo-n-trials", type=int, default=None,
                   help="HPO trials per group (overrides train_config hpo_n_trials)")
    p.add_argument("--hpo-time-budget-s", type=float, default=None,
                   help="Total HPO wall-clock budget in seconds; Tune returns best-so-far "
                        "when exceeded (overrides train_config hpo_time_budget_s)")
    p.add_argument("--trial-time-limit-s", type=float, default=None,
                   help="Per-fold training wall-clock cap in seconds inside each trial, "
                        "and for the final fit (overrides train_config trial_time_limit_s)")
    p.add_argument("--test-group", type=int, default=None,
                   help="Run only this group index as held-out (0-indexed). "
                        "Saves a partial result file; run aggregate_group_cv.py afterward.")
    p.add_argument("--ray-tmpdir", default=None,
                   help="Base temp dir for Ray sockets. Must be short enough for AF_UNIX (<~40 chars).")
    p.add_argument("--n-cpus", type=int, default=1,
                   help="Total CPUs allocated to this job. Ray will use 75%%, rest reserved for system.")
    return p.parse_args()


def main() -> None:
    args   = parse_args()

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

    tcfg        = load_train_config(args.train_config)
    hpo_n_trials = args.hpo_n_trials if args.hpo_n_trials is not None else tcfg["hpo_n_trials"]
    hpo_n_folds  = args.hpo_n_folds  if args.hpo_n_folds  is not None else tcfg["hpo_n_folds"]
    time_budget_s      = (args.hpo_time_budget_s if args.hpo_time_budget_s is not None
                          else tcfg.get("hpo_time_budget_s"))
    trial_time_limit_s = (args.trial_time_limit_s if args.trial_time_limit_s is not None
                          else tcfg.get("trial_time_limit_s"))

    tasks, meta = load_tasks_from_dir(args.individual_ppts_dir, args.features)
    pids        = list(tasks.keys())
    print(f"Feature set '{args.features}': {len(meta['all_feature_cols'])} features")
    print(f"Participants loaded: {len(pids)}")

    input_dim = tasks[pids[0]]["x_train"].shape[-1]
    groups    = _load_outer_fold_groupings(args.individual_ppts_dir)
    n_groups  = len(groups)
    print(f"Group sizes: {[len(g) for g in groups]}")

    # In parallel mode, run only the specified group; in serial mode, run all
    group_indices = [args.test_group] if args.test_group is not None else list(range(n_groups))
    if args.test_group is not None:
        if not (0 <= args.test_group < n_groups):
            raise ValueError(f"--test-group {args.test_group} out of range (0..{n_groups - 1})")
        print(f"Parallel mode: running group {args.test_group} only")

    per_participant: dict[str, dict] = {}
    all_preds: dict[str, dict] = {}
    hpo_cfgs: dict[str, dict] = {}
    timing: dict[str, float] = {}
    experiment_start = time.perf_counter()

    for i in group_indices:
        test_pids  = groups[i]
        train_pids = [pid for j, g in enumerate(groups) for pid in g if j != i]
        meta_train_tasks_with_pids = {pid: tasks[pid] for pid in train_pids}
        meta_test_tasks_with_pids  = {pid: tasks[pid] for pid in test_pids}

        print(f"\n[Group {i+1}/{n_groups}] HPO + evaluation")
        t0 = time.perf_counter()
        group_metrics, best_hpo_cfg, group_preds = run_one_group(
            meta_train_tasks_with_pids=meta_train_tasks_with_pids,
            meta_test_tasks_with_pids=meta_test_tasks_with_pids,
            method=args.method,
            model_type=args.model_type,
            input_dim=input_dim,
            tcfg=tcfg,
            hpo_n_trials=hpo_n_trials,
            hpo_n_folds=hpo_n_folds,
            device=device,
            ray_tmpdir=args.ray_tmpdir,
            n_cpus=args.n_cpus,
            time_budget_s=time_budget_s,
            trial_time_limit_s=trial_time_limit_s,
        )
        elapsed = time.perf_counter() - t0
        for pid, m in group_metrics.items():
            per_participant[pid] = m
        all_preds.update(group_preds)
        hpo_cfgs[f"group_{i}"] = best_hpo_cfg
        timing[f"group_{i}"]   = round(elapsed, 3)
        mean_acc = sum(m["accuracy"] for m in group_metrics.values()) / len(group_metrics)
        print(f"  Group {i} mean accuracy: {mean_acc:.4f}  ({elapsed:.1f}s)")

    total_elapsed = round(time.perf_counter() - experiment_start, 3)
    print(f"Total time: {total_elapsed:.1f}s")

    ppts_tag      = Path(args.individual_ppts_dir).name
    features_safe = args.features.replace('+', '_')
    result = {
        "ppts_tag":          ppts_tag,
        "features":          args.features,
        "method":            args.method,
        "model_type":        args.model_type,
        "train_config":      tcfg,
        "n_groups":          n_groups,
        "hpo_n_trials":      hpo_n_trials,
        "n_participants":    len(per_participant),
        "group_assignments": {f"group_{i}": g for i, g in enumerate(groups)},
        "hpo_cfgs":          hpo_cfgs,
        "timing":            {**timing, "total_elapsed_sec": total_elapsed},
        "per_participant":   per_participant,
        "estimation_mode":   "parallel" if args.test_group is not None else "serial",
        "test_group":        args.test_group,
    }

    if args.test_group is None:
        mean_acc = sum(v["accuracy"] for v in per_participant.values()) / len(per_participant)
        mean_f1  = sum(v["f1"]       for v in per_participant.values()) / len(per_participant)
        auc_vals = [v["auc"] for v in per_participant.values() if not math.isnan(v["auc"])]
        mean_auc = sum(auc_vals) / len(auc_vals) if auc_vals else float("nan")
        result["mean_metrics"] = {"accuracy": mean_acc, "f1": mean_f1, "auc": mean_auc}
        print(f"Mean accuracy: {mean_acc:.4f}  Mean F1: {mean_f1:.4f}  Mean AUC: {mean_auc:.4f}")
        out_file = output_dir / f"{ppts_tag}_{features_safe}_{args.method}_{args.model_type}.json"
    else:
        out_file = output_dir / f"{ppts_tag}_{features_safe}_{args.method}_{args.model_type}_group_{args.test_group}.json"

    with open(out_file, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Results saved to {out_file}")

    if all_preds:
        pred_file = out_file.with_name(out_file.stem + "_predictions.csv")
        feature_cols = meta["all_feature_cols"]
        sd_idx = feature_cols.index("study_day") if "study_day" in feature_cols else None
        rows = []
        for pid, p in all_preds.items():
            df = pd.DataFrame(p)
            if sd_idx is not None:
                # study_day from its (un-chunked) feature column, length n_query. The
                # predictions can have trailing chunk-padding rows (y=-100); pad their
                # study_day with None so every row is kept in its original order.
                sd = tasks[pid]["x_val"][0, :, sd_idx].round().to(torch.long).tolist()
                sd += [None] * (len(df) - len(sd))
                df.insert(0, "study_day", sd)
            df.insert(0, "pid", pid)
            rows.append(df)
        pd.concat(rows, ignore_index=True).to_csv(pred_file, index=False)
        print(f"Predictions saved to {pred_file}")


if __name__ == "__main__":
    main()
