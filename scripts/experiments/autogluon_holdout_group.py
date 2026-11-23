"""
AutoGluon tabular baseline — participant-level hold-out.

Uses the same 5-group outer_fold_groupings.json as group_cv_experiment.py
so results are directly comparable. For each fold, all rows (all days) from
the held-out participant group form the test set; all rows from the remaining
four groups form the training set.

Data is loaded from pre-saved individual participant CSVs in
data/combined/individual_ppts/<feature_set>/. No reprocessing needed.

Usage:
    conda run -n alcoholmaml --no-capture-output \\
        python -m scripts.experiments.autogluon_holdout_group \\
            --features all \\
            --output-dir outputs/autogluon_holdout_group

    # faster / slower quality
    python -m scripts.experiments.autogluon_holdout_group \\
        --presets good_quality --time-limit 300
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor

from alcoholmaml.utils.metrics import (
    REGRESSION_METRIC_KEYS,
    regression_metrics_for_participant,
)

# AutoGluon settings per outcome kind. 'binary' reproduces exactly what every
# run before the count outcome used, so the archived next_AM_drink_TF results
# remain reproducible from this file.
PROBLEM_TYPE = {"binary": "binary", "count": "regression", "continuous": "regression"}
EVAL_METRIC = {
    "binary": "roc_auc",
    "count": "root_mean_squared_error",
    "continuous": "root_mean_squared_error",
}


def _is_regression(target_kind):
    return PROBLEM_TYPE.get(target_kind, "binary") == "regression"


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_flat_df(individual_ppts_dir: Path, feature_set: str) -> tuple[pd.DataFrame, str]:
    """
    Concatenate all per-participant support + query CSVs into one flat DataFrame.

    Returns (df, target_col, target_kind) where df has columns:
    PID + all feature_cols + target_col.
    Rows where target == -100 (missing label) are dropped.

    target_kind comes from meta.json. Data preprocessed before the count outcome
    existed has no such key, so it defaults to 'binary', which is what it was.
    """
    subdir = individual_ppts_dir / feature_set
    with open(subdir / "meta.json") as f:
        meta = json.load(f)
    target_col = meta["target_col"]
    target_kind = meta.get("target_kind", "binary")

    with open(individual_ppts_dir / "outer_fold_groupings.json") as f:
        groupings = json.load(f)
    pids = sorted(pid for group in groupings["groups"].values() for pid in group)

    frames = []
    for pid in pids:
        for split in ("support", "query"):
            x_df = pd.read_csv(subdir / f"ppt_{pid}_x_{split}.csv")
            y_df = pd.read_csv(subdir / f"ppt_{pid}_y_{split}.csv")
            x_df[target_col] = y_df.iloc[:, 0].values
            x_df["PID"] = pid
            frames.append(x_df)

    df = pd.concat(frames, ignore_index=True)
    # -100 is the missing-label sentinel for both kinds; drink counts are never
    # negative, so this filter stays exact for a continuous outcome.
    df = df[df[target_col] != -100].copy()
    df[target_col] = df[target_col].astype(
        float if _is_regression(target_kind) else int)
    return df, target_col, target_kind


def _load_groupings(individual_ppts_dir: Path, rep: int = 0) -> tuple[list[list[str]], int]:
    """
    Load the participant-to-group assignment for one repetition of the k-fold
    split. Returns (groups, outer_fold_seed).

    Repetition r lives in outer_fold_groupings_rep{r}.json. Data preprocessed
    before repeated CV existed has only outer_fold_groupings.json, which is
    accepted for rep 0.
    """
    rep_path = individual_ppts_dir / f"outer_fold_groupings_rep{rep}.json"
    if rep_path.exists():
        path = rep_path
    elif rep == 0:
        path = individual_ppts_dir / "outer_fold_groupings.json"
    else:
        raise SystemExit(
            f"{rep_path} not found. Data was preprocessed without repetitions.\n"
            "Set n_outer_fold_reps in config/expt_config.yml and re-run preprocessing "
            "(scripts/remote/remote_preprocess.sh --reset)."
        )
    with open(path) as f:
        g = json.load(f)
    groups = [g["groups"][f"group_{i}"] for i in range(g["n_groups"])]
    return groups, g.get("outer_fold_seed", -1)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def _majority_class_acc(df: pd.DataFrame, target_col: str) -> float:
    p = float(df[target_col].mean())
    return round(max(p, 1 - p), 6)


def _evaluate_per_ppt(
    predictor: TabularPredictor,
    test_df: pd.DataFrame,
    target_col: str,
    target_kind: str = "binary",
) -> tuple[dict[str, dict], dict]:
    """
    Compute metrics separately for each participant and return
    (per_ppt dict, mean_metrics dict). roc_auc is nan for participants
    with only one class.
    """
    feature_cols = [c for c in test_df.columns if c not in (target_col, "PID")]
    per_ppt: dict[str, dict] = {}
    metric_keys: list[str] | None = None

    if _is_regression(target_kind):
        # Computed here rather than via predictor.evaluate() so that every metric
        # is referenced to THIS participant's own held-out nights. AutoGluon's r2
        # is taken around the pooled mean, which is a different quantity and not
        # the within-person statistic this design is built on.
        preds = predictor.predict(test_df[feature_cols])
        for pid in test_df["PID"].unique():
            sel = (test_df["PID"] == pid).values
            m = regression_metrics_for_participant(
                test_df.loc[sel, target_col].values, preds.values[sel])
            metric_keys = list(m.keys())
            per_ppt[pid] = {k: (round(float(v), 6) if v == v else float("nan"))
                            for k, v in m.items()}
    else:
        for pid in test_df["PID"].unique():
            ppt_df = test_df[test_df["PID"] == pid][feature_cols + [target_col]]
            try:
                m = predictor.evaluate(ppt_df)
                m["majority_class_acc"] = _majority_class_acc(ppt_df, target_col)
                metric_keys = list(m.keys())
                per_ppt[pid] = {k: round(float(v), 6) for k, v in m.items()}
            except ValueError:
                pass  # single-class participant — fill in after loop

    if metric_keys is not None:
        nan_entry = {k: float("nan") for k in metric_keys}
        for pid in test_df["PID"].unique():
            if pid not in per_ppt:
                per_ppt[pid] = copy.deepcopy(nan_entry)
                if not _is_regression(target_kind):
                    per_ppt[pid]["majority_class_acc"] = 1.0

    all_keys = list(next(iter(per_ppt.values())).keys())
    mean_metrics: dict[str, float] = {}
    for k in all_keys:
        vals = [v[k] for v in per_ppt.values() if not math.isnan(v[k])]
        mean_metrics[k] = round(sum(vals) / len(vals), 6) if vals else float("nan")

    return per_ppt, mean_metrics


def _collect_predictions(
    predictor: TabularPredictor,
    test_df: pd.DataFrame,
    target_col: str,
    target_kind: str = "binary",
) -> pd.DataFrame:
    feature_cols = [c for c in test_df.columns if c not in (target_col, "PID")]
    pred  = predictor.predict(test_df[feature_cols])
    out = pd.DataFrame({
        "pid":       test_df["PID"].values,
        "study_day": test_df["study_day"].values if "study_day" in test_df.columns else np.full(len(test_df), np.nan),
        "y_true":    test_df[target_col].values,
        "y_pred":    pred.values,
    })
    # A regression predictor has no predict_proba; calling it raises.
    if not _is_regression(target_kind):
        proba = predictor.predict_proba(test_df[feature_cols])
        out["y_prob_0"] = proba[0].values
        out["y_prob_1"] = proba[1].values
    return out


# ---------------------------------------------------------------------------
# Main experiment loop
# ---------------------------------------------------------------------------

def run_group_cv(
    df: pd.DataFrame,
    target_col: str,
    groups: list[list[str]],
    time_limit: int,
    presets: str,
    output_dir: Path,
    feature_set: str,
    fold: int | None,
    ppts_tag: str = "",
    rep: int = 0,
    target_kind: str = "binary",
    feature_importance: bool = False,
    fi_shuffles: int = 5,
    fi_subsample: int = 5000,
) -> dict:
    """
    Run 5-fold participant-level CV. If fold is specified, runs that fold only.
    PID is excluded from model features — test participants are unseen.
    """
    feature_cols = [c for c in df.columns if c not in (target_col, "PID")]
    fold_indices = [fold] if fold is not None else list(range(len(groups)))
    fold_results = []
    pred_frames  = []

    for i in fold_indices:
        test_set = set(groups[i])
        train_df = df[~df["PID"].isin(test_set)][feature_cols + [target_col]].reset_index(drop=True)
        test_df  = df[ df["PID"].isin(test_set)].reset_index(drop=True)  # keep PID for per-ppt eval
        print(f"\n[Fold {i}] train={len(train_df)} rows ({len(groups[i])} held-out ppts) "
              f"test={len(test_df)} rows")

        model_path = (output_dir / "models" /
                      f"{ppts_tag}_{feature_set.replace('+','_')}_rep{rep}_fold{i}")
        fit_t0 = time.perf_counter()
        predictor = TabularPredictor(
            label=target_col,
            problem_type=PROBLEM_TYPE.get(target_kind, "binary"),
            eval_metric=EVAL_METRIC.get(target_kind, "roc_auc"),
            path=str(model_path),
            verbosity=1,
        ).fit(train_df, presets=presets, time_limit=time_limit)
        fit_wall_sec = round(time.perf_counter() - fit_t0, 2)

        # How much of the time budget this fit actually used, and how many models
        # it got through. A preset that runs out of budget trains fewer models
        # rather than smaller ones, so this is what tells you whether the budget
        # is binding, and whether it binds unequally across feature sets.
        n_models, sum_fit_time = None, None
        try:
            try:
                lb = predictor.leaderboard(display=False)
            except TypeError:       # AutoGluon < 1.0 used silent=
                lb = predictor.leaderboard(silent=True)
            n_models = int(len(lb))
            if "fit_time" in lb.columns:
                sum_fit_time = round(float(lb["fit_time"].sum()), 2)
            lb_dir = output_dir / "leaderboards"
            lb_dir.mkdir(parents=True, exist_ok=True)
            lb.to_csv(
                lb_dir / f"{ppts_tag}_{feature_set.replace('+','_')}_rep{rep}_fold{i}.csv",
                index=False,
            )
        except Exception as e:      # never let bookkeeping kill a fit
            print(f"  (could not capture leaderboard: {e})")

        # Permutation importance, off by default: it refits nothing but
        # re-scores the test set once per feature per shuffle set, so with a
        # wide feature set it can cost more wall time than the fit did. Scored
        # on the held-out participants, so it reports what generalises rather
        # than what the model leaned on in training.
        if feature_importance:
            try:
                fi_t0 = time.perf_counter()
                fi = predictor.feature_importance(
                    test_df[feature_cols + [target_col]],
                    num_shuffle_sets=fi_shuffles,
                    subsample_size=fi_subsample,
                )
                fi_dir = output_dir / "feature_importance"
                fi_dir.mkdir(parents=True, exist_ok=True)
                fi.to_csv(fi_dir / f"{ppts_tag}_{feature_set.replace('+','_')}"
                                   f"_rep{rep}_fold{i}.csv")
                print(f"  feature importance: {len(fi)} features scored in "
                      f"{round(time.perf_counter() - fi_t0, 1)}s")
            except Exception as e:   # never let bookkeeping kill a fit
                print(f"  (feature importance failed: {e})")

        print(f"  fit wall time {fit_wall_sec}s of {time_limit}s budget"
              f"{f', {n_models} models' if n_models is not None else ''}")

        per_ppt, mean_metrics = _evaluate_per_ppt(predictor, test_df, target_col, target_kind)
        if _is_regression(target_kind):
            print(f"  mean r2_oos={mean_metrics.get('r2_oos', float('nan')):.4f}  "
                  f"pearson={mean_metrics.get('pearson', float('nan')):.4f}  "
                  f"spearman={mean_metrics.get('spearman', float('nan')):.4f}  "
                  f"rmse={mean_metrics.get('rmse', float('nan')):.3f} "
                  f"(person-mean baseline {mean_metrics.get('rmse_person_mean', float('nan')):.3f})")
        else:
            print(f"  mean roc_auc={mean_metrics.get('roc_auc', float('nan')):.4f}  "
                  f"accuracy={mean_metrics.get('accuracy', float('nan')):.4f}  "
                  f"balanced_accuracy={mean_metrics.get('balanced_accuracy', float('nan')):.4f}")

        fold_df = _collect_predictions(predictor, test_df, target_col, target_kind)
        fold_df.insert(0, "fold", i)
        fold_df.insert(0, "rep", rep)
        pred_frames.append(fold_df)

        fold_results.append({
            "rep": rep,
            "fold": i,
            "fit_wall_sec": fit_wall_sec,
            "time_limit": time_limit,
            "n_models": n_models,
            "sum_model_fit_time_sec": sum_fit_time,
            "test_pids": groups[i],
            "n_train": len(train_df),
            "n_test": len(test_df),
            "per_participant": per_ppt,
            "mean_metrics": mean_metrics,
        })

    # Pool per-participant metrics across all folds and average directly,
    # matching the approach in aggregate_group_cv.py.
    overall_mean_metrics: dict | None = None
    if len(fold_results) == len(groups):
        all_ppt_metrics: dict[str, dict] = {}
        for r in fold_results:
            all_ppt_metrics.update(r["per_participant"])
        all_keys = list(next(iter(all_ppt_metrics.values())).keys())
        overall_mean_metrics = {}
        for k in all_keys:
            vals = [m[k] for m in all_ppt_metrics.values() if not math.isnan(m[k])]
            overall_mean_metrics[k] = round(sum(vals) / len(vals), 6) if vals else float("nan")
        print(f"\nMean across all participants — roc_auc={overall_mean_metrics.get('roc_auc', float('nan')):.4f}  "
              f"balanced_accuracy={overall_mean_metrics.get('balanced_accuracy', float('nan')):.4f}")

    predictions_df = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame()
    return {"folds": fold_results, "overall_mean_metrics": overall_mean_metrics}, predictions_df


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AutoGluon tabular baseline — participant hold-out CV")
    p.add_argument("--individual-ppts-dir", default="data/combined/individual_ppts")
    p.add_argument(
        "--features", default="all",
        help="Feature-set name; must match a saved subfolder under "
             "--individual-ppts-dir (validated against the folders that exist).",
    )
    p.add_argument("--output-dir", default="outputs/autogluon_holdout_group")
    p.add_argument(
        "--presets", default="medium_quality",
        choices=["medium_quality", "good_quality", "high_quality", "best_quality"],
        help="AutoGluon training preset (higher = slower, more models trained)",
    )
    p.add_argument("--time-limit", type=int, default=120,
                   help="Training time limit in seconds per fold (default: 120)")
    p.add_argument("--fold", type=int, default=None,
                   help="Run a single fold only (0-indexed). Omit to run all 5.")
    p.add_argument("--feature-importance", action="store_true",
                   help="Also compute permutation feature importance on the "
                        "held-out participants and write it to "
                        "<output-dir>/feature_importance/. Off by default "
                        "because it can cost more wall time than the fit.")
    p.add_argument("--fi-shuffles", type=int, default=5,
                   help="Shuffle sets per feature for --feature-importance "
                        "(default 5). Fewer is faster and noisier.")
    p.add_argument("--fi-subsample", type=int, default=5000,
                   help="Rows sampled from the test set for "
                        "--feature-importance (default 5000).")
    p.add_argument("--rep", type=int, default=0,
                   help="Repetition of the k-fold split to run (0-indexed). Each "
                        "repetition reassigns participants to groups with a "
                        "different seed. Default: 0.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    individual_ppts_dir = Path(args.individual_ppts_dir)

    # Valid feature sets are exactly the saved subfolders (each has a meta.json).
    available = sorted(d.name for d in individual_ppts_dir.iterdir() if (d / "meta.json").exists())
    if args.features not in available:
        raise SystemExit(
            f"--features '{args.features}' not found in {individual_ppts_dir}.\n"
            "Available feature sets:\n  " + "\n  ".join(available)
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ppts_tag      = Path(args.individual_ppts_dir).name
    features_safe = args.features.replace("+", "_")

    print(f"Feature set: {args.features}")
    print(f"Presets:     {args.presets}  time_limit={args.time_limit}s/fold")
    df, target_col, target_kind = load_flat_df(individual_ppts_dir, args.features)
    print(f"Outcome:     {target_col}  (kind={target_kind}, "
          f"problem_type={PROBLEM_TYPE.get(target_kind, 'binary')})")
    n_ppts = df["PID"].nunique()
    print(f"Participants: {n_ppts}  rows (target non-missing): {len(df)}")

    if args.rep < 0:
        raise ValueError(f"--rep must be >= 0, got {args.rep}")
    groups, outer_fold_seed = _load_groupings(individual_ppts_dir, args.rep)
    if args.fold is not None and not (0 <= args.fold < len(groups)):
        raise ValueError(f"--fold {args.fold} out of range (0..{len(groups)-1})")
    print(f"Repetition: {args.rep}  (outer_fold_seed={outer_fold_seed})")

    t0 = time.perf_counter()
    cv_result, predictions_df = run_group_cv(
        df, target_col, groups,
        time_limit=args.time_limit,
        presets=args.presets,
        output_dir=output_dir,
        feature_set=args.features,
        fold=args.fold,
        ppts_tag=ppts_tag,
        rep=args.rep,
        target_kind=target_kind,
        feature_importance=args.feature_importance,
        fi_shuffles=args.fi_shuffles,
        fi_subsample=args.fi_subsample,
    )
    elapsed = round(time.perf_counter() - t0, 2)
    fold_tag  = f"_fold{args.fold}" if args.fold is not None else ""
    rep_tag   = f"_rep{args.rep}"
    out_file  = output_dir / f"{ppts_tag}_{features_safe}{rep_tag}{fold_tag}.json"
    pred_file = output_dir / f"{ppts_tag}_{features_safe}{rep_tag}{fold_tag}_predictions.csv"

    with open(out_file, "w") as f:
        json.dump({
            "features":    args.features,
            "rep":         args.rep,
            "target_kind": target_kind,
            "outer_fold_seed": outer_fold_seed,
            "presets":     args.presets,
            "time_limit":  args.time_limit,
            "n_ppts":      n_ppts,
            "n_rows":      len(df),
            "n_features":  len([c for c in df.columns if c not in (target_col, "PID")]),
            "target_col":  target_col,
            "elapsed_sec": elapsed,
            **cv_result,
        }, f, indent=2)
    print(f"\nResults saved to {out_file}")

    if not predictions_df.empty:
        predictions_df.to_csv(pred_file, index=False)
        print(f"Predictions saved to {pred_file}")


if __name__ == "__main__":
    main()
