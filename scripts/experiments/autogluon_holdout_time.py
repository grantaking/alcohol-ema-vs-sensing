"""
AutoGluon tabular baseline — within-person temporal split.

For each participant, the first 70% of their days (chronologically) go to
train and the last 30% go to test. All participants' train rows are pooled
into one training set; all test rows are pooled for evaluation.

This is the natural temporal baseline: can a model trained on early days
predict later days? PID is excluded from features.

Data is loaded from pre-saved individual participant CSVs in
data/combined/individual_ppts/<feature_set>/. Support + query rows are
concatenated per participant to recover the full chronological sequence,
then re-split at 70%.

Usage:
    conda run -n alcoholmaml --no-capture-output \\
        python -m scripts.experiments.autogluon_holdout_time \\
            --features baseline_dow+numdays+demographics+ema \\
            --output-dir outputs/autogluon_holdout_time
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

TRAIN_FRACTION = 0.7


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_temporal_split(
    individual_ppts_dir: Path,
    feature_set: str,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """
    Load all participant CSVs, reconstruct full chronological sequences,
    and split each participant at TRAIN_FRACTION.

    Returns (train_df, test_df, target_col).
    PID is included as a column for per-participant evaluation but should
    NOT be passed to AutoGluon as a feature.
    Rows with target == -100 (missing label) are dropped before splitting.
    """
    subdir = individual_ppts_dir / feature_set
    with open(subdir / "meta.json") as f:
        meta = json.load(f)
    target_col = meta["target_col"]
    target_kind = meta.get("target_kind", "binary")

    with open(individual_ppts_dir / "outer_fold_groupings.json") as f:
        groupings = json.load(f)
    pids = sorted(pid for group in groupings["groups"].values() for pid in group)

    train_frames, test_frames = [], []
    for pid in pids:
        # Concatenate support then query to get the full chronological sequence
        parts = []
        for split in ("support", "query"):
            x_df = pd.read_csv(subdir / f"ppt_{pid}_x_{split}.csv")
            y_df = pd.read_csv(subdir / f"ppt_{pid}_y_{split}.csv")
            x_df[target_col] = y_df.iloc[:, 0].values
            parts.append(x_df)
        ppt_df = pd.concat(parts, ignore_index=True)

        # Drop rows with missing target
        ppt_df = ppt_df[ppt_df[target_col] != -100].reset_index(drop=True)
        if len(ppt_df) == 0:
            continue

        ppt_df[target_col] = ppt_df[target_col].astype(
            float if _is_regression(target_kind) else int)
        ppt_df["PID"] = pid

        n_train = max(1, int(len(ppt_df) * TRAIN_FRACTION))
        train_frames.append(ppt_df.iloc[:n_train])
        test_frames.append(ppt_df.iloc[n_train:])

    train_df = pd.concat(train_frames, ignore_index=True)
    test_df  = pd.concat(test_frames,  ignore_index=True)
    return train_df, test_df, target_col, target_kind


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
    (per_ppt dict, mean_metrics dict).

    For a binary outcome roc_auc is nan for participants with only one class in
    their held-out window. For a count outcome every metric except rmse and mae
    is nan for participants whose held-out counts never vary, which here usually
    means all zeros; see alcoholmaml.utils.metrics for what each one means and
    why r2_oos can be negative.
    """
    feature_cols = [c for c in test_df.columns if c not in (target_col, "PID")]
    per_ppt: dict[str, dict] = {}
    metric_keys: list[str] | None = None

    if _is_regression(target_kind):
        # Computed here rather than via predictor.evaluate() so every metric is
        # referenced to THIS participant's own held-out nights; AutoGluon's r2 is
        # taken around the pooled mean, a different quantity.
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
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="AutoGluon temporal baseline — within-person 70/30 split"
    )
    p.add_argument("--individual-ppts-dir", default="data/combined/individual_ppts")
    p.add_argument(
        "--features", default="all",
        help="Feature-set name; must match a saved subfolder under "
             "--individual-ppts-dir (validated against the folders that exist).",
    )
    p.add_argument("--output-dir", default="outputs/autogluon_holdout_time")
    p.add_argument(
        "--presets", default="medium_quality",
        choices=["medium_quality", "good_quality", "high_quality", "best_quality"],
    )
    p.add_argument("--time-limit", type=int, default=120,
                   help="Training time limit in seconds (default: 120)")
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

    ppts_tag     = Path(args.individual_ppts_dir).name
    features_safe = args.features.replace("+", "_")

    print(f"Feature set: {args.features}")
    print(f"Presets:     {args.presets}  time_limit={args.time_limit}s")
    print(f"Train/test split: first {int(TRAIN_FRACTION*100)}% / last {int((1-TRAIN_FRACTION)*100)}% per participant")

    t0 = time.perf_counter()
    train_df, test_df, target_col, target_kind = load_temporal_split(
        individual_ppts_dir, args.features)
    print(f"Outcome:     {target_col}  (kind={target_kind}, "
          f"problem_type={PROBLEM_TYPE.get(target_kind, 'binary')})")
    n_ppts_train = train_df["PID"].nunique()
    n_ppts_test  = test_df["PID"].nunique()
    print(f"Participants: {n_ppts_train} train / {n_ppts_test} test  "
          f"(train rows: {len(train_df)}  test rows: {len(test_df)})")

    feature_cols = [c for c in train_df.columns if c not in (target_col, "PID")]
    model_path = output_dir / "models" / f"{ppts_tag}_{args.features.replace('+', '_')}"
    predictor = TabularPredictor(
        label=target_col,
        problem_type=PROBLEM_TYPE.get(target_kind, "binary"),
        eval_metric=EVAL_METRIC.get(target_kind, "roc_auc"),
        path=str(model_path),
        verbosity=1,
    ).fit(train_df[feature_cols + [target_col]], presets=args.presets, time_limit=args.time_limit)

    per_ppt, mean_metrics = _evaluate_per_ppt(predictor, test_df, target_col, target_kind)
    if _is_regression(target_kind):
        print(f"mean r2_oos={mean_metrics.get('r2_oos', float('nan')):.4f}  "
              f"pearson={mean_metrics.get('pearson', float('nan')):.4f}  "
              f"spearman={mean_metrics.get('spearman', float('nan')):.4f}  "
              f"rmse={mean_metrics.get('rmse', float('nan')):.3f} "
              f"(person-mean baseline {mean_metrics.get('rmse_person_mean', float('nan')):.3f})")
    else:
        print(f"mean roc_auc={mean_metrics.get('roc_auc', float('nan')):.4f}  "
              f"accuracy={mean_metrics.get('accuracy', float('nan')):.4f}  "
              f"balanced_accuracy={mean_metrics.get('balanced_accuracy', float('nan')):.4f}")

    predictions_df = _collect_predictions(predictor, test_df, target_col, target_kind)

    out_file  = output_dir / f"{ppts_tag}_{features_safe}.json"
    pred_file = output_dir / f"{ppts_tag}_{features_safe}_predictions.csv"
    with open(out_file, "w") as f:
        json.dump({
            "features":               args.features,
            "target_kind":            target_kind,
            "presets":                args.presets,
            "time_limit":             args.time_limit,
            "train_fraction":         TRAIN_FRACTION,
            "n_ppts_train":           n_ppts_train,
            "n_ppts_test":            n_ppts_test,
            "n_train":                len(train_df),
            "n_test":                 len(test_df),
            "target_col":             target_col,
            "elapsed_sec":            round(time.perf_counter() - t0, 2),
            "per_participant":        per_ppt,
            "mean_metrics":           mean_metrics,
        }, f, indent=2)
    print(f"Results saved to {out_file}")

    predictions_df.to_csv(pred_file, index=False)
    print(f"Predictions saved to {pred_file}")


if __name__ == "__main__":
    main()
