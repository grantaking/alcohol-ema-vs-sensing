"""
Aggregate AutoGluon group hold-out results across repetitions and folds.

Each job writes one JSON per (feature set x rep) or, with --split-folds, per
(feature set x rep x fold). This merges them into three tidy CSVs:

    per_participant.csv  one row per (ppts_tag, features, rep, fold, pid)
    per_fold.csv         one row per (ppts_tag, features, rep, fold)
    per_rep.csv          one row per (ppts_tag, features, rep)
    summary.csv          one row per (ppts_tag, features): mean, SD and SE over reps

per_fold.csv is the fold-level input for a corrected resampled t-test or a
multilevel model over (rep, fold). Note that a fold's metric is the MEAN OVER
PARTICIPANTS in the held-out group, not a metric pooled over that group's rows,
and that roc_auc is undefined for a participant whose held-out days are all one
class. Those participants are excluded from the mean, so n_scored_<metric>
records how many actually contributed. per_participant.csv exposes the same
values one level down, for a model with participants nested in folds.

A repetition's score is the mean over participants pooled across that rep's
folds, matching the "overall_mean_metrics" the single-split runs printed. It is
recomputed here rather than read, because a per-fold job cannot know the other
folds and writes overall_mean_metrics: null.

Usage:
    python -m scripts.experiments.aggregate_autogluon_group \
        --output-dir outputs/autogluon_holdout_group/<timestamp>
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

GENERATED = {"per_participant.csv", "per_fold.csv", "per_rep.csv", "summary.csv"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-dir", required=True,
                   help="Directory holding the result JSONs (a fetched results dir)")
    p.add_argument("--presets", default=None,
                   help="Use only results produced with this AutoGluon preset. "
                        "A results directory accumulates across runs, so this is "
                        "how you select one run without moving or deleting files.")
    p.add_argument("--time-limit", type=int, default=None,
                   help="Use only results produced with this per-fold time limit.")
    p.add_argument("--expected-folds", type=int, default=None,
                   help="Folds per repetition. Default: inferred from the highest "
                        "fold index present. Repetitions with fewer are flagged.")
    p.add_argument("--expected-reps", type=int, default=None,
                   help="Repetitions expected per feature set. Default: inferred. "
                        "Feature sets with fewer are flagged.")
    return p.parse_args()


def _ppts_tag(stem: str, features: str, rep: int | None) -> str:
    """Recover the ppts_tag prefix from a result filename."""
    features_safe = features.replace("+", "_")
    marker = f"_{features_safe}_rep" if rep is not None else f"_{features_safe}"
    idx = stem.find(marker)
    return stem[:idx] if idx > 0 else "unknown"


def _mean(values: list[float]) -> float:
    vals = [v for v in values if v is not None and not math.isnan(v)]
    return sum(vals) / len(vals) if vals else float("nan")


def _sd(values: list[float]) -> float:
    vals = [v for v in values if v is not None and not math.isnan(v)]
    if len(vals) < 2:
        return float("nan")
    m = sum(vals) / len(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    if not output_dir.is_dir():
        raise SystemExit(f"--output-dir {output_dir} is not a directory")

    # (ppts_tag, features, rep) -> {fold -> fold_record}
    reps: dict[tuple[str, str, int], dict[int, dict]] = defaultdict(dict)
    meta: dict[tuple[str, str], dict] = {}
    # A results directory accumulates across runs. Folding a fold fitted under a
    # different preset or time limit into a repetition's mean would be silent
    # contamination, so track each fold's run configuration and refuse to do it.
    configs: dict[tuple[str, str], set] = defaultdict(set)
    fold_cfg: dict[tuple, tuple] = {}

    n_files = 0
    skipped_by_filter = 0
    for path in sorted(output_dir.glob("*.json")):
        if path.name in GENERATED:
            continue
        with open(path) as f:
            try:
                res = json.load(f)
            except json.JSONDecodeError:
                print(f"  skipping unreadable JSON: {path.name}")
                continue
        if "folds" not in res or "features" not in res:
            continue
        if args.presets is not None and res.get("presets") != args.presets:
            skipped_by_filter += 1
            continue
        if args.time_limit is not None and res.get("time_limit") != args.time_limit:
            skipped_by_filter += 1
            continue

        features = res["features"]
        rep = res.get("rep", 0)
        tag = _ppts_tag(path.stem, features, res.get("rep"))
        cfg = (res.get("presets"), res.get("time_limit"))
        configs[(tag, features)].add(cfg)
        meta.setdefault((tag, features), {
            "presets": res.get("presets"),
            "time_limit": res.get("time_limit"),
            "n_ppts": res.get("n_ppts"),
        })
        for fr in res["folds"]:
            # A later file for the same (rep, fold) overwrites an earlier one,
            # so a re-run of a failed fold supersedes it.
            reps[(tag, features, fr.get("rep", rep))][fr["fold"]] = fr
            fold_cfg[(tag, features, fr.get("rep", rep), fr["fold"])] = cfg
        n_files += 1

    if not reps:
        extra = (f" {skipped_by_filter} file(s) were excluded by --presets/--time-limit."
                 if skipped_by_filter else "")
        raise SystemExit(f"No AutoGluon group result JSONs found in {output_dir}.{extra}")
    if skipped_by_filter:
        print(f"Excluded {skipped_by_filter} result file(s) not matching "
              f"presets={args.presets} time_limit={args.time_limit}.\n")

    mixed = {k: v for k, v in configs.items() if len(v) > 1}
    if mixed:
        print("ERROR: results from more than one run configuration are present.\n"
              "Repetition means would mix fits given different budgets or presets.\n")
        for (tag, features), cfgs in sorted(mixed.items()):
            print(f"  {features}:")
            for presets, tl in sorted(cfgs, key=lambda c: (str(c[0]), c[1] or 0)):
                n = sum(1 for key, c in fold_cfg.items()
                        if key[1] == features and c == (presets, tl))
                print(f"    presets={presets}  time_limit={tl}  ({n} fold record(s))")
        raise SystemExit(
            "\nSelect one run with --presets and --time-limit; nothing needs to be "
            "moved or deleted. For example:\n"
            "  --presets best_quality --time-limit 18000\n"
            "Results from earlier runs accumulate in the remote output directory "
            "and come down with every fetch, which is why this is explicit."
        )

    max_fold = max(f for folds in reps.values() for f in folds)
    expected_folds = args.expected_folds or (max_fold + 1)

    metric_keys: list[str] = []
    for folds in reps.values():
        for fr in folds.values():
            for k in fr.get("mean_metrics", {}):
                if k not in metric_keys:
                    metric_keys.append(k)
    metric_keys.sort()

    # ---- per participant ----
    per_ppt_rows = []
    for (tag, features, rep), folds in sorted(reps.items()):
        for fold in sorted(folds):
            for pid, m in sorted(folds[fold].get("per_participant", {}).items()):
                row = {"ppts_tag": tag, "features": features, "rep": rep,
                       "fold": fold, "pid": pid}
                for k in metric_keys:
                    row[k] = m.get(k, float("nan"))
                per_ppt_rows.append(row)

    # ---- per fold ----
    per_fold_rows = []
    for (tag, features, rep), folds in sorted(reps.items()):
        for fold in sorted(folds):
            fr = folds[fold]
            per_ppt = fr.get("per_participant", {})
            row = {"ppts_tag": tag, "features": features, "rep": rep, "fold": fold,
                   "n_train": fr.get("n_train"), "n_test": fr.get("n_test"),
                   "n_test_ppts": len(fr.get("test_pids", []))}
            for k in metric_keys:
                row[k] = fr.get("mean_metrics", {}).get(k, float("nan"))
            # How many participants the fold mean is actually over: roc_auc is nan
            # for a participant whose held-out days are all one class.
            for k in metric_keys:
                row[f"n_scored_{k}"] = sum(
                    1 for m in per_ppt.values()
                    if k in m and not (isinstance(m[k], float) and math.isnan(m[k]))
                )
            per_fold_rows.append(row)

    # ---- per rep: pool participants across that rep's folds ----
    per_rep_rows = []
    incomplete_reps = []
    for (tag, features, rep), folds in sorted(reps.items()):
        pooled: dict[str, dict] = {}
        for fr in folds.values():
            pooled.update(fr.get("per_participant", {}))
        row = {"ppts_tag": tag, "features": features, "rep": rep,
               "n_folds": len(folds), "n_ppts": len(pooled),
               "complete": len(folds) == expected_folds}
        for k in metric_keys:
            row[k] = _mean([m.get(k, float("nan")) for m in pooled.values()])
        per_rep_rows.append(row)
        if len(folds) != expected_folds:
            incomplete_reps.append((tag, features, rep, len(folds)))

    # ---- summary across complete reps ----
    by_features: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in per_rep_rows:
        if row["complete"]:
            by_features[(row["ppts_tag"], row["features"])].append(row)

    summary_rows = []
    for (tag, features), rows in sorted(by_features.items()):
        m = meta.get((tag, features), {})
        out = {"ppts_tag": tag, "features": features, "n_reps": len(rows),
               "presets": m.get("presets"), "time_limit": m.get("time_limit"),
               "n_ppts": m.get("n_ppts")}
        for k in metric_keys:
            vals = [r[k] for r in rows]
            sd = _sd(vals)
            out[f"{k}_mean"] = _mean(vals)
            out[f"{k}_sd"] = sd
            out[f"{k}_se"] = sd / math.sqrt(len(vals)) if len(vals) > 1 else float("nan")
        summary_rows.append(out)

    for name, rows in (("per_participant.csv", per_ppt_rows),
                       ("per_fold.csv", per_fold_rows),
                       ("per_rep.csv", per_rep_rows),
                       ("summary.csv", summary_rows)):
        path = output_dir / name
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"Wrote {path}  ({len(rows)} rows)")

    # ---- time-budget check -------------------------------------------
    # A fit that runs out of budget trains fewer models rather than smaller
    # ones, so an accuracy difference between feature sets can be a difference
    # in how much search each could afford. That is only visible here, where
    # the per-fold records are already in hand, and it is worth printing every
    # time rather than leaving it to a separate script nobody remembers to run.
    budget = {}
    for (tag, features, rep), folds in reps.items():
        for fr in folds.values():
            wall, lim, nm = fr.get("fit_wall_sec"), fr.get("time_limit"), fr.get("n_models")
            if wall is None or not lim:
                continue
            b = budget.setdefault(features, {"n": 0, "at_budget": 0, "models": []})
            b["n"] += 1
            if wall >= 0.98 * lim:
                b["at_budget"] += 1
            if nm:
                b["models"].append(nm)
    bound = {f: b for f, b in budget.items() if b["at_budget"]}
    if bound:
        med = lambda xs: sorted(xs)[len(xs) // 2] if xs else -1
        counts = {f: med(b["models"]) for f, b in budget.items() if b["models"]}
        print("\nWARNING: the AutoGluon time limit bound on "
              f"{sum(b['at_budget'] for b in bound.values())} of "
              f"{sum(b['n'] for b in budget.values())} fold fit(s).")
        print("  A truncated fit trains fewer models, so feature sets that hit the")
        print("  limit explored less of the search space than those that did not.")
        for features in sorted(budget):
            b = budget[features]
            print(f"    {features[:58]:<58} {b['at_budget']:>3}/{b['n']:<3} at budget, "
                  f"median {med(b['models'])} models")
        if counts and max(counts.values()) >= 1.5 * min(counts.values()):
            print(f"  The spread in models trained ({min(counts.values())} to "
                  f"{max(counts.values())}) is wide enough that comparisons between")
            print("  these feature sets are partly comparisons of search budget.")
            print("  Re-run with a larger --time-limit before interpreting them.")

    print(f"\nRead {n_files} result file(s): "
          f"{len(by_features)} feature set(s), {expected_folds} fold(s) per rep.")

    if incomplete_reps:
        print(f"\nWARNING: {len(incomplete_reps)} incomplete repetition(s) "
              f"(excluded from summary.csv):")
        for tag, features, rep, n in incomplete_reps[:20]:
            print(f"  {features} rep{rep}: {n}/{expected_folds} folds")
        if len(incomplete_reps) > 20:
            print(f"  ... and {len(incomplete_reps) - 20} more")

    if args.expected_reps:
        short = [(t, f, len(r)) for (t, f), r in by_features.items()
                 if len(r) < args.expected_reps]
        if short:
            print(f"\nWARNING: feature set(s) with fewer than "
                  f"{args.expected_reps} complete repetitions:")
            for tag, features, n in sorted(short):
                print(f"  {features}: {n}/{args.expected_reps}")


if __name__ == "__main__":
    main()
