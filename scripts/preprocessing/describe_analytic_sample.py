"""
Describe the analytic sample: participants, days per participant, and outcome
prevalence, computed from the saved per-participant task files.

These are the numbers for a methods section or Table 1. They are read from the
files the models actually consume, not recomputed from the raw data, so they
cannot drift from what was analysed.

Two day counts are reported, because they answer different questions:

  observed days  every row saved for a participant (support + query)
  labeled days   rows with a usable outcome (target != -100). Rows with a
                 missing label are dropped before fitting, so this is the
                 count that contributed to the analysis.

Uses only the standard library and avoids newer syntax, so it runs under the
system python3 on a login node (3.6+) as well as inside the conda env.

Usage:
    python scripts/preprocessing/describe_analytic_sample.py
    python scripts/preprocessing/describe_analytic_sample.py --csv sample.csv
"""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

MISSING_LABEL = -100


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--individual-ppts-dir", default="data/combined/individual_ppts")
    p.add_argument("--feature-set", default=None,
                   help="Feature set to read. Default: the first available. Day "
                        "counts should be identical across feature sets; pass "
                        "--check-all to verify that.")
    p.add_argument("--check-all", action="store_true",
                   help="Verify participant and day counts match across every "
                        "feature set, and report any that differ.")
    p.add_argument("--csv", default=None,
                   help="Also write per-participant counts to this CSV.")
    return p.parse_args()


def _read_labels(path):
    """Read a single-column y CSV, skipping a header row if present."""
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r and r[0] != ""]
    if not rows:
        return []
    try:
        float(rows[0][0])
    except ValueError:
        rows = rows[1:]          # first row was a header
    out = []
    for r in rows:
        try:
            out.append(float(r[0]))
        except ValueError:
            pass
    return out


def count_feature_set(fs_dir):
    """Per-participant counts for one feature set."""
    per_ppt = defaultdict(
        lambda: {"support": 0, "query": 0, "labeled": 0, "positive": 0})
    for path in sorted(fs_dir.glob("ppt_*_y_support.csv")):
        pid = path.name[len("ppt_"):-len("_y_support.csv")]
        for split in ("support", "query"):
            y_path = fs_dir / f"ppt_{pid}_y_{split}.csv"
            if not y_path.exists():
                continue
            labels = _read_labels(y_path)
            per_ppt[pid][split] = len(labels)
            per_ppt[pid]["labeled"] += sum(1 for v in labels if v != MISSING_LABEL)
            per_ppt[pid]["positive"] += sum(1 for v in labels if v == 1)
    return dict(per_ppt)


def _describe(label, values):
    if not values:
        print(f"  {label:<16} (none)")
        return
    vals = sorted(values)
    n = len(vals)
    q1 = vals[n // 4]
    q3 = vals[(3 * n) // 4]
    sd = statistics.stdev(vals) if n > 1 else float("nan")
    print(f"  {label:<16} M = {statistics.mean(vals):6.2f}  SD = {sd:5.2f}  "
          f"Mdn = {statistics.median(vals):6.1f}  IQR = {q1:.0f}-{q3:.0f}  "
          f"range = {min(vals):.0f}-{max(vals):.0f}  total = {sum(vals):.0f}")


def main():
    args = parse_args()
    root = Path(args.individual_ppts_dir)
    if not root.is_dir():
        raise SystemExit(f"{root} not found. Run preprocessing first.")

    feature_sets = sorted(d.name for d in root.iterdir() if (d / "meta.json").exists())
    if not feature_sets:
        raise SystemExit(f"No feature-set folders with meta.json under {root}")

    fs = args.feature_set or feature_sets[0]
    if fs not in feature_sets:
        raise SystemExit(f"--feature-set '{fs}' not found. Available:\n  "
                         + "\n  ".join(feature_sets))

    per_ppt = count_feature_set(root / fs)
    if not per_ppt:
        raise SystemExit(f"No participant files found in {root / fs}")

    observed = [v["support"] + v["query"] for v in per_ppt.values()]
    labeled  = [v["labeled"] for v in per_ppt.values()]
    support  = [v["support"] for v in per_ppt.values()]
    query    = [v["query"] for v in per_ppt.values()]
    positive = sum(v["positive"] for v in per_ppt.values())
    total_labeled = sum(labeled)

    print(f"Feature set read: {fs}  ({len(feature_sets)} feature sets available)\n")
    print(f"Participants: {len(per_ppt)}\n")
    print("Days per participant:")
    _describe("observed", observed)
    _describe("labeled", labeled)
    _describe("support (early)", support)
    _describe("query (late)", query)

    if total_labeled:
        print(f"\nOutcome prevalence: {positive}/{total_labeled} labeled days "
              f"positive ({positive / total_labeled:.1%})")
    unlabeled = sum(observed) - total_labeled
    if unlabeled:
        print(f"Unlabeled days dropped before fitting: {unlabeled} "
              f"({unlabeled / sum(observed):.1%} of observed)")

    if args.check_all:
        print("\nConsistency across feature sets:")
        ref = {p: v["support"] + v["query"] for p, v in per_ppt.items()}
        for other in feature_sets:
            if other == fs:
                continue
            counts = count_feature_set(root / other)
            got = {p: v["support"] + v["query"] for p, v in counts.items()}
            if got == ref:
                print(f"  {other:<62} identical")
            else:
                only_ref = set(ref) - set(got)
                only_got = set(got) - set(ref)
                diff = [p for p in set(ref) & set(got) if ref[p] != got[p]]
                print(f"  {other:<62} DIFFERS "
                      f"(participants only here: {len(only_got)}, "
                      f"missing: {len(only_ref)}, differing day counts: {len(diff)})")

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["pid", "days_observed", "days_labeled",
                        "days_support", "days_query", "positive_days"])
            for pid in sorted(per_ppt):
                v = per_ppt[pid]
                w.writerow([pid, v["support"] + v["query"], v["labeled"],
                            v["support"], v["query"], v["positive"]])
        print(f"\nPer-participant counts written to {args.csv}")


if __name__ == "__main__":
    main()
