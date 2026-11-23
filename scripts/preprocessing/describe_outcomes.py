"""Base rates and per-participant viability for every derived outcome.

Run this after preprocessing step 5 (combine_EMA_sensor.R) and BEFORE committing
compute to a sweep. It answers the question that decides whether an outcome is
worth running at all: how many participants will still have a defined
within-person score once the design holds days out?

A participant contributes a within-person AUC only if their scored nights
contain BOTH classes. For any-drinking that costs a handful of people. For NIAAA-defined
binge, whose base rate is far lower, it can cost many, and in the temporal arm,
where only the last 30% of each person's nights are scored, it can cost most of
them. That is not something to discover after a sweep finishes.

For the count outcome the analogous requirement is that the scored nights are
not all identical, which for a zero-inflated count usually means "not all zero".

Reports, per outcome:
  - overall base rate / distribution
  - participants scorable in the GROUP design (all of a person's nights are
    scored, so: both classes anywhere in their series)
  - participants scorable in the TEMPORAL design (only the last 30% are scored,
    so: both classes within that tail)
  - the same counts after the >= 2 distinct values filter that
    save_individual_tasks.py applies to the support and query halves

stdlib only and Python 3.6 compatible, so it runs on a Great Lakes login node
without activating the conda environment.

Usage:
    python3 scripts/preprocessing/describe_outcomes.py
    python3 scripts/preprocessing/describe_outcomes.py --csv path/to/combined.csv
"""

import argparse
import csv
import math
import os
import sys

DEFAULT_CSV = os.path.join("data", "combined", "all_ppts",
                           "combined_EMA_sensor_blocked.csv")
TRAIN_FRACTION = 0.7      # must match TRAIN_FRACTION in autogluon_holdout_time.py
SUPPORT_FRACTION = 0.3    # must match support_fraction in save_individual_tasks.py

OUTCOMES = [
    ("next_AM_drink_TF", "binary"),
    ("next_AM_binge_TF", "binary"),
    ("next_AM_num_drinks", "count"),
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default=DEFAULT_CSV,
                   help="combined EMA+sensor CSV (default: %s)" % DEFAULT_CSV)
    p.add_argument("--pid-col", default="PID")
    p.add_argument("--date-col", default="Date")
    p.add_argument("--sex-col", default="sex")
    return p.parse_args()


def to_float(s):
    if s is None:
        return None
    s = s.strip()
    if s == "" or s.upper() in ("NA", "N/A", "NAN", "NULL"):
        return None
    try:
        v = float(s)
    except ValueError:
        if s.upper() == "TRUE":
            return 1.0
        if s.upper() == "FALSE":
            return 0.0
        return None
    if math.isnan(v):
        return None
    return v


def pct(num, den):
    return (100.0 * num / den) if den else float("nan")


def describe_binary(name, by_pid):
    """by_pid: {pid: [values in date order, None for missing]}"""
    all_vals = [v for vals in by_pid.values() for v in vals if v is not None]
    n_obs = len(all_vals)
    n_pos = sum(1 for v in all_vals if v > 0)

    group_ok = temporal_ok = tasks_ok = 0
    binge_days_per_ppt = []
    for pid in sorted(by_pid):
        obs = [v for v in by_pid[pid] if v is not None]
        if not obs:
            continue
        binge_days_per_ppt.append(sum(1 for v in obs if v > 0))
        if len(set(obs)) >= 2:
            group_ok += 1
        # temporal arm scores only the tail
        n_train = max(1, int(len(obs) * TRAIN_FRACTION))
        tail = obs[n_train:]
        if len(set(tail)) >= 2:
            temporal_ok += 1
        # save_individual_tasks requires >= 2 distinct values in BOTH halves
        n_support = max(1, int(len(obs) * SUPPORT_FRACTION))
        if len(set(obs[:n_support])) >= 2 and len(set(obs[n_support:])) >= 2:
            tasks_ok += 1

    n_ppt = len(binge_days_per_ppt)
    print("  observations      : %d non-missing participant-nights" % n_obs)
    print("  base rate         : %.2f%% positive (%d of %d)" % (pct(n_pos, n_obs), n_pos, n_obs))
    print("  positive nights per participant: median %d, min %d, max %d; %d participant(s) have none"
          % (sorted(binge_days_per_ppt)[n_ppt // 2] if n_ppt else -1,
             min(binge_days_per_ppt) if n_ppt else -1,
             max(binge_days_per_ppt) if n_ppt else -1,
             sum(1 for c in binge_days_per_ppt if c == 0)))
    print("  SCORABLE participants")
    print("    group arm (both classes anywhere) : %d of %d  (%.1f%%)"
          % (group_ok, n_ppt, pct(group_ok, n_ppt)))
    print("    temporal arm (both classes in the last %d%%) : %d of %d  (%.1f%%)"
          % (round(100 * (1 - TRAIN_FRACTION)), temporal_ok, n_ppt, pct(temporal_ok, n_ppt)))
    print("    survives save_individual_tasks (>=2 distinct in BOTH halves) : %d of %d  (%.1f%%)"
          % (tasks_ok, n_ppt, pct(tasks_ok, n_ppt)))
    return {"group_ok": group_ok, "temporal_ok": temporal_ok,
            "tasks_ok": tasks_ok, "n_ppt": n_ppt}


def describe_count(name, by_pid):
    all_vals = [v for vals in by_pid.values() for v in vals if v is not None]
    n_obs = len(all_vals)
    n_zero = sum(1 for v in all_vals if v == 0)
    nonzero = sorted(v for v in all_vals if v > 0)
    s = sorted(all_vals)

    group_ok = temporal_ok = tasks_ok = 0
    n_ppt = 0
    for pid in sorted(by_pid):
        obs = [v for v in by_pid[pid] if v is not None]
        if not obs:
            continue
        n_ppt += 1
        if len(set(obs)) >= 2:
            group_ok += 1
        n_train = max(1, int(len(obs) * TRAIN_FRACTION))
        if len(set(obs[n_train:])) >= 2:
            temporal_ok += 1
        n_support = max(1, int(len(obs) * SUPPORT_FRACTION))
        if len(set(obs[:n_support])) >= 2 and len(set(obs[n_support:])) >= 2:
            tasks_ok += 1

    print("  observations      : %d non-missing participant-nights" % n_obs)
    print("  zero nights       : %.2f%% (%d of %d)" % (pct(n_zero, n_obs), n_zero, n_obs))
    print("  all nights        : mean %.2f, median %g, max %g"
          % (sum(all_vals) / n_obs if n_obs else float("nan"),
             s[n_obs // 2] if n_obs else float("nan"), max(all_vals) if n_obs else float("nan")))
    if nonzero:
        print("  drinking nights   : mean %.2f, median %g, 90th pct %g, max %g"
              % (sum(nonzero) / len(nonzero), nonzero[len(nonzero) // 2],
                 nonzero[int(0.9 * len(nonzero))], nonzero[-1]))
    print("  SCORABLE participants (r2 / correlation need >= 2 distinct values)")
    print("    group arm    : %d of %d  (%.1f%%)" % (group_ok, n_ppt, pct(group_ok, n_ppt)))
    print("    temporal arm : %d of %d  (%.1f%%)" % (temporal_ok, n_ppt, pct(temporal_ok, n_ppt)))
    print("    survives save_individual_tasks : %d of %d  (%.1f%%)"
          % (tasks_ok, n_ppt, pct(tasks_ok, n_ppt)))
    return {"group_ok": group_ok, "temporal_ok": temporal_ok,
            "tasks_ok": tasks_ok, "n_ppt": n_ppt}


def main():
    args = parse_args()
    if not os.path.exists(args.csv):
        sys.exit("not found: %s\nRun scripts/preprocessing/run_preprocessing.sh through "
                 "step 5 first." % args.csv)

    rows_by_pid = {}
    sex_by_pid = {}
    header = None
    with open(args.csv, "r") as fh:
        reader = csv.DictReader(fh)
        header = reader.fieldnames or []
        for row in reader:
            pid = row.get(args.pid_col)
            if pid is None:
                continue
            rows_by_pid.setdefault(pid, []).append(row)
            if args.sex_col in row and pid not in sex_by_pid:
                sex_by_pid[pid] = to_float(row.get(args.sex_col))

    missing = [name for name, _ in OUTCOMES if name not in header]
    if missing:
        print("WARNING: outcome column(s) not in the CSV: %s" % ", ".join(missing))
        print("         Re-run preprocessing after pulling the outcome derivations.\n")

    # keep each participant's nights in date order
    for pid in rows_by_pid:
        rows_by_pid[pid].sort(key=lambda r: r.get(args.date_col) or "")

    print("file         : %s" % args.csv)
    print("participants : %d" % len(rows_by_pid))
    print("rows         : %d" % sum(len(v) for v in rows_by_pid.values()))

    if sex_by_pid:
        counts = {}
        for v in sex_by_pid.values():
            counts[v] = counts.get(v, 0) + 1
        print("sex codes    : %s" % ", ".join(
            "%s: %d ppt" % ("missing" if k is None else ("%g" % k), n)
            for k, n in sorted(counts.items(), key=lambda kv: (kv[0] is None, kv[0]))))

    summary = {}
    for name, kind in OUTCOMES:
        if name in missing:
            continue
        by_pid = {}
        for pid, rows in rows_by_pid.items():
            by_pid[pid] = [to_float(r.get(name)) for r in rows]
        print("\n" + "=" * 78)
        print("%s   (%s)" % (name, kind))
        print("=" * 78)
        summary[name] = (describe_binary if kind == "binary" else describe_count)(name, by_pid)

    if len(summary) > 1:
        print("\n" + "=" * 78)
        print("SCORABLE PARTICIPANTS, SIDE BY SIDE")
        print("=" * 78)
        print("  %-22s %12s %12s %12s"
              % ("outcome", "group arm", "temporal arm", "after tasks"))
        for name, _ in OUTCOMES:
            if name in summary:
                d = summary[name]
                print("  %-22s %12d %12d %12d" % (name, d["group_ok"], d["temporal_ok"], d["tasks_ok"]))
        print("\n  A large drop between outcomes is the signal to care about: participants")
        print("  the design cannot score are dropped from that outcome's analysis, and the")
        print("  temporal column is the one that bites, since it scores only the tail.")


if __name__ == "__main__":
    main()
