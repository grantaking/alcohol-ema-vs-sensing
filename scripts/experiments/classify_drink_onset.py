"""Classify each participant-night by drink onset vs PM survey submission.

Builds the input table for the onset sensitivity analysis
(scripts/experiments/onset_sensitivity.py): for every night in the analytic
sample, whether the reported drinking start time was before or after that
evening's PM survey submission.

Run this ON THE CLUSTER, where the raw survey files live. It is stdlib-only
and Python-3.6-safe, so the login-node python3 suffices. The output contains
PID, date and anchored clock times; it lands in outputs/ (gitignored) and,
like all participant-level data, stays off GitHub.

Where each piece comes from:
  - Drink start time: ``drink_time_started`` in the AM source CSV. (An older
    cleaning step renamed this to single_drink_time_started, but that script
    is defunct: the pipeline reads the pre-cleaned am_bing.csv directly, so
    the column keeps its original name. Override with --onset-column if a
    future extract renames it.) The
    AM survey on day d reports night d-1, so the night date is the AM row's
    date minus one day. Parsed with the same clock parser as
    describe_drinking_start_time.py (handles "8:30 PM", "8 PM", "20:30",
    "2030").
  - PM submission time: the ``Date/Time`` column of the PM source CSV, which
    the preprocessing pipeline truncates to a bare date and drops. The PM row
    is matched to a night by its calendar date, exactly as combine_EMA.R
    matches it. A PM survey submitted after midnight therefore lands on the
    next day's row and the night it followed is counted as having no PM
    submission; the script reports how many PM rows carry before-noon
    timestamps so the size of this issue is visible.
  - study_day: from study_day_date_map in a feature set's meta.json, so the
    output joins directly to the (pid, study_day) keys of the saved
    prediction CSVs.

NOON-TO-NOON ANCHORING. Onsets and submissions are expressed as hours since
noon of the night's own day, so a 1:00am onset (anchored 13.0) correctly
counts as AFTER a 9:00pm PM submission (anchored 9.0). Any onset or
submission in the 'morning' half of the clock is treated as belonging to the
small hours of the night, i.e. wrapped past midnight.

Output columns (one row per night in the analytic sample):
  PID, night_date, study_day, pm_present, pm_anchor_hours,
  onset_reported, onset_anchor_hours, onset_after_pm

onset_after_pm is 1/0 when both times exist, empty otherwise. The downstream
script combines it with the outcome label: drinking nights split into
onset-after-PM, onset-before-PM, and unclassifiable (no parseable onset time
or no PM submission); non-drinking nights form the shared negative pool.

Usage (from the repo root on the cluster):
    python3 scripts/experiments/classify_drink_onset.py
    python3 scripts/experiments/classify_drink_onset.py \
        --ppts-dir data/combined/individual_ppts_binge \
        --out outputs/drink_onset_classification_binge.csv
"""

import argparse
import csv
import datetime
import json
import os
import re
import sys

sys.path.insert(0, os.getcwd())
from scripts.preprocessing.describe_drinking_start_time import parse_clock  # noqa: E402

DEFAULT_CONFIG = "config/data_config.yml"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--am-data", default=None,
                   help="AM survey CSV (default: files.am_data from the data config)")
    p.add_argument("--pm-data", default=None,
                   help="PM survey CSV (default: files.pm_data from the data config)")
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("--ppts-dir", default="data/combined/individual_ppts",
                   help="Task directory whose meta.json supplies the analytic "
                        "participants and the date -> study_day map")
    p.add_argument("--onset-column", default="drink_time_started",
                   help="AM-file column holding the reported drinking start "
                        "time (default: drink_time_started)")
    p.add_argument("--pid-col", default="pid")
    p.add_argument("--datetime-col", default="Date/Time")
    p.add_argument("--out", default="outputs/drink_onset_classification.csv")
    return p.parse_args()


def path_from_config(config_path, key):
    """Pull files.<key> without requiring PyYAML (login-node safe)."""
    in_files = False
    with open(config_path) as fh:
        for line in fh:
            if re.match(r"^files:", line):
                in_files = True
                continue
            if in_files:
                if re.match(r"^\S", line):
                    break
                m = re.match(r"\s+" + re.escape(key) + r":\s*(\S+)", line)
                if m:
                    return m.group(1)
    sys.exit("files.%s not found in %s" % (key, config_path))


def parse_dt(value):
    """Parse the raw Date/Time strings; returns datetime or None."""
    if not value:
        return None
    v = value.strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%m/%d/%Y %H:%M:%S",
                "%m/%d/%Y %H:%M", "%m/%d/%y %H:%M", "%Y-%m-%dT%H:%M:%S",
                "%Y-%m-%dT%H:%M:%SZ"):
        try:
            return datetime.datetime.strptime(v, fmt)
        except ValueError:
            continue
    return None


def anchor_minutes(minutes):
    """Minutes since midnight -> hours since noon, wrapping the morning half
    of the clock past midnight (so 1:00am -> 13.0, 9:00pm -> 9.0)."""
    h = minutes / 60.0
    return h - 12.0 if h >= 12.0 else h + 12.0


def load_date_map(ppts_dir):
    """study_day_date_map from the first feature-set meta.json found.
    Every feature set in a run shares the same map."""
    for name in sorted(os.listdir(ppts_dir)):
        meta_path = os.path.join(ppts_dir, name, "meta.json")
        if os.path.exists(meta_path):
            with open(meta_path) as fh:
                meta = json.load(fh)
            if "study_day_date_map" in meta:
                return meta["study_day_date_map"], meta_path
    sys.exit("no meta.json with study_day_date_map under %s" % ppts_dir)


def main():
    args = parse_args()
    am_path = args.am_data or path_from_config(args.config, "am_data")
    pm_path = args.pm_data or path_from_config(args.config, "pm_data")
    for p in (am_path, pm_path):
        if not os.path.exists(p):
            sys.exit("not found: %s (run this on the machine that holds the raw data)" % p)

    date_map, meta_path = load_date_map(args.ppts_dir)
    print("analytic sample and date map: %s (%d participants)" % (meta_path, len(date_map)))

    # ---- PM submissions, keyed by (pid, date) -----------------------------
    pm_time = {}            # (pid, iso_date) -> anchored hours of the LAST submission that day
    n_pm_rows = n_pm_unparsed = n_pm_morning = n_pm_dup = 0
    with open(pm_path) as fh:
        for row in csv.DictReader(fh):
            pid = (row.get(args.pid_col) or "").strip()
            dt = parse_dt(row.get(args.datetime_col) or "")
            if not pid or dt is None:
                n_pm_unparsed += 1
                continue
            n_pm_rows += 1
            if dt.hour < 12:
                n_pm_morning += 1
            key = (pid, dt.date().isoformat())
            if key in pm_time:
                n_pm_dup += 1
            pm_time[key] = anchor_minutes(dt.hour * 60 + dt.minute)
    print("PM rows: %d parsed, %d unparseable timestamps, %d same-day resubmissions "
          "(last kept), %d with before-noon timestamps (anchored into the previous "
          "night's small hours)" % (n_pm_rows, n_pm_unparsed, n_pm_dup, n_pm_morning))

    # ---- Onset times from the AM file, keyed by the NIGHT's date ----------
    onset_time = {}         # (pid, iso_night_date) -> anchored hours
    n_am_rows = n_onset_reported = n_onset_unparsed = 0
    with open(am_path) as fh:
        reader = csv.DictReader(fh)
        if args.onset_column not in (reader.fieldnames or []):
            sys.exit("column %r not in %s; available time-like columns: %s" % (
                args.onset_column, am_path,
                [c for c in (reader.fieldnames or []) if "time" in c.lower()]))
        for row in reader:
            pid = (row.get(args.pid_col) or "").strip()
            dt = parse_dt(row.get(args.datetime_col) or "")
            if not pid or dt is None:
                continue
            n_am_rows += 1
            raw = row.get(args.onset_column)
            if raw is None or raw.strip() == "" or raw.strip().upper() in ("NA", "N/A", "NAN"):
                continue
            minutes = parse_clock(raw)
            if minutes is None:
                n_onset_unparsed += 1
                continue
            n_onset_reported += 1
            night = (dt.date() - datetime.timedelta(days=1)).isoformat()
            onset_time[(pid, night)] = anchor_minutes(minutes)
    print("AM rows: %d; onset times parsed: %d; unparseable onset strings: %d"
          % (n_am_rows, n_onset_reported, n_onset_unparsed))

    # ---- One output row per night in the analytic sample ------------------
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    counts = {"both": 0, "no_pm": 0, "no_onset": 0, "after": 0, "before": 0}
    n_out = 0
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["PID", "night_date", "study_day", "pm_present", "pm_anchor_hours",
                    "onset_reported", "onset_anchor_hours", "onset_after_pm"])
        for pid in sorted(date_map):
            for night, study_day in sorted(date_map[pid].items(), key=lambda kv: kv[1]):
                pm = pm_time.get((pid, night))
                onset = onset_time.get((pid, night))
                if pm is None:
                    counts["no_pm"] += 1
                if onset is None:
                    counts["no_onset"] += 1
                after = ""
                if pm is not None and onset is not None:
                    counts["both"] += 1
                    after = int(onset > pm)
                    counts["after" if after else "before"] += 1
                w.writerow([pid, night, study_day,
                            int(pm is not None), "" if pm is None else "%.3f" % pm,
                            int(onset is not None), "" if onset is None else "%.3f" % onset,
                            after])
                n_out += 1
    print("wrote %s: %d nights | PM submitted: %d missing | onset time: %d missing "
          "(includes all non-drinking nights) | both present: %d (onset after PM: %d, "
          "before: %d)" % (args.out, n_out, counts["no_pm"], counts["no_onset"],
                           counts["both"], counts["after"], counts["before"]))
    print("NOTE: 'onset missing' is expected on every non-drinking night; the split "
          "into strata happens downstream, where the outcome label is known.")


if __name__ == "__main__":
    main()
