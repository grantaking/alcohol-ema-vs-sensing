"""
Average reported drinking start time, among the analytic sample.

The start time is not in any model feature set. It survives in the AM survey
source file as drink_time_started, so it is read from there and restricted to
the participants in the analytic dataset. (CHEEARS_data_cleaning.py would
rename it to single_drink_time_started, but that script is defunct and the
pipeline reads the pre-cleaned am_bing.csv directly, so the original name is
what appears in the data. The column is auto-detected by matching
*time_started*; pass --column if several such columns exist.)

CIRCULAR DATA WARNING. Drinking onsets that span the evening into the small
hours are circular: a naive arithmetic mean of 23:00 and 01:00 gives 12:00,
which is nonsense. Two summaries are reported:

  circular mean   the mean direction on the 24-hour clock, correct regardless
                  of how the onsets wrap around midnight
  hours-since-noon  onsets re-anchored so the day starts at 12:00, then
                  averaged linearly. Easier to report and to compute an SD
                  for, and valid as long as no onset falls before noon.

They should agree closely. If they do not, onsets are spread widely enough
that only the circular summary is trustworthy.

Standard library only and no newer syntax, so it runs under the system python3
on a login node (3.6+) as well as inside the conda env.

Usage:
    python scripts/preprocessing/describe_drinking_start_time.py
    python scripts/preprocessing/describe_drinking_start_time.py --list-columns
"""

import argparse
import csv
import math
import re
import statistics
from collections import Counter
from pathlib import Path

DEFAULT_CONFIG = "config/data_config.yml"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--am-data", default=None,
                   help="AM survey CSV. Default: files.am_data from data_config.yml")
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("--individual-ppts-dir", default="data/combined/individual_ppts",
                   help="Used to restrict to the analytic participants")
    p.add_argument("--column", default=None,
                   help="Start-time column. Default: first match for *time_started*")
    p.add_argument("--all-participants", action="store_true",
                   help="Do not restrict to the analytic sample")
    p.add_argument("--list-columns", action="store_true",
                   help="List time-like columns with non-missing counts, then exit")
    return p.parse_args()


def _am_path_from_config(config_path):
    """Pull files.am_data without requiring PyYAML."""
    if not config_path.exists():
        return None
    in_files = False
    for line in config_path.read_text().splitlines():
        if re.match(r"^files:", line):
            in_files = True
            continue
        if in_files:
            if re.match(r"^\S", line):
                break
            m = re.match(r"\s+am_data:\s*(\S+)", line)
            if m:
                return m.group(1)
    return None


def parse_clock(value):
    """Return minutes since midnight, or None if unparseable."""
    if value is None:
        return None
    v = value.strip()
    if v == "" or v.upper() in {"NA", "N/A", "NAN", "NULL", "."}:
        return None

    # 8:30 PM / 08:30PM / 8:30 p.m.
    m = re.match(r"^(\d{1,2}):(\d{2})\s*([AaPp])\.?[Mm]\.?$", v)
    if m:
        h, mi, ap = int(m.group(1)), int(m.group(2)), m.group(3).upper()
        if h == 12:
            h = 0
        return ((h + (12 if ap == "P" else 0)) % 24) * 60 + mi

    # 8 PM
    m = re.match(r"^(\d{1,2})\s*([AaPp])\.?[Mm]\.?$", v)
    if m:
        h, ap = int(m.group(1)), m.group(2).upper()
        if h == 12:
            h = 0
        return ((h + (12 if ap == "P" else 0)) % 24) * 60

    # ISO datetime or 20:30[:00]
    m = re.search(r"(\d{1,2}):(\d{2})(?::(\d{2}))?", v)
    if m and not re.search(r"[AaPp]\.?[Mm]", v):
        h, mi = int(m.group(1)), int(m.group(2))
        if 0 <= h < 24 and 0 <= mi < 60:
            return h * 60 + mi

    # 2030 (military, no colon)
    m = re.match(r"^(\d{3,4})$", v)
    if m:
        n = int(m.group(1))
        h, mi = n // 100, n % 100
        if 0 <= h < 24 and 0 <= mi < 60:
            return h * 60 + mi

    # Excel time fraction
    try:
        f = float(v)
    except ValueError:
        return None
    if 0.0 <= f < 1.0:
        return int(round(f * 1440)) % 1440
    if 0.0 <= f < 24.0 and float(v) == int(f):   # bare hour
        return int(f) * 60
    return None


def _fmt(minutes):
    minutes = minutes % 1440
    return f"{int(minutes // 60):02d}:{int(round(minutes % 60)):02d}"


def circular_mean(minutes):
    """Mean direction (minutes since midnight) and resultant length R in [0,1]."""
    angles = [2 * math.pi * m / 1440 for m in minutes]
    s = sum(math.sin(a) for a in angles) / len(angles)
    c = sum(math.cos(a) for a in angles) / len(angles)
    mean = (math.atan2(s, c) % (2 * math.pi)) * 1440 / (2 * math.pi)
    return mean, math.hypot(s, c)


def main():
    args = parse_args()

    am_path = args.am_data or _am_path_from_config(Path(args.config))
    if not am_path:
        raise SystemExit("Could not determine the AM data path; pass --am-data")
    am_file = Path(am_path)
    if not am_file.exists():
        raise SystemExit(f"{am_file} not found")

    with open(am_file, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{am_file} is empty")
    columns = list(rows[0].keys())

    if args.list_columns:
        print(f"{am_file}: {len(rows)} rows, {len(columns)} columns\n")
        print("Time-like columns (non-missing count, three example values):")
        for c in columns:
            if not re.search(r"time|start|end", c, re.I):
                continue
            vals = [r[c] for r in rows if r.get(c) not in (None, "", "NA")]
            ex = ", ".join(repr(v) for v in vals[:3])
            print(f"  {c:<42} {len(vals):>6}   {ex}")
        return

    col = args.column
    if col is None:
        cands = [c for c in columns if re.search(r"time_started", c, re.I)]
        if not cands:
            raise SystemExit("No *time_started* column found. Run --list-columns "
                             "to see what is available, then pass --column.")
        col = cands[0]
        if len(cands) > 1:
            print(f"Note: several start-time columns found {cands}; using '{col}'.\n")

    pid_key = next((c for c in columns if c.lower() in ("pid", "participant", "id")), None)
    if pid_key is None:
        raise SystemExit(f"No PID column found in {am_file}")

    analytic = None
    if not args.all_participants:
        root = Path(args.individual_ppts_dir)
        fs_dirs = [d for d in root.iterdir() if (d / "meta.json").exists()] if root.is_dir() else []
        if not fs_dirs:
            print(f"WARNING: {root} has no feature-set folders; reporting on all "
                  f"participants in the AM file instead.\n")
        else:
            analytic = {p.name[len("ppt_"):-len("_y_support.csv")]
                        for p in fs_dirs[0].glob("ppt_*_y_support.csv")}
            print(f"Restricting to the {len(analytic)} analytic participants "
                  f"(from {fs_dirs[0].name}).\n")

    used, unparsed, pids = [], [], set()
    for r in rows:
        pid = (r.get(pid_key) or "").strip()
        if analytic is not None and pid not in analytic:
            continue
        raw = r.get(col)
        if raw is None or raw.strip() == "":
            continue
        mins = parse_clock(raw)
        if mins is None:
            unparsed.append(raw)
        else:
            used.append(mins)
            pids.add(pid)

    print(f"Column: {col}")
    print(f"Reports with a start time: {len(used)} across {len(pids)} participants")
    if unparsed:
        common = Counter(unparsed).most_common(5)
        print(f"Unparseable values: {len(unparsed)} "
              f"(most common: {', '.join(repr(v) + ' x' + str(n) for v, n in common)})")
    if not used:
        raise SystemExit("\nNo parseable start times. Run --list-columns and send me "
                         "the example values, and I will extend the parser.")

    cm, R = circular_mean(used)
    print(f"\nCircular mean start time: {_fmt(cm)}   (resultant R = {R:.3f}; "
          f"R near 1 means tightly clustered, near 0 means spread around the clock)")

    # Re-anchor at noon so evening onsets are linear and an SD is meaningful
    anchored = [(m - 720) % 1440 for m in used]
    mean_a = statistics.mean(anchored)
    sd_a = statistics.stdev(anchored) if len(anchored) > 1 else float("nan")
    med_a = statistics.median(anchored)
    srt = sorted(anchored)
    q1, q3 = srt[len(srt) // 4], srt[(3 * len(srt)) // 4]
    print(f"Anchored at noon:         M = {_fmt(mean_a + 720)}  "
          f"SD = {sd_a / 60:.2f} h  Mdn = {_fmt(med_a + 720)}  "
          f"IQR = {_fmt(q1 + 720)} to {_fmt(q3 + 720)}")
    before_noon = sum(1 for m in used if m < 720)
    if before_noon:
        print(f"  NOTE: {before_noon} onset(s) fall before noon, so the anchored "
              f"summary is distorted. Trust the circular mean.")

    print("\nDistribution by hour:")
    hours = Counter(m // 60 for m in used)
    peak = max(hours.values())
    for h in sorted(hours, key=lambda x: (x - 12) % 24):
        bar = "#" * max(1, round(40 * hours[h] / peak))
        print(f"  {h:02d}:00  {hours[h]:>5}  {bar}")


if __name__ == "__main__":
    main()
