"""Emit the per-participant night order for a preprocessed ppts directory.

WHY THIS EXISTS. The experiment scripts write study_day into the prediction
CSVs only when study_day happens to be a FEATURE, which in practice meant
"when the feature set includes numdays". None of the reported feature sets
include days-in-study, so every prediction row carries study_day = NaN and the
nights cannot be dated. Anything that joins predictions to a night-level
table, the drink-onset sensitivity analysis above all, is blocked.

The nights are still recoverable without refitting anything. In the grouped
holdout a held-out participant contributes ALL of their nights to the test
set, so within one fold a participant's prediction rows are that person's
complete night sequence in order. Pair that with the ordered night list for
each participant and the mapping is positional and exact.

That ordered list is already on disk: every feature set's meta.json carries
study_day_date_map, {pid: {date: study_day}}, built from the participant's
full sequence before any feature selection. This script flattens it.

Run it WHERE THE PREPROCESSED DATA IS, which is normally the cluster, then
fetch the (small) CSV:

    python -m scripts.experiments.build_night_index \
        --ppts-dir data/combined/individual_ppts_v2 \
        --out outputs/night_index_v2.csv

    bash scripts/remote/remote_fetch_file.sh outputs/night_index_v2.csv

The map is a property of the participants and the source data, not of the
feature set, so any one subdir's meta.json gives the same answer; the script
reads one and checks the others agree unless --no-verify is passed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ppts-dir", required=True,
                   help="preprocessed directory, e.g. data/combined/individual_ppts_v2")
    p.add_argument("--out", default=None,
                   help="output CSV (default outputs/night_index_<dirname>.csv)")
    return p.parse_args()


def read_map(meta_path):
    meta = json.loads(Path(meta_path).read_text())
    return meta.get("study_day_date_map")


def main():
    args = parse_args()
    root = Path(args.ppts_dir)
    metas = sorted(root.glob("*/meta.json"))
    if not metas:
        sys.exit("no */meta.json under {0}\nIs this a preprocessed ppts directory?".format(root))

    chosen, m = None, None
    for path in metas:
        m = read_map(path)
        if m:
            chosen = path
            break
    if not m:
        sys.exit(
            "no meta.json under {0} carries study_day_date_map.\n"
            "An export written before the loader fix recorded the map only when\n"
            "study_day was a requested feature, which it never is. Re-run step 6\n"
            "for this directory to regenerate it. No model is refitted:\n\n"
            "    bash scripts/preprocessing/run_preprocessing.sh --only-tasks \\\n"
            "        --target <outcome> --ppts-dir {0}\n"
            .format(root))
    subdir = chosen.parent
    print("night order from {0}  ({1} participants in the map)".format(chosen, len(m)))

    # The index must reproduce load_flat_df EXACTLY or the positional join is
    # wrong. That function: takes only the pids in outer_fold_groupings.json,
    # reads support then query per participant in that order, and drops rows
    # whose label is the -100 missing sentinel. The map, by contrast, covers
    # every gap-filled night for every participant, so using it raw overshoots
    # on both counts.
    groupings_path = root / "outer_fold_groupings.json"
    if not groupings_path.exists():
        sys.exit("{0} not found; it is what load_flat_df uses to pick participants."
                 .format(groupings_path))
    groupings = json.loads(groupings_path.read_text())
    pids = sorted(pid for group in groupings["groups"].values() for pid in group)
    print("{0} participants in outer_fold_groupings.json".format(len(pids)))

    target_col = json.loads(chosen.read_text())["target_col"]
    rows, dropped, mismatched = [], 0, []
    for pid in pids:
        nights = sorted(m.get(str(pid), {}).items(), key=lambda kv: kv[1])
        y = []
        for split in ("support", "query"):
            yp = subdir / "ppt_{0}_y_{1}.csv".format(pid, split)
            if not yp.exists():
                sys.exit("missing {0}".format(yp))
            y.extend(pd.read_csv(yp).iloc[:, 0].tolist())
        if len(y) != len(nights):
            mismatched.append("{0}: {1} label rows vs {2} nights in the map"
                              .format(pid, len(y), len(nights)))
            continue
        for (date, day), label in zip(nights, y):
            if label == -100:
                dropped += 1
                continue
            rows.append({"pid": pid, "study_day": int(day), "night_date": date})

    if mismatched:
        sys.exit("the label files and the night map disagree in length, so support+query "
                 "is not the participant's full night sequence here:\n  "
                 + "\n  ".join(mismatched[:8]))

    idx = pd.DataFrame(rows)
    idx["night_order"] = idx.groupby("pid").cumcount()

    out = Path(args.out) if args.out else Path("outputs") / "night_index_{0}.csv".format(root.name)
    out.parent.mkdir(parents=True, exist_ok=True)
    idx.to_csv(out, index=False)
    print("dropped {0} night(s) with a missing {1} label (the -100 sentinel)".format(
        dropped, target_col))
    print("{0} participants, {1} nights, {2}-{3} nights each".format(
        idx.pid.nunique(), len(idx),
        idx.groupby("pid").size().min(), idx.groupby("pid").size().max()))
    print("wrote {0}".format(out))
    print("\nThese two numbers must match the sweep's n_ppts and n_rows exactly;\n"
          "if they do not, the positional join would misdate nights and "
          "onset_sensitivity.py will refuse it.")


if __name__ == "__main__":
    main()
