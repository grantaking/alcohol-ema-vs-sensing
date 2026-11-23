"""
Report how much of the AutoGluon time budget each fit used, and how many models
it trained, per feature set.

The question this answers: under a fixed --time-limit, does a wide feature set
get less effective search than a narrow one? If it does, an accuracy difference
between feature sets is confounded with the amount of search each could afford,
and the time limit should be raised until the comparison is fair.

Reads the result JSONs written by autogluon_holdout_group.py. Fits produced
before budget bookkeeping was added are reported as unknown rather than skipped.

Usage:
    python -m scripts.experiments.summarize_time_budget \
        --output-dir outputs/autogluon_holdout_group/<timestamp>
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

GENERATED = {"per_participant.csv", "per_fold.csv", "per_rep.csv", "summary.csv"}
# A fit that used this much of its budget did not choose to stop early.
BINDING_FRACTION = 0.95


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--presets", default=None,
                   help="Use only results produced with this AutoGluon preset. "
                        "A results directory accumulates across runs, so this is "
                        "how you select one run without moving or deleting files.")
    p.add_argument("--time-limit", type=int, default=None,
                   help="Use only results produced with this per-fold time limit.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    if not output_dir.is_dir():
        raise SystemExit(f"--output-dir {output_dir} is not a directory")

    # (features, presets, time_limit) -> list of per-fold records
    by_features: dict[tuple, list[dict]] = defaultdict(list)
    n_features: dict[tuple, int | None] = {}
    presets: set[str] = set()

    for path in sorted(output_dir.glob("*.json")):
        if path.name in GENERATED:
            continue
        with open(path) as f:
            try:
                res = json.load(f)
            except json.JSONDecodeError:
                continue
        if "folds" not in res or "features" not in res:
            continue
        if args.presets is not None and res.get("presets") != args.presets:
            continue
        if args.time_limit is not None and res.get("time_limit") != args.time_limit:
            continue
        # Key on the run configuration, not just the feature set: a results
        # directory accumulates across runs, and averaging a 300s good_quality
        # fold together with an 18000s best_quality fold is meaningless.
        fs = res["features"]
        key = (fs, res.get("presets"), res.get("time_limit"))
        if res.get("n_features") is not None:
            n_features[key] = res["n_features"]      # never let a None win
        else:
            n_features.setdefault(key, None)
        if res.get("presets"):
            presets.add(res["presets"])
        for fr in res["folds"]:
            by_features[key].append(fr)

    if not by_features:
        raise SystemExit(f"No AutoGluon group result JSONs found in {output_dir}")

    if len(by_features) > len({k[0] for k in by_features}):
        print("NOTE: this directory holds results from more than one run "
              "configuration. They are reported separately below; do not compare "
              "rows with different presets or budgets.\n")
    header = (f"{'feature set':<44} {'preset':>13} {'cols':>5} {'fits':>5} "
              f"{'models':>7} {'wall s':>9} {'budget s':>9} {'used':>6}")
    print(header)
    print("-" * len(header))

    rows = []
    for key in sorted(by_features, key=lambda k: (n_features.get(k) or 0, str(k))):
        fs, preset, _ = key
        folds = by_features[key]
        walls  = [f["fit_wall_sec"] for f in folds if f.get("fit_wall_sec") is not None]
        models = [f["n_models"] for f in folds if f.get("n_models") is not None]
        limits = [f["time_limit"] for f in folds if f.get("time_limit") is not None]

        wall  = sum(walls) / len(walls) if walls else None
        nmod  = sum(models) / len(models) if models else None
        limit = limits[0] if limits else None
        used  = (wall / limit) if (wall and limit) else None

        rows.append({"features": fs, "preset": preset, "cols": n_features.get(key),
                     "n_fits": len(folds), "models": nmod, "wall": wall,
                     "limit": limit, "used": used})
        print(f"{fs[:44]:<44} {str(preset or '?')[:13]:>13} "
              f"{str(n_features.get(key) or '?'):>5} {len(folds):>5} "
              f"{(f'{nmod:.0f}' if nmod is not None else '?'):>7} "
              f"{(f'{wall:.0f}' if wall is not None else '?'):>9} "
              f"{(str(limit) if limit is not None else '?'):>9} "
              f"{(f'{used:.0%}' if used is not None else '?'):>6}")

    print()
    scored = [r for r in rows if r["used"] is not None]
    if not scored:
        print("No budget information recorded. These results predate the "
              "bookkeeping; re-run a fold to measure it.")
        return

    binding = [r for r in scored if r["used"] >= BINDING_FRACTION]
    if binding:
        print(f"BUDGET IS BINDING for {len(binding)}/{len(scored)} feature set(s): "
              f"they used >= {BINDING_FRACTION:.0%} of the limit, so they stopped "
              f"because time ran out, not because the search converged.")
        for r in binding:
            print(f"  {r['features']}  ({r['used']:.0%})")
    else:
        print(f"Budget is not binding: every feature set finished inside its limit "
              f"(max {max(r['used'] for r in scored):.0%}). Raising --time-limit "
              f"would buy nothing; lowering it would save compute.")

    with_models = [r for r in scored if r["models"] is not None]
    if len(with_models) >= 2:
        lo = min(with_models, key=lambda r: r["models"])
        hi = max(with_models, key=lambda r: r["models"])
        if lo["models"] > 0 and hi["models"] / lo["models"] >= 1.5:
            print(f"\nUNEQUAL SEARCH: '{hi['features']}' trained {hi['models']:.0f} "
                  f"models, '{lo['features']}' only {lo['models']:.0f} at the same "
                  f"budget. A comparison between them is partly a comparison of "
                  f"how much search each could afford. Raise --time-limit until "
                  f"the model counts converge, or report the disparity.")
        else:
            print(f"\nSearch is comparable across feature sets "
                  f"({lo['models']:.0f} to {hi['models']:.0f} models).")


if __name__ == "__main__":
    main()
