# TO MANUALLY CHECK
#   - estimation_mode == "parallel" correctly identifies partial JSONs from group_cv_experiment.py
#   - group_assignments consistency check fires if partials disagree on split
#   - total_elapsed_sec is summed across groups (wall-clock sum, not parallel wall time)

"""
Merge per-group partial group CV JSONs into one result file per (features, method, model_type).
Run locally after fetching results from the remote.

Partial JSONs are identified by estimation_mode == "parallel" (written by group_cv_experiment.py
when --test-group is used). A warning is printed if not all groups are present yet.
Already-aggregated files are skipped.

Usage:
    python -m scripts.experiments.aggregate_group_cv --output-dir outputs/group_cv/
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)

    # Group partial JSONs by (ppts_tag, features, method, model_type); skip serial/aggregated files
    groups: dict[tuple[str, str, str, str], list[dict]] = defaultdict(list)
    for path in sorted(output_dir.glob("*.json")):
        with open(path) as f:
            file_data = json.load(f)
        if file_data.get("estimation_mode") != "parallel":
            continue
        model_type = file_data["model_type"]
        ppts_tag   = file_data["ppts_tag"]
        groups[(ppts_tag, file_data["features"], file_data["method"], model_type)].append(file_data)

    if not groups:
        print("No partial JSONs found.")
        return

    agg_dir = output_dir / "aggregated"
    agg_dir.mkdir(exist_ok=True)

    for (ppts_tag, features, method, model_type), entries in sorted(groups.items()):
        out_file = agg_dir / f"{ppts_tag}_{features.replace('+', '_')}_{method}_{model_type}.json"
        if out_file.exists():
            print(f"Skipping {out_file.name} (already exists)")
            continue

        # Consistency checks across partials
        n_groups_vals       = {e["n_groups"] for e in entries}
        train_configs       = {json.dumps(e["train_config"], sort_keys=True) for e in entries if "train_config" in e}
        group_assignments   = {json.dumps(e["group_assignments"], sort_keys=True) for e in entries if "group_assignments" in e}
        # Resolved value AFTER any --hpo-n-trials override, so it can differ from
        # train_config["hpo_n_trials"]. Carried through so the aggregated file
        # records what actually ran, not just what the config file said.
        hpo_n_trials_vals   = {e["hpo_n_trials"] for e in entries if "hpo_n_trials" in e}
        assert len(n_groups_vals) == 1, f"Inconsistent n_groups across partials: {n_groups_vals}"
        assert len(train_configs) <= 1, f"Inconsistent train_config across partials"
        assert len(group_assignments) <= 1, f"Inconsistent group_assignments across partials"
        assert len(hpo_n_trials_vals) <= 1, f"Inconsistent hpo_n_trials across partials: {hpo_n_trials_vals}"

        n_groups = n_groups_vals.pop()
        present  = {e["test_group"] for e in entries}
        missing  = set(range(n_groups)) - present
        if missing:
            print(f"WARNING: {features}/{method}/{model_type} — missing groups {sorted(missing)}, skipping.")
            continue

        per_participant: dict[str, dict] = {}
        hpo_cfgs: dict[str, dict] = {}
        timing: dict[str, float] = {}
        total_elapsed = 0.0

        for entry in sorted(entries, key=lambda e: e["test_group"]):
            per_participant.update(entry["per_participant"])
            hpo_cfgs.update(entry["hpo_cfgs"])
            for k, v in entry["timing"].items():
                if k != "total_elapsed_sec":
                    timing[k] = v
            total_elapsed += entry["timing"]["total_elapsed_sec"]

        mean_acc       = sum(v["accuracy"] for v in per_participant.values()) / len(per_participant)
        f1_vals        = [v["f1"]       for v in per_participant.values() if "f1"       in v]
        auc_vals       = [v["auc"]      for v in per_participant.values() if "auc"      in v and not math.isnan(v["auc"])]
        converged_vals = [v["converged"] for v in per_participant.values() if "converged" in v]
        mean_f1        = sum(f1_vals)        / len(f1_vals)        if f1_vals        else None
        mean_auc       = sum(auc_vals)       / len(auc_vals)       if auc_vals       else None
        pct_converged  = sum(converged_vals) / len(converged_vals) if converged_vals else None

        result = {
            "features":          features,
            "method":            method,
            "model_type":        model_type,
            "estimation_mode":   "parallel",
            "train_config":      json.loads(train_configs.pop()) if train_configs else None,
            "hpo_n_trials":      hpo_n_trials_vals.pop() if hpo_n_trials_vals else None,
            "n_groups":          n_groups,
            "group_assignments": json.loads(group_assignments.pop()) if group_assignments else None,
            "hpo_cfgs":          hpo_cfgs,
            "timing":            {**timing, "total_elapsed_sec": round(total_elapsed, 3)},
            "n_participants":    len(per_participant),
            "per_participant":   per_participant,
            "mean_metrics":      {"accuracy": mean_acc, "f1": mean_f1, "auc": mean_auc},
            "pct_converged":     pct_converged,
        }

        with open(out_file, "w") as f:
            json.dump(result, f, indent=2)

        f1_str  = f"  mean_f1={mean_f1:.4f}"  if mean_f1  is not None else ""
        auc_str = f"  mean_auc={mean_auc:.4f}" if mean_auc is not None else ""
        print(f"aggregated/{out_file.name}: {len(per_participant)} participants, mean_acc={mean_acc:.4f}{f1_str}{auc_str} [{ppts_tag}]")


if __name__ == "__main__":
    main()
