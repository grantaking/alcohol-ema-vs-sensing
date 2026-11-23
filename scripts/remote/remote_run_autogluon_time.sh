#!/bin/bash
# Submit autogluon_holdout_time experiments to Longleaf (CPU only).
# One SLURM job per (feature_set × ppts_dir) combination.
#
# Usage:
#   bash scripts/remote/remote_run_autogluon_time.sh \
#       --ppts-dirs "data/combined/individual_ppts data/combined/individual_ppts_prevpm" \
#       --time-limit 300 \
#       --presets good_quality
#
#   --ppts-dirs   space-separated list of individual_ppts dirs (default: individual_ppts only)
#   --output-subdir  remote outputs/<subdir> to write results into
#                 (default: autogluon_holdout_time). Result filenames carry the
#                 feature set but NOT the outcome, so two outcomes written to the
#                 same subdir overwrite each other. Give each outcome its own
#                 subdir and pass the same name to remote_fetch.sh -o.
#   --features    single feature set to run (default: all feature sets)
#   --time-limit  AutoGluon time limit in seconds (default: 300)
#   --presets     AutoGluon preset (default: good_quality)
#   --include-centering  also run the "+centering" feature sets (default: excluded)
set -euo pipefail

PPTS_DIRS="data/combined/individual_ppts"
OUTPUT_SUBDIR="autogluon_holdout_time"
FEATURE_FILTER=""
TIME_LIMIT=300
PRESETS="good_quality"

# Person-mean centering variants (feature sets ending in "+centering") are
# excluded by default: the centering comparison has been run and showed no
# effect, so they are no longer part of the analysis. --include-centering runs
# them, and naming one explicitly with --features always runs it.
CENTERING_SUFFIX="+centering"
INCLUDE_CENTERING=false

while [[ "${1:-}" == --* ]]; do
    case "${1}" in
        --ppts-dirs)  PPTS_DIRS="${2:?--ppts-dirs requires a value}";    shift 2 ;;
        --output-subdir) OUTPUT_SUBDIR="${2:?--output-subdir requires a value}"; shift 2 ;;
        --features)   FEATURE_FILTER="${2:?--features requires a value}"; shift 2 ;;
        --time-limit) TIME_LIMIT="${2:?--time-limit requires a value}";  shift 2 ;;
        --presets)    PRESETS="${2:?--presets requires a value}";         shift 2 ;;
        --include-centering) INCLUDE_CENTERING=true;                      shift ;;
        *) echo "Unknown flag: ${1}"; exit 1 ;;
    esac
done

JOBS_FILE="outputs/job_tracking/remote_jobs.txt"
mkdir -p "$(dirname "${JOBS_FILE}")"

for ppts_dir in ${PPTS_DIRS}; do
    # Feature sets = the saved subfolders in this ppts_dir (each has a meta.json),
    # listed on the cluster, so this auto-tracks whatever
    # save_individual_tasks.py produced wherever preprocessing ran.
    features_list=()
    while IFS= read -r _fs; do
        [[ -n "${_fs}" ]] && features_list+=("${_fs}")
    done < <(bash scripts/remote/remote_feature_sets.sh "${ppts_dir}")
    if [[ ${#features_list[@]} -eq 0 ]]; then
        echo "ERROR: no feature-set folders (with meta.json) found in ${ppts_dir} on the cluster."
        echo "       Run scripts/remote/remote_preprocess.sh first (or remote_push_data.sh"
        echo "       if you preprocessed locally)."
        exit 1
    fi
    if [[ -n "${FEATURE_FILTER}" ]]; then
        _found=false
        for _fs in "${features_list[@]}"; do
            [[ "${_fs}" == "${FEATURE_FILTER}" ]] && _found=true
        done
        if [[ "${_found}" == "false" ]]; then
            echo "ERROR: --features '${FEATURE_FILTER}' not found in ${ppts_dir} on the cluster."
            echo "       Available: ${features_list[*]}"
            exit 1
        fi
    fi
    # Drop centering variants unless asked for
    run_list=()
    n_skipped=0
    for features in "${features_list[@]}"; do
        if [[ -z "${FEATURE_FILTER}" && "${INCLUDE_CENTERING}" == "false" \
              && "${features}" == *"${CENTERING_SUFFIX}" ]]; then
            n_skipped=$(( n_skipped + 1 ))
            continue
        fi
        run_list+=("${features}")
    done
    if (( n_skipped > 0 )); then
        echo "==> Excluding ${n_skipped} person-mean centering variant(s); ${#run_list[@]} feature set(s) to run."
        echo "    Use --include-centering to run them."
    fi

    for features in "${run_list[@]}"; do
        [[ -n "${FEATURE_FILTER}" && "${features}" != "${FEATURE_FILTER}" ]] && continue

        output_subdir="${OUTPUT_SUBDIR}"
        echo "==> Submitting: ${ppts_dir} / ${features}"
        # time_limit × 2× buffer, rounded up to nearest hour
        slurm_hours=$(( TIME_LIMIT * 2 / 3600 + 1 ))
        slurm_time="${slurm_hours}:00:00"

        output=$(echo "n" | bash scripts/remote/remote_run.sh \
            --cpu --slurm-time "${slurm_time}" -o "${output_subdir}" \
            scripts.experiments.autogluon_holdout_time \
            --features "${features}" \
            --individual-ppts-dir "${ppts_dir}" \
            --presets "${PRESETS}" \
            --time-limit "${TIME_LIMIT}")
        echo "${output}"

        job_id=$(echo "${output}" | grep -oE 'ID: [0-9]+' | grep -oE '[0-9]+$' | tail -1)
        [[ -n "${job_id}" ]] && echo "${job_id} ${output_subdir} ${features} ${ppts_dir}" >> "${JOBS_FILE}"
    done
done

echo ""
echo "==> Done. Run bash scripts/remote/remote_monitor.sh to track progress."
