#!/bin/bash
# TO MANUALLY CHECK
#   - ALL_METHODS matches custom_holdout_time.py VALID_METHODS (no 'joint')
#   - SBATCH time/mem (from remote.hpc.conf) is sufficient for one HPO + final fit
#   - --n-cpus / --ray-tmpdir are forwarded so Ray uses the allocation and a short
#     socket path (AF_UNIX limit)
#
# Submit SLURM jobs for the within-person temporal holdout experiment.
# One job per (feature_set × method × model_type). Unlike group_cv there are NO
# outer groups (a single early/late split), so there is no --parallel mode.
#
# Usage:
#   bash scripts/remote/remote_run_custom_holdout_time_all.sh --individual-ppts-dir data/combined/individual_ppts
#   bash scripts/remote/remote_run_custom_holdout_time_all.sh --individual-ppts-dir ... --features all --method maml --model-type gru
#   bash scripts/remote/remote_run_custom_holdout_time_all.sh --individual-ppts-dir ... --cpu
set -euo pipefail

INDIVIDUAL_PPTS_DIR=""
OUTPUT_SUBDIR="custom_holdout_time"
FEATURE_FILTER=""
METHOD_FILTER=""
MODEL_TYPE_FILTER=""
FORCE_CPU=false
RUN_CLEAN=false

while [[ "${1:-}" == --* ]]; do
    case "${1}" in
        --individual-ppts-dir) INDIVIDUAL_PPTS_DIR="${2:?--individual-ppts-dir requires a value}"; shift 2 ;;
        --features)            FEATURE_FILTER="${2:?--features requires a value}";    shift 2 ;;
        --method)              METHOD_FILTER="${2:?--method requires a value}";        shift 2 ;;
        --model-type)          MODEL_TYPE_FILTER="${2:?--model-type requires a value}"; shift 2 ;;
        --cpu)                 FORCE_CPU=true;  shift ;;
        --remote-clean)        RUN_CLEAN=true;  shift ;;
        *) echo "Unknown flag: ${1}"; exit 1 ;;
    esac
done

: "${INDIVIDUAL_PPTS_DIR:?--individual-ppts-dir is required}"

# Note: per-job tracking (append to outputs/job_tracking/remote_jobs.txt) is done
# inside remote_run.sh, so this script does not manage the jobs file directly.

# Feature sets to submit = the saved subfolders (each has a meta.json), so this
# auto-tracks whatever save_individual_tasks.py produced (no hardcoded list).
ALL_FEATURES=()
for _d in "${INDIVIDUAL_PPTS_DIR}"/*/; do
    [[ -f "${_d}meta.json" ]] && ALL_FEATURES+=("$(basename "${_d}")")
done
if [[ ${#ALL_FEATURES[@]} -eq 0 ]]; then
    echo "ERROR: no feature-set folders (with meta.json) found in ${INDIVIDUAL_PPTS_DIR}"
    exit 1
fi
# Must match custom_holdout_time.py VALID_METHODS (joint dropped == pretrained_0step here).
ALL_METHODS=(maml pretrained_0step pretrained_1step adam_scratch)
ALL_MODEL_TYPES=(gru mlp)

source config/remote.general.conf
source config/remote.hpc.conf
: "${SERVER:?SERVER not set in remote.general.conf}"
: "${USER:?USER not set in remote.general.conf}"
: "${SLURM_NCPUS:?SLURM_NCPUS not set in remote.hpc.conf}"
: "${RAY_TMPDIR:?RAY_TMPDIR not set in remote.general.conf}"

CPU_FLAG=""
[[ "${FORCE_CPU}" == "true" ]] && CPU_FLAG="--cpu"

if [[ "${RUN_CLEAN}" == "true" ]]; then
    bash scripts/remote/remote_clean.sh
fi

declare -a JOB_IDS=()

for features in "${ALL_FEATURES[@]}"; do
    [[ -n "${FEATURE_FILTER}" && "${features}" != "${FEATURE_FILTER}" ]] && continue
    for method in "${ALL_METHODS[@]}"; do
        [[ -n "${METHOD_FILTER}" && "${method}" != "${METHOD_FILTER}" ]] && continue
        for model_type in "${ALL_MODEL_TYPES[@]}"; do
            [[ -n "${MODEL_TYPE_FILTER}" && "${model_type}" != "${MODEL_TYPE_FILTER}" ]] && continue

            echo "==> Submitting: ${features} / ${method} / ${model_type}"
            output=$(echo "n" | bash scripts/remote/remote_run.sh \
                ${CPU_FLAG} -o "${OUTPUT_SUBDIR}" \
                scripts.experiments.custom_holdout_time \
                --features "${features}" \
                --method "${method}" \
                --model-type "${model_type}" \
                --individual-ppts-dir "${INDIVIDUAL_PPTS_DIR}" \
                --n-cpus "${SLURM_NCPUS}" \
                --ray-tmpdir "${RAY_TMPDIR}")
            echo "${output}"

            job_id=$(echo "${output}" | grep "Job submitted" | grep -oE '[0-9]+$')
            if [[ -z "${job_id}" ]]; then
                echo "    WARNING: could not parse job ID for ${features}/${method}/${model_type}"
            else
                JOB_IDS+=("${job_id}")
            fi
        done
    done
done

echo ""
echo "==> ${#JOB_IDS[@]} jobs submitted."

read -r -p "==> Monitor these jobs now? [y/N] " _reply
if [[ "${_reply}" =~ ^[yY]$ ]]; then
    bash scripts/remote/remote_monitor.sh "${JOB_IDS[@]}"
fi
