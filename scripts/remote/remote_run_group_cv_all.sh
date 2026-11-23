#!/bin/bash
# TO MANUALLY CHECK
#   - FEATURES and METHODS lists match what group_cv_experiment.py accepts
#   - output subdir (-o) is sensible
#   - SLURM time/memory is sufficient for 5-group HPO (each group ~6h on CPU)
#
# Submit SLURM jobs for the group CV experiment.
# Default: one job per (features × method × model_type) — serial over groups, GPU.
# --parallel: one job per (features × method × model_type × group) — passes --test-group;
#             run aggregate_group_cv.py afterward.
# --cpu: submit CPU-only jobs (no GPU directives).
#
# Usage:
#   bash scripts/remote/remote_run_group_cv_all.sh --individual-ppts-dir data/combined/individual_ppts
#   bash scripts/remote/remote_run_group_cv_all.sh --individual-ppts-dir ... --features baseline+demographics+ema
#   bash scripts/remote/remote_run_group_cv_all.sh --individual-ppts-dir ... --method joint --model-type mlp
#   bash scripts/remote/remote_run_group_cv_all.sh --individual-ppts-dir ... --cpu --parallel --remote-clean
set -euo pipefail

INDIVIDUAL_PPTS_DIR=""
OUTPUT_SUBDIR="group_cv"
FEATURE_FILTER=""
METHOD_FILTER=""
MODEL_TYPE_FILTER=""

# Person-mean centering variants (feature sets ending in "+centering") are
# excluded by default: the centering comparison has been run and showed no
# effect, so they are no longer part of the analysis. --include-centering runs
# them, and naming one explicitly with --features always runs it.
CENTERING_SUFFIX="+centering"
INCLUDE_CENTERING=false
FORCE_CPU=false
PARALLEL=false
RUN_CLEAN=false

while [[ "${1:-}" == --* ]]; do
    case "${1}" in
        --individual-ppts-dir)
            INDIVIDUAL_PPTS_DIR="${2:?--individual-ppts-dir requires a value}"
            shift 2 ;;
        --features)
            FEATURE_FILTER="${2:?--features requires a value}"
            shift 2 ;;
        --method)
            METHOD_FILTER="${2:?--method requires a value}"
            shift 2 ;;
        --model-type)
            MODEL_TYPE_FILTER="${2:?--model-type requires a value}"
            shift 2 ;;
        --include-centering) INCLUDE_CENTERING=true; shift ;;
        --cpu)          FORCE_CPU=true;  shift ;;
        --parallel)     PARALLEL=true;   shift ;;
        --remote-clean) RUN_CLEAN=true;  shift ;;
        *) echo "Unknown flag: ${1}"; exit 1 ;;
    esac
done

: "${INDIVIDUAL_PPTS_DIR:?--individual-ppts-dir is required}"

if [[ "${PARALLEL}" == "true" && "${FORCE_CPU}" == "false" ]]; then
    echo "ERROR: --parallel requires --cpu. GPU + parallel is not allowed."
    exit 1
fi

JOBS_FILE="outputs/job_tracking/remote_jobs.txt"
mkdir -p "$(dirname "${JOBS_FILE}")"

# Feature sets to submit = the saved subfolders (each has a meta.json), so this
# auto-tracks whatever save_individual_tasks.py produced (no hardcoded list).
ALL_FEATURES=()
while IFS= read -r _fs; do
    [[ -n "${_fs}" ]] && ALL_FEATURES+=("${_fs}")
done < <(bash scripts/remote/remote_feature_sets.sh "${INDIVIDUAL_PPTS_DIR}")
if [[ ${#ALL_FEATURES[@]} -eq 0 ]]; then
    echo "ERROR: no feature-set folders (with meta.json) found in ${INDIVIDUAL_PPTS_DIR} on the cluster."
    echo "       Run scripts/remote/remote_preprocess.sh first (or remote_push_data.sh"
    echo "       if you preprocessed locally)."
    exit 1
fi
if [[ -n "${FEATURE_FILTER}" ]]; then
    _found=false
    for _fs in "${ALL_FEATURES[@]}"; do
        [[ "${_fs}" == "${FEATURE_FILTER}" ]] && _found=true
    done
    if [[ "${_found}" == "false" ]]; then
        echo "ERROR: --features '${FEATURE_FILTER}' not found in ${INDIVIDUAL_PPTS_DIR} on the cluster."
        echo "       Available: ${ALL_FEATURES[*]}"
        exit 1
    fi
fi
# Drop centering variants unless asked for
_kept=()
_n_skipped=0
for _fs in "${ALL_FEATURES[@]}"; do
    if [[ -z "${FEATURE_FILTER}" && "${INCLUDE_CENTERING}" == "false" \
          && "${_fs}" == *"${CENTERING_SUFFIX}" ]]; then
        _n_skipped=$(( _n_skipped + 1 ))
        continue
    fi
    _kept+=("${_fs}")
done
if (( _n_skipped > 0 )); then
    echo "==> Excluding ${_n_skipped} person-mean centering variant(s); ${#_kept[@]} feature set(s) to run."
    echo "    Use --include-centering to run them."
fi
ALL_FEATURES=("${_kept[@]}")

ALL_METHODS=(maml joint pretrained_0step pretrained_1step adam_scratch)
ALL_MODEL_TYPES=(gru mlp)

source config/remote.general.conf

# Commands sent over a heredoc fail (exit 254, no output) through a reused
# multiplexed SSH session on clusters whose MFA runs a session wrapper, so
# force a fresh connection for these. Argument-form calls (remote_monitor.sh,
# remote_push_data.sh) are multiplex-safe and deliberately left alone.
SSH_NOMUX="-o ControlMaster=no -o ControlPath=none"
source config/remote.hpc.conf
: "${SERVER:?SERVER not set in remote.general.conf}"
: "${USER:?USER not set in remote.general.conf}"
: "${REMOTE_DIR:?REMOTE_DIR not set in remote.general.conf}"
: "${CONDA_BASE:?CONDA_BASE not set in remote.general.conf}"
: "${CONDA_ENV:?CONDA_ENV not set in remote.general.conf}"
: "${GIT_REPO:?GIT_REPO not set in remote.general.conf}"
: "${SLURM_TIME:?SLURM_TIME not set in remote.hpc.conf}"
: "${SLURM_NCPUS:?SLURM_NCPUS not set in remote.hpc.conf}"
: "${SLURM_MEM:?SLURM_MEM not set in remote.hpc.conf}"
: "${SLURM_GPUS:?SLURM_GPUS not set in remote.hpc.conf}"
: "${RAY_TMPDIR:?RAY_TMPDIR not set in remote.general.conf}"

if [[ "${FORCE_CPU}" == "true" ]]; then
    CPU_FLAG="--cpu"
    SLURM_GPUS=0
else
    CPU_FLAG=""
fi

REPO_NAME=$(basename "${GIT_REPO}" .git)
REMOTE_REPO_DIR="${REMOTE_DIR}/${REPO_NAME}"
REMOTE_OUTPUT_DIR="${REMOTE_DIR}/outputs/${OUTPUT_SUBDIR}"
REMOTE_LOG_DIR="${REMOTE_DIR}/logs"
REMOTE_JOBS_DIR="${REMOTE_DIR}/jobs"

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

            if [[ "${PARALLEL}" == "true" ]]; then
                echo "==> Submitting: ${features}/${method}/${model_type} (all groups)"
                batch_output=$(ssh ${SSH_NOMUX} "${USER}@${SERVER}" bash 2>/dev/null <<- ENDSSH
					bash ${REMOTE_REPO_DIR}/scripts/remote/remote_submit_in_hpc_parallel_group_cv.sh \
					    --features '${features}' \
					    --method '${method}' \
					    --model-type '${model_type}' \
					    --individual-ppts-dir '${INDIVIDUAL_PPTS_DIR}' \
					    --output-dir '${REMOTE_OUTPUT_DIR}' \
					    --slurm-time '${SLURM_TIME}' \
					    --slurm-ncpus '${SLURM_NCPUS}' \
					    --slurm-mem '${SLURM_MEM}' \
					    --slurm-gpus '${SLURM_GPUS}' \
					    --slurm-partition '${SLURM_PARTITION:-}' \
					    --slurm-qos '${SLURM_QOS:-}' \
					    --slurm-account '${SLURM_ACCOUNT:-}' \
					    --repo-dir '${REMOTE_REPO_DIR}' \
					    --conda-base '${CONDA_BASE}' \
					    --conda-env '${CONDA_ENV}' \
					    --log-dir '${REMOTE_LOG_DIR}' \
					    --jobs-dir '${REMOTE_JOBS_DIR}' \
					    --repo-name '${REPO_NAME}' \
					    --ray-tmpdir '${RAY_TMPDIR}'
				ENDSSH
)
                echo "${batch_output}" >> "${JOBS_FILE}"
                n_submitted=$(echo "${batch_output}" | wc -l | tr -d ' ')
                echo "  ${n_submitted} jobs submitted for ${features}/${method}/${model_type}"
                while IFS= read -r line; do
                    job_id="${line%% *}"
                    [[ -n "${job_id}" ]] && JOB_IDS+=("${job_id}")
                done <<< "${batch_output}"
            else
                echo "==> Submitting: ${features} / ${method} / ${model_type}"
                output=$(echo "n" | bash scripts/remote/remote_run.sh \
                    ${CPU_FLAG} -o "${OUTPUT_SUBDIR}" \
                    scripts.experiments.group_cv_experiment \
                    --features "${features}" \
                    --method "${method}" \
                    --model-type "${model_type}" \
                    --individual-ppts-dir "${INDIVIDUAL_PPTS_DIR}")
                echo "${output}"

                job_id=$(echo "${output}" | grep "Job submitted" | grep -oE '[0-9]+$')
                if [[ -z "${job_id}" ]]; then
                    echo "    WARNING: could not parse job ID for ${features}/${method}/${model_type}"
                else
                    JOB_IDS+=("${job_id}")
                fi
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
