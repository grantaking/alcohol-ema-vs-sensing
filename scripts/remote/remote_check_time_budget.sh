#!/bin/bash
# Is the AutoGluon time budget binding, and does it bind unequally?
#
# Submits one fold for the NARROWEST and one for the WIDEST feature set at the
# same preset and time limit. Comparing them answers the question that matters
# before a full sweep: under a fixed --time-limit, a wide feature set fits
# fewer models than a narrow one, so any accuracy difference between them is
# partly a difference in how much search each condition could afford.
#
# After both jobs finish, fetch the results and run:
#   python -m scripts.experiments.summarize_time_budget \
#       --output-dir outputs/autogluon_holdout_group/<timestamp>
#
# Usage:
#   bash scripts/remote/remote_check_time_budget.sh
#   bash scripts/remote/remote_check_time_budget.sh --time-limit 3600
#
#   --time-limit  seconds per fold (default: 18000, the original 5-hour setting)
#   --presets     AutoGluon preset (default: best_quality, the original setting)
#   --narrow      narrowest feature set  (default: baseline_dow)
#   --wide        widest feature set     (default: all)
#   --rep         repetition to probe    (default: 0)
#   --fold        fold to probe          (default: 0)
#   --output-subdir  where results go (default: autogluon_holdout_group).
#                 Result files are named by feature set, rep and fold only, NOT
#                 by preset or budget, so two probes with different settings
#                 collide: same JSON, same leaderboard, same AutoGluon model
#                 directory. Give a concurrent probe its own subdirectory.
set -euo pipefail

TIME_LIMIT=18000
PRESETS="best_quality"
NARROW="baseline_dow"
WIDE="all"
REP=0
FOLD=0
OUTPUT_SUBDIR="autogluon_holdout_group"

while [[ "${1:-}" == --* ]]; do
    case "${1}" in
        --time-limit) TIME_LIMIT="${2:?--time-limit requires a value}"; shift 2 ;;
        --presets)    PRESETS="${2:?--presets requires a value}";       shift 2 ;;
        --narrow)     NARROW="${2:?--narrow requires a value}";         shift 2 ;;
        --wide)       WIDE="${2:?--wide requires a value}";             shift 2 ;;
        --rep)        REP="${2:?--rep requires a value}";               shift 2 ;;
        --fold)       FOLD="${2:?--fold requires a value}";             shift 2 ;;
        --output-subdir) OUTPUT_SUBDIR="${2:?--output-subdir requires a value}"; shift 2 ;;
        *) echo "Unknown flag: ${1}" >&2; exit 1 ;;
    esac
done

PPTS_DIR="data/combined/individual_ppts"
JOBS_FILE="outputs/job_tracking/remote_jobs.txt"
mkdir -p "$(dirname "${JOBS_FILE}")"

# Both names must exist on the cluster, or the jobs fail after queueing
available=$(bash scripts/remote/remote_feature_sets.sh "${PPTS_DIR}")
for fs in "${NARROW}" "${WIDE}"; do
    if ! echo "${available}" | grep -qx -- "${fs}"; then
        echo "ERROR: feature set '${fs}' not found in ${PPTS_DIR} on the cluster."
        echo "Available:"
        echo "${available}" | sed 's/^/  /'
        exit 1
    fi
done

# time_limit x 2 buffer, rounded up to the hour. best_quality can overshoot its
# budget, so the buffer is not cosmetic.
slurm_hours=$(( TIME_LIMIT * 2 / 3600 + 1 ))
slurm_time="${slurm_hours}:00:00"

echo "==> Time-budget probe: ${PRESETS}, ${TIME_LIMIT}s/fold, rep ${REP} fold ${FOLD}"
echo "    results -> outputs/${OUTPUT_SUBDIR}"
echo "    narrow: ${NARROW}"
echo "    wide:   ${WIDE}"
echo "    walltime per job: ${slurm_time}"
echo ""

for features in "${NARROW}" "${WIDE}"; do
    echo "==> Submitting: ${features}"
    output=$(echo "n" | bash scripts/remote/remote_run.sh \
        --cpu --slurm-time "${slurm_time}" -o "${OUTPUT_SUBDIR}" \
        scripts.experiments.autogluon_holdout_group \
        --features "${features}" \
        --individual-ppts-dir "${PPTS_DIR}" \
        --presets "${PRESETS}" \
        --time-limit "${TIME_LIMIT}" \
        --rep "${REP}" \
        --fold "${FOLD}")
    echo "${output}"

    job_id=$(echo "${output}" | grep -oE 'ID: [0-9]+' | grep -oE '[0-9]+$' | tail -1)
    [[ -n "${job_id}" ]] && \
        echo "${job_id} time_budget_probe ${features} rep${REP} fold${FOLD}" >> "${JOBS_FILE}"
done

echo ""
echo "==> Submitted. Track with: bash scripts/remote/remote_monitor.sh --interval 600"
echo "    Then: bash scripts/remote/remote_fetch.sh -o ${OUTPUT_SUBDIR}"
echo "          python -m scripts.experiments.summarize_time_budget \\"
echo "              --output-dir outputs/${OUTPUT_SUBDIR}/<timestamp>"
