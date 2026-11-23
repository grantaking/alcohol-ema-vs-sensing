#!/bin/bash
# Render the group CV results report to outputs/reports/.
# Must be run from the repo root with the alcoholmaml conda env active.
#
# Usage:
#   bash scripts/experiments/run_group_cv_results_report.sh \
#       --aggregated-dir outputs/group_cv/aggregated \
#       --individual-ppts-dir data/combined/individual_ppts/baseline \
#       --autogluon-group-dir outputs/autogluon_holdout_group/<timestamp>   # optional
set -euo pipefail

AUTOGLUON_GROUP_DIR=""

while [[ "${1:-}" == --* ]]; do
    case "${1}" in
        --aggregated-dir)       AGGREGATED_DIR="${2:?}";       shift 2 ;;
        --individual-ppts-dir)  INDIVIDUAL_PPTS_DIR="${2:?}";  shift 2 ;;
        --autogluon-group-dir)  AUTOGLUON_GROUP_DIR="${2:?}";  shift 2 ;;
        *) echo "Unknown flag: ${1}"; exit 1 ;;
    esac
done

: "${AGGREGATED_DIR:?--aggregated-dir is required}"
: "${INDIVIDUAL_PPTS_DIR:?--individual-ppts-dir is required}"

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
REPORTS_DIR="$(pwd)/outputs/reports/fitted/${TIMESTAMP}"
mkdir -p "${REPORTS_DIR}"

SRC="$(pwd)/scripts/experiments/group_cv_results_report.qmd"
TMP="${REPORTS_DIR}/group_cv_results_report.qmd"
[[ -f "${SRC}" ]] || { echo "ERROR: ${SRC} not found"; exit 1; }
sed 's|normalizePath("\.\./\.\.")|normalizePath("../../../..")|g' "${SRC}" > "${TMP}"

quarto render "${TMP}" \
    --output-dir "${REPORTS_DIR}" \
    -P "aggregated_dir:${AGGREGATED_DIR}" \
    -P "individual_ppts_dir:${INDIVIDUAL_PPTS_DIR}" \
    -P "autogluon_group_dir:${AUTOGLUON_GROUP_DIR}"

rm -f "${TMP}"

echo ""
echo "==> Done. Reports saved to ${REPORTS_DIR}/"
