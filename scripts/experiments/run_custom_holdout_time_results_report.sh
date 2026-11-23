#!/bin/bash
# Render the within-person temporal holdout results report to outputs/reports/.
# Must be run from the repo root with the alcoholmaml conda env active.
#
# Usage:
#   bash scripts/experiments/run_custom_holdout_time_results_report.sh \
#       --results-dir outputs/custom_holdout_time/<timestamp> \
#       --autogluon-time-dir outputs/autogluon_holdout_time/<timestamp>   # optional
set -euo pipefail

AUTOGLUON_TIME_DIR=""

while [[ "${1:-}" == --* ]]; do
    case "${1}" in
        --results-dir)        RESULTS_DIR="${2:?}";        shift 2 ;;
        --autogluon-time-dir) AUTOGLUON_TIME_DIR="${2:?}"; shift 2 ;;
        *) echo "Unknown flag: ${1}"; exit 1 ;;
    esac
done

: "${RESULTS_DIR:?--results-dir is required}"

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
REPORTS_DIR="$(pwd)/outputs/reports/fitted/${TIMESTAMP}"
mkdir -p "${REPORTS_DIR}"

SRC="$(pwd)/scripts/experiments/custom_holdout_time_results_report.qmd"
TMP="${REPORTS_DIR}/custom_holdout_time_results_report.qmd"
[[ -f "${SRC}" ]] || { echo "ERROR: ${SRC} not found"; exit 1; }
sed 's|normalizePath("\.\./\.\.")|normalizePath("../../../..")|g' "${SRC}" > "${TMP}"

quarto render "${TMP}" \
    --output-dir "${REPORTS_DIR}" \
    -P "results_dir:${RESULTS_DIR}" \
    -P "autogluon_time_dir:${AUTOGLUON_TIME_DIR}"

rm -f "${TMP}"

echo ""
echo "==> Done. Reports saved to ${REPORTS_DIR}/"
