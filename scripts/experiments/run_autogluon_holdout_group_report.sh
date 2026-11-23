#!/bin/bash
# Render the AutoGluon holdout group results report.
# Must be run from the repo root with the alcoholmaml conda env active.
#
# Usage:
#   bash scripts/experiments/run_autogluon_holdout_group_report.sh \
#       --results-dir outputs/autogluon_holdout_group/<timestamp>
set -euo pipefail

while [[ "${1:-}" == --* ]]; do
    case "${1}" in
        --results-dir)  RESULTS_DIR="${2:?}";  shift 2 ;;
        *) echo "Unknown flag: ${1}"; exit 1 ;;
    esac
done

: "${RESULTS_DIR:?--results-dir is required}"

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
REPORTS_DIR="$(pwd)/outputs/reports/fitted/${TIMESTAMP}"
mkdir -p "${REPORTS_DIR}"

SRC="$(pwd)/scripts/experiments/autogluon_holdout_group_report.qmd"
TMP="${REPORTS_DIR}/autogluon_holdout_group_report.qmd"
[[ -f "${SRC}" ]] || { echo "ERROR: ${SRC} not found"; exit 1; }
sed 's|normalizePath("\.\./\.\.")|normalizePath("../../../..")|g' "${SRC}" > "${TMP}"

quarto render "${TMP}" \
    --output-dir "${REPORTS_DIR}" \
    -P "results_dir:${RESULTS_DIR}"

rm -f "${TMP}"

echo ""
echo "==> Done. Report saved to ${REPORTS_DIR}/"
