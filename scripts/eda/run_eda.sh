#!/bin/bash
# Render all EDA reports to outputs/reports/eda/.
# Must be run from the repo root with the alcoholmaml conda env active.
# Activate env first: source $(conda info --base)/etc/profile.d/conda.sh && conda activate alcoholmaml
set -euo pipefail

REPORTS_DIR="$(pwd)/outputs/reports/eda"
mkdir -p "${REPORTS_DIR}"

# Copy each qmd to REPORTS_DIR with root.dir updated so that build artifacts
# (knit.md, tex, etc.) land there instead of scripts/eda/.
# Source qmd files are in scripts/eda/ (two levels from repo root);
# from REPORTS_DIR (outputs/reports/eda/, also two levels) root.dir stays "../..".
render_qmd() {
  local src="$1"
  local tmp="${REPORTS_DIR}/$(basename "${src}")"
  sed 's|normalizePath("\.\./\.\.")|normalizePath("../../..")|g' "${src}" > "${tmp}"
  quarto render "${tmp}" --output-dir "${REPORTS_DIR}"
  rm -f "${tmp}"
}

echo "==> [1/3] Rendering EMA EDA report..."
render_qmd scripts/eda/EMA_eda_pre_sensor_join.qmd

echo "==> [2/3] Rendering combined EMA + sensor EDA report..."
render_qmd scripts/eda/combined_eda.qmd

echo "==> [3/3] Rendering demographics EDA report..."
render_qmd scripts/eda/demographics_eda.qmd

echo ""
echo "==> Done. Reports saved to ${REPORTS_DIR}/"
ls "${REPORTS_DIR}/"
