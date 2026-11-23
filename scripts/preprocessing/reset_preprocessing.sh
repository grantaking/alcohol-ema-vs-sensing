#!/bin/bash
# Clears all processed data and reports, resetting the pipeline to a clean state.
# Source files in data/*/source/ are never touched.
# Must be run from the repo root.
set -euo pipefail

echo "==> Clearing processed EMA data..."
rm -f data/ema/processed/*.csv

echo "==> Clearing processed sensor data..."
rm -f data/sensor/processed/*.csv

echo "==> Clearing processed demographics data..."
rm -f data/demographics/processed/*.csv

echo "==> Clearing combined data..."
rm -rf data/combined/all_ppts data/combined/individual_ppts

echo "==> Clearing EDA reports..."
if [[ -d outputs/reports/eda ]]; then
  pushd outputs/reports/eda > /dev/null
  rm -f *.html *.pdf
  popd > /dev/null
fi

echo "==> Done. Run bash scripts/preprocessing/run_preprocessing.sh to regenerate."
