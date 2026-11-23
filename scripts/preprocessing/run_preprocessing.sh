#!/bin/bash
# Run the full preprocessing pipeline.
# Must be run from the repo root with the alcoholmaml conda env active.
# Activate env first: source $(conda info --base)/etc/profile.d/conda.sh && conda activate alcoholmaml
#
# Usage:
#   bash scripts/preprocessing/run_preprocessing.sh
#   bash scripts/preprocessing/run_preprocessing.sh --target next_AM_binge_TF
#   bash scripts/preprocessing/run_preprocessing.sh --target next_AM_binge_TF \
#       --only-tasks --ppts-dir data/combined/individual_ppts_binge
#
#   --target X     outcome column for the y files, overriding columns.target
#   --ppts-dir D   where step 6 writes (default data/combined/individual_ppts).
#                  Give each outcome its own directory and they coexist instead
#                  of overwriting each other.
#   --only-tasks   run step 6 alone. Steps 1-5 do not depend on the outcome:
#                  they build one combined CSV that already carries every
#                  derived outcome column, so re-running them per outcome is
#                  wasted work and needlessly re-touches the processed files.
#
# To render EDA reports after preprocessing, run: bash scripts/eda/run_eda.sh
set -euo pipefail

TARGET=""
PPTS_DIR="data/combined/individual_ppts"
ONLY_TASKS=false

while [[ $# -gt 0 ]]; do
    case "${1}" in
        --target)     TARGET="${2:?--target requires a value}";   shift 2 ;;
        --ppts-dir)   PPTS_DIR="${2:?--ppts-dir requires a value}"; shift 2 ;;
        --only-tasks) ONLY_TASKS=true;                            shift ;;
        *) echo "Unknown argument: ${1}" >&2; exit 1 ;;
    esac
done
TARGET_ARG=()
[[ -n "${TARGET}" ]] && TARGET_ARG=(--target "${TARGET}")

mkdir -p data/ema/processed data/sensor/processed data/combined/all_ppts "${PPTS_DIR}"

# Reset if any processed outputs already exist. Skipped with --only-tasks,
# which deliberately reuses the combined CSV that steps 1-5 already built.
if [[ "${ONLY_TASKS}" == "false" ]] && [[ -n "$(find data/ema/processed data/sensor/processed data/combined \
        -maxdepth 1 -name "*.csv" 2>/dev/null)" ]]; then
    read -r -p "==> Processed files found. Reset before rerun? [y/N] " _reply
    if [[ "${_reply}" =~ ^[yY]$ ]]; then
        bash scripts/preprocessing/reset_preprocessing.sh
    else
        echo "==> Aborting. Run reset_preprocessing.sh manually to clear outputs first."
        exit 1
    fi
fi

# Step 1 skipped: using preprocessed AM/PM data (am_data.csv + pm_data.csv) dated 2026-03-26.
# To re-run from raw CHEEARS data, uncomment the two lines below:
# echo "==> [1/4] Cleaning raw EMA data..."
# python -m scripts.preprocessing.CHEEARS_data_cleaning

echo ""
echo "==> INFO: Using preprocessed AM/PM data (am_data.csv + pm_data.csv) dated 2026-03-26."
echo "==>       Skipping raw CHEEARS cleaning; pipeline starts at combine_EMA."
echo ""

if [[ "${ONLY_TASKS}" == "true" ]]; then
    echo "==> --only-tasks: skipping steps 1-5, reusing the existing combined CSV."
    echo "==>              (steps 1-5 are outcome-independent)"
else
echo "==> [1/6] Applying data corrections..."
Rscript scripts/preprocessing/apply_data_corrections.R

echo "==> [2/6] Combining EMA AM + PM surveys..."
Rscript scripts/preprocessing/combine_EMA.R

echo "==> [3/6] Recoding demographics categoricals..."
Rscript scripts/preprocessing/recode_demographics.R

echo "==> [4/6] Validating sensor data config..."
Rscript scripts/preprocessing/validate_sensor_data_config.R

echo "==> [5/6] Combining EMA + sensor data..."
Rscript scripts/preprocessing/combine_EMA_sensor.R

fi

echo "==> [6/6] Saving individual participant task CSVs..."
# Nine feature sets. Day of week is the only calendar feature. Four base sets
# (day of week; plus EMA items other than intention/likelihood; plus the single
# likelihood item; plus all EMA items) each appear with and without the full
# passive sensing block, and the last set is passive sensing with no calendar
# feature at all.
FEATURE_SETS=(
    baseline_dow
    baseline_dow+sensor_s0e7+sensor_s7e13+sensor_s13e22
    baseline_dow+ema_no_drink_intent
    baseline_dow+ema_no_drink_intent+sensor_s0e7+sensor_s7e13+sensor_s13e22
    baseline_dow+ema_likelihood
    baseline_dow+ema_likelihood+sensor_s0e7+sensor_s7e13+sensor_s13e22
    baseline_dow+ema_no_drink_intent+ema_drink_intent
    baseline_dow+ema_no_drink_intent+ema_drink_intent+sensor_s0e7+sensor_s7e13+sensor_s13e22
    sensor_s0e7+sensor_s7e13+sensor_s13e22
)

echo "==>        feature sets: ${#FEATURE_SETS[@]}"
python -m scripts.preprocessing.save_individual_tasks \
    "${TARGET_ARG[@]}" \
    --output-dir "${PPTS_DIR}" \
    --feature-sets "${FEATURE_SETS[@]}"

echo ""
echo "==> Done."
