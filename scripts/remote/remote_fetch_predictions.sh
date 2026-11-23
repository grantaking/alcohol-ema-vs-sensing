#!/bin/bash
# Fetches _predictions.csv files from remote outputs/<subdir>/ into a timestamped local subfolder.
# Results land at: outputs/<subdir>/<timestamp>/
#
# Usage:
#   bash scripts/remote/remote_fetch_predictions.sh -o group_cv
set -euo pipefail

OUTPUT_SUBDIR=""
if [[ "${1:-}" == "-o" ]]; then
    OUTPUT_SUBDIR="${2:?-o requires an argument}"
    shift 2
fi

: "${OUTPUT_SUBDIR:?-o <subdir> is required (e.g. -o group_cv)}"

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOCAL_DEST="outputs/${OUTPUT_SUBDIR}/${TIMESTAMP}"

source config/remote.general.conf

: "${SERVER:?SERVER not set in remote.general.conf}"
: "${USER:?USER not set in remote.general.conf}"
: "${REMOTE_DIR:?REMOTE_DIR not set in remote.general.conf}"

REMOTE_SRC="${REMOTE_DIR}/outputs/${OUTPUT_SUBDIR}"

echo "==> Fetching predictions CSVs from ${USER}@${SERVER}:${REMOTE_SRC}/ → ${LOCAL_DEST}/"
mkdir -p "${LOCAL_DEST}"
rsync -av "${USER}@${SERVER}:${REMOTE_SRC}/*_predictions.csv" "${LOCAL_DEST}/"

echo "==> Done. Results saved to ${LOCAL_DEST}/"
