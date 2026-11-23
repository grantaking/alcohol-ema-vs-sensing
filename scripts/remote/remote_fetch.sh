#!/bin/bash
# Rsyncs remote outputs/<subdir>/ into a timestamped local subfolder.
# Results land at: outputs/<subdir>/<timestamp>/
#
# Brings down the result JSONs and the per-fold AutoGluon leaderboards, which
# record which models trained and how long each took. Per-row prediction CSVs
# are left behind by default because they are large; --with-predictions includes
# them. Permutation importance CSVs, written when a run used
# --feature-importance, come down with the leaderboards: they are small and
# there is no point leaving them behind.
#
# Usage:
#   bash scripts/remote/remote_fetch.sh -o group_cv
#   bash scripts/remote/remote_fetch.sh -o group_cv --with-predictions
set -euo pipefail

OUTPUT_SUBDIR=""
WITH_PREDICTIONS=false
while [[ $# -gt 0 ]]; do
    case "${1}" in
        -o) OUTPUT_SUBDIR="${2:?-o requires an argument}"; shift 2 ;;
        --with-predictions) WITH_PREDICTIONS=true; shift ;;
        *) echo "Unknown argument: ${1}" >&2; exit 1 ;;
    esac
done

: "${OUTPUT_SUBDIR:?-o <subdir> is required (e.g. -o group_cv)}"

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOCAL_DEST="outputs/${OUTPUT_SUBDIR}/${TIMESTAMP}"

source config/remote.general.conf

: "${SERVER:?SERVER not set in remote.general.conf}"
: "${USER:?USER not set in remote.general.conf}"
: "${REMOTE_DIR:?REMOTE_DIR not set in remote.general.conf}"

REMOTE_SRC="${REMOTE_DIR}/outputs/${OUTPUT_SUBDIR}"

echo "==> Fetching ${USER}@${SERVER}:${REMOTE_SRC}/ → ${LOCAL_DEST}/"
mkdir -p "${LOCAL_DEST}"

# Explicit, anchored filters. Rsync applies rules in order and the first match
# wins, so a bare --include='*/' would make it descend into models/ before any
# later exclude could prune it. models/ holds one AutoGluon predictor per fit,
# each with hundreds of subdirectories, so merely walking it over NFS takes
# hours. Name only what is wanted, anchored at the transfer root, and exclude
# everything else.
RSYNC_FILTERS=(
    --include='/*.json'
    --include='/leaderboards/'
    --include='/leaderboards/*.csv'
    --include='/feature_importance/'
    --include='/feature_importance/*.csv'
)
if [[ "${WITH_PREDICTIONS}" == "true" ]]; then
    RSYNC_FILTERS+=(--include='/*_predictions.csv')
fi
RSYNC_FILTERS+=(--exclude='*')

rsync -av "${RSYNC_FILTERS[@]}" \
    "${USER}@${SERVER}:${REMOTE_SRC}/" "${LOCAL_DEST}/"

echo "==> Done. Results saved to ${LOCAL_DEST}/"
