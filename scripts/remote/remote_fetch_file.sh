#!/bin/bash
# Fetches one named file (or a glob) from the cluster into the SAME relative
# path locally.
#
# WHICH outputs/ TREE? There are two on the cluster, and they are not the same
# directory:
#
#   ${REMOTE_DIR}/outputs/              <- SWEEP RESULTS.
#       remote_run.sh passes the job an absolute --output-dir of
#       ${REMOTE_DIR}/outputs/<subdir>, so every result JSON, leaderboard and
#       prediction CSV lands here, beside the repo rather than inside it.
#       This is what remote_fetch.sh and remote_fetch_predictions.sh read.
#
#   ${REMOTE_DIR}/${REPO_NAME}/outputs/ <- ANYTHING RUN BY HAND IN THE REPO.
#       A script run from the repo root that writes a relative path, such as
#       classify_drink_onset.py writing outputs/drink_onset_classification.csv,
#       lands here.
#
# This script defaults to the repo tree, since that is where a file you ran a
# script to produce will be. Pass --from-remote-dir for the sweep tree.
#
# Usage:
#   bash scripts/remote/remote_fetch_file.sh outputs/drink_onset_classification.csv
#   bash scripts/remote/remote_fetch_file.sh 'outputs/drink_onset_*.csv'
#   bash scripts/remote/remote_fetch_file.sh --from-remote-dir outputs/job_tracking/remote_jobs.txt
#   bash scripts/remote/remote_fetch_file.sh outputs/foo.csv --dest /tmp/foo.csv
#
# Quote a glob so the local shell does not expand it before rsync sees it.
set -euo pipefail

REMOTE_PATH=""
DEST=""
FROM_REMOTE_DIR=false
while [[ $# -gt 0 ]]; do
    case "${1}" in
        --dest)            DEST="${2:?--dest requires a value}"; shift 2 ;;
        --from-remote-dir) FROM_REMOTE_DIR=true; shift ;;
        -*) echo "Unknown flag: ${1}" >&2; exit 1 ;;
        *)  if [[ -n "${REMOTE_PATH}" ]]; then
                echo "Only one remote path at a time (quote globs)." >&2; exit 1
            fi
            REMOTE_PATH="${1}"; shift ;;
    esac
done

: "${REMOTE_PATH:?a relative remote path is required, e.g. outputs/drink_onset_classification.csv}"

source config/remote.general.conf

: "${SERVER:?SERVER not set in remote.general.conf}"
: "${USER:?USER not set in remote.general.conf}"
: "${REMOTE_DIR:?REMOTE_DIR not set in remote.general.conf}"

if [[ "${FROM_REMOTE_DIR}" == "true" ]]; then
    BASE="${REMOTE_DIR}"
else
    : "${GIT_REPO:?GIT_REPO not set in remote.general.conf (needed to locate the repo on the cluster; or pass --from-remote-dir)}"
    REPO_NAME=$(basename "${GIT_REPO}" .git)
    BASE="${REMOTE_DIR}/${REPO_NAME}"
fi

if [[ -z "${DEST}" ]]; then
    DEST="${REMOTE_PATH}"
    # a glob keeps its directory, not its pattern, as the destination
    if [[ "${DEST}" == *"*"* || "${DEST}" == *"?"* ]]; then
        DEST="$(dirname "${REMOTE_PATH}")/"
    fi
fi
mkdir -p "$(dirname "${DEST%/}")"

echo "==> ${USER}@${SERVER}:${BASE}/${REMOTE_PATH}"
echo "    -> ${DEST}"
if ! rsync -av "${USER}@${SERVER}:${BASE}/${REMOTE_PATH}" "${DEST}"; then
    echo
    echo "If the file was not found, check which tree it is in:" >&2
    echo "    ssh ${USER}@${SERVER} ls ${BASE}/$(dirname "${REMOTE_PATH}")" >&2
    if [[ "${FROM_REMOTE_DIR}" == "false" ]]; then
        echo "Sweep results (job output) live beside the repo, not in it:" >&2
        echo "    re-run with --from-remote-dir" >&2
    fi
    exit 1
fi

echo "==> Done."
