#!/bin/bash
# TO MANUALLY CHECK
# Rsync pre-processed individual participant task CSVs to the remote server.
# Run this after scripts/preprocessing/run_preprocessing.sh before submitting
# a remote job.
#
# Usage:
#   bash scripts/remote/remote_push_data.sh                              # push individual_ppts (default)
#   bash scripts/remote/remote_push_data.sh --ppts-dir data/combined/individual_ppts_prevpm
#   bash scripts/remote/remote_push_data.sh --n-pids N                  # push first N pids (for testing)
#
# Stale data detection:
#   save_individual_tasks.py writes data/combined/individual_ppts/.data_stamp
#   after each run. Before pushing, this script SSHes to compare the remote
#   .data_stamp with the local one and warns if they already match.
set -euo pipefail

N_PIDS=""
LOCAL_DATA="data/combined/individual_ppts"

while [[ "${1:-}" == --* ]]; do
    case "${1}" in
        --n-pids)   N_PIDS="${2:?--n-pids requires a number}"; shift 2 ;;
        --ppts-dir) LOCAL_DATA="${2:?--ppts-dir requires a path}"; shift 2 ;;
        *) echo "Unknown flag: ${1}"; exit 1 ;;
    esac
done

source config/remote.general.conf

: "${SERVER:?SERVER not set in remote.general.conf}"
: "${USER:?USER not set in remote.general.conf}"
: "${REMOTE_DIR:?REMOTE_DIR not set in remote.general.conf}"

REPO_NAME=$(basename "${GIT_REPO}" .git)
REMOTE_DATA="${REMOTE_DIR}/${REPO_NAME}/${LOCAL_DATA}"
STAMP_FILE="${LOCAL_DATA}/.data_stamp"

if [[ ! -f "${STAMP_FILE}" ]]; then
    echo "==> ERROR: ${STAMP_FILE} not found. Run run_preprocessing.sh first."
    exit 1
fi

local_stamp=$(cat "${STAMP_FILE}")

# Build rsync source: all participants or a N-pid subset via a temp dir
if [[ -n "${N_PIDS}" ]]; then
    TMPDIR=$(mktemp -d)
    trap 'rm -rf "${TMPDIR}"' EXIT

    echo "==> Building ${N_PIDS}-participant test subset..."
    for feature_set_dir in "${LOCAL_DATA}"/*/; do
        fs=$(basename "${feature_set_dir}")
        mkdir -p "${TMPDIR}/${fs}"
        # Copy meta.json and stamp
        cp "${feature_set_dir}/meta.json" "${TMPDIR}/${fs}/"
        # Pick first N_PIDS unique pids from x_support files
        pids=$(ls "${feature_set_dir}"ppt_*_x_support.csv 2>/dev/null \
               | xargs -I{} basename {} _x_support.csv \
               | sed 's/^ppt_//' \
               | head -n "${N_PIDS}")
        for pid in ${pids}; do
            cp "${feature_set_dir}ppt_${pid}_"*.csv "${TMPDIR}/${fs}/"
        done
    done
    cp "${STAMP_FILE}" "${TMPDIR}/.data_stamp"
    RSYNC_SRC="${TMPDIR}/"
    REMOTE_DATA="${REMOTE_DIR}/${REPO_NAME}/data/combined/individual_ppts_trial"
    echo "==> Pushing ${N_PIDS}-pid test subset to ${USER}@${SERVER}:${REMOTE_DATA}/"
else
    RSYNC_SRC="${LOCAL_DATA}/"
    echo "==> Pushing all participants to ${USER}@${SERVER}:${REMOTE_DATA}/"
fi

# Warn if remote already has the same stamp (check after REMOTE_DATA is finalized)
remote_stamp=$(ssh "${USER}@${SERVER}" "cat '${REMOTE_DATA}/.data_stamp' 2>/dev/null || echo ''" < /dev/null)
if [[ "${remote_stamp}" == "${local_stamp}" ]]; then
    read -r -p "==> Remote data appears up to date (stamp matches local). Push anyway? [y/N] " _reply
    [[ "${_reply}" =~ ^[yY]$ ]] || exit 0
fi

ssh "${USER}@${SERVER}" "mkdir -p '${REMOTE_DATA}'"
rsync -av --delete "${RSYNC_SRC}" "${USER}@${SERVER}:${REMOTE_DATA}/"

echo "==> Done. Local stamp: ${local_stamp}"
