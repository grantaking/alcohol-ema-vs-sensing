#!/bin/bash
# Print the feature-set folder names under an individual_ppts directory
# ON THE CLUSTER, one per line. A feature-set folder is one containing meta.json.
#
# The submit scripts use this rather than globbing the local filesystem: the
# jobs read the data on the cluster, so the cluster listing is authoritative.
# That also lets preprocessing run there (scripts/remote/remote_preprocess.sh)
# without a copy of the processed data ever existing on your laptop.
#
# The listing is delimited by markers because login banners, MOTD text and
# warnings can land on stdout and would otherwise be read as folder names.
#
# Usage: bash scripts/remote/remote_feature_sets.sh <ppts-dir relative to repo root>
set -euo pipefail

source config/remote.general.conf

# Commands sent over a heredoc fail (exit 254, no output) through a reused
# multiplexed SSH session on clusters whose MFA runs a session wrapper, so
# force a fresh connection for these. Argument-form calls (remote_monitor.sh,
# remote_push_data.sh) are multiplex-safe and deliberately left alone.
SSH_NOMUX="-o ControlMaster=no -o ControlPath=none"

: "${SERVER:?SERVER not set in remote.general.conf}"
: "${USER:?USER not set in remote.general.conf}"
: "${REMOTE_DIR:?REMOTE_DIR not set in remote.general.conf}"
: "${GIT_REPO:?GIT_REPO not set in remote.general.conf}"

PPTS_DIR="${1:?usage: remote_feature_sets.sh <ppts-dir relative to repo root>}"
REPO_NAME=$(basename "${GIT_REPO}" .git)
REPO_PATH="${REMOTE_DIR}/${REPO_NAME}"

ERR_FILE=$(mktemp "${TMPDIR:-/tmp}/remote_feature_sets_err_XXXXXX")
trap 'rm -f "${ERR_FILE}"' EXIT

set +e
RAW=$(ssh ${SSH_NOMUX} "${USER}@${SERVER}" bash 2>"${ERR_FILE}" << ENDSSH
if ! cd "${REPO_PATH}"; then
    echo "__FS_ERROR__ repo not found at ${REPO_PATH}"
    exit 0
fi
if [ ! -d "${PPTS_DIR}" ]; then
    echo "__FS_ERROR__ ${REPO_PATH}/${PPTS_DIR} does not exist"
    exit 0
fi
echo "__FS_BEGIN__"
for d in "${PPTS_DIR}"/*/; do
    [ -f "\${d}meta.json" ] && basename "\${d}"
done
echo "__FS_END__"
ENDSSH
)
SSH_RC=$?
set -e

if [ "${SSH_RC}" -ne 0 ]; then
    echo "remote_feature_sets: ssh exited ${SSH_RC}. Output from ssh:" >&2
    sed 's/^/    /' "${ERR_FILE}" >&2
    echo "    (stdout was: ${RAW:-<empty>})" >&2
    exit 1
fi

if echo "${RAW}" | grep -q '^__FS_ERROR__'; then
    echo "remote_feature_sets: $(echo "${RAW}" | grep '^__FS_ERROR__' | sed 's/^__FS_ERROR__ //')" >&2
    exit 1
fi

if ! echo "${RAW}" | grep -q '^__FS_END__$'; then
    echo "remote_feature_sets: listing was truncated or the remote command failed" >&2
    exit 1
fi

echo "${RAW}" | sed -n '/^__FS_BEGIN__$/,/^__FS_END__$/p' | sed '1d;$d'
