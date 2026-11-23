#!/bin/bash
# Archive the remote working directories: moves the contents of jobs/, logs/
# and each outputs/<subdir> into an archive/<timestamp>/ folder inside each.
# Nothing is deleted, only moved.
#
# With no arguments every immediate subdirectory of outputs/ is archived,
# except archive/ itself. This is deliberately dynamic: an earlier version
# listed three subdirectories by name and so silently skipped every one added
# since. Name one or more subdirectories to narrow it.
#
# Usage:
#   bash scripts/remote/remote_clean.sh
#   bash scripts/remote/remote_clean.sh autogluon_holdout_group_v2b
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

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
REQUESTED="$*"

if [[ -n "${REQUESTED}" ]]; then
    echo "==> Archiving jobs/, logs/ and outputs/{${REQUESTED// /,}} (timestamp: ${TIMESTAMP})"
else
    echo "==> Archiving jobs/, logs/ and every outputs/ subdirectory (timestamp: ${TIMESTAMP})"
fi

ssh ${SSH_NOMUX} "${USER}@${SERVER}" bash 2>/dev/null << ENDSSH
set -euo pipefail
OUT="${REMOTE_DIR}/outputs"
dirs=("${REMOTE_DIR}/jobs" "${REMOTE_DIR}/logs")
if [[ -n "${REQUESTED}" ]]; then
    for s in ${REQUESTED}; do dirs+=("\${OUT}/\${s}"); done
else
    for d in "\${OUT}"/*/; do
        [[ -d "\${d}" ]] || continue
        name=\$(basename "\${d}")
        [[ "\${name}" == "archive" ]] && continue
        dirs+=("\${d%/}")
    done
fi
for dir in "\${dirs[@]}"; do
    if [[ ! -d "\${dir}" ]]; then
        echo "  \$(basename "\${dir}"): not present, skipped"
        continue
    fi
    archive="\${dir}/archive/${TIMESTAMP}"
    mkdir -p "\${archive}"
    moved=0
    for f in \$(ls "\${dir}" 2>/dev/null | grep -v "^archive\$"); do
        mv "\${dir}/\${f}" "\${archive}/"
        moved=\$((moved + 1))
    done
    echo "  \$(basename "\${dir}"): moved \${moved} items -> archive/${TIMESTAMP}"
done
ENDSSH
echo "==> Done."
