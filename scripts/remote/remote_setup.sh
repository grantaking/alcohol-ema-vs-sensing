#!/bin/bash
# TODO: Work in progress
#
# Clones or updates the repo on the cluster.
#
# Authentication is handled by the GitHub CLI (gh) on the cluster, not by a
# token in this repo. Run scripts/remote/remote_check_auth.sh once first; it
# checks that gh is installed and logged in, and wires gh up as git's
# credential helper. No token is written to the cluster or into the git
# remote URL.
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

BRANCH="${BRANCH:-}"
# Optional: absolute path to gh on the cluster, if it is not picked up from
# your shell startup files (e.g. GH_BIN="$HOME/.local/bin/gh").
GH_BIN="${GH_BIN:-}"

if [[ -n "${GIT_PAT:-}" ]]; then
    echo "==> Note: GIT_PAT is set in config/remote.general.conf but is no longer used."
    echo "    Auth now goes through the GitHub CLI on the cluster. You can delete the"
    echo "    line from the config and revoke that token on GitHub."
fi

# Derive repo name from URL (e.g. "alcoholmaml" from "...alcoholmaml.git")
REPO_NAME=$(basename "${GIT_REPO}" .git)

echo "==> Checking repo status on ${USER}@${SERVER}..."

# Check remote repo status (outputs exactly one status word)
REMOTE_STATUS=$(ssh ${SSH_NOMUX} "${USER}@${SERVER}" bash 2>/dev/null << ENDSSH
# Load login environment. A user-installed gh (~/.local/bin, a conda env, a
# module) is usually not on PATH in a non-interactive SSH session.
if [ -f ~/.bash_profile ]; then . ~/.bash_profile > /dev/null 2>&1 || true; fi
if [ -f ~/.bashrc ]; then . ~/.bashrc > /dev/null 2>&1 || true; fi
export PATH="\${HOME}/.local/bin:\${HOME}/bin:\${PATH}"
if [ -n "${GH_BIN}" ]; then export PATH="\$(dirname "${GH_BIN}"):\${PATH}"; fi

if ! command -v gh > /dev/null 2>&1; then
    echo "NO_GH"
elif ! gh auth status > /dev/null 2>&1; then
    echo "GH_NOT_AUTH"
elif [ ! -d "${REMOTE_DIR}" ]; then
    echo "NO_PARENT"
elif [ ! -d "${REMOTE_DIR}/${REPO_NAME}" ]; then
    echo "NO_REPO"
else
    gh auth setup-git > /dev/null 2>&1 || true
    cd "${REMOTE_DIR}/${REPO_NAME}"
    # Never report "up to date" because a check failed. A swallowed fetch error
    # or a branch with no upstream used to look identical to being current,
    # which silently left stale code on the cluster.
    if ! git rev-parse --abbrev-ref --symbolic-full-name @{u} > /dev/null 2>&1; then
        echo "    on branch \$(git rev-parse --abbrev-ref HEAD) with no upstream"
        echo "NO_UPSTREAM"
    elif ! git fetch --quiet; then
        echo "FETCH_FAILED"
    else
        BEHIND=\$(git rev-list HEAD..@{u} --count)
        echo "    branch \$(git rev-parse --abbrev-ref HEAD)"
        echo "    local  \$(git rev-parse --short HEAD)"
        echo "    remote \$(git rev-parse --short @{u})  (\${BEHIND} commit(s) behind)"
        if [ "\${BEHIND}" -gt "0" ]; then
            echo "HAS_UPDATES"
        else
            echo "UP_TO_DATE"
        fi
    fi
fi
ENDSSH
) || { echo "==> SSH connection failed"; exit 1; }

# Strip any banner/warning lines — keep only the last line (the status word)
RAW_STATUS="${REMOTE_STATUS}"
REMOTE_STATUS=$(echo "${REMOTE_STATUS}" | tail -1 | tr -d '[:space:]')

if [[ "${REMOTE_STATUS}" == "NO_GH" ]]; then
    echo "==> The GitHub CLI (gh) was not found on ${SERVER}."
    echo "    Install it in your cluster home directory, then log in:"
    echo "      gh auth login          # choose HTTPS + 'Login with a web browser'"
    echo "    If gh is installed but only on PATH for interactive shells, set"
    echo "    GH_BIN to its absolute path in config/remote.general.conf."
    exit 1
elif [[ "${REMOTE_STATUS}" == "NO_UPSTREAM" ]]; then
    echo "==> The repo on ${SERVER} is on a branch with no upstream, so it cannot be"
    echo "    compared with the remote. Set one there, e.g.:"
    echo "      git branch --set-upstream-to=origin/${BRANCH:-<branch>}"
    exit 1
elif [[ "${REMOTE_STATUS}" == "FETCH_FAILED" ]]; then
    echo "==> git fetch failed on ${SERVER}. Previously this was silently reported"
    echo "    as up to date, leaving stale code in place. Check auth there:"
    echo "      bash scripts/remote/remote_check_auth.sh"
    exit 1
elif [[ "${REMOTE_STATUS}" == "GH_NOT_AUTH" ]]; then
    echo "==> gh is installed on ${SERVER} but not logged in."
    echo "    SSH in and run:  gh auth login"
    exit 1
fi

# Show what the check saw (branch and SHAs), not just its verdict
echo "${RAW_STATUS}" | sed '$d' | grep -E '^    ' || true

DO_CREATE_PARENT=false
DO_CLONE=false
DO_PULL=false

if [[ "${REMOTE_STATUS}" == "NO_PARENT" ]]; then
    read -r -p "==> ${REMOTE_DIR} does not exist. Create it and clone? [y/N] " _reply
    if [[ "${_reply}" =~ ^[yY]$ ]]; then
        DO_CREATE_PARENT=true
        DO_CLONE=true
    fi
elif [[ "${REMOTE_STATUS}" == "NO_REPO" ]]; then
    read -r -p "==> ${REMOTE_DIR} exists but repo not found. Clone? [y/N] " _reply
    if [[ "${_reply}" =~ ^[yY]$ ]]; then
        DO_CLONE=true
    fi
elif [[ "${REMOTE_STATUS}" == "HAS_UPDATES" ]]; then
    read -r -p "==> Updates available on server. Pull latest? [y/N] " _reply
    if [[ "${_reply}" =~ ^[yY]$ ]]; then
        DO_PULL=true
    fi
elif [[ "${REMOTE_STATUS}" == "UP_TO_DATE" ]]; then
    echo "==> Repo is already up to date."
else
    echo "==> Could not determine repo status (got: '${REMOTE_STATUS}')."
    exit 1
fi

# Nothing to do — skip second SSH connection
if [[ "${DO_CREATE_PARENT}" == "false" && "${DO_CLONE}" == "false" && "${DO_PULL}" == "false" ]]; then
    exit 0
fi

# Apply changes on server
ssh ${SSH_NOMUX} "${USER}@${SERVER}" bash 2>/dev/null << ENDSSH
set -euo pipefail
if [ -f ~/.bash_profile ]; then . ~/.bash_profile > /dev/null 2>&1 || true; fi
if [ -f ~/.bashrc ]; then . ~/.bashrc > /dev/null 2>&1 || true; fi
export PATH="\${HOME}/.local/bin:\${HOME}/bin:\${PATH}"
if [ -n "${GH_BIN}" ]; then export PATH="\$(dirname "${GH_BIN}"):\${PATH}"; fi

# Let git borrow gh's stored credentials (idempotent, writes no token to disk)
gh auth setup-git

if [ "${DO_CREATE_PARENT}" == "true" ]; then
    echo "==> Creating ${REMOTE_DIR}..."
    mkdir -p "${REMOTE_DIR}"
fi

if [ "${DO_CLONE}" == "true" ]; then
    cd "${REMOTE_DIR}"
    if [ -n "${BRANCH}" ]; then
        echo "==> Cloning repo (branch: ${BRANCH}) into ${REMOTE_DIR}/${REPO_NAME}..."
        git clone --branch "${BRANCH}" "${GIT_REPO}" 2>&1
    else
        echo "==> Cloning repo into ${REMOTE_DIR}/${REPO_NAME}..."
        git clone "${GIT_REPO}" 2>&1
    fi
elif [ "${DO_PULL}" == "true" ]; then
    echo "==> Pulling latest..."
    cd "${REMOTE_DIR}/${REPO_NAME}"
    git pull 2>&1
else
    echo "==> Nothing to do."
fi
ENDSSH
