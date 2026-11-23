#!/bin/bash
# Checks GitHub authentication on the cluster.
#
# The repo uses the GitHub CLI on the cluster instead of a personal access
# token stored in config/remote.general.conf. This script:
#   1. checks that gh is installed and logged in on the cluster
#   2. wires gh up as git's credential helper there (gh auth setup-git)
#   3. scrubs any token left in the clone URL by an older remote_setup.sh
#
# Run it once before remote_setup.sh, and any time git auth on the cluster
# starts failing.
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

GH_BIN="${GH_BIN:-}"
REPO_NAME=$(basename "${GIT_REPO}" .git)

echo "==> Checking GitHub CLI auth on ${USER}@${SERVER}..."

ssh ${SSH_NOMUX} "${USER}@${SERVER}" bash 2>/dev/null << ENDSSH
if [ -f ~/.bash_profile ]; then . ~/.bash_profile > /dev/null 2>&1 || true; fi
if [ -f ~/.bashrc ]; then . ~/.bashrc > /dev/null 2>&1 || true; fi
export PATH="\${HOME}/.local/bin:\${HOME}/bin:\${PATH}"
if [ -n "${GH_BIN}" ]; then export PATH="\$(dirname "${GH_BIN}"):\${PATH}"; fi

if ! command -v gh > /dev/null 2>&1; then
    echo "==> gh not found on PATH."
    echo "    Install the GitHub CLI in your cluster home directory and run 'gh auth login',"
    echo "    or set GH_BIN to its absolute path in config/remote.general.conf."
    exit 1
fi

echo "==> Found gh at \$(command -v gh) (\$(gh --version | head -1))"

if ! gh auth status 2>&1; then
    echo "==> Not logged in. SSH in and run: gh auth login"
    exit 1
fi

echo "==> Configuring git to use gh's credentials..."
gh auth setup-git
echo "    credential.helper: \$(git config --get-all credential.https://github.com.helper | tr '\n' ' ')"

# Check the token file is not world/group readable
HOSTS_FILE="\${HOME}/.config/gh/hosts.yml"
if [ -f "\${HOSTS_FILE}" ]; then
    PERMS=\$(stat -c '%a' "\${HOSTS_FILE}" 2>/dev/null || stat -f '%Lp' "\${HOSTS_FILE}")
    if [ "\${PERMS}" != "600" ]; then
        echo "==> Tightening permissions on \${HOSTS_FILE} (was \${PERMS})"
        chmod 600 "\${HOSTS_FILE}"
    else
        echo "==> \${HOSTS_FILE} is owner-only (600)."
    fi
fi

# Scrub a token baked into the remote URL by an older version of remote_setup.sh
REPO_PATH="${REMOTE_DIR}/${REPO_NAME}"
if [ -d "\${REPO_PATH}/.git" ]; then
    CURRENT_URL=\$(git -C "\${REPO_PATH}" remote get-url origin 2>/dev/null || echo "")
    case "\${CURRENT_URL}" in
        *@github.com*)
            echo "==> Found credentials embedded in the clone URL. Replacing with a clean URL."
            git -C "\${REPO_PATH}" remote set-url origin "${GIT_REPO}"
            echo "    If that was a personal access token, revoke it at"
            echo "    https://github.com/settings/tokens"
            ;;
        *)
            echo "==> Clone URL on the cluster is clean (no embedded credentials)."
            ;;
    esac
    echo "==> Testing access..."
    if git -C "\${REPO_PATH}" ls-remote --exit-code origin HEAD > /dev/null 2>&1; then
        echo "    OK — git can reach the repo using gh's credentials."
    else
        echo "    FAILED — git could not authenticate. Check 'gh auth status' on the cluster."
        exit 1
    fi
else
    echo "==> Repo not cloned yet at \${REPO_PATH}. Run scripts/remote/remote_setup.sh next."
fi
ENDSSH
