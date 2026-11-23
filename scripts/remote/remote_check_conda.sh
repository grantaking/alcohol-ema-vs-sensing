#!/bin/bash
# TODO: Work in progress
#
# Checks for the conda environment on the cluster and offers to create it.
#
# The environment build runs on a COMPUTE NODE via srun, not on the login node:
# conda's dependency solver routinely exceeds login-node memory limits and gets
# killed ("Solving environment: | Killed"). Set SLURM_ACCOUNT in
# config/remote.hpc.conf on clusters that require one (e.g. UM Great Lakes).
set -euo pipefail

source config/remote.general.conf

# Commands sent over a heredoc fail (exit 254, no output) through a reused
# multiplexed SSH session on clusters whose MFA runs a session wrapper, so
# force a fresh connection for these. Argument-form calls (remote_monitor.sh,
# remote_push_data.sh) are multiplex-safe and deliberately left alone.
SSH_NOMUX="-o ControlMaster=no -o ControlPath=none"
if [[ -f config/remote.hpc.conf ]]; then
    source config/remote.hpc.conf
fi

: "${SERVER:?SERVER not set in remote.general.conf}"
: "${USER:?USER not set in remote.general.conf}"
: "${REMOTE_DIR:?REMOTE_DIR not set in remote.general.conf}"
: "${CONDA_BASE:?CONDA_BASE not set in remote.general.conf}"
: "${CONDA_ENV:?CONDA_ENV not set in remote.general.conf}"
: "${GIT_REPO:?GIT_REPO not set in remote.general.conf}"

# Resources for the environment build itself (not for experiments).
# The solve is memory-hungry and single-threaded; these defaults are generous.
SETUP_TIME="${SLURM_SETUP_TIME:-02:00:00}"
SETUP_CPUS="${SLURM_SETUP_CPUS:-4}"
SETUP_MEM="${SLURM_SETUP_MEM:-32G}"
SETUP_PARTITION="${SLURM_SETUP_PARTITION:-}"

SRUN_ARGS="--time=${SETUP_TIME} --cpus-per-task=${SETUP_CPUS} --mem=${SETUP_MEM}"
if [[ -n "${SLURM_ACCOUNT:-}" ]]; then
    SRUN_ARGS="${SRUN_ARGS} --account=${SLURM_ACCOUNT}"
fi
if [[ -n "${SETUP_PARTITION}" ]]; then
    SRUN_ARGS="${SRUN_ARGS} --partition=${SETUP_PARTITION}"
fi

REPO_NAME=$(basename "${GIT_REPO}" .git)
REPO_PATH="${REMOTE_DIR}/${REPO_NAME}"

# The importable package name, used only to check that `pip install -e .` took.
# Defaults to the repo name, which is the usual convention; set PACKAGE_NAME in
# remote.general.conf when the two differ.
PACKAGE_NAME="${PACKAGE_NAME:-${REPO_NAME}}"

# Environment for the test step. tests/test_hpo.py runs Ray Tune end to end on
# very small models, where multithreaded BLAS is pure overhead and contention,
# and where Ray's default temp dir would land on NFS. ${USER} is expanded here,
# so these are literal paths by the time the remote shell sees them.
#
# Note: Tune's own results directory is ~/ray_results unless run_hpo is passed
# ray_tmpdir, which the tests do not do — so that part stays on NFS.
TEST_ENV="export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export RAY_TMPDIR=/tmp/${USER}/ray
export TMPDIR=/tmp/${USER}/tmp
mkdir -p /tmp/${USER}/ray /tmp/${USER}/tmp"

echo "==> Checking conda environment on ${USER}@${SERVER}..."

CONDA_STATUS=$(ssh ${SSH_NOMUX} "${USER}@${SERVER}" bash 2>/dev/null << ENDSSH
if [ ! -f "${CONDA_BASE}/etc/profile.d/conda.sh" ]; then
    echo "NO_CONDA"
elif [ ! -d "${REPO_PATH}" ]; then
    echo "NO_REPO"
else
    source "${CONDA_BASE}/etc/profile.d/conda.sh"
    if conda env list | grep -q "^${CONDA_ENV}[[:space:]]"; then
        echo "EXISTS"
    elif [ -d "\${HOME}/.conda/envs/${CONDA_ENV}" ] || [ -d "${CONDA_BASE}/envs/${CONDA_ENV}" ]; then
        # Directory exists but conda does not list it: an interrupted build left
        # a prefix with no conda-meta/history. conda env create refuses to
        # overwrite it ("prefix already exists").
        echo "PARTIAL"
    else
        echo "MISSING"
    fi
fi
ENDSSH
) || { echo "==> SSH connection failed"; exit 1; }

CONDA_STATUS=$(echo "${CONDA_STATUS}" | tail -1 | tr -d '[:space:]')

if [[ "${CONDA_STATUS}" == "NO_CONDA" ]]; then
    echo "==> Conda not found at ${CONDA_BASE}."
    echo "    CONDA_BASE must be the conda INSTALL DIRECTORY (the one containing"
    echo "    etc/profile.d/conda.sh), not the path to the conda binary."
    echo "    On a module-based cluster, 'module show <anaconda-module>' shows the root."
    exit 1
elif [[ "${CONDA_STATUS}" == "NO_REPO" ]]; then
    echo "==> Repo not found at ${REPO_PATH}. Run scripts/remote/remote_setup.sh first."
    exit 1
elif [[ "${CONDA_STATUS}" == "EXISTS" ]]; then
    echo "==> Conda environment '${CONDA_ENV}' already exists."
    echo "==> Checking that the package is installed in it..."
    PKG_STATUS=$(ssh ${SSH_NOMUX} "${USER}@${SERVER}" bash 2>/dev/null << ENDSSH
source "${CONDA_BASE}/etc/profile.d/conda.sh"
set +u
conda activate "${CONDA_ENV}"
if python -c "import ${PACKAGE_NAME}" > /dev/null 2>&1; then
    echo "PKG_OK"
else
    echo "PKG_MISSING"
fi
ENDSSH
) || { echo "==> SSH connection failed"; exit 1; }
    PKG_STATUS=$(echo "${PKG_STATUS}" | tail -1 | tr -d '[:space:]')
    if [[ "${PKG_STATUS}" == "PKG_OK" ]]; then
        echo "==> Package '${PACKAGE_NAME}' is importable. Nothing to do."
        exit 0
    fi
    echo "==> Environment exists but '${PACKAGE_NAME}' is not installed in it."
    read -r -p "==> Run 'pip install -e .' and the tests now? [y/N] " _reply
    if [[ ! "${_reply}" =~ ^[yY]$ ]]; then
        exit 0
    fi
    echo "==> Running on a compute node: srun ${SRUN_ARGS}"
    ssh ${SSH_NOMUX} "${USER}@${SERVER}" bash 2>&1 << ENDSSH
set -eo pipefail

# Shared storage: srun runs this on a compute node, which cannot see a file
# written to /tmp on the login node.
FINISH_SCRIPT=\$(mktemp "\${HOME}/.${PACKAGE_NAME}_finish_XXXXXX.sh")
trap 'rm -f "\${FINISH_SCRIPT}"' EXIT

cat > "\${FINISH_SCRIPT}" << INNEREOF
#!/bin/bash
# No 'set -u': conda's activation hooks read unset variables.
set -eo pipefail
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"
cd "${REPO_PATH}"
echo "==> Installing package in editable mode..."
pip install -e . -q
${TEST_ENV}
echo "==> Running tests..."
pytest tests/
INNEREOF

srun ${SRUN_ARGS} bash "\${FINISH_SCRIPT}"
ENDSSH
    exit 0
elif [[ "${CONDA_STATUS}" != "MISSING" && "${CONDA_STATUS}" != "PARTIAL" ]]; then
    echo "==> Could not determine conda status (got: '${CONDA_STATUS}')."
    exit 1
fi

CLEAN_CMDS=""
if [[ "${CONDA_STATUS}" == "PARTIAL" ]]; then
    echo "==> Found a leftover '${CONDA_ENV}' directory from an interrupted build."
    echo "    conda does not list it as an environment, and will refuse to write"
    echo "    over it. It has to be removed before the environment can be created."
    # No loop variable here: this text is pasted into a heredoc that the remote
    # shell expands when it writes the setup script, so a loop variable would be
    # expanded away to nothing. \${HOME} is expanded there, which is what we want.
    CLEAN_CMDS="conda env remove -n ${CONDA_ENV} -y > /dev/null 2>&1 || true
if [ -d \"\${HOME}/.conda/envs/${CONDA_ENV}\" ]; then
    echo \"==> Removing \${HOME}/.conda/envs/${CONDA_ENV}\"
    rm -rf \"\${HOME}/.conda/envs/${CONDA_ENV}\"
fi
if [ -d \"${CONDA_BASE}/envs/${CONDA_ENV}\" ]; then
    echo \"==> Removing ${CONDA_BASE}/envs/${CONDA_ENV}\"
    rm -rf \"${CONDA_BASE}/envs/${CONDA_ENV}\"
fi"
fi

echo "==> Conda environment '${CONDA_ENV}' will be built."
echo "    It will be built on a compute node with: srun ${SRUN_ARGS}"
if [[ -z "${SLURM_ACCOUNT:-}" ]]; then
    echo "    NOTE: SLURM_ACCOUNT is not set in config/remote.hpc.conf. Clusters that"
    echo "    require an account (e.g. Great Lakes) will reject the job."
fi
read -r -p "==> Create it? [y/N] " _reply
if [[ ! "${_reply}" =~ ^[yY]$ ]]; then
    exit 0
fi

ssh ${SSH_NOMUX} "${USER}@${SERVER}" bash 2>/dev/null << ENDSSH
set -euo pipefail

# Must live on SHARED storage: srun runs this on a compute node, which has its
# own local /tmp and cannot see a file written to /tmp on the login node.
SETUP_SCRIPT=\$(mktemp "\${HOME}/.${PACKAGE_NAME}_env_XXXXXX.sh")
trap 'rm -f "\${SETUP_SCRIPT}"' EXIT

cat > "\${SETUP_SCRIPT}" << INNEREOF
#!/bin/bash
# No 'set -u': conda's activation hooks (libblas_mkl_activate.sh and friends)
# read unset variables, which would abort the script at 'conda activate'.
set -eo pipefail
source "${CONDA_BASE}/etc/profile.d/conda.sh"
cd "${REPO_PATH}"
${CLEAN_CMDS}
echo "==> Creating conda environment '${CONDA_ENV}' from environment-hpc.yml..."
conda env create -f environment-hpc.yml
conda activate "${CONDA_ENV}"
echo "==> Installing package in editable mode..."

# Put the environment's own libstdc++ ahead of the system one. pip-installed
# wheels (numpy among them) are built against a newer GLIBCXX than the system
# /lib64/libstdc++.so.6 provides on Great Lakes, and without this numpy fails
# to import at all.
export LD_LIBRARY_PATH="\\\${CONDA_PREFIX}/lib:\\\${LD_LIBRARY_PATH:-}"
pip install -e . -q
${TEST_ENV}
echo "==> Running tests..."
pytest tests/
INNEREOF

if command -v srun > /dev/null 2>&1; then
    echo "==> Requesting a compute node (${SETUP_MEM}, ${SETUP_CPUS} CPUs, ${SETUP_TIME})..."
    srun ${SRUN_ARGS} bash "\${SETUP_SCRIPT}" 2>&1
else
    echo "==> srun not found; building on this node instead."
    bash "\${SETUP_SCRIPT}" 2>&1
fi
ENDSSH
