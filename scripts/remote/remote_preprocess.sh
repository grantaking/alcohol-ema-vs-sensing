#!/bin/bash
# Runs the preprocessing pipeline on the cluster, from your laptop.
#
# The pipeline itself (scripts/preprocessing/run_preprocessing.sh) is entirely
# repo-relative and the R packages it needs are in environment-hpc.yml, so it
# runs on the cluster unmodified. This wrapper just picks the right node.
#
# The work runs on a COMPUTE NODE via srun, not the login node: the sensor join
# and the per-participant task export are memory-hungry and will be killed by
# the login-node limits.
#
# Source CSVs must be in place on the cluster at the paths declared under
# 'files:' in config/data_config.yml (data/*/source/...), relative to the repo
# root there. Symlinks are fine.
#
# Usage:
#   bash scripts/remote/remote_preprocess.sh [--reset] [--eda]
#                                            [--target COL] [--ppts-dir DIR] [--only-tasks]
#                                            [--time HH:MM:SS] [--mem 64G] [--cpus N]
#
#   --reset       clear existing processed outputs first, without prompting
#   --eda         also render the EDA reports (quarto) after preprocessing
#   --target COL  outcome column for the y files, overriding columns.target in
#                 the data config. Must be one of outcomes_available.
#   --ppts-dir D  where step 6 writes (default data/combined/individual_ppts).
#                 Give each outcome its own directory and they coexist rather
#                 than overwriting each other; pass the same path to
#                 remote_run_autogluon_*.sh via --ppts-dirs.
#   --only-tasks  run step 6 alone, reusing the combined CSV from a previous
#                 run. Steps 1-5 are outcome-independent, so this is the right
#                 mode for every outcome after the first. Implies no reset.
set -euo pipefail

DO_RESET=false
TARGET=""
PPTS_DIR=""
ONLY_TASKS=false
DO_EDA=false
TIME_OVERRIDE=""
MEM_OVERRIDE=""
CPUS_OVERRIDE=""

while [[ "${1:-}" == --* ]]; do
    case "${1}" in
        --reset) DO_RESET=true;        shift ;;
        --target)     TARGET="${2:?--target requires a value}";     shift 2 ;;
        --ppts-dir)   PPTS_DIR="${2:?--ppts-dir requires a value}"; shift 2 ;;
        --only-tasks) ONLY_TASKS=true;                              shift ;;
        --eda)   DO_EDA=true;          shift ;;
        --time)  TIME_OVERRIDE="${2}"; shift 2 ;;
        --mem)   MEM_OVERRIDE="${2}";  shift 2 ;;
        --cpus)  CPUS_OVERRIDE="${2}"; shift 2 ;;
        *) echo "Unknown flag: ${1}" >&2; exit 1 ;;
    esac
done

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

PREPROC_TIME="${TIME_OVERRIDE:-${SLURM_PREPROC_TIME:-04:00:00}}"
PREPROC_CPUS="${CPUS_OVERRIDE:-${SLURM_PREPROC_CPUS:-4}}"
PREPROC_MEM="${MEM_OVERRIDE:-${SLURM_PREPROC_MEM:-64G}}"
PREPROC_PARTITION="${SLURM_PREPROC_PARTITION:-}"

SRUN_ARGS="--time=${PREPROC_TIME} --cpus-per-task=${PREPROC_CPUS} --mem=${PREPROC_MEM}"
if [[ -n "${SLURM_ACCOUNT:-}" ]]; then
    SRUN_ARGS="${SRUN_ARGS} --account=${SLURM_ACCOUNT}"
fi
if [[ -n "${PREPROC_PARTITION}" ]]; then
    SRUN_ARGS="${SRUN_ARGS} --partition=${PREPROC_PARTITION}"
fi

REPO_NAME=$(basename "${GIT_REPO}" .git)
REPO_PATH="${REMOTE_DIR}/${REPO_NAME}"

# Source files declared under 'files:' in data_config.yml, space separated
SOURCE_LIST=$(awk '
    /^files:/ { in_files = 1; next }
    in_files && /^[^[:space:]#]/ { exit }
    in_files && /source\// {
        sub(/#.*/, "")
        sub(/^[[:space:]]*[A-Za-z0-9_]+:[[:space:]]*/, "")
        gsub(/[[:space:]]/, "")
        if (length($0)) printf "%s ", $0
    }
' config/data_config.yml)
: "${SOURCE_LIST:?No source files found under files: in config/data_config.yml}"

echo "==> Checking preprocessing prerequisites on ${USER}@${SERVER}..."

RAW=$(ssh ${SSH_NOMUX} "${USER}@${SERVER}" bash 2>/dev/null << ENDSSH
if [ ! -d "${REPO_PATH}" ]; then
    echo "NO_REPO"
    exit 0
fi
source "${CONDA_BASE}/etc/profile.d/conda.sh"
if ! conda env list | grep -q "^${CONDA_ENV}[[:space:]]"; then
    echo "NO_ENV"
    exit 0
fi
cd "${REPO_PATH}"
MISSING=""
for f in ${SOURCE_LIST}; do
    if [ ! -f "\${f}" ]; then
        echo "    missing: ${REPO_PATH}/\${f}"
        MISSING="yes"
    fi
done
if [ -n "\${MISSING}" ]; then
    echo "MISSING_SOURCE"
elif [ -f "data/combined/individual_ppts/.data_stamp" ] || \
     [ -n "\$(find data/ema/processed data/sensor/processed data/combined -maxdepth 1 -name '*.csv' 2>/dev/null)" ]; then
    echo "HAS_PROCESSED"
else
    echo "CLEAN"
fi
ENDSSH
) || { echo "==> SSH connection failed"; exit 1; }

STATUS=$(echo "${RAW}" | tail -1 | tr -d '[:space:]')

case "${STATUS}" in
    NO_REPO)
        echo "==> Repo not found at ${REPO_PATH}. Run scripts/remote/remote_setup.sh first."
        exit 1 ;;
    NO_ENV)
        echo "==> Conda environment '${CONDA_ENV}' not found on the cluster."
        echo "    Run scripts/remote/remote_check_conda.sh first."
        exit 1 ;;
    MISSING_SOURCE)
        echo "==> Source data files are missing on the cluster:"
        echo "${RAW}" | sed '$d'
        echo "    Put them there (or symlink them) at the paths declared under"
        echo "    'files:' in config/data_config.yml, relative to the repo root."
        exit 1 ;;
    HAS_PROCESSED)
        if [[ "${ONLY_TASKS}" == "true" ]]; then
            # --only-tasks deliberately reuses the combined CSV that steps 1-5
            # built; a reset would destroy exactly the input it needs.
            echo "==> --only-tasks: reusing the existing combined CSV, not resetting."
        else
            if [[ "${DO_RESET}" == "false" ]]; then
                read -r -p "==> Processed outputs already exist on the cluster. Reset and rerun? [y/N] " _reply
                if [[ ! "${_reply}" =~ ^[yY]$ ]]; then
                    echo "==> Aborting."
                    exit 0
                fi
            fi
            DO_RESET=true
        fi
        ;;
    CLEAN)
        if [[ "${ONLY_TASKS}" == "true" ]]; then
            echo "==> --only-tasks needs the combined CSV from steps 1-5, and the cluster"
            echo "    has no processed outputs. Run without --only-tasks first."
            exit 1
        fi
        : ;;
    *)
        echo "==> Could not determine preprocessing status (got: '${STATUS}')."
        exit 1 ;;
esac

# Flags forwarded to run_preprocessing.sh on the cluster. Built with explicit
# ifs rather than `[[ ... ]] && ...`, which returns non-zero when the test fails
# and would trip `set -e`.
PREPROC_ARGS=""
if [[ -n "${TARGET}" ]]; then
    PREPROC_ARGS="${PREPROC_ARGS} --target ${TARGET}"
fi
if [[ -n "${PPTS_DIR}" ]]; then
    PREPROC_ARGS="${PREPROC_ARGS} --ppts-dir ${PPTS_DIR}"
fi
if [[ "${ONLY_TASKS}" == "true" ]]; then
    PREPROC_ARGS="${PREPROC_ARGS} --only-tasks"
fi
if [[ -n "${PREPROC_ARGS}" ]]; then
    echo "==> Preprocessing args:${PREPROC_ARGS}"
fi

RESET_CMD=""
if [[ "${DO_RESET}" == "true" ]]; then
    RESET_CMD="echo \"==> Resetting previous outputs...\"
bash scripts/preprocessing/reset_preprocessing.sh"
fi

EDA_CMD=""
if [[ "${DO_EDA}" == "true" ]]; then
    EDA_CMD="echo \"==> Rendering EDA reports...\"
bash scripts/eda/run_eda.sh"
fi

echo "==> Running preprocessing on a compute node: srun ${SRUN_ARGS}"

ssh ${SSH_NOMUX} "${USER}@${SERVER}" bash 2>&1 << ENDSSH
set -eo pipefail

# Must live on SHARED storage: srun runs this on a compute node, which cannot
# see a file written to /tmp on the login node.
PREPROC_SCRIPT=\$(mktemp "\${HOME}/.alcoholmaml_preproc_XXXXXX.sh")
trap 'rm -f "\${PREPROC_SCRIPT}"' EXIT

cat > "\${PREPROC_SCRIPT}" << INNEREOF
#!/bin/bash
# No 'set -u': conda's activation hooks read unset variables.
set -eo pipefail
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"
cd "${REPO_PATH}"

# Put the environment's own libstdc++ ahead of the system one. pip-installed
# wheels (numpy among them) are built against a newer GLIBCXX than the system
# /lib64/libstdc++.so.6 provides on Great Lakes, and without this numpy fails
# to import at all.
export LD_LIBRARY_PATH="\\\${CONDA_PREFIX}/lib:\\\${LD_LIBRARY_PATH:-}"
${RESET_CMD}
echo "==> Running preprocessing pipeline..."
# stdin from /dev/null: the reset prompt inside run_preprocessing.sh is handled
# above, and there is no terminal attached to an srun step started over SSH.
bash scripts/preprocessing/run_preprocessing.sh ${PREPROC_ARGS} < /dev/null
${EDA_CMD}
INNEREOF

srun ${SRUN_ARGS} bash "\${PREPROC_SCRIPT}"
ENDSSH

echo "==> Done. Processed data is in ${REPO_PATH}/data/combined/individual_ppts/"
echo "    You do NOT need scripts/remote/remote_push_data.sh — the data is already"
echo "    on the cluster where the experiments read it."
