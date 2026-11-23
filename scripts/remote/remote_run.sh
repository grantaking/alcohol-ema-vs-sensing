#!/bin/bash
# Usage: ./scripts/remote_run.sh [--cpu] [--slurm-time HH:MM:SS] [-o output_subdir] <python_module> [args...]
# Example: ./scripts/remote_run.sh --cpu --slurm-time 2:00:00 -o autogluon scripts.experiments.autogluon_holdout_group
# Use --cpu to override SLURM_GPUS=0 (CPU-only job, ignores GPU config).
# Use --slurm-time to override SLURM_TIME from remote.hpc.conf.
set -euo pipefail

FORCE_CPU=false
SLURM_TIME_OVERRIDE=""
OUTPUT_SUBDIR=""

while true; do
    case "${1:-}" in
        --cpu)        FORCE_CPU=true; shift ;;
        --slurm-time) SLURM_TIME_OVERRIDE="${2:?--slurm-time requires a value}"; shift 2 ;;
        -o)           OUTPUT_SUBDIR="${2:?-o requires an argument}"; shift 2 ;;
        *)            break ;;
    esac
done

PYTHON_MODULE="${1:?Usage: $0 [-o output_subdir] <python_module> [args...]}"
shift
PYTHON_ARGS="${*:-}"

source config/remote.general.conf

# Commands sent over a heredoc fail (exit 254, no output) through a reused
# multiplexed SSH session on clusters whose MFA runs a session wrapper, so
# force a fresh connection for these. Argument-form calls (remote_monitor.sh,
# remote_push_data.sh) are multiplex-safe and deliberately left alone.
SSH_NOMUX="-o ControlMaster=no -o ControlPath=none"
source config/remote.hpc.conf

: "${SERVER:?SERVER not set in remote.general.conf}"
: "${USER:?USER not set in remote.general.conf}"
: "${REMOTE_DIR:?REMOTE_DIR not set in remote.general.conf}"
: "${CONDA_BASE:?CONDA_BASE not set in remote.general.conf}"
: "${CONDA_ENV:?CONDA_ENV not set in remote.general.conf}"
: "${GIT_REPO:?GIT_REPO not set in remote.general.conf}"
: "${SLURM_TIME:?SLURM_TIME not set in remote.hpc.conf}"
: "${SLURM_NCPUS:?SLURM_NCPUS not set in remote.hpc.conf}"
: "${SLURM_MEM:?SLURM_MEM not set in remote.hpc.conf}"
: "${SLURM_GPUS:?SLURM_GPUS not set in remote.hpc.conf}"

# --cpu / --slurm-time flags override config
if [[ "${FORCE_CPU}" == "true" ]]; then
    SLURM_GPUS=0
fi
if [[ -n "${SLURM_TIME_OVERRIDE}" ]]; then
    SLURM_TIME="${SLURM_TIME_OVERRIDE}"
fi

# Account is required on some clusters (e.g. UM Great Lakes) and unused on others
ACCOUNT_DIRECTIVE=""
if [[ -n "${SLURM_ACCOUNT:-}" ]]; then
    ACCOUNT_DIRECTIVE="#SBATCH --account=${SLURM_ACCOUNT}"
fi

# Build optional GPU SBATCH directives (omitted entirely for CPU-only jobs)
GPU_DIRECTIVES=""
if [[ "${SLURM_GPUS}" -gt 0 ]]; then
    GPU_DIRECTIVES="#SBATCH --partition=${SLURM_PARTITION}
#SBATCH --gres=gpu:${SLURM_GPUS}"
    # Longleaf requires a QoS for GPU jobs; Great Lakes does not have one
    if [[ -n "${SLURM_QOS:-}" ]]; then
        GPU_DIRECTIVES="${GPU_DIRECTIVES}
#SBATCH --qos=${SLURM_QOS}"
    fi
fi

REPO_NAME=$(basename "${GIT_REPO}" .git)
REPO_DIR="${REMOTE_DIR}/${REPO_NAME}"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
# Suffix keeps job scripts distinct when several are submitted in the same
# second, which happens throughout a sweep once SSH is multiplexed.
JOB_SCRIPT="${REMOTE_DIR}/jobs/job_${TIMESTAMP}_${RANDOM}.sh"
LOG_DIR="${REMOTE_DIR}/logs"
OUTPUT_DIR="${REMOTE_DIR}/outputs${OUTPUT_SUBDIR:+/${OUTPUT_SUBDIR}}"

echo "==> Submitting SLURM job on ${USER}@${SERVER}: python -m ${PYTHON_MODULE} ${PYTHON_ARGS}"

# This script is called once per submitted job — 500+ times for a repeated-CV
# sweep — so it must be able to reuse a multiplexed SSH connection. Commands
# sent over a heredoc fail through a reused session on an MFA cluster, so the
# remote script is base64-encoded and passed as an ARGUMENT instead, which
# multiplexes fine and sidesteps quoting entirely. With ControlMaster enabled
# (see README §1b) a whole sweep then costs one authentication, not 500.
REMOTE_SCRIPT=$(cat << ENDSSH
set -euo pipefail
mkdir -p "${REMOTE_DIR}/jobs" "${LOG_DIR}" "${OUTPUT_DIR}"

cat > "${JOB_SCRIPT}" << INNEREOF
#!/bin/bash
#SBATCH --job-name=${REPO_NAME}
#SBATCH --time=${SLURM_TIME}
#SBATCH --cpus-per-task=${SLURM_NCPUS}
#SBATCH --mem=${SLURM_MEM}
#SBATCH --output=${LOG_DIR}/%j.out
#SBATCH --error=${LOG_DIR}/%j.err
${ACCOUNT_DIRECTIVE}
${GPU_DIRECTIVES}

source ${CONDA_BASE}/etc/profile.d/conda.sh
conda activate ${CONDA_ENV}
cd ${REPO_DIR}

# Put the environment's own libstdc++ ahead of the system one. pip-installed
# wheels (numpy among them) are built against a newer GLIBCXX than the system
# /lib64/libstdc++.so.6 provides on Great Lakes, and without this numpy fails
# to import at all.
export LD_LIBRARY_PATH="\\\${CONDA_PREFIX}/lib:\\\${LD_LIBRARY_PATH:-}"

# Pin thread counts to the SLURM allocation. Torch and the BLAS libraries size
# their thread pools from the visible core count, which on a shared node is the
# whole machine (36 cores) rather than this job's cgroup. Left alone they
# oversubscribe the allocation and thrash, which costs far more wall time than
# the models themselves. SLURM_NCPUS is what --cpus-per-task requested above.
export OMP_NUM_THREADS=${SLURM_NCPUS}
export MKL_NUM_THREADS=${SLURM_NCPUS}
export OPENBLAS_NUM_THREADS=${SLURM_NCPUS}
export NUMEXPR_NUM_THREADS=${SLURM_NCPUS}

echo "==> Running ${PYTHON_MODULE}..."
PYTHONUNBUFFERED=1 python -m ${PYTHON_MODULE} ${PYTHON_ARGS} --output-dir ${OUTPUT_DIR}
INNEREOF

sbatch "${JOB_SCRIPT}" | awk '{print \$NF}'
ENDSSH
)

REMOTE_PAYLOAD=$(printf '%s' "${REMOTE_SCRIPT}" | base64 | tr -d '\n')
JOB_ID=$(ssh "${USER}@${SERVER}" "echo ${REMOTE_PAYLOAD} | base64 -d | bash" \
    2>/dev/null < /dev/null) || { echo "==> Job submission failed"; exit 1; }
JOB_ID=$(echo "${JOB_ID}" | tr -d '[:space:]')
if [[ ! "${JOB_ID}" =~ ^[0-9]+$ ]]; then
    echo "==> Job submission failed: sbatch did not return a job ID (got: '${JOB_ID}')"
    exit 1
fi

echo "==> Job submitted — ID: ${JOB_ID}"

# Append to jobs file so remote_monitor.sh can track it (even across sessions)
JOBS_FILE="outputs/job_tracking/remote_jobs.txt"
mkdir -p "$(dirname "${JOBS_FILE}")"
echo "${JOB_ID} ${PYTHON_MODULE}${PYTHON_ARGS:+ ${PYTHON_ARGS}}" >> "${JOBS_FILE}"
echo "==> Appended to ${JOBS_FILE}. Run bash scripts/remote/remote_monitor.sh to resume monitoring later."

# Offer to monitor this job inline
read -r -p "==> Monitor this job until completion? [y/N] " _reply
if [[ "${_reply}" =~ ^[yY]$ ]]; then
    bash scripts/remote/remote_monitor.sh "${JOB_ID}"
fi
