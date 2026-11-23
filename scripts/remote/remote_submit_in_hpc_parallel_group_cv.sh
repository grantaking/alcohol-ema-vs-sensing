#!/bin/bash
# TO MANUALLY CHECK
#   - Job script content (SBATCH directives, conda activation, python command) is correct
#   - N_OUTER_FOLD_GROUPS.txt is sourced correctly and N_OUTER_FOLD_GROUPS is non-zero
#   - All remote paths are constructed correctly
#
# Run ON THE REMOTE SERVER — called by remote_run_group_cv_all.sh --parallel via SSH.
# Reads N_OUTER_FOLD_GROUPS.txt from individual_ppts_dir to determine the number of groups,
# writes one SLURM job script per group index, submits it, and prints one
# "<job_id> <label>" line per submission.
set -euo pipefail

FEATURES=""
METHOD=""
MODEL_TYPE=""
INDIVIDUAL_PPTS_DIR=""
OUTPUT_DIR=""
SLURM_TIME=""
SLURM_NCPUS=""
SLURM_MEM=""
SLURM_GPUS=0
SLURM_PARTITION=""
SLURM_QOS=""
SLURM_ACCOUNT=""
REPO_DIR=""
CONDA_BASE=""
CONDA_ENV=""
LOG_DIR=""
JOBS_DIR=""
REPO_NAME=""
RAY_TMPDIR=""

while [[ "${1:-}" == --* ]]; do
    case "${1}" in
        --features)            FEATURES="${2}";            shift 2 ;;
        --method)              METHOD="${2}";              shift 2 ;;
        --model-type)          MODEL_TYPE="${2}";          shift 2 ;;
        --individual-ppts-dir) INDIVIDUAL_PPTS_DIR="${2}"; shift 2 ;;
        --output-dir)          OUTPUT_DIR="${2}";          shift 2 ;;
        --slurm-time)          SLURM_TIME="${2}";          shift 2 ;;
        --slurm-ncpus)         SLURM_NCPUS="${2}";         shift 2 ;;
        --slurm-mem)           SLURM_MEM="${2}";           shift 2 ;;
        --slurm-gpus)          SLURM_GPUS="${2}";          shift 2 ;;
        --slurm-partition)     SLURM_PARTITION="${2}";     shift 2 ;;
        --slurm-qos)           SLURM_QOS="${2}";           shift 2 ;;
        --slurm-account)       SLURM_ACCOUNT="${2}";       shift 2 ;;
        --repo-dir)            REPO_DIR="${2}";            shift 2 ;;
        --conda-base)          CONDA_BASE="${2}";          shift 2 ;;
        --conda-env)           CONDA_ENV="${2}";           shift 2 ;;
        --log-dir)             LOG_DIR="${2}";             shift 2 ;;
        --jobs-dir)            JOBS_DIR="${2}";            shift 2 ;;
        --repo-name)           REPO_NAME="${2}";           shift 2 ;;
        --ray-tmpdir)          RAY_TMPDIR="${2}";          shift 2 ;;
        *) echo "Unknown flag: ${1}" >&2; exit 1 ;;
    esac
done

: "${FEATURES:?--features is required}"
: "${METHOD:?--method is required}"
: "${MODEL_TYPE:?--model-type is required}"
: "${INDIVIDUAL_PPTS_DIR:?--individual-ppts-dir is required}"
: "${REPO_DIR:?--repo-dir is required}"

mkdir -p "${JOBS_DIR}" "${LOG_DIR}" "${OUTPUT_DIR}"

PPTS_TAG=$(basename "${INDIVIDUAL_PPTS_DIR}")
FEATURES_SAFE="${FEATURES//+/_}"

# Read N_OUTER_FOLD_GROUPS from the text file produced by save_individual_tasks.py
N_OUTER_FOLD_GROUPS_FILE="${REPO_DIR}/${INDIVIDUAL_PPTS_DIR}/N_OUTER_FOLD_GROUPS.txt"
if [[ ! -f "${N_OUTER_FOLD_GROUPS_FILE}" ]]; then
    echo "ERROR: ${N_OUTER_FOLD_GROUPS_FILE} not found. Run save_individual_tasks.py first." >&2
    exit 1
fi
# File format: N_OUTER_FOLD_GROUPS=5
source "${N_OUTER_FOLD_GROUPS_FILE}"
: "${N_OUTER_FOLD_GROUPS:?N_OUTER_FOLD_GROUPS not set in ${N_OUTER_FOLD_GROUPS_FILE}}"

for group_i in $(seq 0 $((N_OUTER_FOLD_GROUPS - 1))); do
    script="${JOBS_DIR}/job_${PPTS_TAG}_${FEATURES_SAFE}_${METHOD}_${MODEL_TYPE}_group_${group_i}.sh"
    {
        echo "#!/bin/bash"
        echo "#SBATCH --job-name=${REPO_NAME}"
        echo "#SBATCH --time=${SLURM_TIME}"
        echo "#SBATCH --cpus-per-task=${SLURM_NCPUS}"
        echo "#SBATCH --mem=${SLURM_MEM}"
        echo "#SBATCH --output=${LOG_DIR}/%j.out"
        echo "#SBATCH --error=${LOG_DIR}/%j.err"
        if [[ -n "${SLURM_ACCOUNT:-}" ]]; then
            echo "#SBATCH --account=${SLURM_ACCOUNT}"
        fi
        if [[ "${SLURM_GPUS}" -gt 0 ]]; then
            echo "#SBATCH --partition=${SLURM_PARTITION}"
            echo "#SBATCH --gres=gpu:${SLURM_GPUS}"
            if [[ -n "${SLURM_QOS:-}" ]]; then
                echo "#SBATCH --qos=${SLURM_QOS}"
            fi
        fi
        echo ""
        echo "source ${CONDA_BASE}/etc/profile.d/conda.sh"
        echo "conda activate ${CONDA_ENV}"
        echo "cd ${REPO_DIR}"
        echo ""
        echo "mkdir -p ${RAY_TMPDIR}"
        echo "PYTHONUNBUFFERED=1 python -m scripts.experiments.group_cv_experiment \\"
        echo "    --features '${FEATURES}' \\"
        echo "    --method ${METHOD} \\"
        echo "    --model-type ${MODEL_TYPE} \\"
        echo "    --individual-ppts-dir ${INDIVIDUAL_PPTS_DIR} \\"
        echo "    --test-group ${group_i} \\"
        echo "    --output-dir ${OUTPUT_DIR} \\"
        echo "    --ray-tmpdir ${RAY_TMPDIR} \\"
        echo "    --n-cpus ${SLURM_NCPUS}"
    } > "${script}"
    job_id=$(sbatch "${script}" | awk '{print $NF}')
    echo "${job_id} scripts.experiments.group_cv_experiment --features ${FEATURES} --method ${METHOD} --model-type ${MODEL_TYPE} --individual-ppts-dir ${INDIVIDUAL_PPTS_DIR} --test-group ${group_i}"
done
