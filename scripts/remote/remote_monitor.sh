#!/bin/bash
# Monitor SLURM jobs with a single batched squeue call per poll interval.
#
# At startup, cleans remote_jobs.txt by removing any jobs no longer in squeue.
# With --group: extracts matching jobs into a group file after cleaning, then
# monitors that file. Multiple monitors can run on different groups in parallel.
#
# Usage:
#   bash scripts/remote/remote_monitor.sh                       # monitor all jobs
#   bash scripts/remote/remote_monitor.sh --group baseline      # monitor only baseline jobs
#   bash scripts/remote/remote_monitor.sh --interval 60         # custom poll interval (seconds)
set -euo pipefail

MAIN_JOBS_FILE="outputs/job_tracking/remote_jobs.txt"
INTERVAL=30
GROUP_FILTER=""

while [[ "${1:-}" == --* ]]; do
    case "${1}" in
        --interval)  INTERVAL="${2:?--interval requires a value}"; shift 2 ;;
        --group)     GROUP_FILTER="${2:?--group requires a value}"; shift 2 ;;
        *) echo "Unknown flag: ${1}"; exit 1 ;;
    esac
done

source config/remote.general.conf
: "${SERVER:?SERVER not set in remote.general.conf}"
: "${USER:?USER not set in remote.general.conf}"

if [[ ! -f "${MAIN_JOBS_FILE}" ]] || [[ ! -s "${MAIN_JOBS_FILE}" ]]; then
    echo "==> No pending jobs in ${MAIN_JOBS_FILE}."
    exit 0
fi

# --- Startup: clean remote_jobs.txt against squeue ---
echo "==> Checking squeue to clean ${MAIN_JOBS_FILE}..."
all_main_ids=()
while IFS= read -r line || [[ -n "${line}" ]]; do
    [[ -z "${line}" ]] && continue
    all_main_ids+=("${line%% *}")
done < "${MAIN_JOBS_FILE}"

ids_csv=$(IFS=,; echo "${all_main_ids[*]}")
active_at_startup=$(ssh "${USER}@${SERVER}" "squeue -j ${ids_csv} -h -o '%i'" 2>/dev/null < /dev/null | grep -E '^[0-9]+' || true)

printf '%s\n' "${active_at_startup}" > /tmp/_monitor_active.txt
awk 'NR==FNR{active[$1]=1; next} ($1 in active)' /tmp/_monitor_active.txt "${MAIN_JOBS_FILE}" > /tmp/_monitor_clean.txt
n_before=${#all_main_ids[@]}
n_after=$(wc -l < /tmp/_monitor_clean.txt | tr -d ' ')
mv /tmp/_monitor_clean.txt "${MAIN_JOBS_FILE}"
echo "==> Cleaned ${MAIN_JOBS_FILE}: ${n_before} → ${n_after} jobs ($(( n_before - n_after )) completed/cancelled removed)"

if [[ ! -s "${MAIN_JOBS_FILE}" ]]; then
    echo "==> No pending jobs remaining."
    exit 0
fi

# --- Extract group file if --group given ---
if [[ -n "${GROUP_FILTER}" ]]; then
    JOBS_FILE="outputs/job_tracking/group_${GROUP_FILTER}.txt"
    matched=()
    while IFS= read -r line || [[ -n "${line}" ]]; do
        [[ -z "${line}" ]] && continue
        label="${line#* }"
        [[ "${label}" == *"${GROUP_FILTER}"* ]] && matched+=("${line}")
    done < "${MAIN_JOBS_FILE}"

    if [[ ${#matched[@]} -eq 0 ]]; then
        echo "==> No jobs matching group '${GROUP_FILTER}' found."
        exit 0
    fi

    printf '%s\n' "${matched[@]}" > "${JOBS_FILE}"
    echo "==> Extracted ${#matched[@]} jobs for group '${GROUP_FILTER}' → ${JOBS_FILE}"
else
    JOBS_FILE="${MAIN_JOBS_FILE}"
fi

echo "==> Monitoring ${JOBS_FILE} (interval: ${INTERVAL}s, Ctrl+C to stop)"
echo ""

START_TIME=$(date +%s)
n_completed_total=0

while true; do
    job_ids=()
    job_lines=()
    while IFS= read -r line || [[ -n "${line}" ]]; do
        [[ -z "${line}" ]] && continue
        job_ids+=("${line%% *}")
        job_lines+=("${line}")
    done < "${JOBS_FILE}"

    if [[ ${#job_ids[@]} -eq 0 ]]; then
        ELAPSED=$(( $(date +%s) - START_TIME ))
        ELAPSED_FMT=$(printf "%02d:%02d:%02d" $((ELAPSED/3600)) $((ELAPSED%3600/60)) $((ELAPSED%60)))
        echo "==> All monitored jobs completed. Total time: ${ELAPSED_FMT}"
        break
    fi

    # Single batched squeue call — skip poll if SSH fails
    ids_csv=$(IFS=,; echo "${job_ids[*]}")
    ssh_out=$(ssh "${USER}@${SERVER}" "squeue -j ${ids_csv} -h -o '%i %T'" < /dev/null 2>/dev/null) || {
        echo "[$(date +%H:%M:%S)] WARNING: SSH connection failed — skipping poll, retrying in ${INTERVAL}s"
        sleep "${INTERVAL}"
        continue
    }
    active_ids=$(echo "${ssh_out}" | grep -E '^[0-9]+' || true)

    pending_lines=()
    remaining_file_lines=()
    completed_ids=()
    n_running=0; n_pending_slurm=0
    n_completed_this_poll=0

    for i in "${!job_ids[@]}"; do
        job_id="${job_ids[$i]}"
        status=$(echo "${active_ids}" | awk -v id="${job_id}" '$1==id {print $2}')
        if [[ -n "${status}" ]]; then
            pending_lines+=("  ${job_id}: ${status}")
            remaining_file_lines+=("${job_lines[$i]}")
            [[ "${status}" == "RUNNING" ]]  && (( n_running++ ))       || true
            [[ "${status}" == "PENDING" ]]  && (( n_pending_slurm++ )) || true
        else
            completed_ids+=("${job_id}")
            (( n_completed_this_poll++ )) || true
        fi
    done

    # Update group file
    printf '%s\n' "${remaining_file_lines[@]:-}" > "${JOBS_FILE}"

    # Update main file if monitoring a group file
    if [[ "${JOBS_FILE}" != "${MAIN_JOBS_FILE}" && ${#completed_ids[@]} -gt 0 ]]; then
        printf '%s\n' "${completed_ids[@]}" > /tmp/_monitor_completed.txt
        awk 'NR==FNR{done[$1]=1; next} !($1 in done)' /tmp/_monitor_completed.txt "${MAIN_JOBS_FILE}" > /tmp/_monitor_main_remaining.txt
        mv /tmp/_monitor_main_remaining.txt "${MAIN_JOBS_FILE}"
    fi

    n_completed_total=$(( n_completed_total + n_completed_this_poll ))
    ELAPSED=$(( $(date +%s) - START_TIME ))
    ELAPSED_FMT=$(printf "%02d:%02d:%02d" $((ELAPSED/3600)) $((ELAPSED%3600/60)) $((ELAPSED%60)))

    echo "[${ELAPSED_FMT}] Running: ${n_running}  Queued: ${n_pending_slurm}  Still active: ${#pending_lines[@]}  Completed so far: ${n_completed_total}"

    if [[ ${#pending_lines[@]} -eq 0 ]]; then
        echo "==> All monitored jobs completed. Total time: ${ELAPSED_FMT}"
        break
    fi
    echo ""
    sleep "${INTERVAL}"
done
