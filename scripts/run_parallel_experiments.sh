#!/usr/bin/env bash
# Parallel orchestrator: splits a TRQB rerun summary across the GPUs visible
# to this container and runs each lane sequentially under its own pinned GPU.
#
# Usage:
#   TRQB_FAILED_SUMMARY=logs/container/<id>-rerun.tsv \
#       bash scripts/run_parallel_experiments.sh
#
# The lanes share the .venv via the host mount; setup-env runs once up front
# and aggregate runs once at the end so both happen exactly once. Each lane
# gets its own RUN_ID suffix (`-laneN`) so log files never collide.

set -uo pipefail

ROOT="${TRQB_ROOT:-$(pwd)}"
PYTHON="${TRQB_PYTHON:-$ROOT/.venv/bin/python}"
LOG_DIR="$ROOT/logs/container"
RERUN_TSV="${TRQB_FAILED_SUMMARY:?TRQB_FAILED_SUMMARY must point to a rerun summary}"

mkdir -p "$LOG_DIR"
cd "$ROOT"

export PATH="/usr/local/cuda/bin:$PATH"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PYTHONUNBUFFERED=1
[ -z "${HOME:-}" ] || [ "$HOME" = "/" ] && export HOME="$ROOT"

BASE_ID="$(date +%Y%m%d-%H%M%S)"
ORCH_LOG="$LOG_DIR/$BASE_ID-orch.log"
exec > >(tee -a "$ORCH_LOG") 2>&1

echo "[$(date -Is)] parallel-orch BASE_ID=$BASE_ID rerun=$RERUN_TSV"

# Enumerate physical GPUs the container has been granted.
mapfile -t GPUS < <(nvidia-smi --query-gpu=index --format=csv,noheader | tr -d ' ')
N_GPUS=${#GPUS[@]}
if [ "$N_GPUS" -lt 1 ]; then
    echo "no GPUs visible" >&2
    exit 1
fi
echo "[$(date -Is)] detected $N_GPUS GPU(s): ${GPUS[*]}"

# Pull the list of experiments to run from the rerun TSV (same filter rule as
# run_container_experiments.sh).
mapfile -t STEPS < <(awk -F'\t' '$2 != 0 && $1 != "step" && $1 != "setup-env" && $1 != "aggregate" { print $1 }' "$RERUN_TSV")
N_STEPS=${#STEPS[@]}
if [ "$N_STEPS" -eq 0 ]; then
    echo "no steps to run in $RERUN_TSV"
    exit 0
fi
echo "[$(date -Is)] $N_STEPS step(s) to dispatch across $N_GPUS lane(s)"

# Run setup-env once synchronously before forking — both lanes share .venv.
echo "[$(date -Is)] START setup-env"
if ! bash "$ROOT/scripts/setup_container.sh" > "$LOG_DIR/$BASE_ID-setup-env.out" 2> "$LOG_DIR/$BASE_ID-setup-env.err"; then
    echo "[$(date -Is)] FAIL  setup-env" >&2
    tail -40 "$LOG_DIR/$BASE_ID-setup-env.err" >&2
    exit 1
fi
echo "[$(date -Is)] OK    setup-env"

# Round-robin assignment: lane i gets steps i, i+N, i+2N, ...
declare -A LANE_TSV
declare -A LANE_PID
for i in "${!GPUS[@]}"; do
    lane_tsv="$LOG_DIR/$BASE_ID-lane$i.tsv"
    LANE_TSV[$i]="$lane_tsv"
    printf "step\tstatus\tstdout\tstderr\n" > "$lane_tsv"
done
for j in "${!STEPS[@]}"; do
    lane=$(( j % N_GPUS ))
    printf "%s\t1\t/dev/null\t/dev/null\n" "${STEPS[$j]}" >> "${LANE_TSV[$lane]}"
done

# Launch each lane.
for i in "${!GPUS[@]}"; do
    gpu="${GPUS[$i]}"
    lane_tsv="${LANE_TSV[$i]}"
    lane_id="${BASE_ID}-lane${i}"
    echo "[$(date -Is)] launching lane$i on GPU $gpu with $(($(wc -l < "$lane_tsv") - 1)) steps"
    (
        export CUDA_VISIBLE_DEVICES="$gpu"
        export TRQB_RUN_ID="$lane_id"
        export TRQB_FAILED_SUMMARY="$lane_tsv"
        export TRQB_SKIP_SETUP=1
        export TRQB_SKIP_AGGREGATE=1
        bash "$ROOT/scripts/run_container_experiments.sh"
    ) > "$LOG_DIR/$lane_id.log" 2>&1 &
    LANE_PID[$i]=$!
done

# Wait for all lanes; record exit status of each.
overall=0
for i in "${!GPUS[@]}"; do
    if wait "${LANE_PID[$i]}"; then
        echo "[$(date -Is)] lane$i (GPU ${GPUS[$i]}) OK"
    else
        rc=$?
        echo "[$(date -Is)] lane$i (GPU ${GPUS[$i]}) FAIL rc=$rc" >&2
        overall=$rc
    fi
done

# Final aggregate runs once on a single GPU (pick the first available).
echo "[$(date -Is)] START aggregate"
CUDA_VISIBLE_DEVICES="${GPUS[0]}" "$PYTHON" main.py --task aggregate \
    > "$LOG_DIR/$BASE_ID-aggregate.out" 2> "$LOG_DIR/$BASE_ID-aggregate.err"
agg_rc=$?
if [ "$agg_rc" -eq 0 ]; then
    echo "[$(date -Is)] OK    aggregate"
else
    echo "[$(date -Is)] FAIL  aggregate rc=$agg_rc" >&2
    overall=$agg_rc
fi

echo "[$(date -Is)] done overall=$overall"
exit "$overall"
