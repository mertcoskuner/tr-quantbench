#!/usr/bin/env bash
set -uo pipefail

# nvcc lives here but is not on the default container PATH.
export PATH="/usr/local/cuda/bin:$PATH"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"

ROOT="${TRQB_ROOT:-$(pwd)}"
PYTHON="${TRQB_PYTHON:-$ROOT/.venv/bin/python}"
LOG_DIR="$ROOT/logs/container"
# TRQB_RUN_ID lets a parallel orchestrator give each lane a distinct id so
# their log files don't collide; otherwise we fall back to a fresh timestamp.
RUN_ID="${TRQB_RUN_ID:-$(date +%Y%m%d-%H%M%S)}"
SUMMARY="$LOG_DIR/$RUN_ID-summary.tsv"
FAILED_SUMMARY="${TRQB_FAILED_SUMMARY:-}"
# Set by the parallel orchestrator: setup-env runs once before the lanes fork
# and aggregate runs once after they join, so individual lanes skip both.
SKIP_SETUP="${TRQB_SKIP_SETUP:-0}"
SKIP_AGGREGATE="${TRQB_SKIP_AGGREGATE:-0}"

mkdir -p "$LOG_DIR"
cd "$ROOT"

if [ -z "${HOME:-}" ] || [ "$HOME" = "/" ]; then
    export HOME="$ROOT"
fi
export PYTHONUNBUFFERED=1

if [ ! -x "$PYTHON" ] && command -v python3 >/dev/null 2>&1; then
    PYTHON="$(command -v python3)"
fi

if [ ! -x "$PYTHON" ]; then
    echo "Python not found or not executable: $PYTHON" >&2
    exit 1
fi

run_step() {
    local name="$1"
    shift

    local out="$LOG_DIR/$RUN_ID-$name.out"
    local err="$LOG_DIR/$RUN_ID-$name.err"

    echo "[$(date -Is)] START $name"
    "$@" >"$out" 2>"$err"
    local status=$?
    echo -e "$name\t$status\t$out\t$err" >>"$SUMMARY"

    if [ "$status" -eq 0 ]; then
        echo "[$(date -Is)] OK    $name"
    else
        echo "[$(date -Is)] FAIL  $name status=$status"
        tail -40 "$err" || true
    fi

    return 0
}

# dispatch_step <name> — knows how to run any single named step.
# Step name conventions:
#   check-cuda
#   tokenizer-<model_short>
#   baseline-<model_short>
#   core-gptq-<calibration>      → llama  + gptq
#   ext-awq-<calibration>        → llama  + awq
#   ext2-gptq-<calibration>      → qwen   + gptq
#   ext3-awq-<calibration>       → qwen   + awq
#   aggregate
dispatch_step() {
    local name="$1"
    case "$name" in
        check-cuda)
            run_step check-cuda "$PYTHON" scripts/check_cuda_env.py
            ;;
        tokenizer-llama)
            run_step tokenizer-llama "$PYTHON" main.py \
                --task tokenizer --model llama-3.1-8b-instruct
            ;;
        tokenizer-qwen)
            run_step tokenizer-qwen "$PYTHON" main.py \
                --task tokenizer --model qwen-2.5-7b-instruct
            ;;
        baseline-llama)
            run_step baseline-llama "$PYTHON" main.py \
                --task baseline --model llama-3.1-8b-instruct \
                --evaluations belebele perplexity mmlu
            ;;
        baseline-qwen)
            run_step baseline-qwen "$PYTHON" main.py \
                --task baseline --model qwen-2.5-7b-instruct \
                --evaluations belebele perplexity mmlu
            ;;
        core-gptq-*)
            local cal="${name#core-gptq-}"
            run_step "$name" "$PYTHON" main.py \
                --task quant_eval --model llama-3.1-8b-instruct --method gptq \
                --calibration "$cal" --evaluations belebele perplexity mmlu
            ;;
        ext-awq-*)
            local cal="${name#ext-awq-}"
            run_step "$name" "$PYTHON" main.py \
                --task quant_eval --model llama-3.1-8b-instruct --method awq \
                --calibration "$cal" --evaluations belebele perplexity mmlu
            ;;
        ext2-gptq-*)
            local cal="${name#ext2-gptq-}"
            run_step "$name" "$PYTHON" main.py \
                --task quant_eval --model qwen-2.5-7b-instruct --method gptq \
                --calibration "$cal" --evaluations belebele perplexity mmlu
            ;;
        ext3-awq-*)
            local cal="${name#ext3-awq-}"
            run_step "$name" "$PYTHON" main.py \
                --task quant_eval --model qwen-2.5-7b-instruct --method awq \
                --calibration "$cal" --evaluations belebele perplexity mmlu
            ;;
        aggregate)
            run_step aggregate "$PYTHON" main.py --task aggregate
            ;;
        *)
            echo "Unknown step: $name" >&2
            return 1
            ;;
    esac
}

# Full pipeline mirrors slurm/submit_all.sh.
ALL_STEPS=(
    check-cuda
    tokenizer-llama
    tokenizer-qwen
    baseline-llama
    baseline-qwen
    core-gptq-english
    core-gptq-multilingual
    core-gptq-turkish
    ext-awq-english
    ext-awq-multilingual
    ext-awq-turkish
    ext2-gptq-english
    ext2-gptq-multilingual
    ext2-gptq-turkish
    ext3-awq-english
    ext3-awq-multilingual
    ext3-awq-turkish
    aggregate
)

echo -e "step\tstatus\tstdout\tstderr" >"$SUMMARY"
echo "TR-QuantBench container experiment run: $RUN_ID"
echo "root=$ROOT"
echo "python=$PYTHON"

# Always rebuild the env first so quantization packages get their CUDA kernels,
# regardless of whether this is a fresh run or a TRQB_FAILED_SUMMARY rerun.
if [ "$SKIP_SETUP" != "1" ]; then
    run_step setup-env bash "$ROOT/scripts/setup_container.sh"
fi

if [ -n "$FAILED_SUMMARY" ]; then
    if [ ! -f "$FAILED_SUMMARY" ]; then
        echo "Failed summary not found: $FAILED_SUMMARY" >&2
        exit 1
    fi

    # Any non-zero, non-setup row from the prior summary becomes a rerun target.
    failed_steps="$(awk -F'\t' '$2 != 0 && $1 != "step" && $1 != "setup-env" { print $1 }' "$FAILED_SUMMARY")"
    if [ -z "$failed_steps" ]; then
        echo "No failed experiments found in: $FAILED_SUMMARY"
        exit 0
    fi

    echo "rerun_failed_from=$FAILED_SUMMARY"
    for step in $failed_steps; do
        dispatch_step "$step"
    done

    # Re-aggregate so the new results land in the combined output. Skipped when
    # the parallel orchestrator wants to aggregate once after all lanes finish.
    if [ "$SKIP_AGGREGATE" != "1" ]; then
        dispatch_step aggregate
    fi
    echo "Summary: $SUMMARY"
    cat "$SUMMARY"
    exit 0
fi

for step in "${ALL_STEPS[@]}"; do
    # ALL_STEPS includes aggregate at the end; honor SKIP_AGGREGATE.
    if [ "$step" = "aggregate" ] && [ "$SKIP_AGGREGATE" = "1" ]; then
        continue
    fi
    dispatch_step "$step"
done

echo "Summary: $SUMMARY"
cat "$SUMMARY"
