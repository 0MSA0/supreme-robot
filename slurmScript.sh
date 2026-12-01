#!/bin/bash
#SBATCH --job-name=gpt2-hpo
#SBATCH --partition=gpu1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/hpo-%A_%a.out
#SBATCH --error=logs/hpo-%A_%a.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs weights

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"

case "$TASK_ID" in
    0)
        BATCH_SIZE=4
        LEARNING_RATE=1e-4
        VALIDATION_STEPS=40
        ;;
    1)
        BATCH_SIZE=4
        LEARNING_RATE=1.5e-4
        VALIDATION_STEPS=40
        ;;
    2)
        BATCH_SIZE=8
        LEARNING_RATE=1e-4
        VALIDATION_STEPS=20
        ;;
    3)
        BATCH_SIZE=8
        LEARNING_RATE=1.5e-4
        VALIDATION_STEPS=20
        ;;
    *)
        echo "Unknown array task: $TASK_ID"
        exit 1
        ;;
esac

RUN_NAME="hpo-${TASK_ID}-b${BATCH_SIZE}-lr${LEARNING_RATE}"
WEIGHTS_PATH="weights/${RUN_NAME}.pth"

if ! command -v uv >/dev/null 2>&1; then
    if [ -x "$HOME/.local/bin/uv" ]; then
        export PATH="$HOME/.local/bin:$PATH"
    else
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="$HOME/.local/bin:$PATH"
    fi
fi

uv sync
uv run supreme-robot \
    --epochs 1 \
    --max-tokens 5000000 \
    --validation-steps "$VALIDATION_STEPS" \
    --batch-size "$BATCH_SIZE" \
    --learning-rate "$LEARNING_RATE" \
    --wandb-project "supreme-robot-hpo" \
    --wandb-run-name "$RUN_NAME" \
    --save-path "$WEIGHTS_PATH" \
    "$@"
