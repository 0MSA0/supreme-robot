#!/bin/bash
#SBATCH --job-name=gpt2-hpo
#SBATCH --partition=gpu1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
# Keep in sync with GPUS below
#SBATCH --gres=gpu:4
#SBATCH --time=01:00:00
#SBATCH --output=logs/hpo-%j.out
#SBATCH --error=logs/hpo-%j.err

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs

GPUS=${GPUS:-4}

if ! command -v uv >/dev/null 2>&1; then
    if [ -x "$HOME/.local/bin/uv" ]; then
        export PATH="$HOME/.local/bin:$PATH"
    else
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="$HOME/.local/bin:$PATH"
    fi
fi

uv sync

# One SLURM task owns all GPUs; torchrun spawns the DDP ranks.
uv run torchrun --nproc_per_node="${GPUS}" --module supreme_robot_torch
