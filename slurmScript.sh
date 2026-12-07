#!/bin/bash
#SBATCH --job-name=gpt2-train
#SBATCH --partition=gpu8
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:4
#SBATCH --time=01:00:00
# Slurm opens these files before the script runs, so logs/ must already exist:
# it is part of the repo (logs/.gitkeep). Submit from the repo root.
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# One-time setup on the LOGIN node (compute nodes may have no internet):
#   curl -LsSf https://astral.sh/uv/install.sh | sh   # if uv is missing
#   uv sync                                            # Python + packages
#   uv run wandb login                                 # API key -> ~/.netrc
#   uv run python -m supreme_robot.download_data <workspace>/data
#
# Submit: everything after the script name goes to the training program
# (list all options: uv run python -m supreme_robot --help).
# Resources are set with sbatch options, not by editing this file:
#   DATA_DIR=<workspace>/data sbatch slurmScript.sh --lr 3e-4 --run-name hpo-lr3e-4
#   DATA_DIR=<workspace>/data sbatch --time=24:00:00 --gres=gpu:8 \
#       slurmScript.sh --model gpt2-medium --micro-batch-size 16 --run-name medium
# Same --run-name again resumes that run (default: the job ID, i.e. a new run).
# Environment variables (passed on to the job):
#   DATA_DIR          local dataset; required when the node has no internet
#   CHECKPOINT_ROOT   where run folders go (default: <repo>/checkpoints)

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"

# One DDP rank per GPU Slurm gave us (follows --gres, no second setting)
GPUS=${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L | wc -l)}

export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
    echo "error: uv not found. Install it on the login node and run 'uv sync' there." >&2
    exit 1
fi

# Without internet: use the local dataset, keep HF from trying the Hub and
# log wandb offline (upload later with 'uv run wandb sync wandb/offline-run-*').
if curl -sS --head --max-time 10 https://huggingface.co >/dev/null 2>&1; then
    echo "Internet available on $(hostname)."
else
    echo "No internet on $(hostname): running offline."
    export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=offline
    if [ -z "${DATA_DIR:-}" ]; then
        echo "error: set DATA_DIR to the folder filled by supreme_robot.download_data." >&2
        exit 1
    fi
fi

echo "Job ${SLURM_JOB_ID:-?} on $(hostname): ${GPUS} GPU(s), args: $*"

# --frozen --offline: use the environment set up by 'uv sync' on the login
# node, never resolve or download anything here.
# One SLURM task owns all GPUs; torchrun spawns the DDP ranks.
uv run --frozen --offline torchrun --nproc_per_node="${GPUS}" --module supreme_robot "$@"
