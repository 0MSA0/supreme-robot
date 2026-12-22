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
# Requeued jobs keep their job ID: append instead of overwriting the logs
#SBATCH --open-mode=append
#SBATCH --requeue

# One-time setup on the LOGIN node (compute nodes may have no internet):
#   curl -LsSf https://astral.sh/uv/install.sh | sh   # if uv is missing
#   uv sync                                            # Python + packages
#   uv run wandb login                                 # API key -> ~/.netrc
#   uv run python -m supreme_robot.download_data <workspace>/data
#   (select datasets: --pretrain wikitext tinystories fineweb-edu dolma|all,
#    --finetune small alpaca alpaca-original ultrachat smoltalk|all)
#
# Submit: everything after the script name goes to the training program
# (list all options: uv run python -m supreme_robot --help).
# Resources are set with sbatch options, not by editing this file:
#   DATA_DIR=<workspace>/data sbatch slurmScript.sh --lr 3e-4 --run-name hpo-lr3e-4
#   DATA_DIR=<workspace>/data sbatch slurmScript.sh --dataset tinystories --run-name stories
#   DATA_DIR=<workspace>/data sbatch --time=24:00:00 --gres=gpu:8 \
#       slurmScript.sh --model gpt2-medium --micro-batch-size 16 --run-name medium
# Multi-node: --nodes plus --gres per node, on a partition with that many nodes:
#   DACHS:        sbatch --partition=gpu1 --nodes=4 --gres=gpu:1 slurmScript.sh ...
#   bwUniCluster: sbatch --partition=gpu_h100 --nodes=2 --gres=gpu:4 slurmScript.sh ...
# Instruction fine-tuning instead of pre-training: set ENTRY (options: uv run
# python -m supreme_robot.finetune --help), e.g. starting from run "medium":
#   DATA_DIR=<workspace>/data ENTRY=supreme_robot.finetune sbatch slurmScript.sh \
#       --base medium --dataset alpaca --run-name sft-medium
# Same --run-name again resumes that run (default: the job ID, i.e. a new run).
# Shortly before --time runs out (--stop-margin, default 10 min) training saves
# a checkpoint and stops. The job then requeues itself (same job ID, options
# and run name) and continues from that checkpoint when it starts again. A
# crash is not requeued. Slurm limits how often a job is requeued (DACHS:
# MaxBatchRequeue = 5); past that, submit again with the same --run-name.
# Environment variables (passed on to the job):
#   AUTO_REQUEUE      0 = don't requeue, stop after the time limit (default 1)
#   DATA_DIR          local dataset and tokenizer (filled by download_data);
#                     required when the node has no internet
#   CHECKPOINT_ROOT   where run folders go (default: <repo>/checkpoints); must
#                     be on a filesystem all nodes see (home or a workspace)

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"

# One DDP rank per GPU Slurm gave us on each node (follows --gres)
GPUS=${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L | wc -l)}
NNODES=${SLURM_NNODES:-1}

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

# The job's end time (Unix time): training saves and stops --stop-margin
# seconds before it. Newer Slurm sets SLURM_JOB_END_TIME, else ask squeue.
JOB_END_TIME=${SLURM_JOB_END_TIME:-}
if [ -z "$JOB_END_TIME" ] && [ -n "${SLURM_JOB_ID:-}" ]; then
    end=$(squeue -h -j "$SLURM_JOB_ID" -o %e 2>/dev/null || true)
    JOB_END_TIME=$(date -d "$end" +%s 2>/dev/null || true)
fi
export JOB_END_TIME
[ -n "$JOB_END_TIME" ] || echo "Warning: job end time unknown, no save before the time limit."

# Rendezvous: torchrun on every node meets the one on the first node.
# Port from the job ID, so two jobs sharing a node don't collide.
RDZV_HOST=$(scontrol show hostnames "${SLURM_JOB_NODELIST:-$(hostname)}" 2>/dev/null | head -n 1)
RDZV_HOST=${RDZV_HOST:-$(hostname)}
RDZV_PORT=$((20000 + ${SLURM_JOB_ID:-0} % 20000))

echo "Job ${SLURM_JOB_ID:-?} (start $((${SLURM_RESTART_COUNT:-0} + 1))): ${NNODES} node(s) x ${GPUS} GPU(s), rendezvous ${RDZV_HOST}:${RDZV_PORT}, args: $*"

# Training creates this file when it stopped for the time limit (not when it
# finished or crashed, nor with AUTO_REQUEUE=0). In the submit dir, which every
# node sees: rank 0 may run on any node, this script only on the first.
export UNFINISHED_MARKER="$PWD/logs/.unfinished-${SLURM_JOB_ID:-local}"
rm -f "$UNFINISHED_MARKER"

# srun starts one task per node (all its GPUs and CPUs); torchrun in it spawns
# one DDP rank per GPU. --kill-on-bad-exit: if one node fails, end the job
# instead of leaving the others waiting in an allreduce.
# uv: --no-sync --offline uses the environment set up by 'uv sync' on the
# login node as it is: never resolves, downloads or writes to it (several
# nodes start at once).
srun --nodes="$NNODES" --ntasks-per-node=1 --cpus-per-task="${SLURM_CPUS_PER_TASK:-16}" \
    --kill-on-bad-exit=1 \
    uv run --no-sync --offline torchrun \
        --nnodes="$NNODES" \
        --nproc_per_node="$GPUS" \
        --rdzv_id="${SLURM_JOB_ID:-local}" \
        --rdzv_backend=c10d \
        --rdzv_endpoint="${RDZV_HOST}:${RDZV_PORT}" \
        --module "${ENTRY:-supreme_robot}" "$@"

# Reached only if training exited cleanly (set -e ends the script on a crash).
if [ -f "$UNFINISHED_MARKER" ]; then
    rm -f "$UNFINISHED_MARKER"
    if [ -z "${SLURM_JOB_ID:-}" ]; then
        echo "Not finished; not a Slurm job, so nothing to requeue."
    elif scontrol requeue "$SLURM_JOB_ID"; then
        echo "Not finished: job $SLURM_JOB_ID requeued, it continues when it starts again."
    else
        echo "error: requeue failed (limit reached?). Submit again with the same --run-name." >&2
        exit 1
    fi
fi
