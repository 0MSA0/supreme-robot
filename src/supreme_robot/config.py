"""Paths, model sizes and command-line arguments."""

import argparse
import os
from pathlib import Path

from .streaming_data_loader import DEFAULT_PRETRAIN_DATASET, PRETRAIN_DATASETS, dataset_parts

_REPO_ROOT = Path(__file__).resolve().parents[2]

# Each run writes its checkpoints into its own folder CHECKPOINT_ROOT/<run name>
CHECKPOINT_ROOT = Path(os.environ.get("CHECKPOINT_ROOT", _REPO_ROOT / "checkpoints"))

# Pretrained GPT-2 small weights; test_text falls back to these
WEIGHTS_PATH = _REPO_ROOT / "weights" / "gpt2-small-124M.pth"


# Model sizes, selected with --model
_GPT2_BASE = {
    "vocab_size": 50257,     # GPT-2 tokenizer (tiktoken "gpt2")
    "context_length": 1024,
    "temperature": 1.0,
    "drop_rate": 0.1,        # --drop-rate overrides it
    "qkv_bias": True,
}
MODEL_CONFIGS = {
    "gpt2-small":  {**_GPT2_BASE, "emb_dim": 768,  "n_layers": 12, "n_heads": 12},
    "gpt2-medium": {**_GPT2_BASE, "emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    "gpt2-large":  {**_GPT2_BASE, "emb_dim": 1280, "n_layers": 36, "n_heads": 20},
    "gpt2-xl":     {**_GPT2_BASE, "emb_dim": 1600, "n_layers": 48, "n_heads": 25},
}

# JENSEN-GPT presets, modelled on Amazon Ergo: hybrid attention with 3 local
# sliding-window RoPE layers, then 1 global NoPE layer; per-head Q/K RMSNorm
# in every layer; RMSNorm instead of LayerNorm in the residual stream;
# non-gated ReLU^2 feed-forward network
_JENSEN_GPT_BASE = {
    **_GPT2_BASE,
    "context_length": 2048,
    "qkv_bias": False,
    "norm": "rmsnorm",
    "ffn": "relu2",
    # No dropout: FlexAttention (sliding-window layers) has no attention
    # dropout, and pre-training on a lot of data doesn't need it
    "drop_rate": 0.0,
    "pos_encoding": "rope_nope",
    "sliding_window": 512,   # tokens a local layer attends to (including itself)
    "global_every": 4,       # every 4th layer is global / NoPE
    "rope_theta": 10_000.0,
}
MODEL_CONFIGS.update({
    "jensen-gpt-small":  {**_JENSEN_GPT_BASE, "emb_dim": 768,  "n_layers": 12, "n_heads": 12},
    "jensen-gpt-medium": {**_JENSEN_GPT_BASE, "emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    "jensen-gpt-large":  {**_JENSEN_GPT_BASE, "emb_dim": 1280, "n_layers": 36, "n_heads": 20},
    "jensen-gpt-xl":     {**_JENSEN_GPT_BASE, "emb_dim": 1600, "n_layers": 48, "n_heads": 25},
})


def default_run_name():
    # The SLURM job ID is the same on all ranks and kept by a requeued job
    return os.environ.get("SLURM_JOB_ID") or "local"


def dataset_name(name):
    """argparse type of --dataset: one dataset or a mix ("a+b")."""
    try:
        dataset_parts(name)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None
    return name


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="supreme_robot",
        description="Pre-train a GPT model (single GPU, or DDP under torchrun).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    run = p.add_argument_group("run")
    run.add_argument("--run-name", default=default_run_name(),
                     help="checkpoint folder name under CHECKPOINT_ROOT; use the same "
                          "name again to resume a run; defaults to the SLURM job ID")
    run.add_argument("--wandb-project", default="supreme-robot-torch")
    run.add_argument("--checkpoint-every", type=int, default=0,
                     help="also save a mid-epoch checkpoint every N optimizer steps "
                          "(0: only at the end of each epoch and before the time "
                          "limit); only the newest mid-epoch checkpoint is kept")
    run.add_argument("--stop-margin", type=int, default=600,
                     help="seconds before the job's end time (env JOB_END_TIME, "
                          "Unix time, set by slurmScript.sh) to save a checkpoint "
                          "and stop; must cover one optimizer step plus the save")

    model = p.add_argument_group("model")
    model.add_argument("--model", choices=MODEL_CONFIGS, default="gpt2-small")
    model.add_argument("--drop-rate", type=float, default=None,
                       help="dropout; default: the model preset's value")

    train = p.add_argument_group("training")
    train.add_argument("--epochs", type=int, default=1,
                       help="total epochs; a resume continues up to this")
    train.add_argument("--lr", type=float, default=6e-4, help="peak LR (after warmup)")
    train.add_argument("--min-lr-ratio", type=float, default=0.1,
                       help="cosine decays to lr * min_lr_ratio")
    train.add_argument("--warmup-steps", type=int, default=100,
                       help="capped at 10%% of all optimizer steps")
    train.add_argument("--total-batch-tokens", type=int, default=2**19,
                       help="tokens per optimizer step over all GPUs: the batch "
                            "size the optimizer sees")
    train.add_argument("--micro-batch-size", type=int, default=32,
                       help="sequences per GPU per forward pass (memory only; "
                            "gradient accumulation makes up the rest)")
    train.add_argument("--weight-decay", type=float, default=0.1)
    train.add_argument("--max-grad-norm", type=float, default=1.0)
    train.add_argument("--steps-per-epoch", type=int, default=None,
                       help="skip counting the data once at the start")
    train.add_argument("--no-compile", action="store_true", help="disable torch.compile")

    data = p.add_argument_group("data")
    data.add_argument("--dataset", type=dataset_name, default=DEFAULT_PRETRAIN_DATASET,
                      help=f"pre-training dataset: {', '.join(PRETRAIN_DATASETS)} (local "
                           "copy from DATA_DIR, else streamed from the Hugging Face Hub); "
                           "or a mix like fineweb-edu+dolma, read document by document "
                           "in proportion to the parts' sizes (needs DATA_DIR)")
    data.add_argument("--num-workers", type=int, default=2, help="DataLoader workers")
    data.add_argument("--shuffle-seed", type=int, default=69420)
    data.add_argument("--shuffle-buffer-size", type=int, default=10000)
    return p.parse_args(argv)


def model_config_for(args):
    cfg = dict(MODEL_CONFIGS[args.model])
    if args.drop_rate is not None:
        cfg["drop_rate"] = args.drop_rate
    return cfg
