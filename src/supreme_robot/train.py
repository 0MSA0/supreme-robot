"""Entry point: `python -m supreme_robot [options]`, or under torchrun
for multi-GPU training. All options: --help."""

import os
import time

import datasets
import torch

from .checkpoints import check_resume_matches, load_latest_checkpoint
from .config import CHECKPOINT_ROOT, model_config_for, parse_args
from .device import get_device
from .generate import test_text
from .gpt_model import SupremeGPTModel
from .streaming_data_loader import (
    create_streaming_dataloader,
    dataset_parts,
    get_tokenizer,
    load_text_stream,
    mix_shares,
)
from .trainer import (
    count_steps_per_epoch,
    param_groups_for_weight_decay,
    train_model,
    warmup_cosine_schedule,
)


def main(argv=None):
    # Parse first, so a typo fails before any GPU or network setup
    args = parse_args(argv)
    model_config = model_config_for(args)
    rank, local_rank, world_size = setup_distributed()
    log = print if rank == 0 else lambda *a, **k: None  # only rank 0 prints

    checkpoint_dir = CHECKPOINT_ROOT / args.run_name
    log(f"Run '{args.run_name}', model {args.model}, dataset {args.dataset}, "
        f"checkpoints in {checkpoint_dir}")

    # 1. Batch: how many micro-batches make up one optimizer step
    context_length = model_config["context_length"]
    tokens_per_micro_step = args.micro_batch_size * context_length * world_size
    grad_accum_steps = max(1, round(args.total_batch_tokens / tokens_per_micro_step))
    log(f"Gradient accumulation: {grad_accum_steps} micro-batches -> "
        f"{grad_accum_steps * tokens_per_micro_step} tokens per optimizer step")

    # 2. Resume: every rank loads the newest checkpoint of the run itself
    resume_checkpoint = load_latest_checkpoint(checkpoint_dir)
    if resume_checkpoint is not None:
        check_resume_matches(resume_checkpoint, model_config, args, verbose=rank == 0)

    # 3. Data
    tokenizer = get_tokenizer()
    assert tokenizer.n_vocab == model_config["vocab_size"]

    parts = dataset_parts(args.dataset)
    if len(parts) > 1:
        shares, counts = mix_shares(parts, log)
        log("Mix: " + ", ".join(f"{p} {n:,} documents ({s:.0%})"
                                for p, n, s in zip(parts, counts, shares)))

    def make_loader(split, dataset, num_workers):
        return create_streaming_dataloader(
            hf_stream=load_text_stream(split, dataset, seed=args.shuffle_seed, log=log),
            tokenizer=tokenizer,
            batch_size=args.micro_batch_size,
            max_length=context_length,
            stride=context_length,
            drop_last=split == "train",
            num_workers=num_workers,
            rank=rank,
            world_size=world_size,
            seed=args.shuffle_seed,
            buffer_size=args.shuffle_buffer_size,
        )

    train_loader = make_loader("train", args.dataset, num_workers=args.num_workers)
    # A mix is validated on each part separately (val/<part>/loss), so the
    # values stay comparable with runs on a single dataset
    val_loader = (make_loader("validation", args.dataset, num_workers=1) if len(parts) == 1
                  else {p: make_loader("validation", p, num_workers=1) for p in parts})

    # 4. LR schedule: needs the total number of optimizer steps
    steps_per_epoch = (
        args.steps_per_epoch
        or (resume_checkpoint or {}).get("steps_per_epoch")
        or count_steps(train_loader, grad_accum_steps, local_rank, world_size, log)
    )
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = min(args.warmup_steps, total_steps // 10)
    log(f"{steps_per_epoch} optimizer steps per epoch, {total_steps} in total, "
        f"{warmup_steps} warmup steps")

    # 5. Model and optimizer
    model = SupremeGPTModel(model_config)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"Model {args.model}: {n_params / 1e6:.1f}M parameters")

    optimizer = torch.optim.AdamW(
        param_groups_for_weight_decay(model, args.weight_decay), lr=args.lr
    )
    lr_scheduler = warmup_cosine_schedule(optimizer, warmup_steps, total_steps, args.min_lr_ratio)

    # 6. Train. Everything below is logged to wandb.
    wandb_config = {
        **vars(args),
        "world_size": world_size,
        "grad_accum_steps": grad_accum_steps,
        "effective_batch_tokens": grad_accum_steps * tokens_per_micro_step,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "effective_warmup_steps": warmup_steps,
        "n_params": n_params,
        "model_config": model_config,
    }
    stop_at = job_stop_time(args.stop_margin)
    if stop_at is not None:
        log(f"Job ends at {time.ctime(stop_at + args.stop_margin)}: will save and "
            f"stop {args.stop_margin} s before.")

    finished = train_model(
        model,
        optimizer,
        lr_scheduler,
        torch.nn.CrossEntropyLoss(),
        train_loader,
        args.epochs,
        args.wandb_project,
        wandb_config,
        checkpoint_dir,
        val_loader=val_loader,
        grad_accum_steps=grad_accum_steps,
        steps_per_epoch=steps_per_epoch,
        resume_checkpoint=resume_checkpoint,
        compile_model=not args.no_compile,
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        max_grad_norm=args.max_grad_norm,
        # Lets a resume and test_text rebuild exactly this model
        extra_checkpoint_state={"model_config": model_config, "args": vars(args)},
        checkpoint_every=args.checkpoint_every or None,
        stop_at=stop_at,
    )
    del resume_checkpoint  # free the CPU copy before test_text

    if not finished:
        if rank == 0:
            report_unfinished(args.run_name, log)
    elif rank == 0:
        test_text("Hello I am", checkpoint_dir)


def job_stop_time(margin):
    """Unix time at which to save and stop: margin seconds before the job's
    end (env JOB_END_TIME), or None if the end is unknown."""
    end = os.environ.get("JOB_END_TIME", "").strip()
    if not end.isdigit():
        return None
    return int(end) - margin


def mark_unfinished():
    """Tell slurmScript.sh that training stopped for the time limit and the
    job should be requeued: create the file named by env UNFINISHED_MARKER.
    A crash never gets here, so it is never requeued. Returns whether the
    job script will requeue the job (marker set, AUTO_REQUEUE not 0)."""
    marker = os.environ.get("UNFINISHED_MARKER", "").strip()
    if not marker or os.environ.get("AUTO_REQUEUE", "1").strip() == "0":
        return False
    open(marker, "w").close()
    return True


def report_unfinished(run_name, log):
    """Rank 0: after a stop for the time limit, request the requeue and say
    how the run continues."""
    if mark_unfinished():
        log("Not finished: the job script requeues this job, which continues "
            "the run when it starts again.")
    else:
        # A new job gets a new SLURM job ID, so the run name must be given
        log(f"Not finished. To continue, submit the same command again, with "
            f"--run-name {run_name}.")


def setup_distributed():
    """(rank, local_rank, world_size). torchrun sets these per process;
    without torchrun it is a single process."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))

    if rank != 0:
        # Keep the SLURM log readable: only rank 0 shows HF info and progress bars
        datasets.logging.set_verbosity_error()
        datasets.disable_progress_bars()

    if world_size > 1:
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        torch.distributed.init_process_group(
            backend="nccl" if torch.cuda.is_available() else "gloo"
        )
        if rank == 0:
            print(f"Distributed training: world_size={world_size}")

    return rank, local_rank, world_size


def count_steps(train_loader, grad_accum_steps, local_rank, world_size, log):
    # A streaming dataset doesn't know its length: count it with one pass.
    # Stored in every checkpoint, so a resume skips this.
    log("Counting optimizer steps per epoch (one pass over the data)...")
    return count_steps_per_epoch(
        train_loader, grad_accum_steps, get_device(local_rank), world_size > 1
    )
