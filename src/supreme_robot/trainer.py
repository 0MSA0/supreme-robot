import datetime
import math
import os
import subprocess
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
import wandb

from .checkpoints import save_checkpoint, save_run_config
from .device import get_device


def param_groups_for_weight_decay(model, weight_decay):
    """Split parameters for AdamW: weight decay only on matrices (Linear
    weights, embeddings), not on biases or norm weights (all 1-D)."""
    decay, no_decay = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def warmup_cosine_schedule(optimizer, warmup_steps, total_steps, min_lr_ratio=0.1):
    """Per optimizer step: linear warmup, then cosine decay down to
    min_lr_ratio * lr. Past total_steps the LR stays at the minimum, so a
    slightly wrong step estimate does no harm."""

    def lr_factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        if step >= total_steps:
            return min_lr_ratio
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)


IGNORE_INDEX = -100  # targets with this value count for neither loss nor accuracy


def set_loader_epoch(loader, epoch):
    """New shuffle order per epoch: streaming datasets shuffle themselves, map
    datasets are shuffled by a DistributedSampler."""
    for obj in (loader.dataset, getattr(loader, "sampler", None)):
        set_epoch = getattr(obj, "set_epoch", None)
        if set_epoch is not None:
            set_epoch(epoch)


def count_steps_per_epoch(train_loader, grad_accum_steps, device, distributed):
    """Count optimizer steps in one epoch by running through the data once
    (tokenization only, no GPU work). Ranks stop together when the first one
    runs out (see train_model), so the minimum over ranks counts."""
    set_loader_epoch(train_loader, 0)
    n_batches = sum(1 for _ in train_loader)
    if distributed:
        t = torch.tensor(n_batches, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
        n_batches = int(t.item())
    return n_batches // grad_accum_steps


@torch.no_grad()
def evaluate(model, loader, device, amp_enabled, distributed):
    """Token-weighted mean loss and accuracy over the whole loader, averaged
    across all ranks. Uses the plain (non-DDP) model, so ranks may have
    different numbers of batches here."""
    was_training = model.training
    model.eval()

    totals = torch.zeros(3, device=device)  # loss sum, correct tokens, tokens
    for in_batch, out_batch in loader:
        in_batch = in_batch.to(device, non_blocking=True)
        out_batch = out_batch.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            logits = model(in_batch)
        logits = logits.float().view(-1, logits.size(-1))
        targets = out_batch.view(-1)
        counted = targets != IGNORE_INDEX
        totals[0] += F.cross_entropy(logits, targets, reduction="sum",
                                     ignore_index=IGNORE_INDEX)
        totals[1] += ((logits.argmax(dim=-1) == targets) & counted).sum()
        totals[2] += counted.sum()

    if distributed:
        dist.all_reduce(totals)

    model.train(was_training)
    n_tokens = max(totals[2].item(), 1.0)
    return totals[0].item() / n_tokens, totals[1].item() / n_tokens


def validation_metrics(model, val_loader, device, amp_enabled, distributed):
    """wandb metrics of the validation: val/loss, val/perplexity and
    val/accuracy. val_loader may also be a dict {part: loader} (a dataset
    mix): then each part gets its own val/<part>/... metrics, and val/... is
    the mean over the parts."""
    loaders = val_loader if isinstance(val_loader, dict) else {"": val_loader}
    metrics = {}
    losses, accuracies = [], []
    for part, loader in loaders.items():
        loss, accuracy = evaluate(model, loader, device, amp_enabled, distributed)
        losses.append(loss)
        accuracies.append(accuracy)
        if part:
            metrics.update(_val_metrics(f"val/{part}/", loss, accuracy))
    metrics.update(_val_metrics("val/", sum(losses) / len(losses),
                                sum(accuracies) / len(accuracies)))
    return metrics


def _val_metrics(prefix, loss, accuracy):
    return {f"{prefix}loss": loss, f"{prefix}perplexity": math.exp(min(loss, 20)),
            f"{prefix}accuracy": accuracy}


def _any_rank(flag, device, distributed):
    """True on every rank if flag is True on at least one rank."""
    if not distributed:
        return flag
    t = torch.tensor(int(flag), device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t.item())


def train_model(
    model,
    optimizer,
    scheduler,            # stepped once per optimizer step
    criterion,
    train_loader,
    num_epochs,           # total epochs, including ones done before a resume
    wandb_project_name,
    wandb_config,
    checkpoint_dir,
    val_loader=None,
    grad_accum_steps=1,
    steps_per_epoch=None,  # stored in checkpoints so a resume needn't recount
    resume_checkpoint=None,  # dict from load_latest_checkpoint, or None
    use_amp=True,         # bf16 autocast -> Tensor Cores + FlashAttention
    compile_model=False,  # optional torch.compile
    rank=0,
    world_size=1,
    local_rank=0,
    max_grad_norm=1.0,    # gradient clipping; None disables it
    log_interval=10,      # log (and sync loss/accuracy) every N optimizer steps
    extra_checkpoint_state=None,  # dict stored in every checkpoint (e.g. model config)
    checkpoint_every=None,  # also save mid-epoch every N optimizer steps
    stop_at=None,         # Unix time: save and stop at the first step after it
):
    """Returns True if all epochs are done, False if training stopped at
    stop_at (the newest checkpoint then continues it)."""
    distributed = world_size > 1 and dist.is_available() and dist.is_initialized()
    is_main = not distributed or rank == 0

    # Each rank trains on its own GPU when distributed
    device = get_device(local_rank)

    if distributed:
        print(f"[rank {rank}/{world_size}] Using {device} device.")
    else:
        print(f"Using {device} device.")

    model.to(device)

    # Resume: load states after model.to(device), so the optimizer state
    # lands on the same device as the parameters.
    start_epoch, global_step, next_version, wandb_run_id = 0, 0, 0, None
    resume_steps_in_epoch = 0  # optimizer steps of start_epoch already done
    if resume_checkpoint is not None:
        model.load_state_dict(resume_checkpoint["model_state_dict"])
        optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(resume_checkpoint["scheduler_state_dict"])
        global_step = resume_checkpoint["global_step"]
        next_version = resume_checkpoint["version"] + 1
        wandb_run_id = resume_checkpoint.get("wandb_run_id")
        # Checkpoints from before mid-epoch saving were all end-of-epoch
        if resume_checkpoint.get("epoch_complete", True):
            start_epoch = resume_checkpoint["epoch"] + 1
            where = f"epoch {resume_checkpoint['epoch']} done"
        else:
            start_epoch = resume_checkpoint["epoch"]
            resume_steps_in_epoch = resume_checkpoint["steps_in_epoch"]
            where = f"epoch {start_epoch}, {resume_steps_in_epoch} steps into it"
        if is_main:
            print(f"Resumed from checkpoint v{resume_checkpoint['version']} "
                  f"({where}, step {global_step}).")
            saved_world_size = resume_checkpoint.get("world_size", world_size)
            if resume_steps_in_epoch and saved_world_size != world_size:
                print(f"Warning: the checkpoint was saved with {saved_world_size} "
                      f"GPUs, this run has {world_size}. Each GPU reads another "
                      "part of the data now, so skipping the data already trained "
                      "on is only approximate for the rest of this epoch.")

    amp_enabled = use_amp and device.type == "cuda"
    if device.type == "cuda":
        # TF32 Tensor Cores for any remaining fp32 matmuls
        torch.set_float32_matmul_precision("high")

    # Wrap in DDP when distributed; `model` itself stays unwrapped so its
    # state_dict keys have no "_orig_mod." / "_ddp." prefixes when saved.
    train_module = model
    if distributed:
        device_ids = [local_rank] if device.type == "cuda" else None
        train_module = DistributedDataParallel(model, device_ids=device_ids)

    # compile goes around the DDP wrapper (recommended order by PyTorch)
    fwd_model = torch.compile(train_module) if compile_model else train_module

    config = dict(wandb_config)
    if distributed:
        config.update(world_size=world_size, rank=rank)

    # Only rank 0 reports to wandb; other ranks use a disabled run. After a
    # resume, rank 0 continues the same wandb run.
    if is_main:
        run = wandb.init(
            project=wandb_project_name,
            config=config,
            id=wandb_run_id,
            resume="allow" if wandb_run_id else None,
        )
    else:
        run = wandb.init(project=wandb_project_name, config=config, mode="disabled")

    if is_main:
        # The full configuration as readable JSON next to the checkpoints
        path = save_run_config(checkpoint_dir, {
            **config,
            "num_epochs": num_epochs,
            "log_interval": log_interval,
            "use_amp": use_amp,
            "compile_model": compile_model,
            "wandb_project": wandb_project_name,
            "wandb_run_id": run.id,
            "git_commit": _git_commit(),
            "started_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "resumed_from_version": (resume_checkpoint or {}).get("version"),
        })
        print(f"Saved run configuration {path}")

    if start_epoch >= num_epochs and is_main:
        print(f"All {num_epochs} epochs already trained; nothing to do.")

    def save(epoch, steps_in_epoch, epoch_complete):
        """Rank 0 writes the checkpoint; the others wait for it."""
        nonlocal next_version
        if is_main:
            path = save_checkpoint(checkpoint_dir, next_version, {
                **(extra_checkpoint_state or {}),
                "version": next_version,
                "epoch": epoch,
                "epoch_complete": epoch_complete,
                "steps_in_epoch": steps_in_epoch,
                "world_size": world_size,
                "global_step": global_step,
                "steps_per_epoch": steps_per_epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "wandb_run_id": run.id,
            }, partial=not epoch_complete)
            print(f"Saved checkpoint {path}")
        next_version += 1
        if distributed:
            dist.barrier()

    stopped = False  # True once stop_at has passed
    with run:
        for epoch in range(start_epoch, num_epochs):
            set_loader_epoch(train_loader, epoch)

            model.train()
            optimizer.zero_grad(set_to_none=True)
            batches = iter(train_loader)
            micro_step = 0

            # Resuming mid-epoch: the shuffle order depends only on seed and
            # epoch, so reading past the micro-batches already trained on
            # (tokenizing them, no GPU work) continues where the run stopped.
            steps_in_epoch = resume_steps_in_epoch if epoch == start_epoch else 0
            if steps_in_epoch:
                if is_main:
                    print(f"Skipping the {steps_in_epoch} optimizer steps of epoch "
                          f"{epoch} already trained...")
                for _ in range(steps_in_epoch * grad_accum_steps):
                    if next(batches, None) is None:
                        break
            # Loss/accuracy summed over the micro-batches of a logged step
            stats = torch.zeros(2, device=device)

            while True:
                batch = next(batches, None)

                # Ranks get different amounts of data. If one rank ran out,
                # all must stop together, or the others hang in DDP's allreduce.
                if distributed:
                    has_data = torch.tensor(int(batch is not None), device=device)
                    dist.all_reduce(has_data, op=dist.ReduceOp.MIN)
                    if has_data.item() == 0:
                        break
                elif batch is None:
                    break

                assert batch is not None  # all ranks had data, so this one did too
                in_batch, out_batch = batch
                in_batch = in_batch.to(device, non_blocking=True)
                out_batch = out_batch.to(device, non_blocking=True)

                last_micro_step = (micro_step + 1) % grad_accum_steps == 0
                log_this_step = global_step % log_interval == 0

                # Only sync gradients across ranks on the last micro-batch of
                # an optimizer step. (Even if a sync happened every time, the
                # result would be the same, just slower.)
                sync_ctx = (
                    train_module.no_sync()
                    if distributed and not last_micro_step
                    else nullcontext()
                )
                with sync_ctx:
                    # bf16 needs no GradScaler (same exponent range as fp32)
                    with torch.autocast(
                        device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled
                    ):
                        out_predicted = fwd_model(in_batch)
                        logits = out_predicted.view(-1, out_predicted.size(-1))
                        targets = out_batch.view(-1)
                        loss = criterion(logits, targets)  # autocast runs CE in fp32
                    # Scale so the accumulated gradient is the mean over micro-batches
                    (loss / grad_accum_steps).backward()
                micro_step += 1

                if log_this_step:
                    with torch.no_grad():
                        stats[0] += loss.detach().float()
                        counted = targets != IGNORE_INDEX
                        correct = (logits.argmax(dim=-1) == targets) & counted
                        stats[1] += correct.sum() / counted.sum().clamp(min=1)

                if not last_micro_step:
                    continue

                # Gradients are already averaged across ranks by DDP here, so
                # every rank computes the same norm and clips identically.
                grad_norm = None
                if max_grad_norm is not None:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), max_grad_norm
                    )

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                # Logging forces a GPU sync (.item()), so only do it every
                # log_interval steps. All ranks reach this point on the same
                # steps (they stop together, see above), so the all_reduce
                # below stays in step.
                if log_this_step:
                    stats /= grad_accum_steps
                    # Average across ranks so the logged values are global
                    # means, not just rank 0's shard.
                    if distributed:
                        dist.all_reduce(stats)
                        stats /= world_size
                    loss_value, accuracy_value = stats.tolist()

                    vram_gb = (
                        torch.cuda.memory_allocated(device) / (1024**3)
                        if device.type == "cuda"
                        else 0.0
                    )

                    metrics = {
                        "train/loss": loss_value,
                        "train/accuracy": accuracy_value,
                        # LR that was used for this step
                        "train/learning_rate": scheduler.get_last_lr()[0],
                        "system/vram_allocated_gb": vram_gb,
                        "epoch": epoch,
                    }
                    if grad_norm is not None:
                        # norm before clipping: shows how often clipping kicks in
                        metrics["train/grad_norm"] = grad_norm.item()
                    run.log(metrics, step=global_step)
                    stats.zero_()

                global_step += 1
                steps_in_epoch += 1

                # The clocks of the nodes may differ a little: stop when the
                # first rank sees the time is up, so all stop on the same step.
                time_up = stop_at is not None and _any_rank(
                    time.time() >= stop_at, device, distributed
                )
                if time_up or (checkpoint_every and global_step % checkpoint_every == 0):
                    save(epoch, steps_in_epoch, epoch_complete=False)
                if time_up:
                    if is_main:
                        print(f"Time limit near: stopped at step {global_step}.")
                    stopped = True
                    break

            if stopped:
                break  # no validation or end-of-epoch checkpoint

            # Micro-batches left over at the end of the epoch (fewer than
            # grad_accum_steps) are dropped.
            optimizer.zero_grad(set_to_none=True)

            if val_loader is not None:
                metrics = validation_metrics(model, val_loader, device, amp_enabled, distributed)
                if is_main:
                    for prefix in sorted(k[:-len("loss")] for k in metrics if k.endswith("/loss")):
                        loss = metrics[prefix + "loss"]
                        part = prefix[len("val/"):-1]
                        print(f"Epoch {epoch}: val loss{' ' + part if part else ''} "
                              f"{loss:.4f}, perplexity {math.exp(min(loss, 20)):.2f}")
                run.log({**metrics, "epoch": epoch}, step=global_step)

            # Nobody starts the next epoch before the checkpoint is written
            save(epoch, steps_in_epoch, epoch_complete=True)

    if distributed:
        dist.barrier()
        dist.destroy_process_group()
    return not stopped


def _git_commit():
    """Commit of the code that trains, with "-dirty" if there are uncommitted
    changes; None outside a git checkout."""
    repo = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True,
                                text=True, timeout=10, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               cwd=repo, capture_output=True, text=True, timeout=10,
                               check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return commit + ("-dirty" if dirty else "")
