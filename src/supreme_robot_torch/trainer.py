import math
from contextlib import nullcontext

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
import wandb

from .checkpoints import save_checkpoint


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


def count_steps_per_epoch(train_loader, grad_accum_steps, device, distributed):
    """Count optimizer steps in one epoch by running through the data once
    (tokenization only, no GPU work). Ranks stop together when the first one
    runs out (see train_model), so the minimum over ranks counts."""
    if hasattr(train_loader.dataset, "set_epoch"):
        train_loader.dataset.set_epoch(0)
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
        totals[0] += F.cross_entropy(logits, targets, reduction="sum")
        totals[1] += (logits.argmax(dim=-1) == targets).sum()
        totals[2] += targets.numel()

    if distributed:
        dist.all_reduce(totals)

    model.train(was_training)
    n_tokens = max(totals[2].item(), 1.0)
    return totals[0].item() / n_tokens, totals[1].item() / n_tokens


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
):
    distributed = world_size > 1 and dist.is_available() and dist.is_initialized()
    is_main = not distributed or rank == 0

    # Get device (each rank trains on its own GPU when distributed)
    if distributed and torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        # Use PyTorch 2.9 or newer for stable mps results
        major, minor = map(int, torch.__version__.split(".")[:2])
        if (major, minor) >= (2, 9):
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device("cpu")

    if distributed:
        print(f"[rank {rank}/{world_size}] Using {device} device.")
    else:
        print(f"Using {device} device.")

    model.to(device)

    # Resume: load states after model.to(device), so the optimizer state
    # lands on the same device as the parameters.
    start_epoch, global_step, next_version, wandb_run_id = 0, 0, 0, None
    if resume_checkpoint is not None:
        model.load_state_dict(resume_checkpoint["model_state_dict"])
        optimizer.load_state_dict(resume_checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(resume_checkpoint["scheduler_state_dict"])
        start_epoch = resume_checkpoint["epoch"] + 1
        global_step = resume_checkpoint["global_step"]
        next_version = resume_checkpoint["version"] + 1
        wandb_run_id = resume_checkpoint.get("wandb_run_id")
        if is_main:
            print(
                f"Resumed from checkpoint v{resume_checkpoint['version']} "
                f"(epoch {resume_checkpoint['epoch']} done, step {global_step})."
            )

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

    if start_epoch >= num_epochs and is_main:
        print(f"All {num_epochs} epochs already trained; nothing to do.")

    with run:
        for epoch in range(start_epoch, num_epochs):
            if hasattr(train_loader.dataset, "set_epoch"):
                train_loader.dataset.set_epoch(epoch)

            model.train()
            optimizer.zero_grad(set_to_none=True)
            batches = iter(train_loader)
            micro_step = 0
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
                        stats[1] += (logits.argmax(dim=-1) == targets).float().mean()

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

            # Micro-batches left over at the end of the epoch (fewer than
            # grad_accum_steps) are dropped.
            optimizer.zero_grad(set_to_none=True)

            if val_loader is not None:
                val_loss, val_accuracy = evaluate(
                    model, val_loader, device, amp_enabled, distributed
                )
                if is_main:
                    print(f"Epoch {epoch}: val loss {val_loss:.4f}, "
                          f"perplexity {math.exp(min(val_loss, 20)):.2f}")
                run.log({
                    "val/loss": val_loss,
                    "val/perplexity": math.exp(min(val_loss, 20)),
                    "val/accuracy": val_accuracy,
                    "epoch": epoch,
                }, step=global_step)

            if is_main:
                path = save_checkpoint(checkpoint_dir, next_version, {
                    "version": next_version,
                    "epoch": epoch,
                    "global_step": global_step,
                    "steps_per_epoch": steps_per_epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "wandb_run_id": run.id,
                })
                print(f"Saved checkpoint {path}")
            next_version += 1

            # Nobody starts the next epoch before the checkpoint is written
            if distributed:
                dist.barrier()

    if distributed:
        dist.barrier()
        dist.destroy_process_group()
