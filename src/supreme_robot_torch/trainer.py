import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
import wandb


def train_model(
    model,
    optimizer,
    scheduler,
    criterion,
    train_loader,
    num_epochs,
    wandb_project_name,
    wandb_config,
    save_path,
    use_amp=True,         # bf16 autocast -> Tensor Cores + FlashAttention
    compile_model=False,  # optional torch.compile
    rank=0,
    world_size=1,
    local_rank=0,
):
    distributed = world_size > 1 and dist.is_available() and dist.is_initialized()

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

    # Only rank 0 reports to wandb; other ranks use a disabled run.
    if distributed and rank != 0:
        run = wandb.init(project=wandb_project_name, config=config, mode="disabled")
    else:
        run = wandb.init(project=wandb_project_name, config=config)
    with run:
        global_step = 0
        for epoch in range(num_epochs):
            model.train()
            for step, (in_batch, out_batch) in enumerate(train_loader):
                in_batch = in_batch.to(device, non_blocking=True)
                out_batch = out_batch.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)

                # bf16 needs no GradScaler (same exponent range as fp32)
                with torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled
                ):
                    out_predicted = fwd_model(in_batch)
                    logits = out_predicted.view(-1, out_predicted.size(-1))
                    targets = out_batch.view(-1)
                    loss = criterion(logits, targets)  # autocast runs CE in fp32

                loss.backward()
                optimizer.step()

                with torch.no_grad():
                    predictions = torch.argmax(logits, dim=-1)
                    accuracy = (predictions == targets).float().mean().item()

                # Average loss/accuracy across ranks so the logged values are
                # global means, not just rank 0's shard. (Tensors live on the
                # rank's device: NCCL requires GPU tensors, gloo uses CPU.)
                loss_value = loss.item()
                if distributed:
                    loss_t = torch.tensor(loss_value, device=device)
                    acc_t = torch.tensor(accuracy, device=device)
                    dist.all_reduce(loss_t)
                    dist.all_reduce(acc_t)
                    loss_value = loss_t.item() / world_size
                    accuracy = acc_t.item() / world_size

                vram_gb = (
                    torch.cuda.memory_allocated(device) / (1024**3)
                    if device.type == "cuda"
                    else 0.0
                )

                run.log({
                    "train/loss": loss_value,
                    "train/accuracy": accuracy,
                    "train/learning_rate": optimizer.param_groups[0]["lr"],
                    "system/vram_allocated_gb": vram_gb,
                    "epoch": epoch,
                })

                global_step += 1

            scheduler.step()

        run.finish()

        if not distributed or rank == 0:
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                },
                save_path,
            )

        if distributed:
            dist.barrier()
            dist.destroy_process_group()
