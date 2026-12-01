import torch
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
    wandb_run_name=None,
    max_steps=None,
    max_tokens=None,
    validation_loader=None,
    validation_steps=50,
):
    if max_steps is not None and max_steps < 1:
        raise ValueError("max_steps must be at least 1")
    if max_tokens is not None and max_tokens < 1:
        raise ValueError("max_tokens must be at least 1")
    if max_steps is not None and max_tokens is not None:
        raise ValueError("Specify either max_steps or max_tokens, not both")
    if validation_loader is not None and validation_steps < 1:
        raise ValueError("validation_steps must be at least 1")

    # Get device
    if torch.cuda.is_available():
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

    print(f"Using {device} device.")

    model.to(device)

    amp_enabled = use_amp and device.type == "cuda"
    if device.type == "cuda":
        # TF32 Tensor Cores for any remaining fp32 matmuls
        torch.set_float32_matmul_precision("high")

    # Keep `model` uncompiled so state_dict keys have no "_orig_mod." prefix
    fwd_model = torch.compile(model) if compile_model else model

    with wandb.init(
        project=wandb_project_name,
        name=wandb_run_name,
        config=wandb_config,
    ) as run:
        global_step = 0
        tokens_seen = 0
        token_budget_exhausted = False
        for epoch in range(num_epochs):
            model.train()
            for step, (in_batch, out_batch) in enumerate(train_loader):
                batch_tokens = in_batch.numel()
                if max_tokens is not None and tokens_seen + batch_tokens > max_tokens:
                    token_budget_exhausted = True
                    break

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

                vram_gb = (
                    torch.cuda.memory_allocated(device) / (1024**3)
                    if device.type == "cuda"
                    else 0.0
                )

                run.log({
                    "train/loss": loss.item(),
                    "train/accuracy": accuracy,
                    "train/learning_rate": optimizer.param_groups[0]["lr"],
                    "system/vram_allocated_gb": vram_gb,
                    "epoch": epoch,
                    "train/tokens_seen": tokens_seen + batch_tokens,
                })

                global_step += 1
                tokens_seen += batch_tokens
                if max_steps is not None and global_step >= max_steps:
                    break
                if max_tokens is not None and (
                    tokens_seen >= max_tokens or token_budget_exhausted
                ):
                    break

            scheduler.step()
            if max_steps is not None and global_step >= max_steps:
                break
            if max_tokens is not None and (
                tokens_seen >= max_tokens or token_budget_exhausted
            ):
                break

        if validation_loader is not None:
            model.eval()
            validation_loss_sum = 0.0
            validation_tokens_seen = 0
            validation_batch_count = 0
            with torch.no_grad():
                for step, (in_batch, out_batch) in enumerate(validation_loader):
                    if step >= validation_steps:
                        break

                    in_batch = in_batch.to(device, non_blocking=True)
                    out_batch = out_batch.to(device, non_blocking=True)

                    with torch.autocast(
                        device_type=device.type,
                        dtype=torch.bfloat16,
                        enabled=amp_enabled,
                    ):
                        out_predicted = fwd_model(in_batch)
                        logits = out_predicted.view(-1, out_predicted.size(-1))
                        targets = out_batch.view(-1)
                        loss = criterion(logits, targets)

                    batch_tokens = targets.numel()
                    validation_loss_sum += loss.item() * batch_tokens
                    validation_tokens_seen += batch_tokens
                    validation_batch_count += 1

            if validation_batch_count == 0:
                raise RuntimeError("Validation loader produced no batches")

            run.log({
                "validation/loss": validation_loss_sum / validation_tokens_seen,
                "global_step": global_step,
                "validation/tokens_seen": validation_tokens_seen,
            })

        run.finish()

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
            },
            save_path,
        )
