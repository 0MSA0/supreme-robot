"""Instruction fine-tuning (SFT) of a pre-trained model:
`python -m supreme_robot.finetune [options]`, or under torchrun for
multi-GPU. All options: --help.

    # quick test: GPT-2 small weights, 1,100 instructions
    python -m supreme_robot.finetune --dataset small --run-name sft-test
    # after pre-training: newest checkpoint of run "medium", Alpaca (52k)
    python -m supreme_robot.finetune --base medium --dataset alpaca --run-name sft-medium
    # multi-turn conversations, trained on the assistant answers only
    python -m supreme_robot.finetune --base medium --dataset ultrachat --mask-prompt \\
        --run-name sft-chat

The fine-tuned model is saved like a pre-training run (CHECKPOINT_ROOT/<run
name>), so `supreme-robot-chat --run-name <run name>` talks to it; the chat
sees from the checkpoint which prompt format (alpaca or chat) it expects.
"""

import argparse
import json
import time
from pathlib import Path

import torch

from .checkpoints import check_resume_matches, find_latest_checkpoint, load_latest_checkpoint
from .config import CHECKPOINT_ROOT, WEIGHTS_PATH, default_run_name
from .generate import load_weights_file, stream_tokens, test_text
from .gpt_model import SupremeGPTModel
from .instruct_data import (
    END_OF_TEXT,
    IGNORE_INDEX,
    INSTRUCT_DATASETS,
    InstructionDataset,
    create_instruct_dataloader,
    encode_conversations,
    format_example,
    load_instruct_data,
    split_data,
)
from .streaming_data_loader import get_tokenizer
from .train import job_stop_time, report_unfinished, setup_distributed
from .trainer import param_groups_for_weight_decay, train_model, warmup_cosine_schedule


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="supreme_robot.finetune",
        description="Instruction fine-tune a pre-trained GPT model "
                    "(single GPU, or DDP under torchrun).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    run = p.add_argument_group("run")
    run.add_argument("--run-name", default=default_run_name(),
                     help="checkpoint folder of the fine-tuned model under "
                          "CHECKPOINT_ROOT; the same name again resumes it")
    run.add_argument("--base", default=None,
                     help="model to start from: a pre-training run name, a folder "
                          "with checkpoints, or a .pth file; default: the "
                          f"pretrained GPT-2 small weights ({WEIGHTS_PATH})")
    run.add_argument("--wandb-project", default="supreme-robot-finetune")
    run.add_argument("--checkpoint-every", type=int, default=0,
                     help="also save a mid-epoch checkpoint every N optimizer steps")
    run.add_argument("--stop-margin", type=int, default=600,
                     help="seconds before the job's end time (env JOB_END_TIME) "
                          "to save a checkpoint and stop")
    run.add_argument("--eval-responses", type=int, default=50,
                     help="after training, let the model answer this many test "
                          "instructions and save them to <run folder>/"
                          "test_responses.json (0: skip)")

    data = p.add_argument_group("data")
    data.add_argument("--dataset", default="small",
                      help=f"one of {sorted(INSTRUCT_DATASETS)}, or a JSON file "
                           "with a list of {instruction, input, output} entries "
                           "or of {messages: [{role, content}, ...]} conversations")
    data.add_argument("--mask-prompt", action="store_true",
                      help="train only on the answers (response / assistant "
                           "messages), not on the instruction, system and user "
                           "tokens; recommended for conversations")
    data.add_argument("--max-length", type=int, default=None,
                      help="cut longer examples to this many tokens; default: "
                           "the model's context length")
    data.add_argument("--seed", type=int, default=123,
                      help="train/val/test split and shuffle order")
    data.add_argument("--num-workers", type=int, default=2)

    train = p.add_argument_group("training")
    train.add_argument("--epochs", type=int, default=2)
    train.add_argument("--lr", type=float, default=5e-5,
                       help="peak LR: about 10x lower than in pre-training, so "
                            "the model keeps what it learned")
    train.add_argument("--min-lr-ratio", type=float, default=0.1)
    train.add_argument("--warmup-steps", type=int, default=20,
                       help="capped at 10%% of all optimizer steps")
    train.add_argument("--batch-size", type=int, default=32,
                       help="examples per optimizer step over all GPUs")
    train.add_argument("--micro-batch-size", type=int, default=8,
                       help="examples per GPU per forward pass (memory only)")
    train.add_argument("--weight-decay", type=float, default=0.1)
    train.add_argument("--max-grad-norm", type=float, default=1.0)
    train.add_argument("--drop-rate", type=float, default=None,
                       help="dropout; default: the base model's value")
    train.add_argument("--compile", action="store_true",
                       help="torch.compile (batches have varying lengths, so it "
                            "recompiles often; rarely worth it here)")
    return p.parse_args(argv)


def resolve_base(base):
    """Path of the weights to start from (see --base)."""
    if base is None:
        return WEIGHTS_PATH
    path = Path(base)
    if path.is_file():
        return path
    folder = path if path.is_dir() else CHECKPOINT_ROOT / base
    found = find_latest_checkpoint(folder)
    if found is None:
        raise SystemExit(f"error: --base {base!r}: no checkpoint_v*.pth in {folder}")
    return found


def main(argv=None):
    args = parse_args(argv)
    rank, local_rank, world_size = setup_distributed()
    log = print if rank == 0 else lambda *a, **k: None

    checkpoint_dir = CHECKPOINT_ROOT / args.run_name
    resume_checkpoint = load_latest_checkpoint(checkpoint_dir)

    # 1. Model: the base model's architecture; its weights only for a new run
    base_path = resolve_base(args.base)
    if resume_checkpoint is None:
        base_state, model_config, _ = (load_weights_file(base_path) if rank == 0
                                       else _quiet_load(base_path))
    else:
        base_state, model_config = None, dict(resume_checkpoint["model_config"])
    model_config = dict(model_config)
    if args.drop_rate is not None:
        model_config["drop_rate"] = args.drop_rate
    if resume_checkpoint is not None:
        check_resume_matches(resume_checkpoint, model_config, args, verbose=rank == 0)
    log(f"Run '{args.run_name}': fine-tuning {base_path}, checkpoints in {checkpoint_dir}")

    model = SupremeGPTModel(model_config)
    if base_state is not None:
        model.load_state_dict(base_state, strict=True)
        del base_state

    # 2. Data
    tokenizer = get_tokenizer()
    assert tokenizer.n_vocab == model_config["vocab_size"]
    max_length = min(args.max_length or model_config["context_length"],
                     model_config["context_length"])
    data, prompt_format = load_instruct_data(args.dataset)
    train_data, val_data, test_data = split_data(data, args.seed)
    del data
    train_set = InstructionDataset(train_data, tokenizer, max_length, prompt_format)
    val_set = InstructionDataset(val_data, tokenizer, max_length, prompt_format)
    del train_data, val_data  # the token ids are all that is needed now
    dropped = train_set.dropped + val_set.dropped
    truncated = train_set.truncated + val_set.truncated
    log(f"Dataset '{args.dataset}' ({prompt_format} format): {len(train_set)} train, "
        f"{len(val_set)} val, {len(test_data)} test examples"
        + (f"; {dropped} dropped (first answer starts after {max_length} tokens)"
           if dropped else "")
        + (f"; {truncated} cut to {max_length} tokens" if truncated else ""))

    common = dict(rank=rank, world_size=world_size, seed=args.seed)
    train_loader = create_instruct_dataloader(
        train_set, args.micro_batch_size, shuffle=True, drop_last=True,
        num_workers=args.num_workers, mask_prompt=args.mask_prompt, **common)
    val_loader = create_instruct_dataloader(
        val_set, args.micro_batch_size, shuffle=False, drop_last=False,
        mask_prompt=args.mask_prompt, **common)

    # 3. Batch size and LR schedule
    grad_accum_steps = max(1, round(args.batch_size / (args.micro_batch_size * world_size)))
    steps_per_epoch = len(train_loader) // grad_accum_steps
    if steps_per_epoch == 0:
        raise SystemExit("error: fewer training examples than one batch; "
                         "lower --batch-size")
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = min(args.warmup_steps, total_steps // 10)
    log(f"{grad_accum_steps * args.micro_batch_size * world_size} examples per optimizer "
        f"step ({grad_accum_steps} micro-batches), {steps_per_epoch} steps per epoch, "
        f"{total_steps} in total, {warmup_steps} warmup steps")

    optimizer = torch.optim.AdamW(
        param_groups_for_weight_decay(model, args.weight_decay), lr=args.lr)
    lr_scheduler = warmup_cosine_schedule(optimizer, warmup_steps, total_steps,
                                          args.min_lr_ratio)

    # 4. Train
    stop_at = job_stop_time(args.stop_margin)
    if stop_at is not None:
        log(f"Job ends at {time.ctime(stop_at + args.stop_margin)}: will save and "
            f"stop {args.stop_margin} s before.")
    finished = train_model(
        model,
        optimizer,
        lr_scheduler,
        # mean over the tokens that count: padding (and with --mask-prompt
        # the instruction) is -100
        torch.nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX),
        train_loader,
        args.epochs,
        args.wandb_project,
        {**vars(args), "base_weights": str(base_path), "world_size": world_size,
         "grad_accum_steps": grad_accum_steps, "steps_per_epoch": steps_per_epoch,
         "total_steps": total_steps, "effective_warmup_steps": warmup_steps,
         "train_examples": len(train_set), "model_config": model_config},
        checkpoint_dir,
        val_loader=val_loader,
        grad_accum_steps=grad_accum_steps,
        steps_per_epoch=steps_per_epoch,
        resume_checkpoint=resume_checkpoint,
        compile_model=args.compile,
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        max_grad_norm=args.max_grad_norm,
        extra_checkpoint_state={
            "model_config": model_config,
            "args": vars(args),
            "base_weights": str(base_path),
            "prompt_format": prompt_format,  # tells the chat how to prompt it
        },
        checkpoint_every=args.checkpoint_every or None,
        stop_at=stop_at,
    )
    del resume_checkpoint

    if not finished:
        if rank == 0:
            report_unfinished(args.run_name, log)
    elif rank == 0:
        if args.eval_responses > 0:
            # 5. Evaluate: answers to instructions the model has not seen
            path = checkpoint_dir / "test_responses.json"
            results = generate_responses(model, tokenizer, test_data[:args.eval_responses],
                                         model_config["context_length"], prompt_format)
            path.write_text(json.dumps(results, indent=2, ensure_ascii=False),
                            encoding="utf-8")
            for entry in results[:3]:
                print("\n" + "─" * 60 + "\n" + entry["prompt"]
                      + f"\n[expected]\n{entry['output']}\n[model]\n{entry['model_response']}")
            print(f"\nSaved {len(results)} test responses to {path}")
        # 6. The same free-text sample as after pre-training
        test_text("Hello I am", checkpoint_dir)


def _quiet_load(path):
    """load_weights_file without its print, for ranks other than 0."""
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        return load_weights_file(path)


@torch.no_grad()
def generate_responses(model, tokenizer, entries, context_length, prompt_format,
                       max_new_tokens=256):
    """The model's greedy answers to test entries: dicts with the "prompt"
    text, the expected "output" and the "model_response". A conversation is
    answered at its first assistant message, from the messages before it."""
    model.eval()
    device = next(model.parameters()).device
    results = []
    started = time.perf_counter()
    for entry in entries:
        if prompt_format == "chat":
            messages = entry["messages"]
            first = next(i for i, m in enumerate(messages) if m["role"] == "assistant")
            ids, _ = encode_conversations([messages[:first]], tokenizer,
                                          add_generation_prompt=True)[0]
            record = {"messages": messages[:first], "output": messages[first]["content"]}
        else:
            prompt, _ = format_example(entry)
            ids = tokenizer.encode_ordinary(prompt)
            record = dict(entry)
        ids = ids[-(context_length - 1):]
        idx = torch.tensor(ids, device=device).unsqueeze(0)
        new = []
        for token in stream_tokens(model, idx, max_new_tokens, context_length, temperature=0):
            if token == END_OF_TEXT:
                break
            new.append(token)
        results.append({**record, "prompt": tokenizer.decode(ids),
                        "model_response": tokenizer.decode(new).strip()})
    print(f"Generated {len(results)} test responses in {time.perf_counter() - started:.0f}s")
    return results


if __name__ == "__main__":
    main()
