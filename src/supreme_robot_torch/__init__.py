from pathlib import Path
import textwrap
import argparse
import random
import numpy as np
#import urllib.request

import tiktoken
import torch

from datasets import load_dataset

from supreme_robot_torch.attention import SupremeMultiHeadAttention
from supreme_robot_torch.feed_forward import FeedForward
from supreme_robot_torch.trainer import train_model
from supreme_robot_torch.transformer import TransformerBlock
from supreme_robot_torch.gpt_model import SupremeGPTModel
from supreme_robot_torch.streaming_data_loader import StreamingSupremeDataset, create_streaming_dataloader

__all__ = [
    "SupremeGPTModel",
    "SupremeMultiHeadAttention",
    "TransformerBlock",
    "FeedForward",
    "StreamingSupremeDataset",
    "create_streaming_dataloader",
    "train_model"
]

def main() -> None:
    print("Hello from supreme-robot-torch!")
    
    tokenizer = tiktoken.get_encoding("gpt2")
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    # Training settings
    config = {
        "epochs": args.epochs,
        "lr": args.learning_rate,
        "batch_size": args.batch_size,
        "weight_decay": args.weight_decay,
        "data_loader_num_workers": args.data_loader_num_workers,
        "seed": args.seed,
        "wandb_run_name": args.wandb_run_name,
        "max_steps": args.max_steps,
        "max_tokens": args.max_tokens,
        "validation_steps": args.validation_steps,
    }

    # Model settings
    gpt_config_124_m = {
        "vocab_size": tokenizer.n_vocab,  # Vocabulary size
        "context_length": args.context_length,
        "emb_dim": args.emb_dim,
        "n_heads": args.n_heads,
        "n_layers": args.n_layers,
        "temperature": args.temperature,
        "drop_rate": args.drop_rate,
        "qkv_bias": args.qkv_bias,
    }

    wandb_project_name = args.wandb_project

    save_path = Path(args.save_path).expanduser().resolve()
    save_path.parent.mkdir(parents=True, exist_ok=True)

    model = SupremeGPTModel(gpt_config_124_m)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"]
    )

    lambda1 = lambda epoch: 0.65 ** epoch

    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda1
    )

    loss_fn = torch.nn.CrossEntropyLoss()

    data_stream = load_dataset(
        "Salesforce/wikitext",
        name="wikitext-103-raw-v1",
        split="train",
        streaming=True
    ).shuffle(seed=69420, buffer_size=10000)

    dataloader = create_streaming_dataloader(
        hf_stream=data_stream,
        tokenizer=tokenizer,
        batch_size=config["batch_size"],
        max_length=gpt_config_124_m["context_length"],
        stride=gpt_config_124_m["context_length"],
        shuffle=False,
        drop_last=True,
        num_workers=config["data_loader_num_workers"]
    )

    validation_stream = load_dataset(
        "Salesforce/wikitext",
        name="wikitext-103-raw-v1",
        split="validation",
        streaming=True,
    )
    validation_dataloader = create_streaming_dataloader(
        hf_stream=validation_stream,
        tokenizer=tokenizer,
        batch_size=config["batch_size"],
        max_length=gpt_config_124_m["context_length"],
        stride=gpt_config_124_m["context_length"],
        shuffle=False,
        drop_last=True,
        num_workers=config["data_loader_num_workers"],
    )

    train_model(model,
                optimizer,
                lr_scheduler,
                loss_fn,
                dataloader,
                config["epochs"],
                wandb_project_name,
                {**config, "model": gpt_config_124_m},
                save_path,
                use_amp=args.use_amp,
                compile_model=args.compile_model,
                wandb_run_name=args.wandb_run_name,
                max_steps=args.max_steps,
                max_tokens=args.max_tokens,
                validation_loader=validation_dataloader,
                validation_steps=args.validation_steps,
    )
    
    test_text("Hello I am", gpt_config_124_m, save_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Supreme Robot GPT model.")

    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--learning-rate", "--lr", dest="learning_rate", type=float, default=1.5e-4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--data-loader-num-workers", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--validation-steps", type=int, default=50)

    parser.add_argument("--context-length", type=int, default=1024)
    parser.add_argument("--emb-dim", type=int, default=768)
    parser.add_argument("--n-heads", type=int, default=12)
    parser.add_argument("--n-layers", type=int, default=12)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--drop-rate", type=float, default=0.1)
    parser.add_argument("--qkv-bias", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--wandb-project", default="supreme-robot-torch")
    parser.add_argument("--wandb-run-name", default=None)
    parser.add_argument("--seed", type=int, default=69420)
    parser.add_argument(
        "--save-path",
        default=str(Path(__file__).resolve().parents[2] / "weights" / "gpt2-small-124M.pth"),
    )
    parser.add_argument("--amp", dest="use_amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile-model", action=argparse.BooleanOptionalAction, default=True)

    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be at least 1")
    if args.max_tokens is not None and args.max_tokens < 1:
        parser.error("--max-tokens must be at least 1")
    if args.max_steps is not None and args.max_tokens is not None:
        parser.error("Use either --max-steps or --max-tokens, not both")
    if args.validation_steps < 1:
        parser.error("--validation-steps must be at least 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.context_length < 1:
        parser.error("--context-length must be at least 1")
    if args.n_heads < 1 or args.n_layers < 1:
        parser.error("--n-heads and --n-layers must be at least 1")
    if args.emb_dim < 1 or args.emb_dim % args.n_heads != 0:
        parser.error("--emb-dim must be positive and divisible by --n-heads")
    if not 0.0 <= args.drop_rate < 1.0:
        parser.error("--drop-rate must be in the range [0, 1)")
    if args.temperature <= 0.0:
        parser.error("--temperature must be positive")
    if args.data_loader_num_workers < 0:
        parser.error("--data-loader-num-workers must be at least 0")

    return args
    

def test_text(start_context: str, gpt_config: dict, weights_path: Path) -> None:
    # Tokenizer to be used
    tokenizer = tiktoken.get_encoding("gpt2")
    device = get_device()
    print(f"Using {device} device.")

    gpt_config_124_m = gpt_config

    encoded = tokenizer.encode(start_context)
    encoded_tensor = torch.tensor(encoded, dtype=torch.long, device=device).unsqueeze(0)

    untrained_model = SupremeGPTModel(gpt_config_124_m).to(device)
    untrained_model.eval()

    out = test_generate_text(
        model=untrained_model,
        idx=encoded_tensor,
        max_new_tokens=6,
        context_size=gpt_config_124_m["context_length"],
        top_k=50,
    )

    decoded_text_untrained = tokenizer.decode(out.squeeze(0).tolist())
    print("Input:  ", start_context)
    print("Output: ", decoded_text_untrained)

    #weights_url = "https://huggingface.co/rasbt/gpt2-from-scratch-pytorch/resolve/main/gpt2-small-124M.pth"
    if not weights_path.exists():
        #print(f"Downloading weights from {weights_url}...")
        #weights_path.parent.mkdir(parents=True, exist_ok=True)
        #urllib.request.urlretrieve(weights_url, weights_path)
        print(f"Error: Weights file not found at {weights_path}. Please ensure the weights file is present.")
        exit(1)

    checkpoint = torch.load(weights_path, map_location=device)
    state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
    state_dict = normalize_state_dict(state_dict)

    trained_model = SupremeGPTModel(gpt_config_124_m).to(device)
    trained_model.load_state_dict(state_dict, strict=True)
    trained_model.eval()

    out_trained = test_generate_text(
        model=trained_model,
        idx=encoded_tensor,
        max_new_tokens=50,
        context_size=gpt_config_124_m["context_length"],
        top_k=50,
    )

    decoded_text_trained = tokenizer.decode(out_trained.squeeze(0).tolist())
    print("Input: ", start_context, "\n")
    print("Output:\n" + "\n".join(textwrap.wrap(decoded_text_trained, width=80)))


def test_generate_text(model, idx, max_new_tokens, context_size, top_k=None):
    device = next(model.parameters()).device
    idx = idx.to(device=device, dtype=torch.long)

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]

        with torch.no_grad():
            logits = model(idx_cond)

        logits = logits[:, -1, :]

        if top_k is not None:
            top_logits, _ = torch.topk(logits, top_k, dim=-1)
            min_val = top_logits[:, [-1]]
            logits = torch.where(
                logits < min_val, torch.tensor(float("-inf")).to(logits.device), logits
            )

        probas = torch.softmax(logits, dim=-1)

        if top_k is not None:
            idx_next = torch.multinomial(probas, num_samples=1)
        else:
            idx_next = torch.argmax(probas, dim=-1, keepdim=True)

        idx = torch.cat((idx, idx_next), dim=1)

    return idx


def normalize_state_dict(state_dict):
    normalized = {}

    for key, value in state_dict.items():
        if key.endswith(".att.mask"):
            continue

        key = key.replace(".norm1.scale", ".norm1.weight")
        key = key.replace(".norm1.shift", ".norm1.bias")
        key = key.replace(".norm2.scale", ".norm2.weight")
        key = key.replace(".norm2.shift", ".norm2.bias")

        if key.startswith("final_norm.scale"):
            key = key.replace("final_norm.scale", "final_norm.weight")
        elif key.startswith("final_norm.shift"):
            key = key.replace("final_norm.shift", "final_norm.bias")

        normalized[key] = value

    return normalized


def get_device():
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

    return device
