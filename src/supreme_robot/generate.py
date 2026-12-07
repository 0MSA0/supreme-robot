"""Text generation, used after training to see what the model learned."""

import textwrap

import torch

from .checkpoints import find_latest_checkpoint
from .config import CHECKPOINT_ROOT, MODEL_CONFIGS, WEIGHTS_PATH, default_run_name
from .device import get_device
from .gpt_model import SupremeGPTModel
from .streaming_data_loader import get_tokenizer


def test_text(start_context, checkpoint_dir=None):
    """Continue start_context with an untrained model and with the trained
    one (newest checkpoint of the run, else the pretrained GPT-2 weights)."""
    tokenizer = get_tokenizer()
    device = get_device()
    print(f"Using {device} device.")

    state_dict, model_config = load_weights(checkpoint_dir or CHECKPOINT_ROOT / default_run_name())
    idx = torch.tensor(tokenizer.encode(start_context), device=device).unsqueeze(0)

    untrained_model = SupremeGPTModel(model_config).to(device).eval()
    out = generate(untrained_model, idx, max_new_tokens=6,
                   context_size=model_config["context_length"], top_k=50)
    print("Input:  ", start_context)
    print("Output: ", tokenizer.decode(out.squeeze(0).tolist()))
    del untrained_model

    trained_model = SupremeGPTModel(model_config).to(device).eval()
    trained_model.load_state_dict(state_dict, strict=True)
    out = generate(trained_model, idx, max_new_tokens=50,
                   context_size=model_config["context_length"], top_k=50)
    print("Input: ", start_context, "\n")
    print("Output:\n" + "\n".join(textwrap.wrap(tokenizer.decode(out.squeeze(0).tolist()), width=80)))


def load_weights(checkpoint_dir):
    """(state_dict, model_config) from the newest checkpoint in checkpoint_dir,
    else from the pretrained GPT-2 small weights."""
    state_dict, model_config, _ = load_weights_file(
        find_latest_checkpoint(checkpoint_dir) or WEIGHTS_PATH)
    return state_dict, model_config


def load_weights_file(path):
    """(state_dict, model_config, meta) from a training checkpoint or the
    downloaded GPT-2 weights. meta: the checkpoint's other entries without
    the optimizer state (e.g. "prompt_format" after fine-tuning), {} for the
    GPT-2 weights."""
    #weights_url = "https://huggingface.co/rasbt/gpt2-from-scratch-pytorch/resolve/main/gpt2-small-124M.pth"
    print(f"Loading weights from {path}")
    if not path.exists():
        print(f"Error: Weights file not found at {path}. Please ensure the weights file is present.")
        raise SystemExit(1)

    checkpoint = torch.load(path, map_location="cpu")
    # Training checkpoints wrap the weights and store the model config; the
    # downloaded GPT-2 weights are a plain state dict of GPT-2 small
    if "model_state_dict" in checkpoint:
        model_config = checkpoint.get("model_config", MODEL_CONFIGS["gpt2-small"])
        meta = {k: v for k, v in checkpoint.items()
                if not k.endswith("_state_dict") and k != "model_config"}
        return normalize_state_dict(checkpoint["model_state_dict"]), model_config, meta
    return normalize_state_dict(checkpoint), MODEL_CONFIGS["gpt2-small"], {}


@torch.no_grad()
def generate(model, idx, max_new_tokens, context_size, top_k=None):
    """Append max_new_tokens tokens to idx: sampled from the top_k most likely
    ones, or the most likely one (greedy) if top_k is None."""
    idx = idx.to(next(model.parameters()).device)

    for _ in range(max_new_tokens):
        logits = model(idx[:, -context_size:])[:, -1, :]
        idx_next = sample_next_token(logits, top_k, temperature=0.0 if top_k is None else 1.0)
        idx = torch.cat((idx, idx_next), dim=1)

    return idx


@torch.no_grad()
def stream_tokens(model, idx, max_new_tokens, context_size, top_k=None, temperature=1.0):
    """Like generate, but yields each new token id as soon as it is sampled.
    temperature <= 0 means greedy."""
    idx = idx.to(next(model.parameters()).device)

    for _ in range(max_new_tokens):
        logits = model(idx[:, -context_size:])[:, -1, :]
        idx_next = sample_next_token(logits, top_k, temperature)
        idx = torch.cat((idx, idx_next), dim=1)
        yield idx_next.item()


def sample_next_token(logits, top_k=None, temperature=1.0):
    """Next token per row of logits (batch, vocab): the most likely one if
    temperature <= 0, else sampled from the top_k most likely ones (all if
    top_k is None) after dividing the logits by temperature."""
    if temperature <= 0:
        return logits.argmax(dim=-1, keepdim=True)

    logits = logits / temperature
    if top_k is not None:
        min_val = torch.topk(logits, top_k, dim=-1).values[:, [-1]]
        logits = logits.masked_fill(logits < min_val, float("-inf"))
    return torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)


def normalize_state_dict(state_dict):
    """Rename keys of the downloaded GPT-2 weights (custom LayerNorm with
    scale/shift, stored attention mask) to match this model."""
    renames = {".norm1.scale": ".norm1.weight", ".norm1.shift": ".norm1.bias",
               ".norm2.scale": ".norm2.weight", ".norm2.shift": ".norm2.bias",
               "final_norm.scale": "final_norm.weight", "final_norm.shift": "final_norm.bias"}
    normalized = {}
    for key, value in state_dict.items():
        if key.endswith(".att.mask"):
            continue
        for old, new in renames.items():
            key = key.replace(old, new)
        normalized[key] = value
    return normalized
