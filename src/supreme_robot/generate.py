"""Text generation, used after training to see what the model learned."""

import textwrap

import torch

from .checkpoints import find_latest_checkpoint
from .config import CHECKPOINT_ROOT, MODEL_CONFIGS, WEIGHTS_PATH, default_run_name
from .device import get_device
from .gpt_model import SupremeGPTModel
from .streaming_data_loader import get_tokenizer


TEST_TOP_K = 50
TEST_TOKENS_UNTRAINED = 6
TEST_TOKENS_TRAINED = 50


def test_text(start_context, checkpoint_dir=None):
    """Quick check after training: continue start_context with an untrained
    model (random weights, for comparison) and with the trained one (newest
    checkpoint of the run, else the pretrained GPT-2 weights), and print both
    with a header that says which weights were used."""
    tokenizer = get_tokenizer()
    device = get_device()

    checkpoint_dir = checkpoint_dir or CHECKPOINT_ROOT / default_run_name()
    checkpoint = find_latest_checkpoint(checkpoint_dir)
    state_dict, model_config, meta = load_weights_file(checkpoint or WEIGHTS_PATH)
    if checkpoint is not None:
        weights = f"{checkpoint} ({describe_checkpoint(meta)})"
    else:
        weights = (f"{WEIGHTS_PATH} (no checkpoint in {checkpoint_dir}, "
                   "so the pretrained GPT-2 small weights, NOT this run's model)")

    prompt_ids = tokenizer.encode(start_context)
    idx = torch.tensor(prompt_ids, device=device).unsqueeze(0)
    context_size = model_config["context_length"]

    rule = "=" * 80
    print(f"\n{rule}")
    print("TEXT SAMPLE: quick check of what the model learned")
    print(f"  Prompt:   {start_context!r}")
    print(f"  Weights:  {weights}")
    print(f"  Device:   {device}")
    print(f"  Sampling: random from the {TEST_TOP_K} most likely tokens, "
          "so every run gives a different text")
    print(rule)

    untrained_model = SupremeGPTModel(model_config).to(device).eval()
    out = generate(untrained_model, idx, max_new_tokens=TEST_TOKENS_UNTRAINED,
                   context_size=context_size, top_k=TEST_TOP_K)
    del untrained_model
    print(f"\n[1/2] UNTRAINED model (random weights, for comparison), "
          f"{TEST_TOKENS_UNTRAINED} new tokens. Expected: gibberish.")
    _print_sample(start_context, tokenizer.decode(out[0, len(prompt_ids):].tolist()))

    trained_model = SupremeGPTModel(model_config).to(device).eval()
    trained_model.load_state_dict(state_dict, strict=True)
    out = generate(trained_model, idx, max_new_tokens=TEST_TOKENS_TRAINED,
                   context_size=context_size, top_k=TEST_TOP_K)
    del trained_model
    print(f"\n[2/2] TRAINED model, {TEST_TOKENS_TRAINED} new tokens. "
          "Expected: readable text that fits the prompt.")
    _print_sample(start_context, tokenizer.decode(out[0, len(prompt_ids):].tolist()))
    print(f"\n{rule}\nEND OF TEXT SAMPLE\n{rule}\n")


def describe_checkpoint(meta):
    """E.g. 'version 3, 2 epochs done, step 35400' from a checkpoint's meta
    entries. Counts finished epochs, because the training log numbers the
    epochs from 0."""
    parts = [f"version {meta.get('version', '?')}"]
    if "epoch" in meta:
        if meta.get("epoch_complete", True):
            done = meta["epoch"] + 1
            parts.append(f"{done} epoch{'s' if done != 1 else ''} done")
        else:
            done = meta["epoch"]
            parts.append(f"{done} epoch{'s' if done != 1 else ''} done "
                         f"+ {meta.get('steps_in_epoch', '?')} steps of the next")
    if "global_step" in meta:
        parts.append(f"step {meta['global_step']}")
    return ", ".join(parts)


def _print_sample(prompt, continuation):
    """The prompt, then the generated continuation marked with >>> <<<, wrapped
    to 80 columns; line breaks the model wrote are kept."""
    print(f"  Prompt:       {prompt!r}")
    print("  Continuation (generated, between >>> and <<<):")
    lines = f">>>{continuation}<<<".splitlines() or [""]
    for line in lines:
        for wrapped in textwrap.wrap(line, width=76) or [""]:
            print("    " + wrapped)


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
def stream_tokens(model, idx, max_new_tokens, context_size, top_k=None, temperature=1.0,
                  top_p=None):
    """Like generate, but yields each new token id as soon as it is sampled.
    temperature <= 0 means greedy."""
    idx = idx.to(next(model.parameters()).device)

    for _ in range(max_new_tokens):
        logits = model(idx[:, -context_size:])[:, -1, :]
        idx_next = sample_next_token(logits, top_k, temperature, top_p)
        idx = torch.cat((idx, idx_next), dim=1)
        yield idx_next.item()


def sample_next_token(logits, top_k=None, temperature=1.0, top_p=None):
    """Next token per row of logits (batch, vocab): the most likely one if
    temperature <= 0, else sampled from the top_k most likely ones (all if
    top_k is None) after dividing the logits by temperature. top_p < 1 keeps
    only the most likely tokens whose probabilities add up to top_p
    (nucleus sampling)."""
    if temperature <= 0:
        return logits.argmax(dim=-1, keepdim=True)

    logits = logits / temperature
    if top_k is not None:
        min_val = torch.topk(logits, top_k, dim=-1).values[:, [-1]]
        logits = logits.masked_fill(logits < min_val, float("-inf"))
    if top_p is not None and top_p < 1.0:
        sorted_logits, order = torch.sort(logits, dim=-1, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        # Drop a token if the more likely ones already reach top_p (the most
        # likely token is always kept)
        drop = sorted_probs.cumsum(dim=-1) - sorted_probs >= top_p
        logits = logits.masked_fill(drop.scatter(-1, order, drop), float("-inf"))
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
