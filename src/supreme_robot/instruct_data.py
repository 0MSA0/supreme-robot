"""Instruction data for supervised fine-tuning (SFT).

Each entry is {"instruction", "input", "output"} (Alpaca style). It is
formatted with the Alpaca prompt template, tokenized, and batched so that:

    inputs:  prompt + response + <|endoftext|> + padding
    targets: the inputs shifted left by one, every padding token after the
             first <|endoftext|> replaced by -100 (ignored by the loss)

With mask_prompt=True the prompt tokens of the targets are -100 too, so the
model is only trained on writing the response.
"""

import json
import os
import random
import urllib.request
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

IGNORE_INDEX = -100  # torch.nn.CrossEntropyLoss ignores targets with this value
END_OF_TEXT = 50256  # <|endoftext|> of the GPT-2 tokenizer, also used for padding

# Datasets selectable by name with --dataset; anything else is a path to a
# JSON file with a list of {"instruction", "input", "output"} entries.
INSTRUCT_DATASETS = {
    # 1,100 entries: quick test with GPT-2 small (from "Build a LLM from Scratch")
    "small": {
        "url": "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/"
               "ch07/01_main-chapter-code/instruction-data.json",
        "file": "instruction-data.json",
    },
    # 51,760 entries: Stanford Alpaca, cleaned of the worst errors
    "alpaca": {
        "hf_repo": "yahma/alpaca-cleaned",
        "file": "alpaca_data_cleaned.json",
    },
}

# Subfolder of DATA_DIR for the instruction datasets
INSTRUCT_SUBDIR = "instruct"

PROMPT_FORMAT = "alpaca"
_PREAMBLE = ("Below is an instruction that describes a task. "
             "Write a response that appropriately completes the request.")
RESPONSE_HEADER = "\n\n### Response:\n"


def format_prompt(entry):
    """The Alpaca prompt for an entry, up to (not including) the response
    header. The "### Input:" section is left out when the input is empty."""
    text = f"{_PREAMBLE}\n\n### Instruction:\n{entry['instruction']}"
    if entry.get("input"):
        text += f"\n\n### Input:\n{entry['input']}"
    return text


def format_example(entry):
    """(prompt, response) text: the model sees prompt + response."""
    return format_prompt(entry) + RESPONSE_HEADER, entry["output"]


# ── loading ──────────────────────────────────────────────────────────────────

def download_instruct_dataset(name, target_dir):
    """Download the named dataset to target_dir and return the file path."""
    spec = INSTRUCT_DATASETS[name]
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    if "hf_repo" in spec:
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(spec["hf_repo"], spec["file"], repo_type="dataset",
                                    local_dir=target_dir))
    path = target_dir / spec["file"]
    tmp = path.with_name(path.name + ".tmp")
    with urllib.request.urlopen(spec["url"], timeout=60) as response:
        tmp.write_bytes(response.read())
    tmp.replace(path)
    return path


def load_instruct_data(name_or_path):
    """List of entries. A known name is read from DATA_DIR/instruct (filled
    by `python -m supreme_robot.download_data`) and, if missing there,
    downloaded into it (or into the HF cache folder when DATA_DIR is unset)."""
    if name_or_path not in INSTRUCT_DATASETS:
        path = Path(name_or_path)
        if not path.is_file():
            raise SystemExit(f"error: --dataset {name_or_path!r} is neither one of "
                             f"{sorted(INSTRUCT_DATASETS)} nor a JSON file")
    else:
        data_dir = os.environ.get("DATA_DIR")
        folder = (Path(data_dir) if data_dir else
                  Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
                  ) / INSTRUCT_SUBDIR
        path = folder / INSTRUCT_DATASETS[name_or_path]["file"]
        if not path.is_file():
            path = download_instruct_dataset(name_or_path, folder)

    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    for entry in data:
        entry.setdefault("input", "")
    return data


def split_data(data, seed, val_fraction=0.05, test_fraction=0.10):
    """(train, val, test): shuffled with seed, so every rank and every resume
    gets the same split."""
    data = list(data)
    random.Random(seed).shuffle(data)
    n_test = int(len(data) * test_fraction)
    n_val = int(len(data) * val_fraction)
    return data[n_test + n_val:], data[n_test:n_test + n_val], data[:n_test]


# ── dataset and batching ─────────────────────────────────────────────────────

class InstructionDataset(Dataset):
    """Tokenized (token ids, prompt length) per entry. Entries are cut to
    max_length + 1 tokens (inputs and targets then both have max_length);
    entries whose prompt alone leaves no room for the response are dropped."""

    def __init__(self, data, tokenizer, max_length):
        self.examples = []
        self.dropped = 0
        for entry in data:
            prompt, response = format_example(entry)
            prompt_ids = tokenizer.encode(prompt)
            ids = prompt_ids + tokenizer.encode(response) + [END_OF_TEXT]
            if len(prompt_ids) >= max_length:
                self.dropped += 1
                continue
            self.examples.append((ids[:max_length + 1], len(prompt_ids)))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        return self.examples[i]


def collate_instructions(batch, pad_id=END_OF_TEXT, ignore_index=IGNORE_INDEX,
                         mask_prompt=False):
    """Pad a list of (ids, prompt_len) to the longest one in the batch.
    Returns (inputs, targets), both (batch, longest - 1)."""
    longest = max(len(ids) for ids, _ in batch)
    inputs, targets = [], []
    for ids, prompt_len in batch:
        padded = torch.tensor(ids + [pad_id] * (longest - len(ids)))
        x, y = padded[:-1], padded[1:].clone()
        # y[i] is the token after x[i]. ids ends in <|endoftext|>: it stays a
        # target (the model must learn to stop), the padding after it is
        # ignored. By position, not value, so the padding token may equal it.
        y[len(ids) - 1:] = ignore_index
        if mask_prompt:
            # The first response token is y[prompt_len - 1]
            y[:prompt_len - 1] = ignore_index
        inputs.append(x)
        targets.append(y)
    return torch.stack(inputs), torch.stack(targets)


def create_instruct_dataloader(dataset, batch_size, shuffle, drop_last, rank=0,
                               world_size=1, seed=123, num_workers=0, mask_prompt=False):
    """DataLoader over an InstructionDataset. The DistributedSampler gives each
    rank its own part, and its shuffle order depends only on seed and epoch
    (set by train_model), so a resume can skip the batches already seen."""
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank,
                                 shuffle=shuffle, seed=seed, drop_last=drop_last)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        collate_fn=partial(collate_instructions, mask_prompt=mask_prompt),
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
