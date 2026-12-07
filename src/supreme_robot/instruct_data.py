"""Instruction and conversation data for supervised fine-tuning (SFT).

The dataset decides the prompt format, which the checkpoint stores so the
chat prompts the model the same way:

  alpaca  {"instruction", "input", "output"} entries: one instruction and one
          response in the Alpaca prompt template (chat mode "instruct")
  chat    {"messages": [{"role", "content"}, ...]} conversations with any
          number of turns (chat mode "conversation"):

              <|system|>
              You are a helpful assistant.
              <|user|>
              Hi!
              <|assistant|>
              Hello! How can I help?<|endoftext|><|user|>
              ...

          The role headers are plain text, <|endoftext|> is the token that
          ends every answer. The system message is optional.

Every example is tokenized and batched so that:

    inputs:  the tokens + padding
    targets: the inputs shifted left by one, the padding replaced by -100
             (ignored by the loss)

With mask_prompt=True every target that is not part of an answer (the
Alpaca response or an assistant message, each with its <|endoftext|>) is -100
too, so the model is only trained on writing the answers.
"""

import json
import os
import random
import urllib.request
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

IGNORE_INDEX = -100  # torch.nn.CrossEntropyLoss ignores targets with this value
END_OF_TEXT = 50256  # <|endoftext|> of the GPT-2 tokenizer, also used for padding

# Datasets selectable by name with --dataset; anything else is a path to a
# JSON file with a list of {"instruction", "input", "output"} entries.
# Sources:
#   url + file              a JSON file from a URL
#   hf_repo + file          a JSON file from a HF dataset repo
#   hf_repo + files         parquet files (pattern) from a HF dataset repo, in
#                           a "format": "alpaca" (instruction/input/output
#                           columns) or "chat" (a "messages" column: a list
#                           of {role, content})
# A JSON file is in the chat format if its entries have "messages".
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
    # 52,002 entries: the original Stanford Alpaca
    "alpaca-original": {
        "hf_repo": "tatsu-lab/alpaca",
        "files": "data/train-*.parquet",
        "format": "alpaca",
    },
    # 207,865 conversations: UltraChat 200k, SFT split
    "ultrachat": {
        "hf_repo": "HuggingFaceH4/ultrachat_200k",
        "files": "data/train_sft-*.parquet",
        "format": "chat",
    },
    # ~1.04M conversations: SmolTalk (all subsets), used for SmolLM2
    "smoltalk": {
        "hf_repo": "HuggingFaceTB/smoltalk",
        "files": "data/all/train-*.parquet",
        "format": "chat",
    },
}

# Subfolder of DATA_DIR for the instruction datasets
INSTRUCT_SUBDIR = "instruct"

PROMPT_FORMATS = ("alpaca", "chat")

# ── alpaca format ──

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


# ── chat format ──

CHAT_HEADERS = {"system": "<|system|>\n", "user": "<|user|>\n", "assistant": "<|assistant|>\n"}
# Stop sequences for the chat: the model should end its answer with
# <|endoftext|>; these catch it writing the next turn instead
CHAT_STOPS = tuple(h.strip() for h in CHAT_HEADERS.values())


def encode_conversations(conversations, tokenizer, add_generation_prompt=False):
    """[(ids, spans)] for lists of {role, content} messages in the chat
    format. spans: the [start, end) token ranges of the assistant answers,
    each with its <|endoftext|>. add_generation_prompt: end with the
    assistant header, for the model to write the next answer. Every message
    is tokenized on its own (a batch on several threads), the same way in
    training and in the chat."""
    headers = {role: tokenizer.encode_ordinary(h) for role, h in CHAT_HEADERS.items()}
    # encode_ordinary: a literal "<|endoftext|>" in a message is plain text
    contents = iter(tokenizer.encode_ordinary_batch(
        [_message_text(m) for conversation in conversations for m in conversation]))
    encoded = []
    for conversation in conversations:
        ids, spans = [], []
        for message in conversation:
            ids += headers[message["role"]]
            content = next(contents)
            if message["role"] == "assistant":
                spans.append((len(ids), len(ids) + len(content) + 1))
                ids += content + [END_OF_TEXT]
            else:
                ids += content
        if add_generation_prompt:
            ids += headers["assistant"]
        encoded.append((ids, spans))
    return encoded


def _message_text(message):
    text = message["content"].strip()
    return text if message["role"] == "assistant" else text + "\n"


def encode_examples(entries, prompt_format, tokenizer):
    """[(ids, spans)] for entries of either format: token ids of the whole
    example and the [start, end) ranges of the answers in it."""
    if prompt_format == "chat":
        return encode_conversations([e["messages"] for e in entries], tokenizer)
    if not entries:
        return []
    prompts, responses = zip(*(format_example(e) for e in entries))
    encoded = []
    for prompt_ids, response_ids in zip(tokenizer.encode_ordinary_batch(list(prompts)),
                                        tokenizer.encode_ordinary_batch(list(responses))):
        ids = prompt_ids + response_ids + [END_OF_TEXT]
        encoded.append((ids, [(len(prompt_ids), len(ids))]))
    return encoded


# ── loading ──────────────────────────────────────────────────────────────────

def _local_path(name, folder):
    """Where a named dataset lies in folder: its JSON file, or the folder of
    its parquet files."""
    spec = INSTRUCT_DATASETS[name]
    return Path(folder) / (spec["file"] if "file" in spec else name)


def download_instruct_dataset(name, target_dir):
    """Download the named dataset to target_dir and return its path (see
    _local_path)."""
    spec = INSTRUCT_DATASETS[name]
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    path = _local_path(name, target_dir)
    if "hf_repo" in spec:
        from huggingface_hub import hf_hub_download, snapshot_download
        if "files" in spec:
            snapshot_download(spec["hf_repo"], repo_type="dataset",
                              allow_patterns=spec["files"], local_dir=path)
            return path
        return Path(hf_hub_download(spec["hf_repo"], spec["file"], repo_type="dataset",
                                    local_dir=target_dir))
    tmp = path.with_name(path.name + ".tmp")
    with urllib.request.urlopen(spec["url"], timeout=60) as response:
        tmp.write_bytes(response.read())
    tmp.replace(path)
    return path


def load_instruct_data(name_or_path):
    """(entries, prompt format): {"instruction", "input", "output"} entries
    ("alpaca") or {"messages"} conversations ("chat"). A known name is read
    from DATA_DIR/instruct (filled by `python -m supreme_robot.download_data`)
    and, if missing there, downloaded into it (or into the HF cache folder
    when DATA_DIR is unset)."""
    if name_or_path not in INSTRUCT_DATASETS:
        path = Path(name_or_path)
        if not path.is_file():
            raise SystemExit(f"error: --dataset {name_or_path!r} is neither one of "
                             f"{sorted(INSTRUCT_DATASETS)} nor a JSON file")
        return _read_json(path)

    spec = INSTRUCT_DATASETS[name_or_path]
    data_dir = os.environ.get("DATA_DIR")
    folder = (Path(data_dir) if data_dir else
              Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
              ) / INSTRUCT_SUBDIR
    path = _local_path(name_or_path, folder)
    if "files" not in spec:
        if not path.is_file():
            path = download_instruct_dataset(name_or_path, folder)
        return _read_json(path)

    files = sorted(path.glob(spec["files"]))
    if not files:
        download_instruct_dataset(name_or_path, folder)
        files = sorted(path.glob(spec["files"]))
    return _read_parquet(files, spec["format"]), spec["format"]


def _read_json(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if data and "messages" in data[0]:
        return [c for c in (_clean_conversation(e["messages"]) for e in data) if c], "chat"
    for entry in data:
        entry.setdefault("input", "")
    return data, "alpaca"


def _read_parquet(files, fmt):
    """Entries from parquet files, read in batches."""
    import pyarrow.parquet as pq

    columns = ["instruction", "input", "output"] if fmt == "alpaca" else ["messages"]
    data = []
    for file in files:
        for batch in pq.ParquetFile(file).iter_batches(columns=columns, batch_size=4096):
            for row in batch.to_pylist():
                if fmt == "chat":
                    entry = _clean_conversation(row["messages"])
                else:
                    entry = {k: row[k] or "" for k in columns}
                    if not (entry["instruction"].strip() and entry["output"].strip()):
                        entry = None
                if entry is not None:
                    data.append(entry)
    return data


def _clean_conversation(messages):
    """{"messages": [{role, content}]} with only system, user and assistant
    messages, or None if no assistant message has content (nothing to train
    on)."""
    messages = [{"role": m["role"], "content": m["content"] or ""} for m in messages
                if m["role"] in CHAT_HEADERS]
    if not any(m["role"] == "assistant" and m["content"].strip() for m in messages):
        return None
    return {"messages": messages}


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
    """Tokenized (token ids, answer spans) per entry; spans are the
    [start, end) token ranges of the answers. Entries are cut to
    max_length + 1 tokens (inputs and targets then both have max_length): a
    long conversation keeps its first turns. Entries whose first answer
    starts only after that are dropped. Token ids are kept as uint16 arrays
    (the GPT-2 vocabulary fits), so large datasets need little memory."""

    def __init__(self, data, tokenizer, max_length, prompt_format="alpaca", chunk_size=10_000):
        self.examples = []
        self.dropped = 0
        self.truncated = 0
        # In chunks: tiktoken tokenizes a batch on several threads
        for start in range(0, len(data), chunk_size):
            for ids, spans in encode_examples(data[start:start + chunk_size], prompt_format,
                                              tokenizer):
                if not spans or spans[0][0] >= max_length:
                    self.dropped += 1
                    continue
                if len(ids) > max_length + 1:
                    self.truncated += 1
                    ids = ids[:max_length + 1]
                    spans = [(s, min(e, len(ids))) for s, e in spans if s < len(ids)]
                self.examples.append((np.array(ids, dtype=np.uint16),
                                      np.array(spans, dtype=np.int32)))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        return self.examples[i]


def collate_instructions(batch, pad_id=END_OF_TEXT, ignore_index=IGNORE_INDEX,
                         mask_prompt=False):
    """Pad a list of (ids, answer spans) to the longest one in the batch.
    Returns (inputs, targets), both (batch, longest - 1)."""
    longest = max(len(ids) for ids, _ in batch)
    inputs, targets = [], []
    for ids, spans in batch:
        padded = torch.full((longest,), pad_id, dtype=torch.long)
        padded[:len(ids)] = torch.as_tensor(np.asarray(ids, dtype=np.int64))
        x, y = padded[:-1], padded[1:].clone()
        # y[i] is the token after x[i]. Each answer ends in <|endoftext|>: it
        # stays a target (the model must learn to stop), the padding after
        # the end is ignored. By position, not value, so the padding token
        # may equal it.
        y[len(ids) - 1:] = ignore_index
        if mask_prompt:
            # Only the answers count: token t is the target y[t - 1]
            keep = torch.zeros(len(y), dtype=torch.bool)
            for start, end in spans:
                keep[start - 1:end - 1] = True
            y[~keep] = ignore_index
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
