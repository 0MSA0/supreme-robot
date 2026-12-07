import os
from pathlib import Path

import tiktoken
import torch
from datasets import load_dataset
from datasets.distributed import split_dataset_by_node
from torch.utils.data import IterableDataset, DataLoader

# Pre-training datasets, selected with --dataset. Each one is a set of
# parquet files with a "text" column in a HF dataset repo:
#   repo        HF dataset repo
#   train       file pattern of the training split (relative to the repo)
#   validation  file pattern of the validation split; if missing, the last
#               training file is held out as validation split instead
#   val_docs    use only this many documents of the validation split, so the
#               evaluation after each epoch stays short
PRETRAIN_DATASETS = {
    # ~100M tokens of Wikipedia articles
    "wikitext": {
        "repo": "Salesforce/wikitext",
        "train": "wikitext-103-raw-v1/train-*.parquet",
        "validation": "wikitext-103-raw-v1/validation-*.parquet",
    },
    # ~470M tokens of simple short stories (GPT-3.5/4 generated): small
    # models learn to write coherent English quickly
    "tinystories": {
        "repo": "roneneldan/TinyStories",
        "train": "data/train-*.parquet",
        "validation": "data/validation-*.parquet",
    },
    # 10B-token sample of FineWeb-Edu (educational web pages), ~30 GB
    "fineweb-edu": {
        "repo": "HuggingFaceFW/fineweb-edu",
        "train": "sample/10BT/*.parquet",
        "val_docs": 10_000,
    },
}
DEFAULT_PRETRAIN_DATASET = "wikitext"

# Subfolders of DATA_DIR: pre-training datasets (one folder per name) and
# the tokenizer files
PRETRAIN_SUBDIR = "pretrain"
TOKENIZER_SUBDIR = "tiktoken"


def get_tokenizer():
    """The GPT-2 tokenizer. tiktoken downloads its files on first use and by
    default caches them in /tmp, which compute nodes don't share with the
    login node. If DATA_DIR is set, keep them in DATA_DIR/tiktoken instead,
    filled by `python -m supreme_robot.download_data`, so no internet is
    needed. An explicit TIKTOKEN_CACHE_DIR wins."""
    data_dir = os.environ.get("DATA_DIR")
    if data_dir and "TIKTOKEN_CACHE_DIR" not in os.environ:
        os.environ["TIKTOKEN_CACHE_DIR"] = str(Path(data_dir) / TOKENIZER_SUBDIR)
    return tiktoken.get_encoding("gpt2")


def download_pretrain_dataset(name, data_dir):
    """Download the parquet files of a pre-training dataset to
    DATA_DIR/pretrain/<name> and return that folder."""
    from huggingface_hub import snapshot_download

    spec = PRETRAIN_DATASETS[name]
    target = Path(data_dir) / PRETRAIN_SUBDIR / name
    snapshot_download(
        repo_id=spec["repo"],
        repo_type="dataset",
        allow_patterns=[p for p in (spec["train"], spec.get("validation")) if p],
        local_dir=target,
    )
    return target


def pretrain_files(name, split):
    """Sorted parquet files of a split. If DATA_DIR is set, the local copies
    downloaded by `python -m supreme_robot.download_data` (works without
    internet, e.g. on compute nodes); else hf:// paths on the Hub."""
    spec = PRETRAIN_DATASETS[name]
    held_out = "validation" not in spec  # last training file is the validation split
    pattern = spec["train"] if held_out else spec[split]

    data_dir = os.environ.get("DATA_DIR")
    if data_dir:
        # Downloads from before the dataset selection put wikitext directly
        # into DATA_DIR: still found there
        roots = [Path(data_dir) / PRETRAIN_SUBDIR / name, Path(data_dir)]
        files = next((found for root in roots
                      if (found := sorted(str(p) for p in root.glob(pattern)))), [])
        if not files:
            raise FileNotFoundError(
                f"No files match {roots[0] / pattern}. Run `python -m "
                f"supreme_robot.download_data {data_dir} --pretrain {name}` first."
            )
    else:
        from huggingface_hub import HfFileSystem
        files = sorted("hf://" + p for p in
                       HfFileSystem().glob(f"datasets/{spec['repo']}/{pattern}"))

    if held_out:
        if len(files) < 2:
            raise ValueError(f"{name}: need at least 2 files to hold one out, got {files}")
        files = files[-1:] if split == "validation" else files[:-1]
    return files


def load_text_stream(split, name=DEFAULT_PRETRAIN_DATASET):
    """Streaming HF dataset ("text" column) for a split of a pre-training
    dataset from PRETRAIN_DATASETS."""
    if name not in PRETRAIN_DATASETS:
        raise ValueError(f"unknown dataset {name!r}, choose one of {sorted(PRETRAIN_DATASETS)}")
    stream = load_dataset("parquet", data_files=pretrain_files(name, split),
                          split="train", streaming=True)
    stream = stream.select_columns(["text"])
    val_docs = PRETRAIN_DATASETS[name].get("val_docs")
    if split == "validation" and val_docs:
        stream = stream.take(val_docs)
    return stream


class StreamingSupremeDataset(IterableDataset):
    def __init__(self, hf_stream, tokenizer, max_length, stride):
        # hf_stream must already be shuffled and split per rank (see
        # create_streaming_dataloader). Splitting across DataLoader workers is
        # done by the Hugging Face stream itself when iterated inside a worker.
        self.hf_stream = hf_stream
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.stride = stride

        self.eos_id = tokenizer.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})[0]

    def set_epoch(self, epoch):
        # Different shuffle order per epoch (HF combines seed and epoch)
        self.hf_stream.set_epoch(epoch)

    def __iter__(self):
        token_buffer = []

        for item in self.hf_stream:

            tokens = self.tokenizer.encode(item["text"], allowed_special={"<|endoftext|>"})
            tokens.append(self.eos_id)
            token_buffer.extend(tokens)

            # Emit chunks as soon as the buffer holds enough tokens
            while len(token_buffer) >= self.max_length + 1:
                input_chunk = token_buffer[:self.max_length]
                target_chunk = token_buffer[1:self.max_length + 1]

                yield torch.tensor(input_chunk), torch.tensor(target_chunk)

                # Advance the buffer by 'stride' tokens
                token_buffer = token_buffer[self.stride:]


def create_streaming_dataloader(
    hf_stream,
    tokenizer,
    batch_size=4,
    max_length=256,
    stride=128,
    drop_last=True,
    num_workers=0,
    rank=0,
    world_size=1,
    seed=69420,
    buffer_size=10000,
):
    # The seed must be identical on every rank and worker: HF shuffles the
    # list of data files with it before handing files to ranks/workers, so
    # differing seeds could make two shards read the same file.
    stream = hf_stream.shuffle(seed=seed, buffer_size=buffer_size)

    # Give each DDP rank its own disjoint part of the data
    if world_size > 1:
        stream = split_dataset_by_node(stream, rank=rank, world_size=world_size)

    dataset = StreamingSupremeDataset(stream, tokenizer, max_length, stride)

    # IterableDataset: DataLoader must not be given shuffle=True (shuffling is
    # done by the HF stream above).
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        drop_last=drop_last,
        num_workers=num_workers,
    )

    return dataloader
