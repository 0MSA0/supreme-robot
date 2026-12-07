"""Download everything training needs from the internet to a local folder:
the dataset's parquet files, the GPT-2 tokenizer files and the instruction
datasets for fine-tuning.

Run this on a machine with internet (e.g. the cluster's login node), then set
DATA_DIR to the same folder for training, so compute nodes need no internet:

    uv run python -m supreme_robot.download_data /path/to/workspace/data
"""

import os
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

from supreme_robot.instruct_data import (
    INSTRUCT_DATASETS,
    INSTRUCT_SUBDIR,
    download_instruct_dataset,
)
from supreme_robot.streaming_data_loader import (
    DATASET_CONFIG,
    DATASET_REPO,
    TOKENIZER_SUBDIR,
    get_tokenizer,
)


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python -m supreme_robot.download_data <data_dir>")
        raise SystemExit(2)

    data_dir = os.path.abspath(sys.argv[1])
    path = snapshot_download(
        repo_id=DATASET_REPO,
        repo_type="dataset",
        allow_patterns=f"{DATASET_CONFIG}/*.parquet",
        local_dir=data_dir,
    )
    print(f"Downloaded {DATASET_REPO} ({DATASET_CONFIG}) to {path}")

    # Loading the tokenizer once with DATA_DIR set stores its files in
    # DATA_DIR/tiktoken, where training finds them (see get_tokenizer).
    # Always this folder, even if TIKTOKEN_CACHE_DIR is set in this shell.
    os.environ["DATA_DIR"] = data_dir
    os.environ.pop("TIKTOKEN_CACHE_DIR", None)
    get_tokenizer()
    print(f"Cached the GPT-2 tokenizer in {Path(data_dir) / TOKENIZER_SUBDIR}")

    # Where supreme_robot.finetune looks for them (see load_instruct_data)
    for name in INSTRUCT_DATASETS:
        path = download_instruct_dataset(name, Path(data_dir) / INSTRUCT_SUBDIR)
        print(f"Downloaded instruction dataset '{name}' to {path}")

    print(f"Train with: export DATA_DIR={data_dir}")


if __name__ == "__main__":
    main()
