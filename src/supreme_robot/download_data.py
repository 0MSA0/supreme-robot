"""Download everything training needs from the internet to a local folder:
the selected pre-training and instruction datasets and the GPT-2 tokenizer
files.

Run this on a machine with internet (e.g. the cluster's login node), then set
DATA_DIR to the same folder for training, so compute nodes need no internet:

    uv run python -m supreme_robot.download_data /path/to/workspace/data
    uv run python -m supreme_robot.download_data /path/to/workspace/data \\
        --pretrain wikitext tinystories --finetune alpaca ultrachat
    uv run python -m supreme_robot.download_data /path/to/workspace/data \\
        --pretrain fineweb-edu+dolma --finetune smoltalk

Files already there are not downloaded again.
"""

import argparse
import os
from pathlib import Path

from supreme_robot.instruct_data import (
    INSTRUCT_DATASETS,
    INSTRUCT_SUBDIR,
    download_instruct_dataset,
)
from supreme_robot.streaming_data_loader import (
    DEFAULT_PRETRAIN_DATASET,
    PRETRAIN_DATASETS,
    TOKENIZER_SUBDIR,
    dataset_parts,
    download_pretrain_dataset,
    get_tokenizer,
    train_document_count,
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="supreme_robot.download_data",
        description="Download datasets and tokenizer for training without internet.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("data_dir", help="target folder; train with DATA_DIR set to it")
    p.add_argument("--pretrain", nargs="*", default=[DEFAULT_PRETRAIN_DATASET],
                   type=_pretrain_name, metavar="NAME",
                   help=f"pre-training datasets: {', '.join(PRETRAIN_DATASETS)} or all; "
                        "a mix like fineweb-edu+dolma downloads its parts; no name: none")
    p.add_argument("--finetune", nargs="*", default=["small", "alpaca"],
                   choices=[*INSTRUCT_DATASETS, "all"], metavar="NAME",
                   help=f"instruction datasets: {', '.join(INSTRUCT_DATASETS)} or all; "
                        "no name: none")
    return p.parse_args(argv)


def _pretrain_name(name):
    if name == "all":
        return name
    try:
        dataset_parts(name)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None
    return name


def _expand(names, everything):
    return list(everything) if "all" in names else list(dict.fromkeys(names))


def main(argv=None) -> None:
    args = parse_args(argv)
    data_dir = os.path.abspath(args.data_dir)
    # Training reads from here: document counts and the tokenizer go here too
    os.environ["DATA_DIR"] = data_dir

    pretrain = [part for name in args.pretrain
                for part in (["all"] if name == "all" else dataset_parts(name))]
    for name in _expand(pretrain, PRETRAIN_DATASETS):
        print(f"Downloading pre-training dataset '{name}' ({PRETRAIN_DATASETS[name]['repo']})...")
        path = download_pretrain_dataset(name, data_dir)
        print(f"Downloaded pre-training dataset '{name}' to {path}")
        # Needed to mix it with others; counted now, so training needn't
        print(f"'{name}': {train_document_count(name):,} training documents")

    # Loading the tokenizer once with DATA_DIR set stores its files in
    # DATA_DIR/tiktoken, where training finds them (see get_tokenizer).
    # Always this folder, even if TIKTOKEN_CACHE_DIR is set in this shell.
    os.environ.pop("TIKTOKEN_CACHE_DIR", None)
    get_tokenizer()
    print(f"Cached the GPT-2 tokenizer in {Path(data_dir) / TOKENIZER_SUBDIR}")

    # Where supreme_robot.finetune looks for them (see load_instruct_data)
    for name in _expand(args.finetune, INSTRUCT_DATASETS):
        path = download_instruct_dataset(name, Path(data_dir) / INSTRUCT_SUBDIR)
        print(f"Downloaded instruction dataset '{name}' to {path}")

    print(f"Train with: export DATA_DIR={data_dir}")


if __name__ == "__main__":
    main()
