"""Download the training dataset's parquet files to a local folder.

Run this on a machine with internet (e.g. the cluster's login node), then set
DATA_DIR to the same folder for training, so compute nodes need no internet:

    uv run python -m supreme_robot.download_data /path/to/workspace/data
"""

import sys

from huggingface_hub import snapshot_download

from supreme_robot.streaming_data_loader import DATASET_CONFIG, DATASET_REPO


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python -m supreme_robot.download_data <data_dir>")
        raise SystemExit(2)

    data_dir = sys.argv[1]
    path = snapshot_download(
        repo_id=DATASET_REPO,
        repo_type="dataset",
        allow_patterns=f"{DATASET_CONFIG}/*.parquet",
        local_dir=data_dir,
    )
    print(f"Downloaded {DATASET_REPO} ({DATASET_CONFIG}) to {path}")
    print(f"Train with: export DATA_DIR={data_dir}")


if __name__ == "__main__":
    main()
