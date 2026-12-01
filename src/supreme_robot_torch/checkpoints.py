import re
from pathlib import Path

import torch

# Checkpoints are named checkpoint_v0.pth, checkpoint_v1.pth, ... (one per epoch)
_CHECKPOINT_NAME = re.compile(r"^checkpoint_v(\d+)\.pth$")


def checkpoint_path(checkpoint_dir, version):
    return Path(checkpoint_dir) / f"checkpoint_v{version}.pth"


def find_latest_checkpoint(checkpoint_dir):
    """Path of the checkpoint with the highest version number, or None."""
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.is_dir():
        return None

    latest_version, latest_path = -1, None
    for path in checkpoint_dir.iterdir():
        match = _CHECKPOINT_NAME.match(path.name)
        if match and int(match.group(1)) > latest_version:
            latest_version, latest_path = int(match.group(1)), path
    return latest_path


def load_latest_checkpoint(checkpoint_dir):
    """Load the newest checkpoint onto the CPU, or return None if there is none."""
    path = find_latest_checkpoint(checkpoint_dir)
    if path is None:
        return None
    return torch.load(path, map_location="cpu")


def save_checkpoint(checkpoint_dir, version, state):
    path = checkpoint_path(checkpoint_dir, version)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Write to a temp file first, then rename: if the job is killed while
    # saving, no half-written file ever counts as the newest checkpoint.
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(state, tmp_path)
    tmp_path.replace(path)
    return path
