import json
import re
from pathlib import Path

import torch

# Checkpoints are named checkpoint_v0.pth, checkpoint_v1.pth, ... The version
# grows with every save. End-of-epoch checkpoints are all kept; mid-epoch ones
# end in "_partial" and only the newest is kept (see save_checkpoint).
_CHECKPOINT_NAME = re.compile(r"^checkpoint_v(\d+)(_partial)?\.pth$")


def checkpoint_path(checkpoint_dir, version, partial=False):
    suffix = "_partial" if partial else ""
    return Path(checkpoint_dir) / f"checkpoint_v{version}{suffix}.pth"


def _list_checkpoints(checkpoint_dir):
    """(version, is_partial, path) of every checkpoint in the folder."""
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.is_dir():
        return []
    found = []
    for path in checkpoint_dir.iterdir():
        match = _CHECKPOINT_NAME.match(path.name)
        if match:
            found.append((int(match.group(1)), match.group(2) is not None, path))
    return found


def find_latest_checkpoint(checkpoint_dir):
    """Path of the checkpoint with the highest version number (mid-epoch or
    not), or None."""
    found = _list_checkpoints(checkpoint_dir)
    return max(found)[2] if found else None


def load_latest_checkpoint(checkpoint_dir):
    """Load the newest checkpoint onto the CPU, or return None if there is none."""
    path = find_latest_checkpoint(checkpoint_dir)
    if path is None:
        return None
    return torch.load(path, map_location="cpu")


def check_resume_matches(checkpoint, model_config, args, verbose=True):
    """The model must match the checkpoint exactly. Changed training settings
    only get a warning: optimizer and LR schedule come from the checkpoint,
    so for example a new --lr has no effect when resuming."""
    saved_model = checkpoint.get("model_config")
    if saved_model is not None and saved_model != model_config:
        raise SystemExit(
            f"error: run '{args.run_name}' was trained with model config "
            f"{saved_model}, but this run uses {model_config}. "
            "Use a new --run-name, or the same --model/--drop-rate."
        )

    # Raising --epochs is the normal way to train on, so it gets no warning
    saved_args = checkpoint.get("args") or {}
    changed = [f"{k}: {saved_args[k]} -> {v}" for k, v in vars(args).items()
               if k in saved_args and saved_args[k] != v and k != "epochs"]
    if changed and verbose:
        print("Warning: settings differ from the checkpoint (old -> new): "
              + ", ".join(changed))


def save_run_config(checkpoint_dir, config):
    """Write the run's settings to <checkpoint_dir>/config.json, readable
    without loading a checkpoint. Each job writes it at its start, so after a
    resume it shows that job's settings; the earlier file is kept as
    config_<started_at>.json if the settings changed."""
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = checkpoint_dir / "config.json"

    if path.is_file():
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            old = None
        if old is not None and _settings(old) != _settings(config):
            stamp = str(old.get("started_at", "old")).replace(":", "-")
            path.replace(checkpoint_dir / f"config_{stamp}.json")

    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(json.dumps(config, indent=2, sort_keys=True, default=str),
                        encoding="utf-8")
    tmp_path.replace(path)
    return path


# Entries that change with every job even when the settings stay the same
_JOB_KEYS = {"started_at", "slurm_job_id", "resumed_from_version", "run_name"}


def _settings(config):
    return {k: v for k, v in config.items() if k not in _JOB_KEYS}


def save_checkpoint(checkpoint_dir, version, state, partial=False):
    """Save state as checkpoint `version`. partial=True marks a mid-epoch
    checkpoint. After saving, older mid-epoch checkpoints are deleted: the
    new one (or the end of the epoch) supersedes them, and each one is as
    large as the model plus optimizer state."""
    path = checkpoint_path(checkpoint_dir, version, partial)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Write to a temp file first, then rename: if the job is killed while
    # saving, no half-written file ever counts as the newest checkpoint.
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(state, tmp_path)
    tmp_path.replace(path)

    for old_version, old_partial, old_path in _list_checkpoints(checkpoint_dir):
        if old_partial and old_version < version:
            old_path.unlink(missing_ok=True)
    return path
