# Supreme Robot
In this repository, a large language model is being created for educational purposes.

## Training

Start the default training run:

```bash
uv run supreme-robot
```

Training and model parameters can be set from the command line:

```bash
uv run supreme-robot --epochs 3 --learning-rate 1e-4 --batch-size 4 \
  --context-length 1024 --emb-dim 768 --n-heads 12 --n-layers 12 \
  --wandb-project my-training-run --save-path weights/custom.pth
```

List all available options with `uv run supreme-robot --help`.

## Hyperparameter optimization with SLURM

Start four one-epoch GPT-2-Small jobs:

```bash
sbatch slurmScript.sh
```

The job array tests batch sizes `4` and `8` together with learning rates `1e-4`
and `1.5e-4`. Each run uses the same seed and writes its own W&B run and
checkpoint under `weights/`. Each run processes approximately 5 million
training tokens. Validation loss is measured on the same number of tokens from
the WikiText-103 validation split for both batch sizes.
