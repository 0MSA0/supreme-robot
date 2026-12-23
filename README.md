# Supreme Robot

A GPT-style large language model built from scratch in PyTorch, for educational purposes.

**Languages:** [English](#english) · [Deutsch](#deutsch)

---

<a id="english"></a>

## English

### Contents

1. [Overview](#overview)
2. [Setup on the cluster (once)](#setup-on-the-cluster-once)
3. [Pre-training on a GPU cluster](#pre-training-on-a-gpu-cluster)
4. [Instruction fine-tuning](#instruction-fine-tuning)
5. [Run folders: checkpoints, resuming, configuration](#run-folders-checkpoints-resuming-configuration)
6. [Chatting with the model (CLI)](#chatting-with-the-model-cli)
7. [REST API (OpenAI-compatible)](#rest-api-openai-compatible)
8. [Training locally](#training-locally)
9. [Environment variables](#environment-variables)

### Overview

| Command | What it does |
| --- | --- |
| `python -m supreme_robot` (`supreme-robot`) | Pre-trains a GPT-2 or JENSEN-GPT model on WikiText-103, TinyStories, FineWeb-Edu, Dolma or a mix of them |
| `python -m supreme_robot.finetune` (`supreme-robot-finetune`) | Fine-tunes a pre-trained model on instructions (Alpaca format) or conversations (chat format) |
| `python -m supreme_robot.chat` (`supreme-robot-chat`) | Interactive chat with a trained model in the terminal |
| `python -m supreme_robot.api` (`supreme-robot-api`) | Serves a trained model over an OpenAI-compatible REST API |
| `python -m supreme_robot.download_data <dir>` | Downloads the selected datasets and the tokenizer for offline use |
| `slurmScript.sh` | Slurm job script: runs pre-training or fine-tuning with `torchrun` on one or more nodes |

Every command shows all of its options with `--help`.

**Typical workflow:**

1. [Setup](#setup-on-the-cluster-once): install the packages and download the datasets on the login node.
2. [Pre-training](#pre-training-on-a-gpu-cluster): the model learns language from a large text corpus. Result: a *base model* that continues text.
3. [Fine-tuning](#instruction-fine-tuning): the base model learns to answer instructions or to hold a conversation.
4. [Chat](#chatting-with-the-model-cli) or [REST API](#rest-api-openai-compatible): try the model in the terminal or use it from other programs.

Each training run (pre-training or fine-tuning) gets its own folder `CHECKPOINT_ROOT/<run name>` with its checkpoints and the configuration it used (see [Run folders](#run-folders-checkpoints-resuming-configuration)). `CHECKPOINT_ROOT` defaults to `<repo>/checkpoints`.

### Setup on the cluster (once)

Run these steps on the **login node**, because compute nodes often have no internet access:

```bash
git clone <repo-url> supreme-robot && cd supreme-robot

curl -LsSf https://astral.sh/uv/install.sh | sh      # only if uv is missing
uv sync                                               # Python 3.14 + packages (PyTorch with CUDA 12.8)
uv run wandb login                                    # Weights & Biases API key -> ~/.netrc

# Datasets and GPT-2 tokenizer (default: wikitext + the instruction sets small and alpaca)
uv run python -m supreme_robot.download_data <workspace>/data

# Choose the datasets yourself ("all" = every dataset, the option without a name = none,
# a mix like fineweb-edu+dolma = both parts)
uv run python -m supreme_robot.download_data <workspace>/data \
    --pretrain fineweb-edu --finetune smoltalk alpaca
```

- Use a workspace or another filesystem that **all nodes can see** for `<workspace>/data`, and later also for `CHECKPOINT_ROOT`. FineWeb-Edu alone takes ~28 GB (Dolma ~16 GB), so the home directory is usually too small.
- You can run `download_data` again at any time to add more datasets. Files that are already there are skipped.
- Folder layout: pre-training datasets go to `<data>/pretrain/<name>/`, instruction datasets to `<data>/instruct/`, the tokenizer to `<data>/tiktoken/`.

Optional: fine-tuning without `--base` and the chat without a checkpoint both fall back to the pretrained GPT-2 small weights. Download them once to `weights/`:

```bash
mkdir -p weights
curl -L -o weights/gpt2-small-124M.pth \
  https://huggingface.co/rasbt/gpt2-from-scratch-pytorch/resolve/main/gpt2-small-124M.pth
```

### Pre-training on a GPU cluster

Submit jobs **from the repo root**. The Slurm logs go to `logs/<job name>-<job id>.out/.err`.

```bash
DATA_DIR=<workspace>/data sbatch [resources] slurmScript.sh [training options]
```

Options **before** `slurmScript.sh` go to Slurm (GPUs, nodes, time, partition, see [Selecting the resources](#4-selecting-the-resources)). Everything **after** it is passed to the training program. You don't need to edit the script. The script:

- starts one DDP process per GPU on each node (`srun` + `torchrun`),
- switches to offline mode by itself if the node has no internet. `DATA_DIR` is then required, and wandb logs offline (upload later with `uv run wandb sync wandb/offline-run-*`),
- saves a checkpoint shortly before the time limit, stops and requeues the job, which continues the run when it starts again (see [Resuming a run](#resuming-a-run)).

#### 1. Selecting the dataset

Choose the pre-training dataset with `--dataset`:

| `--dataset` | Source | Size | Validation split | Suitable for |
| --- | --- | --- | --- | --- |
| `wikitext` (default) | [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext) (`wikitext-103-raw-v1`) | ~100M tokens, ~300 MB | Its own validation split | Tests of the setup. Too small for more than GPT-2 small |
| `tinystories` | [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) | ~0.5B tokens, ~1 GB | Its own validation split | Fast experiments: simple short stories, small models quickly write coherent text |
| `fineweb-edu` | [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (`sample-10BT`) | ~10B tokens, ~28 GB | The last of the 14 files is held out. 10,000 documents from it are used | Real pre-training, from GPT-2 medium upwards |
| `dolma` | [allenai/dolma](https://huggingface.co/datasets/allenai/dolma) (`v1_6-sample`) | ~8–10B tokens, ~16.4 GB | The last `.json.gz` shard is held out. 10,000 documents from it are used | Real pre-training on a diverse mix (web, Wikipedia, books, code, papers) |

- With `DATA_DIR` set, the local copy is read. It must have been downloaded with `download_data --pretrain <name>`. Without `DATA_DIR`, the dataset is streamed from the Hugging Face Hub (or `olmo-data.org` for Dolma).
- Rule of thumb for the amount of data: about 20 training tokens per model parameter (GPT-2 medium: ~7B tokens), more is better.
- **FineWeb-Edu / Dolma: skip the counting pass.** Before training, the program counts the optimizer steps of one epoch by tokenizing the whole dataset once. For 10B tokens this takes hours. `--steps-per-epoch` skips it (≈ training tokens / 524,288 with the default `--total-batch-tokens`). The value only shapes the learning-rate schedule: the epoch still ends when the data runs out.
  - FineWeb-Edu: `--steps-per-epoch 17700`.
  - Dolma: between ~15000 and ~19000, because its exact size is not published. Let a short test job count it once (the log prints `… optimizer steps per epoch`) and use that number.
- **Mixing datasets:** join the names with `+`, e.g. `--dataset fineweb-edu+dolma`. Useful when one dataset is too small for the model: instead of repeating the same data over many epochs, the model sees more different text.
  - How it works: the documents of the datasets are interleaved at random, in proportion to their sizes. Every document is read exactly once per epoch, so one epoch of `fineweb-edu+dolma` contains both datasets in full (~18–20B tokens).
  - Preparation: download with `download_data --pretrain fineweb-edu+dolma` and set `DATA_DIR` (mixes can't be streamed from the Hub). The download also counts the documents of each dataset once, which the shares are computed from (Dolma: a few minutes; saved in `doc_counts.json` next to the data). The training log shows the shares (`Mix: …`).
  - `--steps-per-epoch`: about the sum of the parts (FineWeb-Edu 17700 + the counted Dolma value). For the exact number, let a test job count it once.
  - Validation: each dataset separately (`val/fineweb-edu/loss`, `val/dolma/loss`), and `val/loss` is the mean of both. `val/fineweb-edu/loss` can be compared directly with runs on FineWeb-Edu alone.
- To add another dataset (Parquet or JSONL files with a `text` column, in a Hugging Face repo or, like Dolma, listed in a URL file `url_list`), add an entry to `PRETRAIN_DATASETS` in [src/supreme_robot/streaming_data_loader.py](src/supreme_robot/streaming_data_loader.py).

#### 2. Selecting the model configuration

Choose the model size and attention architecture with `--model`:

| `--model` | Parameters | `emb_dim` | `n_layers` | `n_heads` | `context_length` | Attention / position |
| --- | --- | --- | --- | --- | --- | --- |
| `gpt2-small` (default) | ~163M | 768 | 12 | 12 | 1024 | Learned `pos_emb`, full causal |
| `gpt2-medium` | ~406M | 1024 | 24 | 16 | 1024 | Learned `pos_emb`, full causal |
| `gpt2-large` | ~838M | 1280 | 36 | 20 | 1024 | Learned `pos_emb`, full causal |
| `gpt2-xl` | ~1.6B | 1600 | 48 | 25 | 1024 | Learned `pos_emb`, full causal |
| `jensen-gpt-small` | ~162M | 768 | 12 | 12 | 2048 | 3:1 SWA-512 RoPE / global NoPE, RMSNorm (incl. QK-Norm), ReLU² FFN |
| `jensen-gpt-medium` | ~405M | 1024 | 24 | 16 | 2048 | 3:1 SWA-512 RoPE / global NoPE, RMSNorm (incl. QK-Norm), ReLU² FFN |
| `jensen-gpt-large` | ~837M | 1280 | 36 | 20 | 2048 | 3:1 SWA-512 RoPE / global NoPE, RMSNorm (incl. QK-Norm), ReLU² FFN |
| `jensen-gpt-xl` | ~1.6B | 1600 | 48 | 25 | 2048 | 3:1 SWA-512 RoPE / global NoPE, RMSNorm (incl. QK-Norm), ReLU² FFN |

All presets use the GPT-2 tokenizer (vocabulary 50257). To add a new size, add an entry to `MODEL_CONFIGS` in [src/supreme_robot/config.py](src/supreme_robot/config.py).

**GPT-2 vs. JENSEN-GPT.** The `jensen-gpt-*` presets keep the structure of GPT-2 but change some parts, following the architecture of Amazon Ergo:

| Part | `gpt2-*` | `jensen-gpt-*` |
| --- | --- | --- |
| Attention | Every layer sees all earlier tokens | 3 of 4 layers are *local*: each token only sees the last 512 tokens (sliding window, SWA). Every 4th layer is *global* and sees all earlier tokens |
| Position information | Learned position embedding (`pos_emb`), added once at the input | Local layers: rotary position encoding (RoPE, computed in FP32). Global layers: none (NoPE) |
| Normalization | LayerNorm | RMSNorm, plus RMSNorm on the queries and keys of every head (QK-Norm) |
| Feed-forward network | GELU | ReLU², i.e. relu(x)² |
| Context length | 1024 | 2048 |
| Dropout (default) | 0.1 | 0.0 |

JENSEN-GPT models must be pre-trained from scratch: the GPT-2 weights in `weights/` don't fit them.

**Speed.** Global layers use FlashAttention (PyTorch SDPA). Local layers use FlexAttention, which skips the parts of the attention matrix outside the window. FlexAttention only runs with `torch.compile` on CUDA and without dropout. Otherwise (`--no-compile`, CPU, or dropout > 0 during training) the local layers fall back to SDPA with a mask: same result, but slower, because the full attention matrix is computed.

**Dropout.** `--drop-rate` overrides the preset's value. For pre-training on a lot of data (1–2 epochs of FineWeb-Edu or Dolma), `--drop-rate 0.0` is better for GPT-2 too: dropout then only slows learning.

#### 3. Selecting the training configuration

| Option | Default | Meaning |
| --- | --- | --- |
| `--epochs` | 1 | Total number of epochs (a resumed run continues up to this) |
| `--lr` | 6e-4 | Peak learning rate after the warmup. For GPT-2 medium and larger, 3e-4 is safer |
| `--min-lr-ratio` | 0.1 | Cosine decay down to `lr * min_lr_ratio` |
| `--warmup-steps` | 100 | Linear warmup, capped at 10 % of all steps. For long runs (FineWeb-Edu) ~700 |
| `--total-batch-tokens` | 524288 (2^19) | Tokens per optimizer step **over all GPUs**, i.e. the batch size the optimizer sees |
| `--micro-batch-size` | 32 | Sequences per GPU per forward pass. This only affects memory: gradient accumulation makes up the rest |
| `--weight-decay` | 0.1 | AdamW weight decay |
| `--max-grad-norm` | 1.0 | Gradient clipping |
| `--steps-per-epoch` | – | Skips the counting pass over the data at the start |
| `--no-compile` | off | Disables `torch.compile` |
| `--num-workers` | 2 | DataLoader workers per GPU |
| `--shuffle-seed`, `--shuffle-buffer-size` | 69420, 10000 | Shuffling of the streaming dataset |

Run options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--run-name` | Slurm job ID | Name of the run folder. The same name again resumes the run |
| `--checkpoint-every` | 0 | Also save a mid-epoch checkpoint every N optimizer steps (only the newest one is kept) |
| `--stop-margin` | 600 | Seconds before the job's end at which to save and stop |
| `--wandb-project` | `supreme-robot-torch` | Weights & Biases project |

**Effective batch size:** the gradient accumulation steps are computed as `total_batch_tokens / (micro_batch_size × context_length × number of GPUs)`, with `context_length` 1024 for `gpt2-*` and 2048 for `jensen-gpt-*`. Example: GPT-2 medium with `--micro-batch-size 16` on 8 GPUs → 524,288 / (16 × 1024 × 8) = 4 micro-batches per optimizer step. A JENSEN-GPT sequence is twice as long, so `--micro-batch-size 8` gives the same tokens per micro-batch and the same 4 micro-batches. If a GPU runs out of memory, lower `--micro-batch-size`. The optimizer still sees the same batch size, so the training does not change.

**Choose `--epochs` before the start.** The learning-rate curve is computed from the total number of steps (`steps_per_epoch × epochs`). If you raise `--epochs` when resuming, the curve is recomputed for the new length and the learning rate jumps up again in the middle of the run.

#### 4. Selecting the resources

| `sbatch` option | Default in the script | Meaning |
| --- | --- | --- |
| `--partition` | `gpu8` | Partition (queue) |
| `--gres=gpu:N` | `gpu:4` | GPUs **per node** |
| `--nodes` | 1 | Number of nodes |
| `--time` | `01:00:00` | Time limit |
| `--cpus-per-task` | 16 | CPU cores per node (for the DataLoader workers) |
| `--mem` | cluster default | RAM per node, e.g. `--mem=500G` |

Partition names and limits depend on the cluster (check them with `sinfo`). The script's default partition `gpu8` only exists on DACHS: on other clusters, always pass `--partition`. The tables below follow the bwHPC wiki as of December 2026; AMD GPUs (MI300A) **do not work** on either cluster, because `uv sync` installs PyTorch for NVIDIA (CUDA).

**DACHS** ([hardware](https://wiki.bwhpc.de/e/DACHS/Hardware)):

| Partition | Nodes | GPUs per node | Max. time | Notes |
| --- | --- | --- | --- | --- |
| `gpu1` | 45 | 1× NVIDIA L40S (48 GB) | 72 h | Multi-node: `--nodes=N --gres=gpu:1` (up to 16 nodes) |
| `gpu4` | 1 | 4× AMD MI300A | 72 h | Does not work (AMD) |
| `gpu8` | 1 | 8× NVIDIA H100 (80 GB) | 48 h | Use all GPUs with `--gres=gpu:8 --cpus-per-task=64` |

On DACHS, Slurm gives little RAM by default (5 GB per core, on `gpu1` 5 GB per node). Request more with more cores or with `--mem`. Otherwise the job is killed when it loads data.

**bwUniCluster 3.0** ([hardware](https://wiki.bwhpc.de/e/BwUniCluster3.0/Hardware_and_Architecture), [queues](https://wiki.bwhpc.de/e/BwUniCluster3.0/Running_Jobs)):

| Partition | Nodes | GPUs per node | Max. time | Max. nodes per job | Notes |
| --- | --- | --- | --- | --- | --- |
| `gpu_h100` | 20 | 4× NVIDIA H100 (94 GB) | 72 h | 12 | The largest H100 partition. Up to 24 cores per GPU: `--cpus-per-task=96` |
| `gpu_h100_il` | part of 14 Ice Lake nodes | 4× NVIDIA H100 (80 GB) | 48 h | 5 | Up to 16 cores per GPU: `--cpus-per-task=64` |
| `gpu_a100_il` | part of 14 Ice Lake nodes | 4× NVIDIA A100 (80 GB) | 48 h | 9 | Up to 16 cores per GPU: `--cpus-per-task=64` |
| `dev_gpu_h100` | (H100 nodes) | 4× NVIDIA H100 (94 GB) | 30 min | 1 | For tests only: one running job at a time. Good for the test job before a long run |
| `dev_gpu_a100_il` | (Ice Lake nodes) | 4× NVIDIA A100 (80 GB) | 30 min | 1 | For tests only, like `dev_gpu_h100` |
| `gpu_mi300` | 1 | 4× AMD MI300A | 72 h | 1 | Does not work (AMD) |

On bwUniCluster every node has 4 GPUs, so `--gres=gpu:4` is the script's default already. For more GPUs, use several nodes (`--nodes=N`). The default memory is ample (~190 GB per H100, ~125 GB per A100), so `--mem` is usually not needed. Put the data and `CHECKPOINT_ROOT` in a workspace (Lustre, visible on all nodes), not in `$TMPDIR`, which is local to each node and deleted after the job.

#### Examples

```bash
# Test of the setup: GPT-2 small on WikiText-103, 1 node, 4 GPUs, 1 hour
DATA_DIR=<workspace>/data AUTO_REQUEUE=0 sbatch slurmScript.sh --run-name small

# GPT-2 small on TinyStories
DATA_DIR=<workspace>/data sbatch --time=08:00:00 slurmScript.sh \
    --dataset tinystories --run-name stories

# Learning-rate experiment
DATA_DIR=<workspace>/data sbatch slurmScript.sh --lr 3e-4 --run-name hpo-lr3e-4

# GPT-2 medium on FineWeb-Edu (2 epochs ≈ 19B tokens), all 8 H100 of the gpu8 node, 48 hours
DATA_DIR=<workspace>/data sbatch --time=48:00:00 --gres=gpu:8 --cpus-per-task=64 \
    slurmScript.sh --model gpt2-medium --dataset fineweb-edu --steps-per-epoch 17700 \
    --epochs 2 --lr 3e-4 --warmup-steps 700 --drop-rate 0.0 --micro-batch-size 16 \
    --num-workers 4 --checkpoint-every 1000 --run-name medium

# JENSEN-GPT medium on Dolma, all 8 H100 of the gpu8 node, 48 hours (context 2048, so half the micro-batch;
# dropout is already 0.0; take --steps-per-epoch from a counting test job, see above)
DATA_DIR=<workspace>/data sbatch --time=48:00:00 --gres=gpu:8 --cpus-per-task=64 \
    slurmScript.sh --model jensen-gpt-medium --dataset dolma --steps-per-epoch <counted> \
    --epochs 2 --lr 3e-4 --warmup-steps 700 --micro-batch-size 8 \
    --num-workers 4 --checkpoint-every 1000 --run-name jensen-medium

# Several nodes: --nodes plus --gres per node (DACHS: 4 L40S nodes)
DATA_DIR=<workspace>/data sbatch --partition=gpu1 --nodes=4 --gres=gpu:1 --mem=200G \
    slurmScript.sh --model gpt2-small --dataset tinystories --micro-batch-size 16 --run-name multi

# bwUniCluster: 30-minute test of the GPT-2 medium settings on the dev partition
DATA_DIR=<workspace>/data AUTO_REQUEUE=0 sbatch --partition=dev_gpu_h100 --time=00:30:00 --cpus-per-task=96 \
    slurmScript.sh --model gpt2-medium --dataset fineweb-edu --steps-per-epoch 17700 \
    --epochs 2 --lr 3e-4 --warmup-steps 700 --drop-rate 0.0 --micro-batch-size 16 \
    --num-workers 4 --run-name medium-test

# bwUniCluster: GPT-2 medium on 2 H100 nodes (8 GPUs), 48 hours
DATA_DIR=<workspace>/data sbatch --partition=gpu_h100 --nodes=2 --gres=gpu:4 --cpus-per-task=96 \
    --time=48:00:00 slurmScript.sh --model gpt2-medium --dataset fineweb-edu \
    --steps-per-epoch 17700 --epochs 2 --lr 3e-4 --warmup-steps 700 --drop-rate 0.0 \
    --micro-batch-size 16 --num-workers 4 --checkpoint-every 1000 --run-name medium

# Checkpoints somewhere other than <repo>/checkpoints
CHECKPOINT_ROOT=<workspace>/checkpoints DATA_DIR=<workspace>/data sbatch slurmScript.sh ...
```

Before a long run, submit a short test job (e.g. `--time=00:30:00`) with the same options and `AUTO_REQUEUE=0`, so it does not requeue itself at the time limit. It shows whether the micro-batch fits into GPU memory, and the step rate in wandb tells you how long an epoch takes: time per epoch ≈ steps per epoch / steps per second.

#### Monitoring a job

- `squeue -u $USER` shows your jobs, `tail -f logs/gpt2-train-<job id>.out` the output.
- After the time limit, a requeued job is `PENDING` again under the same job ID, and its next start appends to the same log (`Job <id> (start 2): …`).
- In Weights & Biases: `train/loss`, `train/learning_rate` and `train/grad_norm` every 10 steps, `val/loss` and `val/perplexity` after each epoch (for a dataset mix also per part, e.g. `val/dolma/loss`).
- After the last epoch of pre-training or fine-tuning (not after a stop for the time limit) the log shows a `TEXT SAMPLE` block (after fine-tuning, below the test answers) as a quick check: the header names the checkpoint used, then an untrained model (random weights, for comparison) and the trained model continue the prompt "Hello I am". The generated text stands between `>>>` and `<<<`. Sampling is random, so the text differs every time.

### Instruction fine-tuning

A pre-trained model only continues text. Fine-tuning teaches it to answer instructions or to hold a conversation. The same job script runs fine-tuning when `ENTRY=supreme_robot.finetune` is set. Resources, the time limit, resuming and `config.json` work the same as in pre-training.

```bash
# Quick test: GPT-2 small weights, 1,100 instructions
DATA_DIR=<workspace>/data ENTRY=supreme_robot.finetune sbatch slurmScript.sh \
    --dataset small --run-name sft-test

# Instructions: newest checkpoint of the pre-training run "medium", Alpaca (52k)
DATA_DIR=<workspace>/data ENTRY=supreme_robot.finetune sbatch slurmScript.sh \
    --base medium --dataset alpaca --run-name sft-alpaca

# Chat model: SmolTalk conversations on all 8 GPUs of the gpu8 node
DATA_DIR=<workspace>/data ENTRY=supreme_robot.finetune \
    sbatch --time=12:00:00 --gres=gpu:8 --cpus-per-task=64 slurmScript.sh \
    --base medium --dataset smoltalk --mask-prompt --epochs 2 --lr 1e-4 \
    --batch-size 128 --micro-batch-size 16 --warmup-steps 200 \
    --checkpoint-every 1000 --run-name sft-chat
```

**Selecting the dataset** with `--dataset`:

| `--dataset` | Source | Examples | Format |
| --- | --- | --- | --- |
| `small` (default) | [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) (ch. 7) | 1,100 | Alpaca: instructions, for quick tests |
| `alpaca` | [yahma/alpaca-cleaned](https://huggingface.co/datasets/yahma/alpaca-cleaned) | 51,760 | Alpaca: instructions (Stanford Alpaca, cleaned) |
| `alpaca-original` | [tatsu-lab/alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) | ~52,000 | Alpaca: instructions (original Stanford Alpaca) |
| `ultrachat` | [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) (`train_sft`) | 207,865 | Chat: multi-turn conversations (~3 answers each) |
| `smoltalk` | [HuggingFaceTB/smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) (`all`) | ~1,040,000 | Chat: conversations, partly with system prompts. Made for small models |
| path to a `.json` file | your own data | – | Alpaca: a list of `{instruction, input, output}` entries, or chat: a list of `{"messages": [{"role", "content"}, …]}` entries (roles `system`, `user`, `assistant`) |

The dataset determines the **prompt format**. The format is stored in the checkpoint, so the chat automatically prompts the model the same way:

- **Alpaca** (instruction datasets): one instruction and one response in the Alpaca template. Chat mode `instruct`: every message is answered on its own.
- **Chat** (conversations): the whole conversation with all turns, in this format:

  ```text
  <|system|>
  You are a helpful assistant.
  <|user|>
  Hi!
  <|assistant|>
  Hello! How can I help?<|endoftext|><|user|>
  …
  ```

  The role headers are plain text, and every answer ends with the `<|endoftext|>` token. The system message is optional. Chat mode `conversation`: the model sees the whole conversation so far.

Notes:

- Use **`--mask-prompt`** for conversations. The loss is then computed on the assistant answers of all turns only, not on the system and user messages.
- Examples longer than the context length (1024 tokens for GPT-2, 2048 for JENSEN-GPT, or `--max-length`) are cut: a long conversation keeps its first turns. Examples whose first answer starts only after that limit are dropped. The log shows how many.
- With `DATA_DIR` set, the copy from `download_data --finetune <name>` is read. If it is missing, the dataset is downloaded on the first run, which needs internet.
- Every GPU process loads the whole dataset into memory. `smoltalk` needs several GB of RAM per process, so request enough memory (see [Selecting the resources](#4-selecting-the-resources)).
- 5 % of the examples are held out for validation and 10 % for the test answers. `--seed` determines the split.
- To add another dataset, add an entry to `INSTRUCT_DATASETS` in [src/supreme_robot/instruct_data.py](src/supreme_robot/instruct_data.py).

**Options:**

| Option | Default | Meaning |
| --- | --- | --- |
| `--base` | GPT-2 small weights in `weights/` | Starting model: a pre-training run name (its newest checkpoint), a checkpoint folder or a `.pth` file |
| `--dataset` | `small` | See the table above |
| `--mask-prompt` | off | Compute the loss on the answers only (response or assistant messages). Recommended for conversations |
| `--max-length` | the base model's context length (1024 or 2048) | Cut longer examples to this many tokens |
| `--epochs` | 2 | Total number of epochs |
| `--lr` | 5e-5 | Peak learning rate, about 10× lower than in pre-training, so the model keeps what it learned. With larger batches (≥ 128) up to ~1e-4 |
| `--min-lr-ratio` | 0.1 | Cosine decay down to `lr * min_lr_ratio` |
| `--warmup-steps` | 20 | Linear warmup, capped at 10 % of all steps |
| `--batch-size` | 32 | Examples per optimizer step over all GPUs |
| `--micro-batch-size` | 8 | Examples per GPU per forward pass (memory only) |
| `--weight-decay` | 0.1 | AdamW weight decay |
| `--max-grad-norm` | 1.0 | Gradient clipping |
| `--drop-rate` | the base model's | Dropout |
| `--compile` | off | `torch.compile`. Batches have different lengths, so it recompiles often and is rarely worth it |
| `--seed` | 123 | Train/validation/test split and shuffle order |
| `--num-workers` | 2 | DataLoader workers per GPU |
| `--run-name` | Slurm job ID | Name of the run folder. The same name again resumes the run |
| `--checkpoint-every` | 0 | Also save a mid-epoch checkpoint every N optimizer steps |
| `--stop-margin` | 600 | Seconds before the job's end at which to save and stop |
| `--wandb-project` | `supreme-robot-finetune` | Weights & Biases project |
| `--eval-responses` | 50 | After training, answers this many test examples and saves them to `<run folder>/test_responses.json` (0: skip). A conversation is answered at its first assistant message |

### Run folders: checkpoints, resuming, configuration

Every pre-training and fine-tuning run writes into its own folder `CHECKPOINT_ROOT/<run name>`:

```text
checkpoints/medium/
├── config.json                       <- configuration of the newest job
├── config_2026-12-07T10-15-02.json   <- earlier configuration (only if the settings changed)
├── checkpoint_v0.pth                 <- end of epoch 1 (all of these are kept)
├── checkpoint_v1_partial.pth         <- mid-epoch (--checkpoint-every, before the time limit; only the newest is kept)
└── test_responses.json               <- fine-tuning only: the model's answers to test examples
```

A checkpoint contains the model weights, the optimizer and learning-rate state, the training position and the options. The version number grows with every save. Resuming, `--base` and the chat always use the checkpoint with the highest version.

#### Resuming a run

**Automatically after the time limit:** when training stops shortly before the time limit, the job script requeues the job (`scontrol requeue`). It keeps its job ID, resources, options and run name, and continues from the newest checkpoint when it starts again. This works without `--run-name` too, because the default run name is the job ID. All starts append to the same log file.

- Only a stop for the time limit is requeued, never a crash.
- Slurm limits how often a job can be requeued (DACHS: `MaxBatchRequeue = 5`). Past that, the log says `error: requeue failed`; continue by hand as below.
- `AUTO_REQUEUE=0` before `sbatch` turns it off, for example for a short test job. `scancel <jobid>` ends the job for good, also while it waits to start again.

**By hand:** by default the run name is the Slurm job ID, so every job starts a new run. To continue a run, for example after a crash, **submit again with the same `--run-name` and the same options**:

```bash
DATA_DIR=<workspace>/data sbatch --time=48:00:00 --gres=gpu:8 --cpus-per-task=64 \
    slurmScript.sh --model gpt2-medium --dataset fineweb-edu --steps-per-epoch 17700 \
    --epochs 2 --lr 3e-4 --warmup-steps 700 --drop-rate 0.0 --micro-batch-size 16 \
    --num-workers 4 --checkpoint-every 1000 --run-name medium
```

- The newest checkpoint in `CHECKPOINT_ROOT/medium` is loaded, and training continues where it stopped, mid-epoch as well.
- If a stop for the time limit is not requeued (`AUTO_REQUEUE=0`), the log says how to continue.
- The model (`--model`, `--drop-rate`) must stay the same, otherwise the program stops with an error. Other changed options only cause a warning. Optimizer and learning-rate state come from the checkpoint, so for example a new `--lr` has no effect.
- Use the same number of GPUs. Otherwise skipping the data already trained on is only approximate for the rest of the epoch.

#### Saved configuration (`config.json`)

At the start of every job, the program writes the full configuration of the run as readable JSON into the run folder. You can see how a run was trained without loading a checkpoint. The file is written before the first training step, so it also exists when a job fails early. Only rank 0 writes it.

**Contents.** The keys are sorted alphabetically:

| Group | Keys | Meaning |
| --- | --- | --- |
| Options | `lr`, `epochs`, `model`, `dataset`, `micro_batch_size`, … | Every command-line option with the value it had, defaults included |
| Model | `model_config` | Architecture: `emb_dim`, `n_layers`, `n_heads`, `context_length`, `vocab_size`, `drop_rate`, `qkv_bias`; for JENSEN-GPT also `norm`, `ffn`, `pos_encoding`, `sliding_window`, `global_every`, `rope_theta` |
| Derived values | `world_size`, `grad_accum_steps`, `steps_per_epoch`, `total_steps`, `effective_warmup_steps` | What the program computed from the options and the resources |
| Pre-training only | `effective_batch_tokens`, `n_params` | Tokens per optimizer step, number of parameters |
| Fine-tuning only | `base_weights`, `train_examples` | Starting model, number of training examples |
| Trainer | `num_epochs`, `use_amp`, `compile_model`, `log_interval` | Settings of the training loop |
| Origin | `git_commit` | Commit of the code that trained. `-dirty` at the end means there were uncommitted changes, so the commit alone does not reproduce the run |
| Job | `started_at`, `slurm_job_id`, `resumed_from_version`, `wandb_project`, `wandb_run_id` | When and in which job it ran, from which checkpoint it continued (`null` for a new run), and the matching wandb run |

Shortened example from a pre-training run:

```json
{
  "dataset": "fineweb-edu",
  "drop_rate": 0.0,
  "effective_batch_tokens": 524288,
  "epochs": 2,
  "git_commit": "b86c76cbca4f1fe86172feac724a0d35b9494450",
  "grad_accum_steps": 4,
  "lr": 0.0003,
  "micro_batch_size": 16,
  "model": "gpt2-medium",
  "model_config": {"context_length": 1024, "emb_dim": 1024, "n_heads": 16, "n_layers": 24, "...": "..."},
  "resumed_from_version": null,
  "slurm_job_id": "123456",
  "started_at": "2026-12-07T10:15:02",
  "total_steps": 35400,
  "world_size": 8,
  "...": "..."
}
```

**When resuming**, every job writes `config.json` again. If only the job details differ (start time, job ID, checkpoint version), the file is overwritten. If a setting or the git commit differs, for example a raised `--epochs` or new code, the earlier file is first renamed to `config_<its start time>.json`. The folder thus holds the history of every configuration the run was trained with.

**Uses:**

- Compare two runs: `diff checkpoints/hpo-lr3e-4/config.json checkpoints/small/config.json`
- Repeat a run: `git checkout <git_commit>`, then submit with the options from the file and the same number of GPUs (`world_size`)
- Look up a value quickly: `jq .lr checkpoints/medium/config.json`

`config.json` is only for reading. Training and the chat take the model and the settings from the checkpoint (`.pth`). Editing `config.json` changes nothing.

### Chatting with the model (CLI)

The chat loads the **newest checkpoint** of a run. Copy the run folder from the cluster if needed (e.g. `scp -r cluster:<repo>/checkpoints/sft-chat checkpoints/`). It runs on GPU, Apple MPS or CPU.

```bash
uv run supreme-robot-chat --run-name sft-chat
# or
uv run python -m supreme_robot.chat --run-name medium --mode complete
```

If the run has no checkpoint, the chat falls back to the pretrained GPT-2 weights in `weights/`. Outside Slurm the default run name is `local`.

**Modes** (`--mode`, or `/mode` during the chat):

| Mode | For | Behavior |
| --- | --- | --- |
| `chat` | base models (pre-training only) | Builds a `User: … / Assistant: …` transcript with a system prompt and keeps earlier turns. The default for base models |
| `conversation` | models fine-tuned on conversations (`ultrachat`, `smoltalk`, chat JSON) | The whole conversation in the trained chat format. Older turns are dropped when the context is full. The default for these checkpoints |
| `instruct` | models fine-tuned on instructions (`small`, `alpaca`, …) | Each message is a separate instruction in the Alpaca format, without earlier turns. The default for these checkpoints |
| `complete` | any | The model continues your text |

A base model has never seen a conversation, so its answers in `chat` mode are often off topic. `complete` shows best what it has learned.

**Startup options:**

| Option | Default | Meaning |
| --- | --- | --- |
| `--run-name` | Slurm job ID or `local` | Run whose newest checkpoint is loaded |
| `--checkpoint-dir` | – | Folder with `checkpoint_v*.pth`, overrides `--run-name` |
| `--mode` | from the checkpoint | `chat`, `conversation`, `instruct` or `complete` |
| `--system` | `chat`: friendly assistant, `conversation`: none | System prompt (chat and conversation mode) |
| `--temperature` | 0.8 | 0 = greedy |
| `--top-k` | 50 | Sample only from the k most likely tokens |
| `--max-new-tokens` | 200 | Maximum length of an answer |
| `--seed` | – | Reproducible sampling |
| `--no-color` | off | No colors (`NO_COLOR` also works) |

**Commands during the chat:**

| Command | Effect |
| --- | --- |
| `/help` | Show all commands |
| `/clear` | Start a new conversation |
| `/retry` | Generate the last answer again |
| `/mode chat\|conversation\|instruct\|complete` | Switch the mode |
| `/temp <t>` | Set the temperature |
| `/topk <k>\|off` | Set top-k sampling |
| `/max <n>` | Set the maximum number of new tokens |
| `/system [text\|none]` | Show, set or remove the system prompt |
| `/history` | Show the conversation so far |
| `/settings` | Show the current settings |
| `/exit` | Quit (also Ctrl+D or Ctrl+C twice) |

A line ending in `\` continues the message on the next line. Ctrl+C while the model is writing interrupts the answer.

### REST API (OpenAI-compatible)

`supreme-robot-api` serves a trained model over HTTP in the format of [OpenAI's chat completions API](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create). Every OpenAI-compatible client can then use it, for example the `openai` Python package. Like the chat, it loads the newest checkpoint of a run and picks the prompt format from the checkpoint.

```bash
uv run supreme-robot-api --run-name sft-chat            # http://127.0.0.1:8000/v1
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
response = client.chat.completions.create(
    model="sft-chat",                                    # any name works: there is only one model
    messages=[{"role": "system", "content": "You are a helpful assistant."},
              {"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

Or without a client: `curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{"model": "m", "messages": [{"role": "user", "content": "Hello!"}]}'`. The interactive documentation of all endpoints is at `http://localhost:8000/docs`.

| Endpoint | Meaning |
| --- | --- |
| `POST /v1/chat/completions` | Answer a conversation. `stream: true` sends the answer piece by piece (server-sent events) |
| `GET /v1/models` | The one model served (its id is `--model-name`, default the run name) |
| `GET /health` | Returns `{"status": "ok"}` while the server is running |

- **Supported request fields:** `messages` (roles `system`, `developer`, `user`, `assistant`; text only), `max_tokens` / `max_completion_tokens`, `temperature`, `top_p`, `stop`, `stream`, `stream_options.include_usage`, `seed`, and, beyond OpenAI's API, `top_k`. Unknown fields are ignored.
- **Not supported:** images and other media, tools/function calling, `logprobs`, `n` > 1. There is no authentication: any API key is accepted.
- **Prompt format** as in the chat (see [Modes](#chatting-with-the-model-cli)): `conversation` for models fine-tuned on conversations, `instruct` for models fine-tuned on instructions (only the last message is answered), `chat` for base models. `--mode` overrides it.
- `finish_reason` is `stop` when the model ended its answer or hit a stop sequence, `length` when `max_tokens` was reached.
- One request is answered at a time; further requests wait.

| Option | Default | Meaning |
| --- | --- | --- |
| `--run-name`, `--checkpoint-dir` | Slurm job ID or `local` | Which checkpoint to serve, as in the chat |
| `--model-name` | the run name | Model id in the responses and in `/v1/models` |
| `--mode` | from the checkpoint | `chat`, `conversation` or `instruct` |
| `--system` | – | System prompt for requests without one |
| `--max-tokens` | 200 | Answer length when a request doesn't set `max_tokens` |
| `--top-k` | 50 | Sample only from the k most likely tokens (0: all); a request's `top_k` overrides it |
| `--host` | `127.0.0.1` | `0.0.0.0` makes the server reachable from other machines |
| `--port` | 8000 | Port |
### Training locally

Without Slurm, training runs on one GPU (or CPU/MPS):

```bash
uv run python -m supreme_robot --model gpt2-small --dataset tinystories \
    --micro-batch-size 8 --run-name local-test
```

With several GPUs on one machine:

```bash
uv run torchrun --nproc_per_node=2 --module supreme_robot --run-name local-ddp
```

Fine-tuning works the same with `supreme_robot.finetune` instead of `supreme_robot`. Without `DATA_DIR`, the datasets are downloaded or streamed from the Hugging Face Hub. Without a time limit, the run trains until all epochs are done.

### Environment variables

| Variable | Meaning |
| --- | --- |
| `DATA_DIR` | Folder filled by `download_data`. Required on nodes without internet |
| `CHECKPOINT_ROOT` | Where the run folders go (default `<repo>/checkpoints`). Must be visible to all nodes |
| `ENTRY` | Python module the job script starts (default `supreme_robot`; `supreme_robot.finetune` for fine-tuning) |
| `JOB_END_TIME` | End of the job as Unix time. Set by the job script, training saves and stops `--stop-margin` seconds before it |
| `AUTO_REQUEUE` | `0` = don't requeue the job after the time limit (default `1`) |
| `UNFINISHED_MARKER` | Set by the job script: file training creates when it stopped for the time limit (unless `AUTO_REQUEUE=0`), so the script requeues the job |
| `NO_COLOR` | Chat without colors |

---

<a id="deutsch"></a>

## Deutsch

### Inhalt

1. [Überblick](#überblick)
2. [Einrichtung auf dem Cluster (einmalig)](#einrichtung-auf-dem-cluster-einmalig)
3. [Pre-Training auf einem GPU-Cluster](#pre-training-auf-einem-gpu-cluster)
4. [Instruction Fine-Tuning](#instruction-fine-tuning-1)
5. [Run-Ordner: Checkpoints, Fortsetzen, Konfiguration](#run-ordner-checkpoints-fortsetzen-konfiguration)
6. [Mit dem Modell chatten (CLI)](#mit-dem-modell-chatten-cli)
7. [REST-API (OpenAI-kompatibel)](#rest-api-openai-kompatibel)
8. [Lokal trainieren](#lokal-trainieren)
9. [Umgebungsvariablen](#umgebungsvariablen)

### Überblick

| Befehl | Funktion |
| --- | --- |
| `python -m supreme_robot` (`supreme-robot`) | Pre-Training eines GPT-2- oder JENSEN-GPT-Modells auf WikiText-103, TinyStories, FineWeb-Edu, Dolma oder einer Mischung daraus |
| `python -m supreme_robot.finetune` (`supreme-robot-finetune`) | Fine-Tuning eines vortrainierten Modells auf Instruktionen (Alpaca-Format) oder Konversationen (Chat-Format) |
| `python -m supreme_robot.chat` (`supreme-robot-chat`) | Interaktiver Chat mit einem trainierten Modell im Terminal |
| `python -m supreme_robot.api` (`supreme-robot-api`) | Stellt ein trainiertes Modell über eine OpenAI-kompatible REST-API bereit |
| `python -m supreme_robot.download_data <dir>` | Lädt die ausgewählten Datensätze und den Tokenizer für den Offline-Betrieb herunter |
| `slurmScript.sh` | Slurm-Jobskript: startet Pre-Training oder Fine-Tuning mit `torchrun` auf einem oder mehreren Knoten |

Jeder Befehl zeigt alle seine Optionen mit `--help`.

**Typischer Ablauf:**

1. [Einrichtung](#einrichtung-auf-dem-cluster-einmalig): Pakete installieren und Datensätze auf dem Login-Knoten herunterladen.
2. [Pre-Training](#pre-training-auf-einem-gpu-cluster): Das Modell lernt Sprache aus einem großen Textkorpus. Ergebnis: ein *Basismodell*, das Text fortsetzt.
3. [Fine-Tuning](#instruction-fine-tuning-1): Das Basismodell lernt, auf Instruktionen zu antworten oder ein Gespräch zu führen.
4. [Chat](#mit-dem-modell-chatten-cli) oder [REST-API](#rest-api-openai-kompatibel): Das Modell im Terminal ausprobieren oder aus anderen Programmen nutzen.

Jeder Trainingslauf („Run“, Pre-Training oder Fine-Tuning) bekommt einen eigenen Ordner `CHECKPOINT_ROOT/<run name>` mit seinen Checkpoints und der verwendeten Konfiguration (siehe [Run-Ordner](#run-ordner-checkpoints-fortsetzen-konfiguration)). `CHECKPOINT_ROOT` ist standardmäßig `<repo>/checkpoints`.

### Einrichtung auf dem Cluster (einmalig)

Diese Schritte auf dem **Login-Knoten** ausführen, da Compute-Knoten oft keinen Internetzugang haben:

```bash
git clone <repo-url> supreme-robot && cd supreme-robot

curl -LsSf https://astral.sh/uv/install.sh | sh      # nur falls uv fehlt
uv sync                                               # Python 3.14 + Pakete (PyTorch mit CUDA 12.8)
uv run wandb login                                    # Weights-&-Biases-API-Key -> ~/.netrc

# Datensätze und GPT-2-Tokenizer (Standard: wikitext + die Instruction-Sets small und alpaca)
uv run python -m supreme_robot.download_data <workspace>/data

# Datensätze selbst auswählen ("all" = alle Datensätze, die Option ohne Namen = keine,
# eine Mischung wie fineweb-edu+dolma = beide Teile)
uv run python -m supreme_robot.download_data <workspace>/data \
    --pretrain fineweb-edu --finetune smoltalk alpaca
```

- Für `<workspace>/data` (und später für `CHECKPOINT_ROOT`) einen Workspace oder ein anderes Dateisystem verwenden, das **alle Knoten sehen**. FineWeb-Edu allein belegt ~28 GB (Dolma ~16 GB), das Home-Verzeichnis ist dafür meist zu klein.
- `download_data` kann jederzeit erneut aufgerufen werden, um weitere Datensätze hinzuzufügen. Bereits vorhandene Dateien werden übersprungen.
- Ordnerstruktur: Pre-Training-Datensätze landen in `<data>/pretrain/<name>/`, Instruction-Datensätze in `<data>/instruct/`, der Tokenizer in `<data>/tiktoken/`.

Optional: Fine-Tuning ohne `--base` und der Chat ohne Checkpoint greifen auf die vortrainierten GPT-2-small-Gewichte zurück. Diese einmalig nach `weights/` herunterladen:

```bash
mkdir -p weights
curl -L -o weights/gpt2-small-124M.pth \
  https://huggingface.co/rasbt/gpt2-from-scratch-pytorch/resolve/main/gpt2-small-124M.pth
```

### Pre-Training auf einem GPU-Cluster

Jobs **aus dem Repo-Root** abschicken. Die Slurm-Logs landen in `logs/<job name>-<job id>.out/.err`.

```bash
DATA_DIR=<workspace>/data sbatch [Ressourcen] slurmScript.sh [Trainingsoptionen]
```

Optionen **vor** `slurmScript.sh` gehen an Slurm (GPUs, Knoten, Zeit, Partition, siehe [Ressourcen wählen](#4-ressourcen-wählen)). Alles **danach** wird an das Trainingsprogramm weitergereicht. Das Skript muss nicht angepasst werden. Das Skript:

- startet pro Knoten einen DDP-Prozess je GPU (`srun` + `torchrun`),
- wechselt selbstständig in den Offline-Modus, wenn der Knoten kein Internet hat. Dann ist `DATA_DIR` Pflicht, und wandb loggt offline (später hochladen mit `uv run wandb sync wandb/offline-run-*`),
- speichert kurz vor dem Zeitlimit einen Checkpoint, beendet sich und stellt den Job wieder in die Warteschlange; beim nächsten Start setzt er den Run fort (siehe [Run fortsetzen](#run-fortsetzen)).

#### 1. Datensatz wählen

Der Pre-Training-Datensatz wird mit `--dataset` gewählt:

| `--dataset` | Quelle | Größe | Validierungs-Split | Geeignet für |
| --- | --- | --- | --- | --- |
| `wikitext` (Standard) | [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext) (`wikitext-103-raw-v1`) | ~100M Tokens, ~300 MB | Eigener Validierungs-Split | Tests des Setups. Für mehr als GPT-2 small zu klein |
| `tinystories` | [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) | ~0,5B Tokens, ~1 GB | Eigener Validierungs-Split | Schnelle Experimente: einfache Kurzgeschichten, kleine Modelle schreiben schnell zusammenhängenden Text |
| `fineweb-edu` | [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (`sample-10BT`) | ~10B Tokens, ~28 GB | Die letzte der 14 Dateien wird zurückgehalten. Davon werden 10.000 Dokumente verwendet | Echtes Pre-Training, ab GPT-2 medium |
| `dolma` | [allenai/dolma](https://huggingface.co/datasets/allenai/dolma) (`v1_6-sample`) | ~8–10B Tokens, ~16,4 GB | Der letzte `.json.gz`-Shard wird zurückgehalten. Davon werden 10.000 Dokumente verwendet | Echtes Pre-Training auf gemischten Daten (Web, Wikipedia, Bücher, Code, Paper) |

- Ist `DATA_DIR` gesetzt, wird die lokale Kopie gelesen. Sie muss mit `download_data --pretrain <name>` heruntergeladen worden sein. Ohne `DATA_DIR` wird der Datensatz vom Hugging Face Hub (bzw. `olmo-data.org` bei Dolma) gestreamt.
- Faustregel für die Datenmenge: etwa 20 Trainings-Tokens pro Modellparameter (GPT-2 medium: ~7B Tokens), mehr ist besser.
- **FineWeb-Edu / Dolma: Zähldurchlauf überspringen.** Vor dem Training zählt das Programm die Optimizer-Schritte einer Epoche, indem es den ganzen Datensatz einmal tokenisiert. Bei 10B Tokens dauert das Stunden. `--steps-per-epoch` überspringt das (≈ Trainings-Tokens / 524.288 beim Standardwert von `--total-batch-tokens`). Der Wert bestimmt nur den Lernraten-Verlauf: Die Epoche endet trotzdem erst, wenn die Daten aufgebraucht sind.
  - FineWeb-Edu: `--steps-per-epoch 17700`.
  - Dolma: zwischen ~15000 und ~19000, weil die genaue Größe nicht veröffentlicht ist. Einmal in einem kurzen Testjob zählen lassen (das Log zeigt `… optimizer steps per epoch`) und diesen Wert verwenden.
- **Datensätze mischen:** die Namen mit `+` verbinden, z. B. `--dataset fineweb-edu+dolma`. Sinnvoll, wenn ein Datensatz für das Modell zu klein ist: Statt dieselben Daten über viele Epochen zu wiederholen, sieht das Modell mehr verschiedenen Text.
  - Funktionsweise: Die Dokumente der Datensätze werden zufällig verzahnt, im Verhältnis ihrer Größe. Jedes Dokument wird pro Epoche genau einmal gelesen. Eine Epoche von `fineweb-edu+dolma` enthält also beide Datensätze vollständig (~18–20 Mrd. Tokens).
  - Vorbereitung: mit `download_data --pretrain fineweb-edu+dolma` herunterladen und `DATA_DIR` setzen (Mischungen lassen sich nicht vom Hub streamen). Der Download zählt außerdem einmal die Dokumente jedes Datensatzes, daraus werden die Anteile berechnet (Dolma: einige Minuten; gespeichert in `doc_counts.json` bei den Daten). Das Trainings-Log zeigt die Anteile (`Mix: …`).
  - `--steps-per-epoch`: etwa die Summe der Teile (FineWeb-Edu 17700 + der gezählte Dolma-Wert). Für den genauen Wert einmal in einem Testjob zählen lassen.
  - Validierung: jeder Datensatz getrennt (`val/fineweb-edu/loss`, `val/dolma/loss`), `val/loss` ist der Mittelwert beider. `val/fineweb-edu/loss` ist direkt mit Runs nur auf FineWeb-Edu vergleichbar.
- Ein weiterer Datensatz (Parquet- oder JSONL-Dateien mit einer `text`-Spalte, in einem Hugging-Face-Repo oder wie bei Dolma in einer URL-Datei `url_list` aufgelistet) wird als Eintrag in `PRETRAIN_DATASETS` in [src/supreme_robot/streaming_data_loader.py](src/supreme_robot/streaming_data_loader.py) ergänzt.

#### 2. Modellkonfiguration wählen

Modellgröße und Attention-Architektur werden mit `--model` gewählt:

| `--model` | Parameter | `emb_dim` | `n_layers` | `n_heads` | `context_length` | Attention / Position |
| --- | --- | --- | --- | --- | --- | --- |
| `gpt2-small` (Standard) | ~163M | 768 | 12 | 12 | 1024 | Gelerntes `pos_emb`, voll kausal |
| `gpt2-medium` | ~406M | 1024 | 24 | 16 | 1024 | Gelerntes `pos_emb`, voll kausal |
| `gpt2-large` | ~838M | 1280 | 36 | 20 | 1024 | Gelerntes `pos_emb`, voll kausal |
| `gpt2-xl` | ~1,6B | 1600 | 48 | 25 | 1024 | Gelerntes `pos_emb`, voll kausal |
| `jensen-gpt-small` | ~162M | 768 | 12 | 12 | 2048 | 3:1 SWA-512 RoPE / globales NoPE, RMSNorm (inkl. QK-Norm), ReLU²-FFN |
| `jensen-gpt-medium` | ~405M | 1024 | 24 | 16 | 2048 | 3:1 SWA-512 RoPE / globales NoPE, RMSNorm (inkl. QK-Norm), ReLU²-FFN |
| `jensen-gpt-large` | ~837M | 1280 | 36 | 20 | 2048 | 3:1 SWA-512 RoPE / globales NoPE, RMSNorm (inkl. QK-Norm), ReLU²-FFN |
| `jensen-gpt-xl` | ~1,6B | 1600 | 48 | 25 | 2048 | 3:1 SWA-512 RoPE / globales NoPE, RMSNorm (inkl. QK-Norm), ReLU²-FFN |

Alle Presets nutzen den GPT-2-Tokenizer (Vokabular 50257). Eine neue Größe wird als Eintrag in `MODEL_CONFIGS` in [src/supreme_robot/config.py](src/supreme_robot/config.py) ergänzt.

**GPT-2 und JENSEN-GPT im Vergleich.** Die `jensen-gpt-*`-Presets behalten den Aufbau von GPT-2, ändern aber einige Teile nach dem Vorbild der Architektur von Amazon Ergo:

| Teil | `gpt2-*` | `jensen-gpt-*` |
| --- | --- | --- |
| Attention | Jeder Layer sieht alle vorherigen Tokens | 3 von 4 Layern sind *lokal*: Jedes Token sieht nur die letzten 512 Tokens (Sliding Window, SWA). Jeder 4. Layer ist *global* und sieht alle vorherigen Tokens |
| Positionsinformation | Gelerntes Position-Embedding (`pos_emb`), einmal am Eingang addiert | Lokale Layer: Rotary Position Encoding (RoPE, in FP32 berechnet). Globale Layer: keine (NoPE) |
| Normalisierung | LayerNorm | RMSNorm, dazu RMSNorm auf Queries und Keys jedes Heads (QK-Norm) |
| Feed-Forward-Netz | GELU | ReLU², also relu(x)² |
| Kontextlänge | 1024 | 2048 |
| Dropout (Standard) | 0,1 | 0,0 |

JENSEN-GPT-Modelle müssen von Grund auf vortrainiert werden: Die GPT-2-Gewichte in `weights/` passen nicht.

**Geschwindigkeit.** Die globalen Layer nutzen FlashAttention (PyTorch SDPA). Die lokalen Layer nutzen FlexAttention, das die Teile der Attention-Matrix außerhalb des Fensters überspringt. FlexAttention läuft nur mit `torch.compile` auf CUDA und ohne Dropout. Sonst (`--no-compile`, CPU oder Dropout > 0 im Training) fallen die lokalen Layer auf SDPA mit Maske zurück: gleiches Ergebnis, aber langsamer, weil die volle Attention-Matrix berechnet wird.

**Dropout.** `--drop-rate` überschreibt den Wert des Presets. Für Pre-Training auf vielen Daten (1–2 Epochen FineWeb-Edu oder Dolma) ist `--drop-rate 0.0` auch bei GPT-2 besser: Dropout bremst dann nur das Lernen.

#### 3. Trainingskonfiguration wählen

| Option | Standard | Bedeutung |
| --- | --- | --- |
| `--epochs` | 1 | Gesamtzahl der Epochen (ein fortgesetzter Run trainiert bis hierhin weiter) |
| `--lr` | 6e-4 | Maximale Lernrate nach dem Warmup. Ab GPT-2 medium ist 3e-4 sicherer |
| `--min-lr-ratio` | 0.1 | Cosine-Decay bis `lr * min_lr_ratio` |
| `--warmup-steps` | 100 | Lineares Warmup, höchstens 10 % aller Schritte. Für lange Runs (FineWeb-Edu) ~700 |
| `--total-batch-tokens` | 524288 (2^19) | Tokens pro Optimizer-Schritt **über alle GPUs**, also die Batchgröße, die der Optimizer sieht |
| `--micro-batch-size` | 32 | Sequenzen pro GPU pro Forward-Pass. Betrifft nur den Speicher: Gradient Accumulation gleicht den Rest aus |
| `--weight-decay` | 0.1 | AdamW Weight Decay |
| `--max-grad-norm` | 1.0 | Gradient Clipping |
| `--steps-per-epoch` | – | Überspringt das Durchzählen der Daten am Anfang |
| `--no-compile` | aus | Schaltet `torch.compile` ab |
| `--num-workers` | 2 | DataLoader-Worker pro GPU |
| `--shuffle-seed`, `--shuffle-buffer-size` | 69420, 10000 | Mischen des Streaming-Datensatzes |

Run-Optionen:

| Option | Standard | Bedeutung |
| --- | --- | --- |
| `--run-name` | Slurm-Job-ID | Name des Run-Ordners. Derselbe Name erneut setzt den Run fort |
| `--checkpoint-every` | 0 | Zusätzlich alle N Optimizer-Schritte einen Checkpoint mitten in der Epoche speichern (nur der neueste bleibt) |
| `--stop-margin` | 600 | Sekunden vor Jobende, zu denen gespeichert und gestoppt wird |
| `--wandb-project` | `supreme-robot-torch` | Weights-&-Biases-Projekt |

**Effektive Batchgröße:** Die Zahl der Gradient-Accumulation-Schritte ergibt sich aus `total_batch_tokens / (micro_batch_size × context_length × Anzahl GPUs)`, mit `context_length` 1024 bei `gpt2-*` und 2048 bei `jensen-gpt-*`. Beispiel: GPT-2 medium mit `--micro-batch-size 16` auf 8 GPUs → 524.288 / (16 × 1024 × 8) = 4 Micro-Batches pro Optimizer-Schritt. Eine JENSEN-GPT-Sequenz ist doppelt so lang, `--micro-batch-size 8` ergibt also gleich viele Tokens pro Micro-Batch und ebenfalls 4 Micro-Batches. Reicht der GPU-Speicher nicht, `--micro-batch-size` verringern. Der Optimizer sieht weiterhin dieselbe Batchgröße, das Training ändert sich also nicht.

**`--epochs` vor dem Start festlegen.** Die Lernraten-Kurve wird aus der Gesamtzahl der Schritte berechnet (`steps_per_epoch × epochs`). Wird `--epochs` beim Fortsetzen erhöht, wird die Kurve für die neue Länge neu berechnet, und die Lernrate springt mitten im Run wieder nach oben.

#### 4. Ressourcen wählen

| `sbatch`-Option | Standard im Skript | Bedeutung |
| --- | --- | --- |
| `--partition` | `gpu8` | Partition (Warteschlange) |
| `--gres=gpu:N` | `gpu:4` | GPUs **pro Knoten** |
| `--nodes` | 1 | Anzahl Knoten |
| `--time` | `01:00:00` | Zeitlimit |
| `--cpus-per-task` | 16 | CPU-Kerne pro Knoten (für die DataLoader-Worker) |
| `--mem` | Cluster-Standard | Arbeitsspeicher pro Knoten, z. B. `--mem=500G` |

Partitionsnamen und Limits hängen vom Cluster ab (anzeigen mit `sinfo`). Die Standard-Partition des Skripts, `gpu8`, gibt es nur auf DACHS: Auf anderen Clustern immer `--partition` angeben. Die Tabellen folgen dem bwHPC-Wiki, Stand Dezember 2026. AMD-GPUs (MI300A) **funktionieren** auf beiden Clustern **nicht**, weil `uv sync` PyTorch für NVIDIA (CUDA) installiert.

**DACHS** ([Hardware](https://wiki.bwhpc.de/e/DACHS/Hardware)):

| Partition | Knoten | GPUs pro Knoten | Max. Zeit | Hinweise |
| --- | --- | --- | --- | --- |
| `gpu1` | 45 | 1× NVIDIA L40S (48 GB) | 72 h | Mehrere Knoten: `--nodes=N --gres=gpu:1` (bis 16 Knoten) |
| `gpu4` | 1 | 4× AMD MI300A | 72 h | Funktioniert nicht (AMD) |
| `gpu8` | 1 | 8× NVIDIA H100 (80 GB) | 48 h | Alle GPUs nutzen mit `--gres=gpu:8 --cpus-per-task=64` |

Auf DACHS gibt Slurm standardmäßig wenig Arbeitsspeicher (5 GB pro Kern, auf `gpu1` 5 GB pro Knoten). Mehr gibt es über mehr Kerne oder mit `--mem`. Sonst wird der Job beim Laden der Daten beendet.

**bwUniCluster 3.0** ([Hardware](https://wiki.bwhpc.de/e/BwUniCluster3.0/Hardware_and_Architecture), [Warteschlangen](https://wiki.bwhpc.de/e/BwUniCluster3.0/Running_Jobs)):

| Partition | Knoten | GPUs pro Knoten | Max. Zeit | Max. Knoten pro Job | Hinweise |
| --- | --- | --- | --- | --- | --- |
| `gpu_h100` | 20 | 4× NVIDIA H100 (94 GB) | 72 h | 12 | Die größte H100-Partition. Bis zu 24 Kerne pro GPU: `--cpus-per-task=96` |
| `gpu_h100_il` | Teil der 14 Ice-Lake-Knoten | 4× NVIDIA H100 (80 GB) | 48 h | 5 | Bis zu 16 Kerne pro GPU: `--cpus-per-task=64` |
| `gpu_a100_il` | Teil der 14 Ice-Lake-Knoten | 4× NVIDIA A100 (80 GB) | 48 h | 9 | Bis zu 16 Kerne pro GPU: `--cpus-per-task=64` |
| `dev_gpu_h100` | (H100-Knoten) | 4× NVIDIA H100 (94 GB) | 30 min | 1 | Nur für Tests: ein laufender Job gleichzeitig. Gut für den Testjob vor einem langen Run |
| `dev_gpu_a100_il` | (Ice-Lake-Knoten) | 4× NVIDIA A100 (80 GB) | 30 min | 1 | Nur für Tests, wie `dev_gpu_h100` |
| `gpu_mi300` | 1 | 4× AMD MI300A | 72 h | 1 | Funktioniert nicht (AMD) |

Auf dem bwUniCluster hat jeder Knoten 4 GPUs, `--gres=gpu:4` ist also schon der Standard des Skripts. Für mehr GPUs mehrere Knoten nehmen (`--nodes=N`). Der Standard-Arbeitsspeicher reicht (~190 GB pro H100, ~125 GB pro A100), `--mem` ist meist nicht nötig. Daten und `CHECKPOINT_ROOT` in einen Workspace legen (Lustre, auf allen Knoten sichtbar), nicht nach `$TMPDIR`: Das liegt lokal auf jedem Knoten und wird nach dem Job gelöscht.

#### Beispiele

```bash
# Test des Setups: GPT-2 small auf WikiText-103, 1 Knoten, 4 GPUs, 1 Stunde
DATA_DIR=<workspace>/data AUTO_REQUEUE=0 sbatch slurmScript.sh --run-name small

# GPT-2 small auf TinyStories
DATA_DIR=<workspace>/data sbatch --time=08:00:00 slurmScript.sh \
    --dataset tinystories --run-name stories

# Lernraten-Experiment
DATA_DIR=<workspace>/data sbatch slurmScript.sh --lr 3e-4 --run-name hpo-lr3e-4

# GPT-2 medium auf FineWeb-Edu (2 Epochen ≈ 19B Tokens), alle 8 H100 des gpu8-Knotens, 48 Stunden
DATA_DIR=<workspace>/data sbatch --time=48:00:00 --gres=gpu:8 --cpus-per-task=64 \
    slurmScript.sh --model gpt2-medium --dataset fineweb-edu --steps-per-epoch 17700 \
    --epochs 2 --lr 3e-4 --warmup-steps 700 --drop-rate 0.0 --micro-batch-size 16 \
    --num-workers 4 --checkpoint-every 1000 --run-name medium

# JENSEN-GPT medium auf Dolma, alle 8 H100 des gpu8-Knotens, 48 Stunden (Kontext 2048, daher halber Micro-Batch;
# Dropout ist schon 0.0; --steps-per-epoch aus einem Zähl-Testjob übernehmen, siehe oben)
DATA_DIR=<workspace>/data sbatch --time=48:00:00 --gres=gpu:8 --cpus-per-task=64 \
    slurmScript.sh --model jensen-gpt-medium --dataset dolma --steps-per-epoch <gezählt> \
    --epochs 2 --lr 3e-4 --warmup-steps 700 --micro-batch-size 8 \
    --num-workers 4 --checkpoint-every 1000 --run-name jensen-medium

# Mehrere Knoten: --nodes plus --gres pro Knoten (DACHS: 4 L40S-Knoten)
DATA_DIR=<workspace>/data sbatch --partition=gpu1 --nodes=4 --gres=gpu:1 --mem=200G \
    slurmScript.sh --model gpt2-small --dataset tinystories --micro-batch-size 16 --run-name multi

# bwUniCluster: 30-Minuten-Test der GPT-2-medium-Einstellungen auf der Dev-Partition
DATA_DIR=<workspace>/data AUTO_REQUEUE=0 sbatch --partition=dev_gpu_h100 --time=00:30:00 --cpus-per-task=96 \
    slurmScript.sh --model gpt2-medium --dataset fineweb-edu --steps-per-epoch 17700 \
    --epochs 2 --lr 3e-4 --warmup-steps 700 --drop-rate 0.0 --micro-batch-size 16 \
    --num-workers 4 --run-name medium-test

# bwUniCluster: GPT-2 medium auf 2 H100-Knoten (8 GPUs), 48 Stunden
DATA_DIR=<workspace>/data sbatch --partition=gpu_h100 --nodes=2 --gres=gpu:4 --cpus-per-task=96 \
    --time=48:00:00 slurmScript.sh --model gpt2-medium --dataset fineweb-edu \
    --steps-per-epoch 17700 --epochs 2 --lr 3e-4 --warmup-steps 700 --drop-rate 0.0 \
    --micro-batch-size 16 --num-workers 4 --checkpoint-every 1000 --run-name medium

# Checkpoints woanders als in <repo>/checkpoints ablegen
CHECKPOINT_ROOT=<workspace>/checkpoints DATA_DIR=<workspace>/data sbatch slurmScript.sh ...
```

Vor einem langen Run einen kurzen Testjob (z. B. `--time=00:30:00`) mit denselben Optionen und `AUTO_REQUEUE=0` abschicken, damit er sich am Zeitlimit nicht selbst neu einreiht. Er zeigt, ob der Micro-Batch in den GPU-Speicher passt, und an der Schrittrate in wandb lässt sich ablesen, wie lange eine Epoche dauert: Zeit pro Epoche ≈ Schritte pro Epoche / Schritte pro Sekunde.

#### Job beobachten

- `squeue -u $USER` zeigt die eigenen Jobs, `tail -f logs/gpt2-train-<job id>.out` die Ausgabe.
- Nach dem Zeitlimit steht ein neu eingereihter Job unter derselben Job-ID wieder auf `PENDING`, und sein nächster Start schreibt weiter in dasselbe Log (`Job <id> (start 2): …`).
- In Weights & Biases: `train/loss`, `train/learning_rate` und `train/grad_norm` alle 10 Schritte, `val/loss` und `val/perplexity` nach jeder Epoche (bei einer Datensatz-Mischung auch je Teil, z. B. `val/dolma/loss`).
- Nach der letzten Epoche von Pre-Training oder Fine-Tuning (nicht nach einem Stopp wegen des Zeitlimits) zeigt das Log einen Block `TEXT SAMPLE` (nach dem Fine-Tuning unter den Testantworten) als schnellen Check: Der Kopf nennt den verwendeten Checkpoint, dann setzen ein untrainiertes Modell (Zufallsgewichte, zum Vergleich) und das trainierte Modell den Prompt „Hello I am“ fort. Der erzeugte Text steht zwischen `>>>` und `<<<`. Das Sampling ist zufällig, der Text ist also jedes Mal anders.

<a id="instruction-fine-tuning-1"></a>

### Instruction Fine-Tuning

Ein vortrainiertes Modell setzt nur Text fort. Durch Fine-Tuning lernt es, auf Instruktionen zu antworten oder ein Gespräch zu führen. Dasselbe Jobskript startet das Fine-Tuning, wenn `ENTRY=supreme_robot.finetune` gesetzt ist. Ressourcen, Zeitlimit, Fortsetzen und `config.json` funktionieren wie beim Pre-Training.

```bash
# Schnelltest: GPT-2-small-Gewichte, 1.100 Instruktionen
DATA_DIR=<workspace>/data ENTRY=supreme_robot.finetune sbatch slurmScript.sh \
    --dataset small --run-name sft-test

# Instruktionen: neuester Checkpoint des Pre-Training-Runs "medium", Alpaca (52k)
DATA_DIR=<workspace>/data ENTRY=supreme_robot.finetune sbatch slurmScript.sh \
    --base medium --dataset alpaca --run-name sft-alpaca

# Chat-Modell: SmolTalk-Konversationen auf allen 8 GPUs des gpu8-Knotens
DATA_DIR=<workspace>/data ENTRY=supreme_robot.finetune \
    sbatch --time=12:00:00 --gres=gpu:8 --cpus-per-task=64 slurmScript.sh \
    --base medium --dataset smoltalk --mask-prompt --epochs 2 --lr 1e-4 \
    --batch-size 128 --micro-batch-size 16 --warmup-steps 200 \
    --checkpoint-every 1000 --run-name sft-chat
```

**Datensatz wählen** mit `--dataset`:

| `--dataset` | Quelle | Beispiele | Format |
| --- | --- | --- | --- |
| `small` (Standard) | [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) (Kap. 7) | 1.100 | Alpaca: Instruktionen, für Schnelltests |
| `alpaca` | [yahma/alpaca-cleaned](https://huggingface.co/datasets/yahma/alpaca-cleaned) | 51.760 | Alpaca: Instruktionen (Stanford Alpaca, bereinigt) |
| `alpaca-original` | [tatsu-lab/alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) | ~52.000 | Alpaca: Instruktionen (originales Stanford Alpaca) |
| `ultrachat` | [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) (`train_sft`) | 207.865 | Chat: Konversationen über mehrere Runden (~3 Antworten je Konversation) |
| `smoltalk` | [HuggingFaceTB/smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) (`all`) | ~1.040.000 | Chat: Konversationen, teils mit System-Prompt. Für kleine Modelle gemacht |
| Pfad zu einer `.json`-Datei | eigene Daten | – | Alpaca: Liste von `{instruction, input, output}`-Einträgen, oder Chat: Liste von `{"messages": [{"role", "content"}, …]}`-Einträgen (Rollen `system`, `user`, `assistant`) |

Der Datensatz bestimmt das **Prompt-Format**. Es wird im Checkpoint gespeichert, sodass der Chat das Modell automatisch genauso anspricht:

- **Alpaca** (Instruktions-Datensätze): eine Instruktion und eine Antwort im Alpaca-Template. Chat-Modus `instruct`: Jede Nachricht wird für sich beantwortet.
- **Chat** (Konversationen): die ganze Konversation mit allen Runden, in diesem Format:

  ```text
  <|system|>
  You are a helpful assistant.
  <|user|>
  Hi!
  <|assistant|>
  Hello! How can I help?<|endoftext|><|user|>
  …
  ```

  Die Rollen-Überschriften sind normaler Text, und jede Antwort endet mit dem Token `<|endoftext|>`. Die System-Nachricht ist optional. Chat-Modus `conversation`: Das Modell sieht die ganze bisherige Unterhaltung.

Hinweise:

- Für Konversationen **`--mask-prompt`** verwenden. Der Loss wird dann nur auf den Antworten des Assistenten aus allen Runden berechnet, nicht auf System- und Nutzer-Nachrichten.
- Beispiele, die länger als die Kontextlänge (1024 Tokens bei GPT-2, 2048 bei JENSEN-GPT, bzw. `--max-length`) sind, werden abgeschnitten: Eine lange Konversation behält ihre ersten Runden. Beispiele, deren erste Antwort erst danach beginnt, werden verworfen. Wie viele es sind, steht im Log.
- Ist `DATA_DIR` gesetzt, wird die Kopie aus `download_data --finetune <name>` gelesen. Fehlt sie, wird der Datensatz beim ersten Lauf heruntergeladen, was Internet erfordert.
- Jeder GPU-Prozess lädt den ganzen Datensatz in den Arbeitsspeicher. `smoltalk` braucht mehrere GB RAM pro Prozess, also genug Speicher anfordern (siehe [Ressourcen wählen](#4-ressourcen-wählen)).
- 5 % der Beispiele werden für die Validierung und 10 % für die Testantworten zurückgehalten. `--seed` bestimmt die Aufteilung.
- Ein weiterer Datensatz wird als Eintrag in `INSTRUCT_DATASETS` in [src/supreme_robot/instruct_data.py](src/supreme_robot/instruct_data.py) ergänzt.

**Optionen:**

| Option | Standard | Bedeutung |
| --- | --- | --- |
| `--base` | GPT-2-small-Gewichte in `weights/` | Ausgangsmodell: Name eines Pre-Training-Runs (dessen neuester Checkpoint), ein Checkpoint-Ordner oder eine `.pth`-Datei |
| `--dataset` | `small` | Siehe Tabelle oben |
| `--mask-prompt` | aus | Loss nur auf den Antworten berechnen (Response bzw. Assistenten-Nachrichten). Für Konversationen empfohlen |
| `--max-length` | Kontextlänge des Basismodells (1024 bzw. 2048) | Längere Beispiele auf so viele Tokens kürzen |
| `--epochs` | 2 | Gesamtzahl der Epochen |
| `--lr` | 5e-5 | Maximale Lernrate, etwa 10× kleiner als im Pre-Training, damit das Modell Gelerntes behält. Bei größeren Batches (≥ 128) bis ~1e-4 |
| `--min-lr-ratio` | 0.1 | Cosine-Decay bis `lr * min_lr_ratio` |
| `--warmup-steps` | 20 | Lineares Warmup, höchstens 10 % aller Schritte |
| `--batch-size` | 32 | Beispiele pro Optimizer-Schritt über alle GPUs |
| `--micro-batch-size` | 8 | Beispiele pro GPU pro Forward-Pass (betrifft nur den Speicher) |
| `--weight-decay` | 0.1 | AdamW Weight Decay |
| `--max-grad-norm` | 1.0 | Gradient Clipping |
| `--drop-rate` | wie das Basismodell | Dropout |
| `--compile` | aus | `torch.compile`. Die Batches sind unterschiedlich lang, daher wird oft neu kompiliert, das lohnt sich selten |
| `--seed` | 123 | Aufteilung in Training/Validierung/Test und Reihenfolge |
| `--num-workers` | 2 | DataLoader-Worker pro GPU |
| `--run-name` | Slurm-Job-ID | Name des Run-Ordners. Derselbe Name erneut setzt den Run fort |
| `--checkpoint-every` | 0 | Zusätzlich alle N Optimizer-Schritte einen Checkpoint mitten in der Epoche speichern |
| `--stop-margin` | 600 | Sekunden vor Jobende, zu denen gespeichert und gestoppt wird |
| `--wandb-project` | `supreme-robot-finetune` | Weights-&-Biases-Projekt |
| `--eval-responses` | 50 | Beantwortet nach dem Training so viele Testbeispiele und speichert sie in `<Run-Ordner>/test_responses.json` (0: überspringen). Eine Konversation wird an ihrer ersten Assistenten-Nachricht beantwortet |

### Run-Ordner: Checkpoints, Fortsetzen, Konfiguration

Jeder Pre-Training- und Fine-Tuning-Run schreibt in einen eigenen Ordner `CHECKPOINT_ROOT/<run name>`:

```text
checkpoints/medium/
├── config.json                       <- Konfiguration des neuesten Jobs
├── config_2026-12-07T10-15-02.json   <- frühere Konfiguration (nur wenn sich Einstellungen geändert haben)
├── checkpoint_v0.pth                 <- Ende von Epoche 1 (diese bleiben alle erhalten)
├── checkpoint_v1_partial.pth         <- mitten in der Epoche (--checkpoint-every, vor dem Zeitlimit; nur der neueste bleibt)
└── test_responses.json               <- nur Fine-Tuning: Antworten des Modells auf Testbeispiele
```

Ein Checkpoint enthält die Modellgewichte, den Zustand von Optimizer und Lernrate, die Trainingsposition und die Optionen. Die Versionsnummer steigt mit jedem Speichern. Fortsetzen, `--base` und der Chat verwenden immer den Checkpoint mit der höchsten Version.

#### Run fortsetzen

**Automatisch nach dem Zeitlimit:** Stoppt das Training kurz vor dem Zeitlimit, stellt das Jobskript den Job wieder in die Warteschlange (`scontrol requeue`). Er behält Job-ID, Ressourcen, Optionen und Run-Namen und setzt beim nächsten Start am neuesten Checkpoint fort. Das klappt auch ohne `--run-name`, denn der Standard-Run-Name ist die Job-ID. Alle Starts schreiben hintereinander in dieselbe Log-Datei.

- Neu eingereiht wird nur ein Stopp wegen des Zeitlimits, nie ein Absturz.
- Slurm begrenzt, wie oft ein Job neu eingereiht werden kann (DACHS: `MaxBatchRequeue = 5`). Danach steht im Log `error: requeue failed`; dann wie unten von Hand fortsetzen.
- `AUTO_REQUEUE=0` vor `sbatch` schaltet es ab, etwa für einen kurzen Testjob. `scancel <jobid>` beendet den Job endgültig, auch während er auf den nächsten Start wartet.

**Von Hand:** Standardmäßig ist der Run-Name die Slurm-Job-ID, jeder Job startet also einen neuen Run. Um einen Run fortzusetzen, etwa nach einem Absturz, **erneut mit demselben `--run-name` und denselben Optionen abschicken**:

```bash
DATA_DIR=<workspace>/data sbatch --time=48:00:00 --gres=gpu:8 --cpus-per-task=64 \
    slurmScript.sh --model gpt2-medium --dataset fineweb-edu --steps-per-epoch 17700 \
    --epochs 2 --lr 3e-4 --warmup-steps 700 --drop-rate 0.0 --micro-batch-size 16 \
    --num-workers 4 --checkpoint-every 1000 --run-name medium
```

- Geladen wird der neueste Checkpoint in `CHECKPOINT_ROOT/medium`, und das Training geht dort weiter, wo es aufgehört hat, auch mitten in einer Epoche.
- Wird ein Stopp wegen des Zeitlimits nicht neu eingereiht (`AUTO_REQUEUE=0`), steht im Log, wie es weitergeht.
- Das Modell (`--model`, `--drop-rate`) muss gleich bleiben, sonst bricht das Programm mit einem Fehler ab. Andere geänderte Optionen erzeugen nur eine Warnung. Optimizer- und Lernraten-Zustand kommen aus dem Checkpoint, ein neues `--lr` wirkt also zum Beispiel nicht.
- Dieselbe Anzahl GPUs verwenden. Sonst ist das Überspringen der bereits trainierten Daten für den Rest der Epoche nur ungefähr.

#### Gespeicherte Konfiguration (`config.json`)

Zu Beginn jedes Jobs schreibt das Programm die vollständige Konfiguration des Runs als lesbares JSON in den Run-Ordner. So lässt sich nachsehen, wie ein Run trainiert wurde, ohne einen Checkpoint zu laden. Die Datei entsteht vor dem ersten Trainingsschritt, ist also auch vorhanden, wenn ein Job früh abbricht. Nur Rank 0 schreibt sie.

**Inhalt.** Die Schlüssel sind alphabetisch sortiert:

| Gruppe | Schlüssel | Bedeutung |
| --- | --- | --- |
| Optionen | `lr`, `epochs`, `model`, `dataset`, `micro_batch_size`, … | Jede Kommandozeilen-Option mit ihrem Wert, auch die Standardwerte |
| Modell | `model_config` | Architektur: `emb_dim`, `n_layers`, `n_heads`, `context_length`, `vocab_size`, `drop_rate`, `qkv_bias`; bei JENSEN-GPT zusätzlich `norm`, `ffn`, `pos_encoding`, `sliding_window`, `global_every`, `rope_theta` |
| Abgeleitete Werte | `world_size`, `grad_accum_steps`, `steps_per_epoch`, `total_steps`, `effective_warmup_steps` | Was das Programm aus den Optionen und Ressourcen berechnet hat |
| Nur Pre-Training | `effective_batch_tokens`, `n_params` | Tokens pro Optimizer-Schritt, Anzahl Parameter |
| Nur Fine-Tuning | `base_weights`, `train_examples` | Ausgangsmodell, Anzahl Trainingsbeispiele |
| Trainer | `num_epochs`, `use_amp`, `compile_model`, `log_interval` | Einstellungen der Trainingsschleife |
| Herkunft | `git_commit` | Commit des Codes, mit dem trainiert wurde. `-dirty` am Ende heißt, es gab nicht committete Änderungen, der Commit allein reproduziert den Run also nicht |
| Job | `started_at`, `slurm_job_id`, `resumed_from_version`, `wandb_project`, `wandb_run_id` | Wann und in welchem Job es lief, von welchem Checkpoint fortgesetzt wurde (`null` bei einem neuen Run) und der zugehörige wandb-Run |

Gekürztes Beispiel aus einem Pre-Training-Run:

```json
{
  "dataset": "fineweb-edu",
  "drop_rate": 0.0,
  "effective_batch_tokens": 524288,
  "epochs": 2,
  "git_commit": "b86c76cbca4f1fe86172feac724a0d35b9494450",
  "grad_accum_steps": 4,
  "lr": 0.0003,
  "micro_batch_size": 16,
  "model": "gpt2-medium",
  "model_config": {"context_length": 1024, "emb_dim": 1024, "n_heads": 16, "n_layers": 24, "...": "..."},
  "resumed_from_version": null,
  "slurm_job_id": "123456",
  "started_at": "2026-12-07T10:15:02",
  "total_steps": 35400,
  "world_size": 8,
  "...": "..."
}
```

**Beim Fortsetzen** schreibt jeder Job `config.json` neu. Unterscheiden sich nur die Job-Angaben (Startzeit, Job-ID, Checkpoint-Version), wird die Datei überschrieben. Unterscheidet sich eine Einstellung oder der Git-Commit, etwa ein erhöhtes `--epochs` oder neuer Code, wird die bisherige Datei vorher in `config_<ihre Startzeit>.json` umbenannt. Der Ordner enthält so die Geschichte aller Konfigurationen, mit denen der Run trainiert wurde.

**Verwendung:**

- Zwei Runs vergleichen: `diff checkpoints/hpo-lr3e-4/config.json checkpoints/small/config.json`
- Einen Run wiederholen: `git checkout <git_commit>`, dann mit den Optionen aus der Datei und derselben Anzahl GPUs (`world_size`) abschicken
- Einen Wert schnell nachsehen: `jq .lr checkpoints/medium/config.json`

`config.json` dient nur zum Nachlesen. Training und Chat holen Modell und Einstellungen aus dem Checkpoint (`.pth`). Änderungen an `config.json` bewirken nichts.

### Mit dem Modell chatten (CLI)

Der Chat lädt den **neuesten Checkpoint** eines Runs. Den Run-Ordner bei Bedarf vom Cluster kopieren (z. B. `scp -r cluster:<repo>/checkpoints/sft-chat checkpoints/`). Er läuft auf GPU, Apple MPS oder CPU.

```bash
uv run supreme-robot-chat --run-name sft-chat
# oder
uv run python -m supreme_robot.chat --run-name medium --mode complete
```

Hat der Run keinen Checkpoint, greift der Chat auf die vortrainierten GPT-2-Gewichte in `weights/` zurück. Außerhalb von Slurm ist der Standard-Run-Name `local`.

**Modi** (`--mode`, oder `/mode` im Chat):

| Modus | Für | Verhalten |
| --- | --- | --- |
| `chat` | Basismodelle (nur Pre-Training) | Baut ein `User: … / Assistant: …`-Transkript mit System-Prompt auf und behält frühere Nachrichten. Standard für Basismodelle |
| `conversation` | auf Konversationen fine-getunte Modelle (`ultrachat`, `smoltalk`, Chat-JSON) | Die ganze Unterhaltung im trainierten Chat-Format. Ist der Kontext voll, fallen die ältesten Runden weg. Standard für diese Checkpoints |
| `instruct` | auf Instruktionen fine-getunte Modelle (`small`, `alpaca`, …) | Jede Nachricht ist eine eigene Instruktion im Alpaca-Format, ohne frühere Nachrichten. Standard für diese Checkpoints |
| `complete` | alle | Das Modell setzt deinen Text fort |

Ein Basismodell hat nie ein Gespräch gesehen, im Modus `chat` gehen seine Antworten daher oft am Thema vorbei. `complete` zeigt am besten, was es gelernt hat.

**Startoptionen:**

| Option | Standard | Bedeutung |
| --- | --- | --- |
| `--run-name` | Slurm-Job-ID bzw. `local` | Run, dessen neuester Checkpoint geladen wird |
| `--checkpoint-dir` | – | Ordner mit `checkpoint_v*.pth`, überschreibt `--run-name` |
| `--mode` | aus dem Checkpoint | `chat`, `conversation`, `instruct` oder `complete` |
| `--system` | `chat`: freundlicher Assistent, `conversation`: keiner | System-Prompt (Modi `chat` und `conversation`) |
| `--temperature` | 0.8 | 0 = greedy |
| `--top-k` | 50 | Nur aus den k wahrscheinlichsten Tokens samplen |
| `--max-new-tokens` | 200 | Maximale Länge einer Antwort |
| `--seed` | – | Reproduzierbares Sampling |
| `--no-color` | aus | Keine Farben (auch über `NO_COLOR`) |

**Befehle im Chat:**

| Befehl | Wirkung |
| --- | --- |
| `/help` | Alle Befehle anzeigen |
| `/clear` | Neue Unterhaltung beginnen |
| `/retry` | Letzte Antwort neu erzeugen |
| `/mode chat\|conversation\|instruct\|complete` | Modus wechseln |
| `/temp <t>` | Temperatur setzen |
| `/topk <k>\|off` | Top-k-Sampling setzen |
| `/max <n>` | Maximale Anzahl neuer Tokens setzen |
| `/system [text\|none]` | System-Prompt anzeigen, setzen oder entfernen |
| `/history` | Bisherige Unterhaltung anzeigen |
| `/settings` | Aktuelle Einstellungen anzeigen |
| `/exit` | Beenden (auch Strg+D oder zweimal Strg+C) |

Eine Zeile, die mit `\` endet, wird in der nächsten Zeile fortgesetzt. Strg+C während das Modell schreibt, bricht die Antwort ab.

### REST-API (OpenAI-kompatibel)

`supreme-robot-api` stellt ein trainiertes Modell per HTTP im Format der [Chat-Completions-API von OpenAI](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) bereit. Jeder OpenAI-kompatible Client kann es dann nutzen, zum Beispiel das Python-Paket `openai`. Wie der Chat lädt der Server den neuesten Checkpoint eines Runs und übernimmt das Prompt-Format aus dem Checkpoint.

```bash
uv run supreme-robot-api --run-name sft-chat            # http://127.0.0.1:8000/v1
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
response = client.chat.completions.create(
    model="sft-chat",                                    # jeder Name geht: es gibt nur ein Modell
    messages=[{"role": "system", "content": "You are a helpful assistant."},
              {"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

Oder ohne Client: `curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{"model": "m", "messages": [{"role": "user", "content": "Hello!"}]}'`. Die interaktive Dokumentation aller Endpunkte liegt unter `http://localhost:8000/docs`.

| Endpunkt | Bedeutung |
| --- | --- |
| `POST /v1/chat/completions` | Eine Konversation beantworten. `stream: true` schickt die Antwort stückweise (Server-Sent Events) |
| `GET /v1/models` | Das eine bereitgestellte Modell (seine ID ist `--model-name`, standardmäßig der Run-Name) |
| `GET /health` | Liefert `{"status": "ok"}`, solange der Server läuft |

- **Unterstützte Felder der Anfrage:** `messages` (Rollen `system`, `developer`, `user`, `assistant`; nur Text), `max_tokens` / `max_completion_tokens`, `temperature`, `top_p`, `stop`, `stream`, `stream_options.include_usage`, `seed` und, über die OpenAI-API hinaus, `top_k`. Unbekannte Felder werden ignoriert.
- **Nicht unterstützt:** Bilder und andere Medien, Tools/Function Calling, `logprobs`, `n` > 1. Es gibt keine Authentifizierung: Jeder API-Key wird akzeptiert.
- **Prompt-Format** wie im Chat (siehe [Modi](#mit-dem-modell-chatten-cli)): `conversation` für auf Konversationen feinabgestimmte Modelle, `instruct` für auf Instruktionen feinabgestimmte (nur die letzte Nachricht wird beantwortet), `chat` für Basismodelle. `--mode` überschreibt es.
- `finish_reason` ist `stop`, wenn das Modell seine Antwort beendet hat oder eine Stoppsequenz kam, und `length`, wenn `max_tokens` erreicht wurde.
- Anfragen werden nacheinander beantwortet; weitere Anfragen warten.

| Option | Standard | Bedeutung |
| --- | --- | --- |
| `--run-name`, `--checkpoint-dir` | Slurm-Job-ID bzw. `local` | Welcher Checkpoint bereitgestellt wird, wie im Chat |
| `--model-name` | der Run-Name | Modell-ID in den Antworten und in `/v1/models` |
| `--mode` | aus dem Checkpoint | `chat`, `conversation` oder `instruct` |
| `--system` | – | System-Prompt für Anfragen ohne einen |
| `--max-tokens` | 200 | Antwortlänge, wenn eine Anfrage kein `max_tokens` setzt |
| `--top-k` | 50 | Nur aus den k wahrscheinlichsten Tokens samplen (0: alle); `top_k` einer Anfrage überschreibt es |
| `--host` | `127.0.0.1` | `0.0.0.0` macht den Server von anderen Rechnern aus erreichbar |
| `--port` | 8000 | Port |
### Lokal trainieren

Ohne Slurm läuft das Training auf einer GPU (oder CPU/MPS):

```bash
uv run python -m supreme_robot --model gpt2-small --dataset tinystories \
    --micro-batch-size 8 --run-name local-test
```

Mit mehreren GPUs auf einem Rechner:

```bash
uv run torchrun --nproc_per_node=2 --module supreme_robot --run-name local-ddp
```

Fine-Tuning funktioniert genauso mit `supreme_robot.finetune` statt `supreme_robot`. Ohne `DATA_DIR` werden die Datensätze vom Hugging Face Hub geladen bzw. gestreamt. Ohne Zeitlimit trainiert der Run, bis alle Epochen fertig sind.

### Umgebungsvariablen

| Variable | Bedeutung |
| --- | --- |
| `DATA_DIR` | Ordner, den `download_data` befüllt hat. Pflicht auf Knoten ohne Internet |
| `CHECKPOINT_ROOT` | Ablageort der Run-Ordner (Standard `<repo>/checkpoints`). Muss für alle Knoten sichtbar sein |
| `ENTRY` | Python-Modul, das das Jobskript startet (Standard `supreme_robot`; `supreme_robot.finetune` für Fine-Tuning) |
| `JOB_END_TIME` | Jobende als Unix-Zeit. Setzt das Jobskript, das Training speichert und stoppt `--stop-margin` Sekunden davor |
| `AUTO_REQUEUE` | `0` = Job nach dem Zeitlimit nicht neu einreihen (Standard `1`) |
| `UNFINISHED_MARKER` | Setzt das Jobskript: Datei, die das Training anlegt, wenn es wegen des Zeitlimits gestoppt hat (außer bei `AUTO_REQUEUE=0`), damit das Skript den Job neu einreiht |
| `NO_COLOR` | Chat ohne Farben |

---

```text
                    _.-~~~~~~~~-._
                  .'  ~~~~ ~~~~~  '.
                 /  ~~~~~~~~~~~~~~  \
                |   .------------.   |
                |  /   _      _   \  |
                |  | ( o )--( o ) |  |
                |  |      __      |  |
                |   \   \____/   /   |
                 \   '----------'   /
                  '._   ______   _.'
            ________ |          | ________
          /   ///   \|__________|/   \\\   \
         /   ///     \   /\   /     \\\    \
        |   ///       \ /  \ /       \\\    |
        |  |//|    .--------------.   |\\|  |
        |  |  |    |  [  H100  ]  |   |  |  |
        |  |  |    '--------------'   |  |  |
       (____) |_______________________| (____)

          The more you buy, the more you save!
          (Jensen Huang)
```
