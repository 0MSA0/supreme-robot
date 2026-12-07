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
5. [Chatting with the model (CLI)](#chatting-with-the-model-cli)
6. [Training locally](#training-locally)

### Overview

| Command | What it does |
| --- | --- |
| `python -m supreme_robot` (`supreme-robot`) | Pre-trains a GPT model on WikiText-103, TinyStories or FineWeb-Edu |
| `python -m supreme_robot.finetune` (`supreme-robot-finetune`) | Instruction fine-tuning (Alpaca format) of a pre-trained model |
| `python -m supreme_robot.chat` (`supreme-robot-chat`) | Interactive chat with a trained model in the terminal |
| `python -m supreme_robot.download_data <dir>` | Downloads the selected datasets and the tokenizer for offline use |
| `slurmScript.sh` | Slurm job script: runs training with `torchrun` on one or more nodes |

Every command shows all of its options with `--help`. Every training run writes its checkpoints to its own folder, `CHECKPOINT_ROOT/<run name>`. `CHECKPOINT_ROOT` defaults to `<repo>/checkpoints`.

### Setup on the cluster (once)

Run these steps on the **login node**, because compute nodes often have no internet access:

```bash
git clone <repo-url> supreme-robot && cd supreme-robot

curl -LsSf https://astral.sh/uv/install.sh | sh      # only if uv is missing
uv sync                                               # Python 3.14 + packages (PyTorch with CUDA 12.8)
uv run wandb login                                    # Weights & Biases API key -> ~/.netrc

# Datasets and GPT-2 tokenizer (default: wikitext + the instruction sets small and alpaca)
uv run python -m supreme_robot.download_data <workspace>/data

# Choose the datasets yourself ("all" = every dataset, the option without a name = none)
uv run python -m supreme_robot.download_data <workspace>/data \
    --pretrain wikitext tinystories --finetune alpaca ultrachat
```

Use a workspace or another filesystem that **all nodes can see** for `<workspace>/data`, and later also for `CHECKPOINT_ROOT`. You can run `download_data` again at any time to add more datasets. Files that are already there are skipped. Pre-training datasets go to `<data>/pretrain/<name>/`, instruction datasets to `<data>/instruct/`, and the tokenizer to `<data>/tiktoken/`.

Optional: fine-tuning without `--base` and the chat without a checkpoint both fall back to the pretrained GPT-2 small weights. Download them once to `weights/`:

```bash
mkdir -p weights
curl -L -o weights/gpt2-small-124M.pth \
  https://huggingface.co/rasbt/gpt2-from-scratch-pytorch/resolve/main/gpt2-small-124M.pth
```

### Pre-training on a GPU cluster

Submit jobs **from the repo root**. The Slurm logs go to `logs/<job name>-<job id>.out/.err`.

```bash
DATA_DIR=<workspace>/data sbatch slurmScript.sh [training options]
```

Everything after `slurmScript.sh` is passed to the training program. **Resources** (GPUs, nodes, time, partition) are set with `sbatch` options, so you don't need to edit the script. The script:

- starts one DDP process per GPU on each node (`srun` + `torchrun`),
- switches to offline mode by itself if the node has no internet. `DATA_DIR` is then required, and wandb logs offline (upload later with `uv run wandb sync wandb/offline-run-*`),
- saves a checkpoint shortly before the time limit and stops (see [Resuming](#resuming-a-run)).

#### 1. Selecting the dataset

Choose the pre-training dataset with `--dataset`:

| `--dataset` | Source | Size | Validation split |
| --- | --- | --- | --- |
| `wikitext` (default) | [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext) (`wikitext-103-raw-v1`) | ~100M tokens, ~300 MB | Its own validation split |
| `tinystories` | [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) | ~0.5B tokens, ~1 GB | Its own validation split |
| `fineweb-edu` | [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (`sample-10BT`) | ~10B tokens, ~28 GB | The last of the 14 files is held out. 10,000 documents from it are used |

- With `DATA_DIR` set, the local copy is read. It must have been downloaded with `download_data --pretrain <name>`. Without `DATA_DIR`, the dataset is streamed from the Hugging Face Hub.
- **TinyStories** consists of simple short stories. Even small models learn to write coherent text from it quickly, so it is good for fast experiments.
- **FineWeb-Edu**: before training, the program counts the optimizer steps of one epoch by tokenizing the whole dataset once, which takes hours for 10B tokens. Skip it with `--steps-per-epoch`, e.g. `--steps-per-epoch 17700` with the default `--total-batch-tokens` (≈ 9.3B training tokens / 524,288). This value only shapes the learning-rate schedule: the epoch still ends when the data runs out.
- To add another dataset (parquet files with a `text` column), add an entry to `PRETRAIN_DATASETS` in [src/supreme_robot/streaming_data_loader.py](src/supreme_robot/streaming_data_loader.py).

#### 2. Selecting the model configuration

Choose the model size with `--model`:

| `--model` | Parameters | `emb_dim` | `n_layers` | `n_heads` |
| --- | --- | --- | --- | --- |
| `gpt2-small` (default) | ~124M | 768 | 12 | 12 |
| `gpt2-medium` | ~355M | 1024 | 24 | 16 |
| `gpt2-large` | ~774M | 1280 | 36 | 20 |
| `gpt2-xl` | ~1.5B | 1600 | 48 | 25 |

All presets use the GPT-2 tokenizer (vocabulary 50257) and a context length of 1024. `--drop-rate` overrides the dropout (default 0.1). To add a new size, add an entry to `MODEL_CONFIGS` in [src/supreme_robot/config.py](src/supreme_robot/config.py).

#### 3. Selecting the training configuration

| Option | Default | Meaning |
| --- | --- | --- |
| `--epochs` | 1 | Total number of epochs (a resumed run continues up to this) |
| `--lr` | 6e-4 | Peak learning rate after the warmup |
| `--min-lr-ratio` | 0.1 | Cosine decay down to `lr * min_lr_ratio` |
| `--warmup-steps` | 100 | Linear warmup, capped at 10 % of all steps |
| `--total-batch-tokens` | 524288 (2^19) | Tokens per optimizer step **over all GPUs**, i.e. the batch size the optimizer sees |
| `--micro-batch-size` | 32 | Sequences per GPU per forward pass. This only affects memory: gradient accumulation makes up the rest |
| `--weight-decay` | 0.1 | AdamW weight decay |
| `--max-grad-norm` | 1.0 | Gradient clipping |
| `--steps-per-epoch` | – | Skips the counting pass over the data at the start |
| `--no-compile` | off | Disables `torch.compile` |
| `--num-workers` | 2 | DataLoader workers |
| `--shuffle-seed`, `--shuffle-buffer-size` | 69420, 10000 | Shuffling of the streaming dataset |

Run options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--run-name` | Slurm job ID | Name of the checkpoint folder. The same name again resumes the run |
| `--checkpoint-every` | 0 | Also save a mid-epoch checkpoint every N optimizer steps (only the newest one is kept) |
| `--stop-margin` | 600 | Seconds before the job's end at which to save and stop |
| `--wandb-project` | `supreme-robot-torch` | Weights & Biases project |

**Effective batch size:** the gradient accumulation steps are computed as `total_batch_tokens / (micro_batch_size × 1024 × number of GPUs)`. If a GPU runs out of memory, lower `--micro-batch-size`. The optimizer still sees the same batch size, so the training does not change.

#### 4. Selecting the resources

| `sbatch` option | Default in the script | Example |
| --- | --- | --- |
| `--partition` | `gpu8` | `--partition=gpu_h100` |
| `--gres=gpu:N` | `gpu:4` | GPUs **per node** |
| `--nodes` | 1 | Number of nodes |
| `--time` | `01:00:00` | Time limit |
| `--cpus-per-task` | 16 | CPU cores per node |

Partition names depend on your cluster (check them with `sinfo`).

#### Examples

```bash
# GPT-2 small on WikiText-103, defaults: 1 node, 4 GPUs, 1 hour
DATA_DIR=<workspace>/data sbatch slurmScript.sh --run-name small

# GPT-2 small on TinyStories
DATA_DIR=<workspace>/data sbatch --time=08:00:00 slurmScript.sh \
    --dataset tinystories --run-name stories

# GPT-2 small on FineWeb-Edu (10B tokens), 8 GPUs, without the counting pass
DATA_DIR=<workspace>/data sbatch --time=48:00:00 --gres=gpu:8 slurmScript.sh \
    --dataset fineweb-edu --steps-per-epoch 17700 --checkpoint-every 1000 --run-name fineweb

# Learning-rate experiment
DATA_DIR=<workspace>/data sbatch slurmScript.sh --lr 3e-4 --run-name hpo-lr3e-4

# GPT-2 medium on 8 GPUs for 24 hours, smaller micro-batches for memory
DATA_DIR=<workspace>/data sbatch --time=24:00:00 --gres=gpu:8 \
    slurmScript.sh --model gpt2-medium --micro-batch-size 16 --epochs 3 \
    --checkpoint-every 500 --run-name medium

# Several nodes: --nodes plus --gres per node
DATA_DIR=<workspace>/data sbatch --partition=gpu_h100 --nodes=2 --gres=gpu:4 \
    slurmScript.sh --model gpt2-large --micro-batch-size 8 --run-name large

# Checkpoints somewhere other than <repo>/checkpoints
CHECKPOINT_ROOT=<workspace>/checkpoints DATA_DIR=<workspace>/data sbatch slurmScript.sh ...
```

Check on the job with `squeue -u $USER` and `tail -f logs/gpt2-train-<job id>.out`. The metrics are logged to Weights & Biases.

#### Resuming a run

By default the run name is the Slurm job ID, so every job starts a new run. To continue a run, for example after the time limit, **submit again with the same `--run-name` and the same options**:

```bash
DATA_DIR=<workspace>/data sbatch --time=24:00:00 --gres=gpu:8 \
    slurmScript.sh --model gpt2-medium --micro-batch-size 16 --epochs 3 --run-name medium
```

The newest checkpoint in `CHECKPOINT_ROOT/medium` is loaded. When the time is almost up, the log prints the exact command to continue.

#### Environment variables

| Variable | Meaning |
| --- | --- |
| `DATA_DIR` | Folder filled by `download_data`. Required on nodes without internet |
| `CHECKPOINT_ROOT` | Where the run folders go (default `<repo>/checkpoints`). Must be visible to all nodes |
| `ENTRY` | Python module the job starts (default `supreme_robot`; `supreme_robot.finetune` for fine-tuning) |

### Instruction fine-tuning

The same job script runs fine-tuning when `ENTRY=supreme_robot.finetune` is set:

```bash
# Starts from the newest checkpoint of the pre-training run "medium", Alpaca dataset (52k)
DATA_DIR=<workspace>/data ENTRY=supreme_robot.finetune sbatch slurmScript.sh \
    --base medium --dataset alpaca --run-name sft-medium

# Quick test: GPT-2 small weights, 1,100 instructions
DATA_DIR=<workspace>/data ENTRY=supreme_robot.finetune sbatch slurmScript.sh \
    --dataset small --run-name sft-test

# UltraChat conversations, starting from the FineWeb-Edu run
DATA_DIR=<workspace>/data ENTRY=supreme_robot.finetune sbatch --time=08:00:00 slurmScript.sh \
    --base fineweb --dataset ultrachat --mask-prompt --run-name sft-ultrachat
```

**Selecting the dataset** with `--dataset`:

| `--dataset` | Source | Examples | Format |
| --- | --- | --- | --- |
| `small` (default) | [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) (ch. 7) | 1,100 | Alpaca: instructions, for quick tests |
| `alpaca` | [yahma/alpaca-cleaned](https://huggingface.co/datasets/yahma/alpaca-cleaned) | 51,760 | Alpaca: instructions (Stanford Alpaca, cleaned) |
| `alpaca-original` | [tatsu-lab/alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) | ~52,000 | Alpaca: instructions (original Stanford Alpaca) |
| `ultrachat` | [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) (`train_sft`) | 207,865 | Chat: multi-turn conversations (~3 answers each) |
| `smoltalk` | [HuggingFaceTB/smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) (`all`) | ~1,040,000 | Chat: conversations, partly with system prompts |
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
- Examples longer than the context length (1024 tokens) are cut: a long conversation keeps its first turns. Examples whose first answer starts only after that limit are dropped. The log shows how many.
- With `DATA_DIR` set, the copy from `download_data --finetune <name>` is read. If it is missing, the dataset is downloaded on the first run, which needs internet.
- Every rank loads the whole dataset into memory. `smoltalk` needs several GB of RAM per GPU process.
- 5 % of the examples are held out for validation and 10 % for the test answers (`--seed`).
- To add another dataset, add an entry to `INSTRUCT_DATASETS` in [src/supreme_robot/instruct_data.py](src/supreme_robot/instruct_data.py).

| Option | Default | Meaning |
| --- | --- | --- |
| `--base` | GPT-2 small weights | Starting model: a pre-training run name, a checkpoint folder or a `.pth` file |
| `--dataset` | `small` | See the table above |
| `--mask-prompt` | off | Compute the loss on the answers only (response or assistant messages). Recommended for conversations |
| `--epochs` | 2 | |
| `--lr` | 5e-5 | About 10× lower than in pre-training |
| `--batch-size` / `--micro-batch-size` | 32 / 8 | Examples per optimizer step (all GPUs) / per GPU per forward pass |
| `--eval-responses` | 50 | After training, answers this many test examples and saves them to `<run folder>/test_responses.json`. A conversation is answered at its first assistant message |

### Chatting with the model (CLI)

The chat loads the **newest checkpoint** of a run. Copy the run folder from the cluster if needed (e.g. `scp -r cluster:<repo>/checkpoints/sft-medium checkpoints/`). It runs on GPU, Apple MPS or CPU.

```bash
uv run supreme-robot-chat --run-name sft-medium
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

Without `DATA_DIR`, the dataset is streamed from the Hugging Face Hub.

---

<a id="deutsch"></a>

## Deutsch

### Inhalt

1. [Überblick](#überblick)
2. [Einrichtung auf dem Cluster (einmalig)](#einrichtung-auf-dem-cluster-einmalig)
3. [Pre-Training auf einem GPU-Cluster](#pre-training-auf-einem-gpu-cluster)
4. [Instruction Fine-Tuning](#instruction-fine-tuning-1)
5. [Mit dem Modell chatten (CLI)](#mit-dem-modell-chatten-cli)
6. [Lokal trainieren](#lokal-trainieren)

### Überblick

| Befehl | Funktion |
| --- | --- |
| `python -m supreme_robot` (`supreme-robot`) | Pre-Training eines GPT-Modells auf WikiText-103, TinyStories oder FineWeb-Edu |
| `python -m supreme_robot.finetune` (`supreme-robot-finetune`) | Instruction Fine-Tuning (Alpaca-Format) eines vortrainierten Modells |
| `python -m supreme_robot.chat` (`supreme-robot-chat`) | Interaktiver Chat mit einem trainierten Modell im Terminal |
| `python -m supreme_robot.download_data <dir>` | Lädt die ausgewählten Datensätze und den Tokenizer für den Offline-Betrieb herunter |
| `slurmScript.sh` | Slurm-Jobskript: startet das Training mit `torchrun` auf einem oder mehreren Knoten |

Jeder Befehl zeigt alle seine Optionen mit `--help`. Jeder Trainingslauf („Run“) schreibt seine Checkpoints in einen eigenen Ordner `CHECKPOINT_ROOT/<run name>`. `CHECKPOINT_ROOT` ist standardmäßig `<repo>/checkpoints`.

### Einrichtung auf dem Cluster (einmalig)

Diese Schritte auf dem **Login-Knoten** ausführen, da Compute-Knoten oft keinen Internetzugang haben:

```bash
git clone <repo-url> supreme-robot && cd supreme-robot

curl -LsSf https://astral.sh/uv/install.sh | sh      # nur falls uv fehlt
uv sync                                               # Python 3.14 + Pakete (PyTorch mit CUDA 12.8)
uv run wandb login                                    # Weights-&-Biases-API-Key -> ~/.netrc

# Datensätze und GPT-2-Tokenizer (Standard: wikitext + die Instruction-Sets small und alpaca)
uv run python -m supreme_robot.download_data <workspace>/data

# Datensätze selbst auswählen ("all" = alle Datensätze, die Option ohne Namen = keine)
uv run python -m supreme_robot.download_data <workspace>/data \
    --pretrain wikitext tinystories --finetune alpaca ultrachat
```

Für `<workspace>/data` (und später für `CHECKPOINT_ROOT`) einen Workspace oder ein anderes Dateisystem verwenden, das **alle Knoten sehen**. `download_data` kann jederzeit erneut aufgerufen werden, um weitere Datensätze hinzuzufügen. Bereits vorhandene Dateien werden übersprungen. Pre-Training-Datensätze landen in `<data>/pretrain/<name>/`, Instruction-Datensätze in `<data>/instruct/`, der Tokenizer in `<data>/tiktoken/`.

Optional: Fine-Tuning ohne `--base` und der Chat ohne Checkpoint greifen auf die vortrainierten GPT-2-small-Gewichte zurück. Diese einmalig nach `weights/` herunterladen:

```bash
mkdir -p weights
curl -L -o weights/gpt2-small-124M.pth \
  https://huggingface.co/rasbt/gpt2-from-scratch-pytorch/resolve/main/gpt2-small-124M.pth
```

### Pre-Training auf einem GPU-Cluster

Jobs **aus dem Repo-Root** abschicken. Die Slurm-Logs landen in `logs/<job name>-<job id>.out/.err`.

```bash
DATA_DIR=<workspace>/data sbatch slurmScript.sh [Trainingsoptionen]
```

Alles nach `slurmScript.sh` wird an das Trainingsprogramm weitergereicht. **Ressourcen** (GPUs, Knoten, Zeit, Partition) werden mit `sbatch`-Optionen gesetzt, das Skript muss also nicht angepasst werden. Das Skript:

- startet pro Knoten einen DDP-Prozess je GPU (`srun` + `torchrun`),
- wechselt selbstständig in den Offline-Modus, wenn der Knoten kein Internet hat. Dann ist `DATA_DIR` Pflicht, und wandb loggt offline (später hochladen mit `uv run wandb sync wandb/offline-run-*`),
- speichert kurz vor dem Zeitlimit einen Checkpoint und beendet sich (siehe [Run fortsetzen](#run-fortsetzen)).

#### 1. Datensatz wählen

Der Pre-Training-Datensatz wird mit `--dataset` gewählt:

| `--dataset` | Quelle | Größe | Validierungs-Split |
| --- | --- | --- | --- |
| `wikitext` (Standard) | [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext) (`wikitext-103-raw-v1`) | ~100M Tokens, ~300 MB | Eigener Validierungs-Split |
| `tinystories` | [roneneldan/TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) | ~0,5B Tokens, ~1 GB | Eigener Validierungs-Split |
| `fineweb-edu` | [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (`sample-10BT`) | ~10B Tokens, ~28 GB | Die letzte der 14 Dateien wird zurückgehalten. Davon werden 10.000 Dokumente verwendet |

- Ist `DATA_DIR` gesetzt, wird die lokale Kopie gelesen. Sie muss mit `download_data --pretrain <name>` heruntergeladen worden sein. Ohne `DATA_DIR` wird der Datensatz vom Hugging Face Hub gestreamt.
- **TinyStories** besteht aus einfachen Kurzgeschichten. Schon kleine Modelle lernen damit schnell, zusammenhängenden Text zu schreiben. Gut für schnelle Experimente.
- **FineWeb-Edu**: Vor dem Training zählt das Programm die Optimizer-Schritte einer Epoche, indem es den ganzen Datensatz einmal tokenisiert. Bei 10B Tokens dauert das Stunden. Mit `--steps-per-epoch` lässt sich das überspringen, z. B. `--steps-per-epoch 17700` beim Standardwert von `--total-batch-tokens` (≈ 9,3B Trainings-Tokens / 524.288). Der Wert bestimmt nur den Lernraten-Verlauf: Die Epoche endet trotzdem erst, wenn die Daten aufgebraucht sind.
- Ein weiterer Datensatz (Parquet-Dateien mit einer `text`-Spalte) wird als Eintrag in `PRETRAIN_DATASETS` in [src/supreme_robot/streaming_data_loader.py](src/supreme_robot/streaming_data_loader.py) ergänzt.

#### 2. Modellkonfiguration wählen

Die Modellgröße wird mit `--model` gewählt:

| `--model` | Parameter | `emb_dim` | `n_layers` | `n_heads` |
| --- | --- | --- | --- | --- |
| `gpt2-small` (Standard) | ~124M | 768 | 12 | 12 |
| `gpt2-medium` | ~355M | 1024 | 24 | 16 |
| `gpt2-large` | ~774M | 1280 | 36 | 20 |
| `gpt2-xl` | ~1,5B | 1600 | 48 | 25 |

Alle Presets nutzen den GPT-2-Tokenizer (Vokabular 50257) und eine Kontextlänge von 1024. `--drop-rate` überschreibt das Dropout (Standard 0,1). Eine neue Größe wird als Eintrag in `MODEL_CONFIGS` in [src/supreme_robot/config.py](src/supreme_robot/config.py) ergänzt.

#### 3. Trainingskonfiguration wählen

| Option | Standard | Bedeutung |
| --- | --- | --- |
| `--epochs` | 1 | Gesamtzahl der Epochen (ein fortgesetzter Run trainiert bis hierhin weiter) |
| `--lr` | 6e-4 | Maximale Lernrate nach dem Warmup |
| `--min-lr-ratio` | 0.1 | Cosine-Decay bis `lr * min_lr_ratio` |
| `--warmup-steps` | 100 | Lineares Warmup, höchstens 10 % aller Schritte |
| `--total-batch-tokens` | 524288 (2^19) | Tokens pro Optimizer-Schritt **über alle GPUs**, also die Batchgröße, die der Optimizer sieht |
| `--micro-batch-size` | 32 | Sequenzen pro GPU pro Forward-Pass. Betrifft nur den Speicher: Gradient Accumulation gleicht den Rest aus |
| `--weight-decay` | 0.1 | AdamW Weight Decay |
| `--max-grad-norm` | 1.0 | Gradient Clipping |
| `--steps-per-epoch` | – | Überspringt das Durchzählen der Daten am Anfang |
| `--no-compile` | aus | Schaltet `torch.compile` ab |
| `--num-workers` | 2 | DataLoader-Worker |
| `--shuffle-seed`, `--shuffle-buffer-size` | 69420, 10000 | Mischen des Streaming-Datensatzes |

Run-Optionen:

| Option | Standard | Bedeutung |
| --- | --- | --- |
| `--run-name` | Slurm-Job-ID | Name des Checkpoint-Ordners. Derselbe Name erneut setzt den Run fort |
| `--checkpoint-every` | 0 | Zusätzlich alle N Optimizer-Schritte einen Checkpoint mitten in der Epoche speichern (nur der neueste bleibt) |
| `--stop-margin` | 600 | Sekunden vor Jobende, zu denen gespeichert und gestoppt wird |
| `--wandb-project` | `supreme-robot-torch` | Weights-&-Biases-Projekt |

**Effektive Batchgröße:** Die Zahl der Gradient-Accumulation-Schritte ergibt sich aus `total_batch_tokens / (micro_batch_size × 1024 × Anzahl GPUs)`. Reicht der GPU-Speicher nicht, `--micro-batch-size` verringern. Der Optimizer sieht weiterhin dieselbe Batchgröße, das Training ändert sich also nicht.

#### 4. Ressourcen wählen

| `sbatch`-Option | Standard im Skript | Beispiel |
| --- | --- | --- |
| `--partition` | `gpu8` | `--partition=gpu_h100` |
| `--gres=gpu:N` | `gpu:4` | GPUs **pro Knoten** |
| `--nodes` | 1 | Anzahl Knoten |
| `--time` | `01:00:00` | Zeitlimit |
| `--cpus-per-task` | 16 | CPU-Kerne pro Knoten |

Die Partitionsnamen hängen vom Cluster ab (anzeigen mit `sinfo`).

#### Beispiele

```bash
# GPT-2 small auf WikiText-103, Standardwerte: 1 Knoten, 4 GPUs, 1 Stunde
DATA_DIR=<workspace>/data sbatch slurmScript.sh --run-name small

# GPT-2 small auf TinyStories
DATA_DIR=<workspace>/data sbatch --time=08:00:00 slurmScript.sh \
    --dataset tinystories --run-name stories

# GPT-2 small auf FineWeb-Edu (10B Tokens), 8 GPUs, ohne Durchzählen
DATA_DIR=<workspace>/data sbatch --time=48:00:00 --gres=gpu:8 slurmScript.sh \
    --dataset fineweb-edu --steps-per-epoch 17700 --checkpoint-every 1000 --run-name fineweb

# Lernraten-Experiment
DATA_DIR=<workspace>/data sbatch slurmScript.sh --lr 3e-4 --run-name hpo-lr3e-4

# GPT-2 medium auf 8 GPUs für 24 Stunden, kleinere Micro-Batches wegen Speicher
DATA_DIR=<workspace>/data sbatch --time=24:00:00 --gres=gpu:8 \
    slurmScript.sh --model gpt2-medium --micro-batch-size 16 --epochs 3 \
    --checkpoint-every 500 --run-name medium

# Mehrere Knoten: --nodes plus --gres pro Knoten
DATA_DIR=<workspace>/data sbatch --partition=gpu_h100 --nodes=2 --gres=gpu:4 \
    slurmScript.sh --model gpt2-large --micro-batch-size 8 --run-name large

# Checkpoints woanders als in <repo>/checkpoints ablegen
CHECKPOINT_ROOT=<workspace>/checkpoints DATA_DIR=<workspace>/data sbatch slurmScript.sh ...
```

Den Job mit `squeue -u $USER` und `tail -f logs/gpt2-train-<job id>.out` beobachten. Die Metriken werden in Weights & Biases geloggt.

#### Run fortsetzen

Standardmäßig ist der Run-Name die Slurm-Job-ID, jeder Job startet also einen neuen Run. Um einen Run fortzusetzen, etwa nach dem Zeitlimit, **erneut mit demselben `--run-name` und denselben Optionen abschicken**:

```bash
DATA_DIR=<workspace>/data sbatch --time=24:00:00 --gres=gpu:8 \
    slurmScript.sh --model gpt2-medium --micro-batch-size 16 --epochs 3 --run-name medium
```

Geladen wird der neueste Checkpoint in `CHECKPOINT_ROOT/medium`. Läuft die Zeit ab, steht der genaue Befehl zum Fortsetzen im Log.

#### Umgebungsvariablen

| Variable | Bedeutung |
| --- | --- |
| `DATA_DIR` | Ordner, den `download_data` befüllt hat. Pflicht auf Knoten ohne Internet |
| `CHECKPOINT_ROOT` | Ablageort der Run-Ordner (Standard `<repo>/checkpoints`). Muss für alle Knoten sichtbar sein |
| `ENTRY` | Python-Modul, das der Job startet (Standard `supreme_robot`; `supreme_robot.finetune` für Fine-Tuning) |

<a id="instruction-fine-tuning-1"></a>

### Instruction Fine-Tuning

Dasselbe Jobskript startet das Fine-Tuning, wenn `ENTRY=supreme_robot.finetune` gesetzt ist:

```bash
# Start vom neuesten Checkpoint des Pre-Training-Runs "medium", Alpaca-Datensatz (52k)
DATA_DIR=<workspace>/data ENTRY=supreme_robot.finetune sbatch slurmScript.sh \
    --base medium --dataset alpaca --run-name sft-medium

# Schnelltest: GPT-2-small-Gewichte, 1.100 Instruktionen
DATA_DIR=<workspace>/data ENTRY=supreme_robot.finetune sbatch slurmScript.sh \
    --dataset small --run-name sft-test

# UltraChat-Konversationen, ausgehend vom FineWeb-Edu-Run
DATA_DIR=<workspace>/data ENTRY=supreme_robot.finetune sbatch --time=08:00:00 slurmScript.sh \
    --base fineweb --dataset ultrachat --mask-prompt --run-name sft-ultrachat
```

**Datensatz wählen** mit `--dataset`:

| `--dataset` | Quelle | Beispiele | Format |
| --- | --- | --- | --- |
| `small` (Standard) | [LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch) (Kap. 7) | 1.100 | Alpaca: Instruktionen, für Schnelltests |
| `alpaca` | [yahma/alpaca-cleaned](https://huggingface.co/datasets/yahma/alpaca-cleaned) | 51.760 | Alpaca: Instruktionen (Stanford Alpaca, bereinigt) |
| `alpaca-original` | [tatsu-lab/alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca) | ~52.000 | Alpaca: Instruktionen (originales Stanford Alpaca) |
| `ultrachat` | [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) (`train_sft`) | 207.865 | Chat: Konversationen über mehrere Runden (~3 Antworten je Konversation) |
| `smoltalk` | [HuggingFaceTB/smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) (`all`) | ~1.040.000 | Chat: Konversationen, teils mit System-Prompt |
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
- Beispiele, die länger als die Kontextlänge (1024 Tokens) sind, werden abgeschnitten: Eine lange Konversation behält ihre ersten Runden. Beispiele, deren erste Antwort erst danach beginnt, werden verworfen. Wie viele es sind, steht im Log.
- Ist `DATA_DIR` gesetzt, wird die Kopie aus `download_data --finetune <name>` gelesen. Fehlt sie, wird der Datensatz beim ersten Lauf heruntergeladen, was Internet erfordert.
- Jeder Rank lädt den ganzen Datensatz in den Arbeitsspeicher. `smoltalk` braucht mehrere GB RAM pro GPU-Prozess.
- 5 % der Beispiele werden für die Validierung und 10 % für die Testantworten zurückgehalten (`--seed`).
- Ein weiterer Datensatz wird als Eintrag in `INSTRUCT_DATASETS` in [src/supreme_robot/instruct_data.py](src/supreme_robot/instruct_data.py) ergänzt.

| Option | Standard | Bedeutung |
| --- | --- | --- |
| `--base` | GPT-2-small-Gewichte | Ausgangsmodell: Name eines Pre-Training-Runs, ein Checkpoint-Ordner oder eine `.pth`-Datei |
| `--dataset` | `small` | Siehe Tabelle oben |
| `--mask-prompt` | aus | Loss nur auf den Antworten berechnen (Response bzw. Assistenten-Nachrichten). Für Konversationen empfohlen |
| `--epochs` | 2 | |
| `--lr` | 5e-5 | Etwa 10× kleiner als im Pre-Training |
| `--batch-size` / `--micro-batch-size` | 32 / 8 | Beispiele pro Optimizer-Schritt (alle GPUs) / pro GPU pro Forward-Pass |
| `--eval-responses` | 50 | Beantwortet nach dem Training so viele Testbeispiele und speichert sie in `<Run-Ordner>/test_responses.json`. Eine Konversation wird an ihrer ersten Assistenten-Nachricht beantwortet |

### Mit dem Modell chatten (CLI)

Der Chat lädt den **neuesten Checkpoint** eines Runs. Den Run-Ordner bei Bedarf vom Cluster kopieren (z. B. `scp -r cluster:<repo>/checkpoints/sft-medium checkpoints/`). Er läuft auf GPU, Apple MPS oder CPU.

```bash
uv run supreme-robot-chat --run-name sft-medium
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

Ohne `DATA_DIR` wird der Datensatz direkt vom Hugging Face Hub gestreamt.
