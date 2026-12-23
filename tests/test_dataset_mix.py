import gzip
import json
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from datasets.distributed import split_dataset_by_node

from supreme_robot.config import parse_args
from supreme_robot.download_data import parse_args as parse_download_args
from supreme_robot.streaming_data_loader import (
    DOC_COUNTS_FILE,
    create_streaming_dataloader,
    dataset_parts,
    load_text_stream,
    mix_shares,
    train_document_count,
)
from supreme_robot.trainer import validation_metrics


class _CharTokenizer:
    def encode(self, text, allowed_special=None):
        if text == "<|endoftext|>":
            return [0]
        return [1 + (ord(c) % 60) for c in text]


def _write_parquet(path, texts):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"text": texts, "id": list(range(len(texts)))}), path)


def _write_jsonl_gz(path, texts):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for i, t in enumerate(texts):
            f.write(json.dumps({"id": str(i), "text": t, "metadata": {"n": i}}) + "\n")


def _make_data_dir(root):
    """Local copies as download_data leaves them: tinystories (parquet, with a
    validation split) with 60 training documents and dolma (jsonl.gz, last
    file held out) with 30."""
    data = Path(root)
    stories = data / "pretrain" / "tinystories" / "data"
    for i in range(3):
        _write_parquet(stories / f"train-{i:05d}-of-00003.parquet",
                       [f"story {i}-{j} " * 5 for j in range(20)])
    _write_parquet(stories / "validation-00000-of-00001.parquet",
                   [f"story val {j} " * 5 for j in range(4)])
    dolma = data / "pretrain" / "dolma"
    for i in range(3):
        _write_jsonl_gz(dolma / f"v1_5r2_sample-{i:04d}.json.gz",
                        [f"dolma {i}-{j} " * 5 for j in range(15)])
    return data


class TestDatasetMix(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)  # Windows file locks
        self.addCleanup(tmp.cleanup)
        self.data_dir = _make_data_dir(tmp.name)
        env = patch.dict(os.environ, {"DATA_DIR": str(self.data_dir)})
        env.start()
        self.addCleanup(env.stop)

    def test_names_and_cli(self):
        self.assertEqual(dataset_parts("dolma"), ["dolma"])
        self.assertEqual(dataset_parts("fineweb-edu+dolma"), ["fineweb-edu", "dolma"])
        for bad in ("dolma+nope", "dolma+dolma", "nope"):
            with self.assertRaises(ValueError):
                dataset_parts(bad)

        self.assertEqual(parse_args(["--dataset", "fineweb-edu+dolma"]).dataset, "fineweb-edu+dolma")
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            parse_args(["--dataset", "fineweb-edu+nope"])

        dl = parse_download_args(["/data", "--pretrain", "fineweb-edu+dolma", "all"])
        self.assertEqual(dl.pretrain, ["fineweb-edu+dolma", "all"])
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            parse_download_args(["/data", "--pretrain", "nope"])

    def test_document_counts_are_cached(self):
        self.assertEqual(train_document_count("tinystories", log=lambda *a: None), 60)
        self.assertEqual(train_document_count("dolma", log=lambda *a: None), 30)
        cache = json.loads((self.data_dir / "pretrain" / "dolma" / DOC_COUNTS_FILE).read_text())
        self.assertEqual(cache, {"v1_5r2_sample-0000.json.gz": 15, "v1_5r2_sample-0001.json.gz": 15})
        # Second call reads the cache instead of the files
        with patch("supreme_robot.streaming_data_loader._count_file_documents",
                   side_effect=AssertionError("counted again")):
            self.assertEqual(train_document_count("dolma"), 30)
        self.assertEqual(mix_shares(["tinystories", "dolma"])[0], [2 / 3, 1 / 3])

    def test_mix_reads_every_document_once_and_interleaved(self):
        docs = [d["text"] for d in load_text_stream("train", "tinystories+dolma", seed=1,
                                                    log=lambda *a: None)]
        expected = ([f"story {i}-{j} " * 5 for i in range(3) for j in range(20)]
                    + [f"dolma {i}-{j} " * 5 for i in range(2) for j in range(15)])
        self.assertEqual(Counter(docs), Counter(expected))
        # Interleaved in proportion (2:1), not one dataset after the other
        first_half = docs[: len(docs) // 2]
        n_dolma = sum(d.startswith("dolma") for d in first_half)
        self.assertTrue(5 <= n_dolma <= 25, n_dolma)

        # Same seed: same order (a resume replays the same data)
        again = [d["text"] for d in load_text_stream("train", "tinystories+dolma", seed=1,
                                                     log=lambda *a: None)]
        self.assertEqual(docs, again)

    def test_mix_validation_split_has_all_parts(self):
        docs = [d["text"] for d in load_text_stream("validation", "tinystories+dolma")]
        self.assertEqual(sum(d.startswith("story val") for d in docs), 4)
        self.assertEqual(sum(d.startswith("dolma 2-") for d in docs), 15)

    def test_mix_split_across_ranks_and_epochs(self):
        stream = load_text_stream("train", "tinystories+dolma", seed=3, log=lambda *a: None)
        shuffled = stream.shuffle(seed=7, buffer_size=16)
        per_rank = []
        for rank in range(2):
            part = split_dataset_by_node(shuffled, rank=rank, world_size=2)
            per_rank.append([d["text"] for d in part])
        # Ranks get disjoint halves that together are every document once
        self.assertEqual(Counter(per_rank[0] + per_rank[1]),
                         Counter(d["text"] for d in stream))
        self.assertFalse(set(per_rank[0]) & set(per_rank[1]))

        # A new epoch has a new order
        epoch0 = [d["text"] for d in shuffled]
        shuffled.set_epoch(1)
        epoch1 = [d["text"] for d in shuffled]
        self.assertEqual(Counter(epoch0), Counter(epoch1))
        self.assertNotEqual(epoch0, epoch1)

    def test_mix_dataloader_with_workers(self):
        loader = create_streaming_dataloader(
            load_text_stream("train", "tinystories+dolma", log=lambda *a: None),
            tokenizer=_CharTokenizer(), batch_size=2, max_length=16, stride=16,
            num_workers=2,
        )
        batches = list(loader)
        self.assertGreater(len(batches), 10)
        self.assertEqual(batches[0][0].shape, (2, 16))

    def test_validation_metrics_per_part(self):
        class Fixed(torch.nn.Module):
            """Predicts token 1 with high confidence everywhere."""
            def forward(self, x):
                logits = torch.zeros(*x.shape, 4)
                logits[..., 1] = 5.0
                return logits

        def loader(target):
            x = torch.zeros(2, 3, dtype=torch.long)
            return [(x, torch.full((2, 3), target))]

        cpu = torch.device("cpu")
        single = validation_metrics(Fixed(), loader(1), cpu, False, False)
        self.assertEqual(set(single), {"val/loss", "val/perplexity", "val/accuracy"})
        self.assertEqual(single["val/accuracy"], 1.0)

        mixed = validation_metrics(Fixed(), {"a": loader(1), "b": loader(2)}, cpu, False, False)
        self.assertEqual(mixed["val/a/accuracy"], 1.0)
        self.assertEqual(mixed["val/b/accuracy"], 0.0)
        self.assertGreater(mixed["val/b/loss"], mixed["val/a/loss"])
        self.assertAlmostEqual(mixed["val/loss"], (mixed["val/a/loss"] + mixed["val/b/loss"]) / 2)
        self.assertAlmostEqual(mixed["val/accuracy"], 0.5)


if __name__ == "__main__":
    unittest.main()
