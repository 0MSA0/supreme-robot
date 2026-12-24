import gzip
import importlib.util
import json
import math
import os
import tempfile
import unittest
import urllib.request
import warnings
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F

from supreme_robot.attention import SupremeMultiHeadAttention, sliding_window_block_mask
from supreme_robot.config import MODEL_CONFIGS, WEIGHTS_PATH, model_config_for, parse_args
from supreme_robot.download_data import parse_args as parse_download_args
from supreme_robot.feed_forward import FeedForward, ReLUSquared
from supreme_robot.generate import load_weights_file
from supreme_robot.gpt_model import SupremeGPTModel
from supreme_robot.rope import RotaryEmbedding, is_global_layer
from supreme_robot.streaming_data_loader import (
    create_streaming_dataloader,
    download_pretrain_dataset,
    load_text_stream,
    pretrain_files,
)
from supreme_robot.trainer import param_groups_for_weight_decay


def _tiny_jensen_gpt_cfg(**overrides):
    cfg = {
        "vocab_size": 64,
        "context_length": 32,
        "emb_dim": 32,
        "n_layers": 8,
        "n_heads": 4,
        "temperature": 1.0,
        "drop_rate": 0.0,
        "qkv_bias": False,
        "norm": "rmsnorm",
        "ffn": "relu2",
        "pos_encoding": "rope_nope",
        "sliding_window": 8,
        "global_every": 4,
        "rope_theta": 10_000.0,
    }
    cfg.update(overrides)
    return cfg


def _manual_attention_reference(att: SupremeMultiHeadAttention, x: torch.Tensor) -> torch.Tensor:
    b, T, _ = x.shape
    h, hd = att.num_heads, att.head_dim
    q = att.W_query(x).view(b, T, h, hd).transpose(1, 2)
    k = att.W_key(x).view(b, T, h, hd).transpose(1, 2)
    v = att.W_value(x).view(b, T, h, hd).transpose(1, 2)
    if att.q_norm is not None:
        q = att.q_norm(q)
        k = att.k_norm(k)
    if att.rope is not None:
        q = att.rope(q)
        k = att.rope(k)

    scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / (math.sqrt(hd) * att.temperature))
    idx = torch.arange(T, device=x.device)
    dist = idx[:, None] - idx[None, :]
    allowed = dist >= 0
    if att.sliding_window is not None:
        allowed = allowed & (dist < att.sliding_window)
    scores = scores.masked_fill(~allowed, float("-inf"))
    weights = F.softmax(scores, dim=-1)
    ctx = torch.matmul(weights, v).transpose(1, 2).reshape(b, T, att.d_k)
    return att.out_proj(ctx)


class _CharTokenizer:
    def encode(self, text, allowed_special=None):
        if text == "<|endoftext|>":
            return [0]
        return [1 + (ord(c) % 60) for c in text]


class TestJensenGptRopeNope(unittest.TestCase):
    def test_jensen_gpt_presets_and_layer_schedule(self):
        for size in ("small", "medium", "large", "xl"):
            cfg = MODEL_CONFIGS[f"jensen-gpt-{size}"]
            self.assertEqual(cfg["context_length"], 2048)
            self.assertEqual(cfg["sliding_window"], 512)
            self.assertEqual(cfg["global_every"], 4)
            self.assertEqual(cfg["pos_encoding"], "rope_nope")
            self.assertEqual(cfg["norm"], "rmsnorm")
            self.assertEqual(cfg["ffn"], "relu2")
            self.assertEqual(cfg["drop_rate"], 0.0)
            self.assertFalse(cfg["qkv_bias"])

        cfg = {**MODEL_CONFIGS["jensen-gpt-small"], "vocab_size": 128, "emb_dim": 48, "n_heads": 6}
        model = SupremeGPTModel(cfg)
        self.assertIsNone(model.pos_emb)

        global_indices = {i for i in range(cfg["n_layers"]) if is_global_layer(cfg, i)}
        self.assertEqual(global_indices, {3, 7, 11})

        # RMSNorm everywhere in the residual stream, no LayerNorm left
        self.assertIsInstance(model.final_norm, nn.RMSNorm)
        self.assertFalse(any(isinstance(m, nn.LayerNorm) for m in model.modules()))

        for i, block in enumerate(model.trf_blocks):
            self.assertIsInstance(block.ff.layers[1], ReLUSquared)
            self.assertIsInstance(block.norm1, nn.RMSNorm)
            self.assertIsInstance(block.norm2, nn.RMSNorm)
            att = block.att
            self.assertIsInstance(att.q_norm, nn.RMSNorm)
            self.assertIsInstance(att.k_norm, nn.RMSNorm)
            self.assertEqual(att.q_norm.normalized_shape, (att.head_dim,))
            self.assertEqual(att.k_norm.normalized_shape, (att.head_dim,))
            if i in global_indices:
                self.assertIsNone(att.rope)
                self.assertIsNone(att.sliding_window)
            else:
                self.assertIsInstance(att.rope, RotaryEmbedding)
                self.assertEqual(att.sliding_window, 512)

    def test_gpt2_backward_compatibility(self):
        cfg = {
            "vocab_size": 64,
            "context_length": 32,
            "emb_dim": 32,
            "n_layers": 4,
            "n_heads": 4,
            "temperature": 1.0,
            "drop_rate": 0.0,
            "qkv_bias": True,
        }
        self.assertNotIn("pos_encoding", MODEL_CONFIGS["gpt2-small"])
        self.assertNotIn("norm", MODEL_CONFIGS["gpt2-small"])
        model = SupremeGPTModel(cfg)
        self.assertIsInstance(model.pos_emb, nn.Embedding)
        self.assertIsInstance(model.final_norm, nn.LayerNorm)
        self.assertFalse(any(isinstance(m, nn.RMSNorm) for m in model.modules()))
        with self.assertRaises(ValueError):
            SupremeGPTModel({**cfg, "norm": "batchnorm"})
        self.assertNotIn("ffn", MODEL_CONFIGS["gpt2-small"])
        self.assertIsInstance(model.trf_blocks[0].ff.layers[1], nn.GELU)
        with self.assertRaises(ValueError):
            SupremeGPTModel({**cfg, "ffn": "swish"})
        sd_keys = set(model.state_dict().keys())
        self.assertIn("pos_emb.weight", sd_keys)
        self.assertFalse(any("q_norm" in k or "k_norm" in k or "rope" in k for k in sd_keys))
        self.assertEqual(list(model.buffers()), [])
        for block in model.trf_blocks:
            self.assertIsNone(block.att.rope)
            self.assertIsNone(block.att.q_norm)
            self.assertIsNone(block.att.k_norm)
            self.assertIsNone(block.att.sliding_window)

        if WEIGHTS_PATH.exists():
            state_dict, model_config, _ = load_weights_file(WEIGHTS_PATH)
            gpt2 = SupremeGPTModel(model_config)
            gpt2.load_state_dict(state_dict, strict=True)

    def test_relu_squared(self):
        x = torch.tensor([-2.0, -0.5, 0.0, 0.5, 3.0])
        self.assertTrue(torch.equal(ReLUSquared()(x), torch.tensor([0.0, 0.0, 0.0, 0.25, 9.0])))
        # Same parameter names as the GELU network: only the activation differs
        gelu_keys = set(FeedForward(_tiny_jensen_gpt_cfg(ffn="gelu")).state_dict())
        relu2_keys = set(FeedForward(_tiny_jensen_gpt_cfg()).state_dict())
        self.assertEqual(gelu_keys, relu2_keys)

    def test_rope_relative_position_and_norm(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                torch.manual_seed(0)
                hd = 16
                rope = RotaryEmbedding(head_dim=hd, theta=10_000.0)
                seq_len = 64
                q_vec = torch.randn(1, 2, 1, hd, dtype=dtype)
                k_vec = torch.randn(1, 2, 1, hd, dtype=dtype)
                q = q_vec.expand(1, 2, seq_len, hd).clone()
                k = k_vec.expand(1, 2, seq_len, hd).clone()

                rq = rope(q)
                rk = rope(k)
                self.assertEqual(rq.dtype, dtype)
                self.assertEqual(rk.dtype, dtype)

                atol = 1e-5 if dtype == torch.float32 else 5e-2
                self.assertTrue(torch.allclose(rq.float().norm(dim=-1), q.float().norm(dim=-1), atol=atol))

                # Dot product q[p1] . k[p2] must depend only on relative offset (p1 - p2)
                ref = (rq[:, :, 10, :].float() * rk[:, :, 3, :].float()).sum(dim=-1)
                shifted = (rq[:, :, 47, :].float() * rk[:, :, 40, :].float()).sum(dim=-1)
                self.assertTrue(torch.allclose(ref, shifted, atol=atol))

                if dtype == torch.bfloat16:
                    # Rotation is computed in fp32 and cast back to bf16
                    self.assertTrue(torch.equal(rq, rope(q.float()).to(torch.bfloat16)))

    def test_jensen_gpt_runs_beyond_training_context_length(self):
        torch.manual_seed(1)
        cfg = _tiny_jensen_gpt_cfg(context_length=32, sliding_window=8, n_layers=4)
        model = SupremeGPTModel(cfg).eval()
        # 3x the configured context_length: no fixed RoPE or mask buffer cap
        idx = torch.randint(0, cfg["vocab_size"], (2, 96))
        with torch.no_grad():
            logits = model(idx)
        self.assertEqual(logits.shape, (2, 96, cfg["vocab_size"]))
        self.assertTrue(torch.isfinite(logits).all())

    def test_sliding_window_and_global_receptive_field(self):
        torch.manual_seed(2)
        d, h, w, T = 32, 4, 6, 16
        x = torch.randn(1, T, d)

        local_att = SupremeMultiHeadAttention(
            d_in=d, d_out=d, d_k=d, context_length=T, temperature=1.0,
            dropout=0.0, num_heads=h, qkv_bias=False,
            use_rope=True, sliding_window=w, qk_norm=True,
        ).eval()
        global_att = SupremeMultiHeadAttention(
            d_in=d, d_out=d, d_k=d, context_length=T, temperature=1.0,
            dropout=0.0, num_heads=h, qkv_bias=False,
            use_rope=False, sliding_window=None, qk_norm=True,
        ).eval()

        with torch.no_grad():
            base_local = local_att(x)
            base_global = global_att(x)

            t = 12
            # Token at t - w is just outside the sliding window -> no effect on local[t]
            x_outside = x.clone()
            x_outside[:, t - w, :] += 5.0
            self.assertTrue(torch.allclose(local_att(x_outside)[:, t, :], base_local[:, t, :], atol=1e-6))
            # Global NoPE layer DOES see token t - w
            self.assertFalse(torch.allclose(global_att(x_outside)[:, t, :], base_global[:, t, :], atol=1e-4))

            # Token at t - w + 1 is the oldest token inside the window -> affects local[t]
            x_inside = x.clone()
            x_inside[:, t - w + 1, :] += 5.0
            self.assertFalse(torch.allclose(local_att(x_inside)[:, t, :], base_local[:, t, :], atol=1e-4))

            # Short sequence (T <= w) takes is_causal fast path and matches manual masked reference
            x_short = x[:, :w, :]
            out_fast = local_att(x_short)
            out_ref = _manual_attention_reference(local_att, x_short)
            self.assertTrue(torch.allclose(out_fast, out_ref, atol=1e-5))

    def test_attention_matches_manual_reference(self):
        for use_rope, sliding_window in ((True, 5), (False, None)):
            with self.subTest(use_rope=use_rope, sliding_window=sliding_window):
                torch.manual_seed(3)
                d, h, T = 32, 4, 14
                att = SupremeMultiHeadAttention(
                    d_in=d, d_out=d, d_k=d, context_length=T, temperature=1.0,
                    dropout=0.0, num_heads=h, qkv_bias=False,
                    use_rope=use_rope, sliding_window=sliding_window, qk_norm=True,
                ).eval()
                x = torch.randn(2, T, d)
                with torch.no_grad():
                    actual = att(x)
                    expected = _manual_attention_reference(att, x)
                self.assertTrue(torch.allclose(actual, expected, atol=1e-5))

    def test_flex_attention_path_matches_manual_reference(self):
        torch.manual_seed(6)
        d, h, T, w = 32, 4, 40, 6
        att = SupremeMultiHeadAttention(
            d_in=d, d_out=d, d_k=d, context_length=T, temperature=1.0,
            dropout=0.0, num_heads=h, qkv_bias=False,
            use_rope=True, sliding_window=w, qk_norm=True,
        ).eval()
        x = torch.randn(2, T, d)
        block_mask = sliding_window_block_mask(w, T, x.device)
        self.assertIs(block_mask, sliding_window_block_mask(w, T, x.device))  # cached
        with torch.no_grad(), warnings.catch_warnings():
            warnings.simplefilter("ignore")  # eager flex_attention warns it is unfused
            actual = att(x, block_mask=block_mask)
            expected = _manual_attention_reference(att, x)
            fallback = att(x)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-5))
        self.assertTrue(torch.allclose(fallback, expected, atol=1e-5))

    def test_flex_block_mask_only_when_compiled_on_cuda(self):
        cfg = _tiny_jensen_gpt_cfg(context_length=32, sliding_window=8)
        model = SupremeGPTModel(cfg).eval()
        # Eager / CPU: keep the SDPA fallback
        self.assertIsNone(model._local_block_mask(32, torch.device("cpu")))
        if torch.cuda.is_available():
            self.assertIsNone(model._local_block_mask(32, torch.device("cuda")))
        # GPT-2 presets never use it
        gpt2 = SupremeGPTModel({**cfg, "pos_encoding": "learned"})
        self.assertIsNone(gpt2.sliding_window)

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"),
                         "needs CUDA and Triton for torch.compile")
    def test_compiled_flex_matches_sdpa_fallback(self):
        torch.manual_seed(7)
        cfg = _tiny_jensen_gpt_cfg(context_length=256, sliding_window=64, n_layers=4,
                             emb_dim=128, n_heads=2)
        model = SupremeGPTModel(cfg).cuda().eval()
        idx = torch.randint(0, cfg["vocab_size"], (2, 256), device="cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            eager = model(idx).float()  # eager: SDPA with explicit mask
            compiled = torch.compile(model)(idx).float()  # compiled: FlexAttention
        self.assertTrue(torch.allclose(compiled, eager, atol=5e-2, rtol=5e-2))

    def test_full_jensen_gpt_model_causality(self):
        torch.manual_seed(4)
        cfg = _tiny_jensen_gpt_cfg(context_length=24, sliding_window=6, n_layers=8)
        model = SupremeGPTModel(cfg).eval()
        idx = torch.randint(0, cfg["vocab_size"], (2, 20))
        idx_perturbed = idx.clone()
        idx_perturbed[:, 12:] = (idx_perturbed[:, 12:] + 1) % cfg["vocab_size"]
        with torch.no_grad():
            out1 = model(idx)
            out2 = model(idx_perturbed)
        self.assertTrue(torch.allclose(out1[:, :12, :], out2[:, :12, :], atol=1e-5))
        self.assertFalse(torch.allclose(out1[:, 12:, :], out2[:, 12:, :], atol=1e-4))

    def test_jensen_gpt_state_dict_weight_decay_and_training_smoke(self):
        torch.manual_seed(5)
        cfg = _tiny_jensen_gpt_cfg(context_length=24, sliding_window=6, n_layers=4)
        model = SupremeGPTModel(cfg)

        # Round-trip state_dict with strict=True
        clone = SupremeGPTModel(cfg)
        clone.load_state_dict(model.state_dict(), strict=True)
        x = torch.randint(0, cfg["vocab_size"], (2, 16))
        with torch.no_grad():
            self.assertTrue(torch.allclose(model.eval()(x), clone.eval()(x)))

        # RMSNorm weights are 1-D -> must land in the no-decay group
        groups = param_groups_for_weight_decay(model, weight_decay=0.1)
        no_decay_ids = {id(p) for p in groups[1]["params"]}
        self.assertIn(id(model.final_norm.weight), no_decay_ids)
        for block in model.trf_blocks:
            self.assertIn(id(block.norm1.weight), no_decay_ids)
            self.assertIn(id(block.norm2.weight), no_decay_ids)
            self.assertIn(id(block.att.q_norm.weight), no_decay_ids)
            self.assertIn(id(block.att.k_norm.weight), no_decay_ids)

        # Overfit one batch
        model.train()
        opt = torch.optim.AdamW(groups, lr=5e-3)
        inputs = torch.randint(0, cfg["vocab_size"], (4, 16))
        targets = torch.randint(0, cfg["vocab_size"], (4, 16))
        losses = []
        for _ in range(60):
            opt.zero_grad()
            logits = model(inputs)
            loss = F.cross_entropy(logits.view(-1, cfg["vocab_size"]), targets.view(-1))
            loss.backward()
            opt.step()
            losses.append(loss.item())
        self.assertLess(losses[-1], losses[0] * 0.25)

    def test_dolma_local_jsonl_loader_and_download(self):
        # ignore_cleanup_errors: on Windows, streamed files may still be open
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            tmp_path = Path(tmp)
            src_dir = tmp_path / "remote_shards"
            src_dir.mkdir()
            shards = [
                [{"id": "a", "text": "alpha beta gamma " * 10, "metadata": {"score": 1}}],
                [{"id": "b", "text": "delta epsilon zeta " * 10, "metadata": {"score": "high", "tags": [1, 2]}}],
                [{"id": "c", "text": "validation text " * 10, "extra_col": 99}],
            ]
            urls = []
            for i, rows in enumerate(shards):
                p = src_dir / f"v1_5r2_sample-{i:04d}.json.gz"
                with gzip.open(p, "wt", encoding="utf-8") as f:
                    for r in rows:
                        f.write(json.dumps(r) + "\n")
                urls.append(p.as_uri())

            data_dir = tmp_path / "data"
            seen_requests = []
            real_urlopen = urllib.request.urlopen

            def _record_urlopen(req, *args, **kwargs):
                seen_requests.append(req)
                return real_urlopen(req, *args, **kwargs)

            with (
                patch("supreme_robot.streaming_data_loader._url_list_entries", return_value=urls),
                patch("supreme_robot.streaming_data_loader.urllib.request.urlopen", side_effect=_record_urlopen),
            ):
                out_dir = download_pretrain_dataset("dolma", str(data_dir))
                self.assertEqual(out_dir, data_dir / "pretrain" / "dolma")
                self.assertEqual(len(list(out_dir.glob("*.json.gz"))), 3)
                self.assertEqual(len(seen_requests), 3)
                for req in seen_requests:
                    self.assertIsInstance(req, urllib.request.Request)
                    ua = req.get_header("User-agent")
                    self.assertTrue(ua and not ua.startswith("Python-urllib"))
                # Second call skips already downloaded files cleanly
                download_pretrain_dataset("dolma", str(data_dir))
                self.assertEqual(len(seen_requests), 3)

            with patch.dict(os.environ, {"DATA_DIR": str(data_dir)}):
                train_files = pretrain_files("dolma", "train")
                val_files = pretrain_files("dolma", "validation")
                self.assertEqual(len(train_files), 2)
                self.assertEqual(len(val_files), 1)
                self.assertEqual(Path(val_files[0]).name, "v1_5r2_sample-0002.json.gz")

                train_docs = list(load_text_stream("train", "dolma"))
                val_docs = list(load_text_stream("validation", "dolma"))
                self.assertEqual(len(train_docs), 2)
                self.assertEqual(len(val_docs), 1)
                self.assertEqual(set(train_docs[0].keys()), {"text"})
                self.assertIn("validation text", val_docs[0]["text"])

                # End-to-end DataLoader with multiprocessing workers (checks pickleability)
                loader = create_streaming_dataloader(
                    load_text_stream("train", "dolma"),
                    tokenizer=_CharTokenizer(),
                    batch_size=2,
                    max_length=16,
                    stride=16,
                    num_workers=2,
                )
                batches = list(loader)
                self.assertGreater(len(batches), 0)
                x, y = batches[0]
                self.assertEqual(x.shape, (2, 16))
                self.assertEqual(y.shape, (2, 16))

    def test_cli_lists_jensen_gpt_and_dolma(self):
        args = parse_args(["--model", "jensen-gpt-small", "--dataset", "dolma"])
        self.assertEqual(args.model, "jensen-gpt-small")
        self.assertEqual(args.dataset, "dolma")
        cfg = model_config_for(args)
        self.assertEqual(cfg["context_length"], 2048)
        self.assertEqual(cfg["sliding_window"], 512)

        dl_args = parse_download_args(["/tmp/data", "--pretrain", "dolma"])
        self.assertEqual(dl_args.pretrain, ["dolma"])


if __name__ == "__main__":
    unittest.main()
