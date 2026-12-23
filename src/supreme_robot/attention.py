from typing import Callable, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention

from .residual_projection import ResidualProjection
from .rope import RotaryEmbedding


_BLOCK_MASK_CACHE: dict[tuple[int, int, str], BlockMask] = {}


def _sliding_window_block_mask(window: int, seq_len: int, device: torch.device) -> BlockMask:
    key = (window, seq_len, str(device))
    if key not in _BLOCK_MASK_CACHE:
        def mask_mod(b, h, q_idx, kv_idx):
            return (q_idx >= kv_idx) & (q_idx - kv_idx < window)
        _BLOCK_MASK_CACHE[key] = create_block_mask(
            mask_mod, B=None, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=device)
    return _BLOCK_MASK_CACHE[key]


# FlexAttention block mask for causal sliding-window attention (query sees
# itself and the window - 1 tokens before it). Tiles entirely outside the
# window are skipped by the kernel, not computed and masked. Cached per
# (window, seq_len, device); built eagerly outside torch.compile.
# (cast: torch.compiler.disable is untyped, so the signature would be lost)
sliding_window_block_mask = cast(
    Callable[[int, int, torch.device], BlockMask],
    torch.compiler.disable(_sliding_window_block_mask),
)


class SupremeMultiHeadAttention(nn.Module):
    def __init__(
        self,
        d_in: int,
        d_out: int,
        d_k: int,
        context_length: int,  # kept for API compatibility; RoPE and window masks are built on demand
        temperature: float,
        dropout: float,
        num_heads: int,
        qkv_bias=False,
        *,
        use_rope: bool = False,
        rope_theta: float = 10_000.0,
        sliding_window: int | None = None,
        qk_norm: bool = False,
    ):
        super().__init__()
        assert d_k % num_heads == 0, "d_k must be divisible by num_heads"
        if sliding_window is not None and sliding_window < 1:
            raise ValueError(f"sliding_window must be >= 1, got {sliding_window}")

        self.d_out = d_out
        self.d_k = d_k
        self.temperature = temperature
        self.num_heads = num_heads
        self.head_dim = d_k // num_heads
        self.dropout_p = dropout
        self.sliding_window = sliding_window

        # Same scaling as before: softmax(QK^T / (sqrt(head_dim) * temperature))
        self.scale = 1.0 / (self.head_dim**0.5 * temperature)

        self.W_key = nn.Linear(d_in, d_k, bias=qkv_bias)
        self.W_query = nn.Linear(d_in, d_k, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_k, bias=qkv_bias)
        self.out_proj = ResidualProjection(d_k, d_out)  # scaled init, see SupremeGPTModel

        # Ergo: per-head RMSNorm on queries and keys (1-D weights -> no weight decay)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=1e-6) if qk_norm else None
        self.k_norm = nn.RMSNorm(self.head_dim, eps=1e-6) if qk_norm else None
        self.rope = RotaryEmbedding(self.head_dim, rope_theta) if use_rope else None

    def forward(self, x, block_mask=None):
        """block_mask: sliding-window FlexAttention mask for this sequence
        length (see SupremeGPTModel._local_block_mask), or None. Only used
        by sliding-window layers, and only without attention dropout."""
        b, num_tokens, _ = x.shape
        h, hd = self.num_heads, self.head_dim

        # (b, T, d_k) -> (b, h, T, hd)
        q = self.W_query(x).view(b, num_tokens, h, hd).transpose(1, 2)
        k = self.W_key(x).view(b, num_tokens, h, hd).transpose(1, 2)
        v = self.W_value(x).view(b, num_tokens, h, hd).transpose(1, 2)

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        if self.rope is not None:
            q = self.rope(q)
            k = self.rope(k)

        dropout_p = self.dropout_p if self.training else 0.0

        # Global layers and sequences <= sliding_window (where the window mask
        # equals a plain causal mask): SDPA with is_causal=True -> FlashAttention
        # for fp16/bf16 on CUDA.
        # Sliding-window layers on longer sequences: FlexAttention (skips tiles
        # outside the window; fast only under torch.compile, has no dropout),
        # else SDPA with an explicit mask (mem-efficient / math kernel, computes
        # the full T x T scores).
        window = self.sliding_window
        local = window is not None and num_tokens > window
        if local and block_mask is not None and dropout_p == 0.0:
            # Q/K come out of RMSNorm/RoPE in fp32 under autocast; V is bf16
            context_vec = flex_attention(
                q.to(v.dtype), k.to(v.dtype), v,
                block_mask=block_mask,
                scale=self.scale,
            )
            assert isinstance(context_vec, torch.Tensor)  # no return_lse/aux requested
        elif window is not None and local:
            idx = torch.arange(num_tokens, device=x.device)
            dist = idx[:, None] - idx[None, :]  # query - key
            attn_mask = (dist >= 0) & (dist < window)
            context_vec = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attn_mask,
                dropout_p=dropout_p,
                scale=self.scale,
            )
        else:
            context_vec = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=dropout_p,
                is_causal=True,
                scale=self.scale,
            )

        # (b, h, T, hd) -> (b, T, d_k)
        context_vec = context_vec.transpose(1, 2).reshape(b, num_tokens, self.d_k)
        return self.out_proj(context_vec)
