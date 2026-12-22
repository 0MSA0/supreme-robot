import torch
import torch.nn as nn


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE, rotate-half form), computed on demand
    in fp32 for any sequence length and cast back to the input dtype."""

    def __init__(self, head_dim: int, theta: float = 10_000.0):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
        self.head_dim = head_dim
        self.theta = float(theta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, heads, seq_len, head_dim)
        seq_len = x.shape[-2]
        dim_idx = torch.arange(0, self.head_dim, 2, device=x.device, dtype=torch.float32)
        inv_freq = 1.0 / (self.theta ** (dim_idx / self.head_dim))
        positions = torch.arange(seq_len, device=x.device, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)  # (seq_len, head_dim / 2)
        emb = torch.cat((freqs, freqs), dim=-1)   # (seq_len, head_dim)
        cos = emb.cos()
        sin = emb.sin()

        xf = x.float()
        x1, x2 = xf.chunk(2, dim=-1)
        rotated = torch.cat((-x2, x1), dim=-1)
        return (xf * cos + rotated * sin).to(x.dtype)


def is_global_layer(cfg: dict, layer_idx: int) -> bool:
    """Amazon Ergo layer schedule: every global_every-th layer (1-based) uses
    global NoPE attention; the remaining layers use local sliding-window RoPE."""
    global_every = cfg.get("global_every", 4)
    if global_every < 1:
        raise ValueError(f"global_every must be >= 1, got {global_every}")
    return (layer_idx + 1) % global_every == 0
