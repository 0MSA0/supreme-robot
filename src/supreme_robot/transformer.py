import torch.nn as nn

from .attention import SupremeMultiHeadAttention
from .feed_forward import FeedForward
from .rope import is_global_layer


def make_norm(cfg) -> nn.Module:
    """Normalization layer of the residual stream (before attention, before
    the feed-forward network, and at the end of the model), chosen with
    cfg["norm"]: "layernorm" (GPT-2, default) or "rmsnorm" (Ergo, Llama, ...:
    no mean subtraction and no bias)."""
    norm = cfg.get("norm", "layernorm")
    if norm == "layernorm":
        return nn.LayerNorm(cfg["emb_dim"], eps=1e-5)
    if norm == "rmsnorm":
        return nn.RMSNorm(cfg["emb_dim"], eps=1e-6)
    raise ValueError(f"unknown norm {norm!r}, choose 'layernorm' or 'rmsnorm'")


class TransformerBlock(nn.Module):
    def __init__(self, cfg, layer_idx: int = 0):
        super().__init__()

        rope_nope = cfg.get("pos_encoding", "learned") == "rope_nope"
        is_global = rope_nope and is_global_layer(cfg, layer_idx)
        use_rope = rope_nope and not is_global
        sliding_window = cfg.get("sliding_window") if use_rope else None

        self.att = SupremeMultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            d_k=cfg["emb_dim"],
            context_length=cfg["context_length"],
            temperature=cfg["temperature"],
            dropout=cfg["drop_rate"],
            num_heads=cfg["n_heads"],
            qkv_bias=cfg["qkv_bias"],
            use_rope=use_rope,
            rope_theta=cfg.get("rope_theta", 10_000.0),
            sliding_window=sliding_window,
            qk_norm=rope_nope,
        )

        self.ff = FeedForward(cfg)
        self.norm1 = make_norm(cfg)
        self.norm2 = make_norm(cfg)
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x, local_block_mask=None):
        shortcut = x
        x = self.norm1(x)
        x = self.att(x, block_mask=local_block_mask)
        x = self.drop_shortcut(x)
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        return x
