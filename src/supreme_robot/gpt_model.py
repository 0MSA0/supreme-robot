import torch
import torch.nn as nn

from .attention import sliding_window_block_mask
from .residual_projection import ResidualProjection
from .transformer import TransformerBlock, make_norm


class SupremeGPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        pos_encoding = cfg.get("pos_encoding", "learned")
        if pos_encoding not in ("learned", "rope_nope"):
            raise ValueError(f"unknown pos_encoding {pos_encoding!r}")
        self.pos_emb = (
            nn.Embedding(cfg["context_length"], cfg["emb_dim"])
            if pos_encoding == "learned"
            else None
        )
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.Sequential(
            *[TransformerBlock(cfg, layer_idx=i) for i in range(cfg["n_layers"])]
        )

        self.final_norm = make_norm(cfg)
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

        # Sliding-window layers use FlexAttention when possible, see _local_block_mask
        self.sliding_window = cfg.get("sliding_window") if pos_encoding == "rope_nope" else None
        self.attn_drop_rate = cfg["drop_rate"]

        # GPT-2 style init. Loading pretrained weights overwrites this.
        self.init_std = cfg.get("init_std", 0.02)
        self.n_layers = cfg["n_layers"]
        self.apply(self._init_weights)

    def _init_weights(self, module):
        # Chosen by module type, not name, so it keeps working when the
        # architecture changes. Norm layers keep their defaults (1 / 0).
        if isinstance(module, nn.Linear):
            std = self.init_std
            # Layers that write into the residual stream (created as
            # ResidualProjection where they are defined) are scaled down so
            # the residual stream doesn't grow with depth. Plain nn.Linear
            # layers simply get the plain init.
            if isinstance(module, ResidualProjection):
                std /= (2 * self.n_layers) ** 0.5
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.init_std)

    def _local_block_mask(self, seq_len, device):
        """FlexAttention block mask for the sliding-window layers, or None to
        keep the SDPA fallback. Flex is only worth it compiled on CUDA (eager
        it runs an unfused reference implementation) and has no attention
        dropout. Built once per forward and shared by all local layers."""
        if (self.sliding_window is None or seq_len <= self.sliding_window
                or device.type != "cuda" or not torch.compiler.is_compiling()
                or (self.training and self.attn_drop_rate > 0)):
            return None
        return sliding_window_block_mask(self.sliding_window, seq_len, device)

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        x = self.tok_emb(in_idx)
        if self.pos_emb is not None:
            x = x + self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = self.drop_emb(x)
        local_block_mask = self._local_block_mask(seq_len, in_idx.device)
        for block in self.trf_blocks:
            x = block(x, local_block_mask)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits
