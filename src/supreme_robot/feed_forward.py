import torch
import torch.nn as nn
import torch.nn.functional as F

from .residual_projection import ResidualProjection


class ReLUSquared(nn.Module):
    """relu(x)^2 (Primer, So et al. 2021; Amazon Ergo's non-gated experts).
    Sparse like ReLU, but smooth at 0 and grows quadratically."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x).square()


def make_activation(cfg) -> nn.Module:
    """Activation of the feed-forward network, chosen with cfg["ffn"]:
    "gelu" (GPT-2, default) or "relu2" (Ergo)."""
    ffn = cfg.get("ffn", "gelu")
    if ffn == "gelu":
        return nn.GELU(approximate="tanh")  # same formula as the old custom GELU
    if ffn == "relu2":
        return ReLUSquared()
    raise ValueError(f"unknown ffn {ffn!r}, choose 'gelu' or 'relu2'")


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        # Both variants: emb_dim -> 4 * emb_dim -> emb_dim, same parameter
        # names, so only the activation in between differs
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            make_activation(cfg),
            # scaled init, see SupremeGPTModel
            ResidualProjection(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)
