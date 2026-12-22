"""GPT model in PyTorch. Training starts in train.py (main)."""

from supreme_robot.attention import SupremeMultiHeadAttention
from supreme_robot.feed_forward import FeedForward
from supreme_robot.generate import generate, test_text
from supreme_robot.gpt_model import SupremeGPTModel
from supreme_robot.rope import RotaryEmbedding
from supreme_robot.streaming_data_loader import (
    StreamingSupremeDataset,
    create_streaming_dataloader,
)
from supreme_robot.train import main
from supreme_robot.trainer import (
    param_groups_for_weight_decay,
    train_model,
    warmup_cosine_schedule,
)
from supreme_robot.transformer import TransformerBlock

__all__ = [
    "SupremeGPTModel",
    "SupremeMultiHeadAttention",
    "RotaryEmbedding",
    "TransformerBlock",
    "FeedForward",
    "StreamingSupremeDataset",
    "create_streaming_dataloader",
    "train_model",
    "param_groups_for_weight_decay",
    "warmup_cosine_schedule",
    "generate",
    "test_text",
    "main",
]
