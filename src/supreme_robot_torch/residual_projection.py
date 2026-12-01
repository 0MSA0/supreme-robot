import torch.nn as nn


class ResidualProjection(nn.Linear):
    """A plain nn.Linear that writes into the residual stream.

    Behaves exactly like nn.Linear (same parameters and state_dict keys); the
    type only marks it so SupremeGPTModel can give it a scaled-down init.
    """
