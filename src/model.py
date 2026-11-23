"""A small diffusion-style transformer with adaLN-Zero conditioning."""
import math

import torch
from torch import nn


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class TimeEmbedding(nn.Module):
    def __init__(self, width, freqs=128):
        super().__init__()
        self.register_buffer(
            "freq", torch.exp(-math.log(10_000) * torch.arange(freqs) / freqs),
            persistent=False)
        self.mlp = nn.Sequential(
            nn.Linear(2 * freqs, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, t):
        # t is in [0, 1]; scaling it spreads it over the sinusoid frequencies.
        a = 1000 * t[:, None] * self.freq[None]
        return self.mlp(torch.cat([a.cos(), a.sin()], dim=1))
