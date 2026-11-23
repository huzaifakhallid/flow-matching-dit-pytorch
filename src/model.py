"""A small diffusion-style transformer with adaLN-Zero conditioning."""
import math

import torch
from torch import nn
import torch.nn.functional as F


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


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = (self.qkv(x).view(b, n, 3, self.heads, d // self.heads)
                   .permute(2, 0, 3, 1, 4))
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(b, n, d))


class Block(nn.Module):
    """Conditioning sets a shift, scale and gate for each sublayer.

    `ada` starts at zero, so every gate is closed and the block is the identity.
    """

    def __init__(self, width, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=False)
        self.attn = Attention(width, heads)
        self.fc1 = nn.Linear(width, 4 * width)
        self.fc2 = nn.Linear(4 * width, width)
        self.ada = nn.Linear(width, 6 * width)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x, c):
        s1, k1, g1, s2, k2, g2 = self.ada(F.silu(c)).chunk(6, dim=1)
        x = x + g1.unsqueeze(1) * self.attn(modulate(self.norm1(x), s1, k1))
        h = self.fc2(F.gelu(self.fc1(modulate(self.norm2(x), s2, k2))))
        return x + g2.unsqueeze(1) * h


class FlowTransformer(nn.Module):
    def __init__(self, width=256, depth=6, heads=4, patch=2, size=28):
        super().__init__()
        self.patch = patch
        self.embed = nn.Conv2d(1, width, patch, stride=patch)
        self.pos = nn.Parameter(torch.randn(1, (size // patch) ** 2, width) * 0.02)
        self.time = TimeEmbedding(width)
        self.classes = nn.Embedding(11, width)  # ten classes plus null
        nn.init.normal_(self.classes.weight, std=0.02)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.ada = nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, patch * patch)
        for layer in (self.ada, self.out):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x, t, y):
        side = x.shape[-1] // self.patch
        h = self.embed(x).flatten(2).transpose(1, 2) + self.pos
        c = self.time(t) + self.classes(y)
        for block in self.blocks:
            h = block(h, c)
        shift, scale = self.ada(F.silu(c)).chunk(2, dim=1)
        h = self.out(modulate(self.norm(h), shift, scale))
        h = h.transpose(1, 2).reshape(len(x), self.patch ** 2, side, side)
        return F.pixel_shuffle(h, self.patch)


def load_base(path, device):
    """The trained model with its averaged weights."""
    model = FlowTransformer().to(device)
    model.load_state_dict(torch.load(path, map_location=device)["ema"])
    return model
