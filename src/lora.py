"""LoRA adapters and a trainable embedding for the held-out bag class."""
import torch
from torch import nn

from src.data import BAG, BASE_CLASSES


class LoRALinear(nn.Module):
    """base(x) + B(A(x)), with B = 0 at the start so the output is unchanged."""

    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        device = base.weight.device
        self.A = nn.Parameter(torch.randn(rank, base.in_features, device=device)
                              / base.in_features ** 0.5)
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=device))

    def forward(self, x):
        return self.base(x) + x @ self.A.T @ self.B.T


class BagEmbedding(nn.Module):
    """The original class table, with the bag row replaced by a new parameter."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        # The base never saw a bag, so start from the average known class.
        self.bag = nn.Parameter(base.weight[BASE_CLASSES].mean(0).detach().clone())

    def forward(self, y):
        return torch.where((y == BAG).unsqueeze(1), self.bag, self.base(y))


def add_lora(model, rank):
    """Wrap the attention, MLP and adaLN linear layers of every block."""
    for block in model.blocks:
        for parent, name in ((block.attn, "qkv"), (block.attn, "proj"),
                             (block, "fc1"), (block, "fc2"), (block, "ada")):
            setattr(parent, name, LoRALinear(getattr(parent, name), rank))


def prepare(model, method):
    """Set up `model` in place for "loraN", "embedding" or "full" fine-tuning."""
    model.requires_grad_(method == "full")
    model.classes = BagEmbedding(model.classes)
    if method.startswith("lora"):
        add_lora(model, int(method[4:]))
    elif method not in ("embedding", "full"):
        raise ValueError(f"unknown method: {method}")
    return model


def trainable(model):
    return [p for p in model.parameters() if p.requires_grad]
